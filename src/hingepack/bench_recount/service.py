from .operating_ledger import operating_ledger
from collections import Counter, defaultdict
from math import exp, isfinite

from .contracts import RuleNotice, Job, Plan, Policy, RISK_CUTOFF
from .constraints import WorkOrder, apply_bench_recount
from .sampling import allocate_quota, plan_samples, reconciliation, sampled_job


def measures(raw):
    return tuple(raw)


def signals(data, estimate, missing=()):
    absent=frozenset(missing)
    scan_count, expected, mass_g, variant, partial, scan_repeat = data
    hits = []
    if not absent.intersection(('scan_count', 'scan_repeat')) and (scan_repeat >= 11 and scan_count <= 16):
        hits.append(RuleNotice('REPEAT_SCAN', '有效扫码数须复核', hard=True))
    if not absent.intersection(('expected', 'mass_g')) and (mass_g >= 3800 and expected <= 10):
        hits.append(RuleNotice('HEAVY_KIT', '重量与应装数不符', hard=False))
    if not absent.intersection(('variant', 'partial')) and (variant >= 7 and partial >= 3):
        hits.append(RuleNotice('VARIANT_COUNT', '非标件补领复点', hard=False))
    return tuple(hits)


def expected_load(measurements):
    scan_count, expected, mass_g, variant, partial, scan_repeat = measurements
    return 1 + int(expected >= 17)


def dispatch_pressure(values, estimate):
    scan_count, expected, mass_g, variant, partial, scan_repeat = values
    return max(0,expected-scan_count+scan_repeat)/15 + partial/12


def confidence_weight(estimate, cutoff):
    shifted = (estimate - cutoff) / max(.5, abs(cutoff) * .35)
    if shifted >= 0:
        return 1 / (1 + exp(-shifted))
    bounded = exp(shifted)
    return bounded / (1 + bounded)


def recommend(assessment, attention, policy):
    raw = assessment.raw
    data = measures(raw.input_values)
    estimate = assessment.estimate
    domain_codes = signals(data, estimate, raw.missing)
    level = confidence_weight(estimate, policy.trigger)
    cost = expected_load(data)
    if not isfinite(estimate) or not 1 <= cost <= 12:
        raise ValueError('处置量不在有效范围')
    if domain_codes and domain_codes[0].hard:
        state = '暂停'
        reason = domain_codes[0].rule_id
        summary = domain_codes[0].meaning
    elif raw.key in attention or assessment.uncertain:
        state = '人工判读'
        reason = 'OUT_OF_REFERENCE' if raw.key in attention else 'INSUFFICIENT_CALIBRATION'
        summary = '分布偏移或校准量不足，需核对原始单据'
    elif domain_codes or estimate >= policy.trigger:
        state = '候选'
        reason = domain_codes[0].rule_id if domain_codes else 'ABOVE_TRIGGER'
        summary = domain_codes[0].meaning if domain_codes else '达到本班复核阈值'
    else:
        state = '观察'
        reason = 'BELOW_TRIGGER'
        summary = '保留记录并等待下一次巡查'
    return Job(raw.key, raw.cohort, round(estimate, 4), assessment.lower, assessment.upper, cost,
               state, reason, summary, round(level, 5), tuple(item.rule_id for item in domain_codes))


def allocate(assessments, attention, policy, *, revisions=None, receipts=None, frozen=(), seed=''):
    work = [WorkOrder(recommend(assessment, attention, policy), assessment) for assessment in assessments]
    if len({item.job.key for item in work}) != len(work):
        raise ValueError('待处理单据编号重复')
    candidates = sorted((order for order in work if order.job.state == '候选'),
                        key=lambda order: (not bool(order.job.rule_hits), -dispatch_pressure(order.assessment.raw.input_values, order.job.estimate),
                                           -order.job.priority, order.job.cost, order.job.key))
    low_jobs = sorted((item.job for item in work if item.job.state == '观察'),
                      key=lambda job: (job.cohort, job.key))
    populations = Counter(job.cohort for job in low_jobs)
    remaining = policy.capacity
    used = defaultdict(int)
    allocated = {}

    def wait(order, reason, evidence):
        allocated[order.job.key] = order.job.change('候补', reason, evidence)

    def admit(order):
        nonlocal remaining
        job = order.job
        if job.cost > remaining:
            wait(order,'CAPACITY_REACHED','剩余作业额度不足')
        elif used[job.cohort] + job.cost > policy.group_quota:
            wait(order,'GROUP_CAP_REACHED','已达分区额度上限')
        else:
            remaining -= job.cost
            used[job.cohort] += job.cost
            allocated[job.key] = job.change('已分派', job.reason, job.summary)
            return True
        return False

    # High-risk work keeps its stations first.  Low-risk sampling is funded
    # only from what high-risk leaves behind: one station per area first, then
    # round-robin extras.  If the leftover cannot reach every area the draw
    # still proceeds where it can, but the estimate stays withheld
    # (SAMPLING_GAP) — an area with no chance is never silently skipped.
    apply_bench_recount(candidates, admit, wait)
    if set(allocated) != {item.job.key for item in candidates}:
        raise ArithmeticError('存在未经过工位规则的候选单据')
    risk_used = sum(job.cost for job in allocated.values() if job.state == '已分派')

    quotas = allocate_quota(populations, policy.capacity - risk_used, base=1)
    sampling = plan_samples(low_jobs, quotas, revisions=revisions,
                            receipts=receipts, frozen=frozen, seed=seed)
    for unit in sampling.units:
        used[unit.cohort] += 1
        source = next(job for job in low_jobs if job.key == unit.key)
        allocated[unit.key] = sampled_job(source, unit)
    remaining = policy.capacity - risk_used - sampling.station_cost
    if remaining < 0 or risk_used + sampling.station_cost + remaining != policy.capacity:
        raise ArithmeticError('派发余额核对失败')

    resolved = sorted((allocated.get(item.job.key,item.job) for item in work),
                      key=lambda job: (job.state != '已分派', job.state == '观察', -job.priority, job.key))
    if sum(used.values()) + remaining != policy.capacity:
        raise ArithmeticError('派发余额核对失败')
    reconciliation(sampling, policy.capacity, risk_used, remaining)
    return Plan(tuple(resolved), policy.capacity, remaining, tuple(sorted(used.items())), sampling)


def plan_jobs(assessments, attention, capacity, mode='balanced', *, revisions=None, receipts=None,
              frozen=(), seed=''):
    return allocate(assessments, frozenset(attention), Policy.select(capacity, mode),
                    revisions=revisions, receipts=receipts, frozen=frozen, seed=seed)


def action_evidence(plan):
    counts = Counter(job.state for job in plan.jobs)
    status = [{'处置': state, '单量': count} for state, count in sorted(counts.items())]
    status.extend({'处置': '分区 ' + group, '额度': cost} for group, cost in plan.used_by_group)
    status += [{'处置': '剩余额度', '额度': plan.balance}]
    return status


def count_track(raw):
    expected = raw[1]
    return int(expected//6)


def operating_group(assessments, progression):
    source={line.raw.key:line.raw.input_values for line in assessments}
    cells=Counter()
    for work in progression.jobs:
        if work.state != '已分派':
            continue
        band=count_track(source[work.key])
        cells[work.cohort,band] += work.cost
    return [{ '作业区': zone, '封箱台': band, '班组用量': total } for (zone,band),total in sorted(cells.items())]

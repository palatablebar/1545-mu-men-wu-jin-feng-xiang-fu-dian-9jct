"""Low-risk (观察档) station sampling and missed-detection estimation.

High-risk boxes are dispatched to stations by the rules in ``service``.  The
boxes that remain in the calibrated 观察 tier are never inspected, so their
defect rate is the *missed* rate of the shift.  Because stations are scarce a
small sample of those boxes is checked, drawing on the same station pool:

* the sample budget is whatever capacity is left after high-risk work keeps
  its stations;
* every work area with 观察 boxes gets a non-zero inclusion chance when the
  budget reaches it, and quota is spread round-robin across areas;
* a deterministic, outcome-independent draw inside each area gives every box
  the same inclusion probability ``quota / population``;
* the missed count is the Horvitz-Thompson sum ``sum(1 / inclusion)`` over
  sampled positives, divided by the whole 观察 population.

The estimate is withheld when an area could not be sampled at all, or when a
drawn box has no receipt on the accepted revision.  Re-running with receipts
only (same observations, same capacity) draws exactly the same boxes and counts
each sample station once; a ``frozen`` key list also pins earlier draws.
"""

from collections import defaultdict
from hashlib import blake2s
from math import fsum, sqrt

from .contracts import Job, MissedReport, SampleUnit, SamplingPlan, ZoneFrame

SAMPLE_REASON = 'LOW_RISK_SAMPLE'
SAMPLE_SUMMARY = '观察档低风险箱抽查'
SAMPLE_COST = 1


def ranking(seed, cohort, key):
    """Deterministic, outcome-independent draw order inside one work area."""
    return blake2s(f'{seed}|{cohort}|{key}'.encode('utf-8'), digest_size=8).digest()


def receipt_state(per_key, revision):
    """Classify a receipt against the accepted revision.

    ``per_key`` maps revision -> ``(revision, outcome, observed, result_day)``
    for every receipt filed on that box key.  Only a receipt signed on the
    accepted revision with a mature result counts; a receipt filed on another
    revision is reported as ``版次不符`` so it cannot silently stand in for a
    missing same-version receipt.
    """
    per_key = per_key or {}
    match = per_key.get(revision)
    if match is None:
        return ('版次不符', None) if per_key else ('待回执', None)
    rev, outcome, observed, result_day = match
    if rev != revision:
        return '版次不符', None
    if result_day is None or not observed or outcome not in (0, 1):
        return '待回执', None
    return '已回执', float(outcome)


def allocate_quota(populations, budget, *, base=0):
    """Quota per area: a base draw per area first, then round-robin extras.

    ``populations`` maps cohort -> 观察 population.  ``base`` is one station
    held for every area so each keeps a non-zero inclusion chance; extras are
    then spent round-robin, largest area first, up to ``budget`` or until every
    area is fully enumerated.
    """
    order = sorted(populations, key=lambda name: (-populations[name], name))
    quotas = dict.fromkeys(order, 0)
    remaining = min(max(0, budget), sum(populations.values()))
    if base:
        for name in order:
            if remaining and quotas[name] < populations[name]:
                quotas[name] = 1
                remaining -= 1
    cursor = 0
    while remaining > 0 and order:
        name = order[cursor % len(order)]
        if quotas[name] < populations[name]:
            quotas[name] += 1
            remaining -= 1
        cursor += 1
    return quotas


def plan_samples(low_jobs, quotas, *, revisions, seed='', receipts=None, frozen=()):
    """Build the per-area frame from ``quotas`` and draw the boxes.

    ``quota`` maps cohort -> number of boxes to draw (already capped by the
    caller against both population and station budget).  ``revisions`` maps
    key -> accepted revision; ``receipts`` maps key -> {revision: (revision,
    outcome, observed, result_day)}.  A zero quota leaves that area uncovered,
    which :func:`estimate_missed` reports as a sampling gap.
    """
    revisions = revisions or {}
    receipts = receipts or {}
    frozen = frozenset(frozen)
    zones = defaultdict(list)
    for job in low_jobs:
        zones[job.cohort].append(job)
    for group in zones.values():
        group.sort(key=lambda job: job.key)
    frame = []
    units = []
    for name in sorted(zones):
        group = zones[name]
        population = len(group)
        quota = min(quotas.get(name, 0), population)
        by_key = {job.key: job for job in group}
        chosen = []
        if quota:
            pinned = sorted((job.key for job in group if job.key in frozen),
                            key=lambda key: ranking(seed, name, key))[:quota]
            chosen.extend(pinned)
            if len(chosen) < quota:
                spare = sorted((job.key for job in group if job.key not in chosen),
                               key=lambda key: ranking(seed, name, key))
                chosen.extend(spare[:quota - len(chosen)])
            chosen.sort(key=lambda key: ranking(seed, name, key))
        inclusion = quota / population if quota else 0.
        frame.append(ZoneFrame(name, population, quota, inclusion,
                               tuple(job.key for job in group), tuple(chosen)))
        for key in chosen:
            job = by_key[key]
            revision = revisions.get(key)
            label, outcome = receipt_state(receipts.get(key), revision)
            units.append(SampleUnit(key, name, job.estimate, inclusion, 1 / inclusion,
                                    label, outcome, revision, key in frozen))
    return SamplingPlan(tuple(frame), tuple(sorted(units, key=lambda unit: (unit.cohort, unit.key))))


def estimate_missed(frame, units):
    """Horvitz-Thompson missed count / rate over the 观察 population."""
    population = sum(zone.population for zone in frame)
    base = dict(population=population, sample_size=len(units), zone_count=len(frame),
                covered_zones=sum(zone.quota > 0 for zone in frame))
    empty = dict(missed=None, rate=None, variance=None, lower=None, upper=None)
    if not frame:
        return MissedReport('NO_LOW_RISK', False, ('无观察档低风险箱可抽查',), **base, **empty)
    uncovered = tuple(zone.cohort for zone in frame if zone.quota == 0)
    if uncovered:
        reasons = tuple(f'作业区未入样:{name}' for name in uncovered)
        return MissedReport('SAMPLING_GAP', False, reasons, **base, **empty)
    pending = tuple(unit.key for unit in units if unit.receipt != '已回执')
    if pending:
        reasons = tuple(f'缺同版回执:{key}' for key in pending)
        return MissedReport('RECEIPT_PENDING', False, reasons, **base, **empty)
    missed = fsum(unit.weight for unit in units if unit.outcome == 1)
    rate = missed / population
    variance = 0.
    defined = True
    for zone in frame:
        facts = [unit.outcome for unit in units if unit.cohort == zone.cohort]
        size = len(facts)
        if size == zone.population:
            continue
        if size < 2:
            # One draw per stratum cannot estimate within-stratum spread.  Do
            # not fabricate a zero interval (TRAP-43); leave bounds undefined.
            defined = False
            break
        centre = fsum(facts) / size
        spread = fsum((value - centre) ** 2 for value in facts) / (size - 1)
        variance += zone.population ** 2 * (1 - size / zone.population) * spread / size
    if not defined:
        variance = None
    lower = upper = None
    if variance is not None:
        band = 1.96 * sqrt(variance) / population if variance else 0.
        lower = min(1., max(0., rate - band))
        upper = min(1., max(0., rate + band))
    return MissedReport('PUBLISHED', True, (), missed=missed, rate=rate, variance=variance,
                        lower=lower, upper=upper, **base)


def sample_view(plan):
    """Export-friendly sampling evidence."""
    report = plan.report
    design = [{'作业区': zone.cohort, '观察箱数': zone.population, '入样名额': zone.quota,
               '入样概率': round(zone.inclusion, 6), '抽中箱数': len(zone.selected),
               '抽中单号': list(zone.selected)} for zone in plan.frame]
    units = [{'单号': unit.key, '作业区': unit.cohort, '估计': round(unit.estimate, 4),
              '入样概率': round(unit.inclusion, 6), '权重': round(unit.weight, 6),
              '回执': unit.receipt, '版次': unit.revision, '实绩': unit.outcome,
              '沿用上批': unit.frozen} for unit in plan.units]
    estimate = {'状态': report.status, '发布': report.published, '原因': list(report.reasons),
                '低风险箱': report.population, '抽查箱': report.sample_size,
                '作业区': report.zone_count, '入样作业区': report.covered_zones,
                '漏检数估计': None if report.missed is None else round(report.missed, 6),
                '漏检率估计': None if report.rate is None else round(report.rate, 6),
                '方差': None if report.variance is None else round(report.variance, 8),
                '下限': None if report.lower is None else round(report.lower, 6),
                '上限': None if report.upper is None else round(report.upper, 6)}
    return {'design': design, 'units': units, 'estimate': estimate}


def reconciliation(plan, capacity, risk_stations, balance):
    """Rows that tie sampling, stations and the estimate together for export."""
    report = plan.report
    sampled = plan.station_cost
    if risk_stations + sampled + balance != capacity:
        raise ArithmeticError('抽查与高风险工位及结余未闭合')
    total_weight = round(fsum(unit.weight for unit in plan.units), 6)
    rows = [{'核对项': '低风险观察箱', '数量': report.population},
            {'核对项': '应入样作业区', '数量': report.zone_count},
            {'核对项': '已入样作业区', '数量': report.covered_zones},
            {'核对项': '抽查箱数', '数量': sampled},
            {'核对项': '抽查工位单位', '数量': sampled},
            {'核对项': '高风险工位单位', '数量': risk_stations},
            {'核对项': '工位额度', '数量': capacity},
            {'核对项': '工位结余', '数量': balance},
            {'核对项': '入样权重合计', '数量': total_weight},
            {'核对项': '漏检估计状态', '数量': report.status}]
    return rows


def sampled_job(job, unit):
    """Turn a 观察 job into a station-consuming sample job."""
    return Job(key=job.key, cohort=job.cohort, estimate=job.estimate,
               lower=job.lower, upper=job.upper, cost=SAMPLE_COST, state='已分派',
               reason=SAMPLE_REASON,
               summary=f'{SAMPLE_SUMMARY} · 入样概率 {unit.inclusion:.4f}',
               priority=job.priority, rule_hits=job.rule_hits, track='sample',
               inclusion=unit.inclusion, weight=unit.weight, receipt=unit.receipt,
               outcome=unit.outcome)

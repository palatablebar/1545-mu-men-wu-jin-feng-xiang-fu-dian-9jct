from copy import deepcopy

import pytest

from hingepack.bench_recount.contracts import Job
from hingepack.bench_recount.sampling import (
    allocate_quota, plan_samples, receipt_state,
)
from hingepack.pipeline import execute, open_fixture


def _job(key, cohort, estimate=.2):
    return Job(key, cohort, estimate, None, None, 1, '观察', 'BELOW_TRIGGER', '', 0., ())


def low_jobs(counts):
    jobs = []
    for cohort, size in counts.items():
        jobs.extend(_job(f'{cohort}-{i}', cohort) for i in range(size))
    return jobs


def revisions_for(jobs, revision=1):
    return {job.key: revision for job in jobs}


def settled_receipts(plan, outcomes, revision=1):
    """Build same-version receipts for every drawn unit."""
    return {unit.key: {revision: (revision, outcomes.get(unit.key, 0.), True, 90)}
            for unit in plan.units}


def test_every_area_gets_nonzero_inclusion_when_budget_reaches_them():
    populations = {'甲区': 4, '乙区': 2, '丙区': 3}
    quotas = allocate_quota(populations, 5, base=1)
    assert all(quotas[name] >= 1 for name in populations)
    assert sum(quotas.values()) == 5


def test_quota_never_exceeds_population_and_budget():
    populations = {'甲区': 2, '乙区': 1}
    quotas = allocate_quota(populations, 99, base=1)
    assert quotas == {'甲区': 2, '乙区': 1}


def test_inclusion_probability_is_quota_over_population():
    plan = plan_samples(low_jobs({'甲区': 4, '乙区': 2}), {'甲区': 2, '乙区': 1}, revisions={})
    by_zone = {zone.cohort: zone for zone in plan.frame}
    assert by_zone['甲区'].inclusion == .5 and by_zone['乙区'].inclusion == .5
    for unit in plan.units:
        assert unit.weight == pytest.approx(1 / unit.inclusion)


def test_draw_is_deterministic_and_outcome_independent():
    jobs = low_jobs({'甲区': 6})
    first = plan_samples(jobs, {'甲区': 2}, revisions={}, seed='s1')
    second = plan_samples(list(reversed(jobs)), {'甲区': 2}, revisions={}, seed='s1')
    assert first.frame[0].selected == second.frame[0].selected
    different = plan_samples(jobs, {'甲区': 2}, revisions={}, seed='s2')
    assert different.frame[0].selected != first.frame[0].selected


def test_frozen_keys_are_kept_on_rerun():
    jobs = low_jobs({'甲区': 6})
    pinned = _job('甲区-3', '甲区')
    plan = plan_samples(jobs, {'甲区': 2}, revisions={}, seed='s', frozen=(pinned.key,))
    assert pinned.key in plan.frame[0].selected


def test_estimate_withholds_when_an_area_cannot_be_sampled():
    plan = plan_samples(low_jobs({'甲区': 3, '乙区': 2}), {'甲区': 1, '乙区': 0}, revisions={})
    report = plan.report
    assert report.status == 'SAMPLING_GAP' and not report.published
    assert '作业区未入样:乙区' in report.reasons


def test_estimate_withholds_until_same_version_receipts_arrive():
    jobs = low_jobs({'甲区': 4})
    plan = plan_samples(jobs, {'甲区': 2}, revisions=revisions_for(jobs))
    assert plan.report.status == 'RECEIPT_PENDING' and not plan.report.published
    settled = plan_samples(jobs, {'甲区': 2}, revisions=revisions_for(jobs),
                           receipts=settled_receipts(plan, {}))
    assert settled.report.status == 'PUBLISHED' and settled.report.published


def test_receipt_on_wrong_revision_is_not_accepted():
    assert receipt_state({1: (1, 0., True, 5)}, 2) == ('版次不符', None)
    assert receipt_state({1: (1, 0., True, 5)}, 1) == ('已回执', 0.)
    assert receipt_state({1: (1, None, True, None)}, 1) == ('待回执', None)
    assert receipt_state(None, 1) == ('待回执', None)


def test_horvitz_thompson_missed_count_uses_weights():
    jobs = low_jobs({'甲区': 4, '乙区': 3})
    quotas = {'甲区': 2, '乙区': 1}
    plan = plan_samples(jobs, quotas, revisions=revisions_for(jobs))
    positives = {unit.key: 1. for unit in plan.units if unit.cohort == '乙区'}
    positives[next(unit.key for unit in plan.units if unit.cohort == '甲区')] = 1.
    settled = plan_samples(jobs, quotas, revisions=revisions_for(jobs),
                           receipts=settled_receipts(plan, positives))
    report = settled.report
    expected = sum(unit.weight for unit in settled.units if unit.outcome == 1)
    assert expected > 0
    assert report.missed == pytest.approx(expected)
    assert report.rate == pytest.approx(expected / 7)


def test_rerun_with_receipts_keeps_draw_and_decisions():
    base = open_fixture()
    before = execute(base['records'], 12, 'balanced')
    drawn = [unit['单号'] for unit in before['sampling']['units']]
    records = deepcopy(base['records'])
    for row in records:
        if row['key'] in drawn and row.get('result_day') is None:
            row['result_day'] = row['day']
            row['outcome'] = 1.
    after = execute(records, 12, 'balanced')
    assert [unit['单号'] for unit in after['sampling']['units']] == drawn
    assert {r['key']: r['state'] for r in before['rows']} == {r['key']: r['state'] for r in after['rows']}
    assert after['sampling']['estimate']['状态'] == 'PUBLISHED'


def test_missing_receipt_withholds_in_preset():
    report = execute(open_fixture()['records'], 12, 'balanced')
    assert report['sampling']['estimate']['状态'] == 'RECEIPT_PENDING'
    assert report['sampling']['estimate']['发布'] is False


def test_receipt_on_dropped_revision_does_not_publish():
    # A newer revision without a result is accepted; an older revision that has
    # a result must not be used as the sampled receipt.
    base = open_fixture()
    before = execute(base['records'], 12, 'balanced')
    drawn = {unit['单号'] for unit in before['sampling']['units']}
    records = deepcopy(base['records'])
    additions = []
    for row in records:
        if row['key'] in drawn and row.get('result_day') is None:
            newer = {**row, 'revision': 2, 'received': row['day']}
            older = {**row, 'result_day': row['day'], 'outcome': 1.}
            additions.extend((newer, older))
    report = execute(records + additions, 12, 'balanced')
    assert report['sampling']['estimate']['状态'] == 'RECEIPT_PENDING'
    assert all(unit['回执'] == '待回执' for unit in report['sampling']['units'])


def test_sample_draw_survives_input_reordering():
    base = open_fixture()
    forward = execute(base['records'], 12, 'balanced')
    backward = execute(list(reversed(base['records'])), 12, 'balanced')
    assert forward['sampling']['units'] == backward['sampling']['units']
    assert forward['sampling']['design'] == backward['sampling']['design']


def test_sampling_and_risk_share_one_budget():
    report = execute(open_fixture()['records'], 12, 'balanced')
    sample_stations = sum(row['cost'] for row in report['rows'] if row['track'] == 'sample')
    risk_stations = sum(row['cost'] for row in report['rows'] if row['track'] == 'risk' and row['state'] == '已分派')
    assert sample_stations + risk_stations + report['metrics'][-1]['value'] == 12
    rows = {row['核对项']: row['数量'] for row in report['sections'][6]['records'] if '核对项' in row}
    assert rows['抽查工位单位'] == sample_stations
    assert rows['高风险工位单位'] == risk_stations


def test_tight_capacity_keeps_high_risk_stations():
    # With too few stations to reach every area, high-risk work is preserved and
    # the estimate is withheld rather than displacing it.
    report = execute(open_fixture()['records'], 7, 'balanced')
    assert report['sampling']['estimate']['状态'] == 'SAMPLING_GAP'
    assert report['sampling']['estimate']['发布'] is False
    assert any(row['state'] == '已分派' and row['track'] == 'risk' for row in report['rows'])


def test_sample_unit_never_counts_two_stations():
    report = execute(open_fixture()['records'], 12, 'balanced')
    units = report['sampling']['units']
    assert len({unit['单号'] for unit in units}) == len(units)
    assert all(row['cost'] == 1 for row in report['rows'] if row['track'] == 'sample')

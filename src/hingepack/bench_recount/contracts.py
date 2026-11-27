from dataclasses import dataclass, replace

RISK_CUTOFF = 0.57


@dataclass(frozen=True, slots=True)
class Policy:
    capacity: int
    group_quota: int
    trigger: float

    @classmethod
    def select(cls, capacity, mode):
        if type(capacity) is not int or not 1 <= capacity <= 60:
            raise ValueError('本班额度须在 1 至 60 之间')
        if mode == 'balanced':
            per_group = max(3, (capacity*3 + 4)//5)
            return cls(capacity, per_group, RISK_CUTOFF)
        if mode == 'focus':
            return cls(capacity, capacity, RISK_CUTOFF * .92)
        raise ValueError('未知复核策略')


@dataclass(frozen=True, slots=True)
class RuleNotice:
    rule_id: str
    meaning: str
    hard: bool = False


@dataclass(frozen=True, slots=True)
class Job:
    key: str
    cohort: str
    estimate: float
    lower: float | None
    upper: float | None
    cost: int
    state: str
    reason: str
    summary: str
    priority: float
    rule_hits: tuple[str, ...]
    track: str = 'risk'
    inclusion: float | None = None
    weight: float | None = None
    receipt: str | None = None
    outcome: float | None = None

    def change(self, state, reason, summary):
        return replace(self, state=state, reason=reason, summary=summary)


@dataclass(frozen=True, slots=True)
class ZoneFrame:
    cohort: str
    population: int
    quota: int
    inclusion: float
    keys: tuple[str, ...]
    selected: tuple[str, ...]

    def __post_init__(self):
        if self.population < 1 or not 0 <= self.quota <= self.population:
            raise ValueError('抽样本量与入样框不符')
        if self.quota and self.inclusion <= 0:
            raise ValueError('入样概率必须为正')
        if not 0 <= self.inclusion <= 1:
            raise ValueError('入样概率必须落在 0 到 1 之间')


@dataclass(frozen=True, slots=True)
class SampleUnit:
    key: str
    cohort: str
    estimate: float
    inclusion: float
    weight: float
    receipt: str
    outcome: float | None
    revision: int | None
    frozen: bool = False

    def __post_init__(self):
        if self.inclusion <= 0 or self.weight <= 0:
            raise ValueError('抽查箱缺少可核算的入样概率')
        if abs(self.weight * self.inclusion - 1) > 1e-9:
            raise ValueError('抽查权重与入样概率不互为倒数')


@dataclass(frozen=True, slots=True)
class MissedReport:
    status: str
    published: bool
    reasons: tuple[str, ...]
    population: int
    sample_size: int
    zone_count: int
    covered_zones: int
    missed: float | None
    rate: float | None
    variance: float | None
    lower: float | None
    upper: float | None


@dataclass(frozen=True, slots=True)
class SamplingPlan:
    frame: tuple[ZoneFrame, ...]
    units: tuple[SampleUnit, ...] = ()

    @property
    def report(self):
        from .sampling import estimate_missed

        return estimate_missed(self.frame, self.units)

    @property
    def station_cost(self):
        return len(self.units)


@dataclass(frozen=True, slots=True)
class Plan:
    jobs: tuple[Job, ...]
    capacity: int
    balance: int
    used_by_group: tuple[tuple[str, int], ...]
    sampling: SamplingPlan | None = None

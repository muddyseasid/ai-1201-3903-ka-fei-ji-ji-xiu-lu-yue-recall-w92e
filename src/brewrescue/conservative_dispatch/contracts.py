from dataclasses import dataclass, field
from math import log, sqrt
from typing import Mapping

from ..model import ContractError, integer, mapping, number


@dataclass(frozen=True)
class ConservativePolicy:
    """Thresholds for the conservative dispatch lane.

    ``min_samples`` is the small-sample guard: a cohort below it never trips the
    guard regardless of its raw failure rate, so a fresh shift cannot be
    downgraded on a single unlucky visit. ``failure_rate`` is the tolerated
    rate; the Wilson lower bound of the observed rate must exceed it before a
    cohort is considered genuinely out of tolerance.
    """

    min_samples: int
    failure_rate: float
    confidence: float
    load_tightening: float
    settings: Mapping = field(default_factory=dict)

    @classmethod
    def load(cls, policy):
        raw = mapping(policy.get('conservative', {}), 'conservative')
        rate = number(raw.get('failure_rate', .35), 'conservative failure_rate', .01, .99)
        return cls(integer(raw.get('min_samples', 6), 'conservative min_samples', 1, 10000),
                   rate,
                   number(raw.get('confidence', .9), 'conservative confidence', .5, .9999),
                   number(raw.get('load_tightening', .25), 'conservative load_tightening', 0, 1),
                   raw)


@dataclass(frozen=True)
class RiskVerdict:
    lane: str
    reason: str
    risky_groups: frozenset
    risky_adapters: frozenset
    lane_stat: Mapping
    route_stats: Mapping
    group_stats: Mapping
    adapter_stats: Mapping

    @property
    def conservative(self):
        return self.lane == 'conservative'


def wilson_lower_bound(failures, total, confidence):
    """One-sided Wilson lower bound of the failure rate.

    Using a lower confidence bound rather than the raw ratio is what makes the
    small-sample guard robust: with few observations the bound stays below the
    policy rate even when every early visit failed, so the cohort is not
    prematurely condemned.
    """
    if total <= 0:
        return 0.0
    # One-sided normal critical value derived from the two-sided z table.
    z = _critical_z(confidence)
    phat = failures / total
    denom = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)
    return max(0.0, (centre - margin) / denom)


def _critical_z(confidence):
    # Inverse standard-normal CDF via Beasley-Springer-Moro for the upper tail.
    p = 1 - (1 - confidence) / 2
    if p <= .5:
        raise ContractError('conservative confidence', 'CONFIDENCE_OUT_OF_RANGE')
    q = 1 - p
    t = sqrt(-2 * log(q))
    c0, c1, c2 = 2.515517, .802853, .010328
    d1, d2, d3 = 1.432788, .189269, .001308
    return t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)


def _stats(tally, policy):
    report = {}
    for name, cell in tally.items():
        total, failed = cell['total'], cell['failed']
        bound = wilson_lower_bound(failed, total, policy.confidence)
        report[name] = {
            'total': total,
            'failed': failed,
            'failure_rate': round(failed / total, 6) if total else None,
            'wilson_lower': round(bound, 6),
            'sufficient_sample': total >= policy.min_samples,
            'out_of_tolerance': total >= policy.min_samples and bound > policy.failure_rate,
        }
    return report


def _pool(tally):
    """Merge every route-label cohort into one gating cohort.

    The lane label is a decision output, not a stable cohort identity: outcomes
    recorded before a switch are stored under ``standard`` and later ones under
    ``conservative``. Judging each label separately would strand the early
    failures and make recovery impossible, so the gate pools all labels while
    the per-label breakdown is still exposed for transparency.
    """
    total = sum(cell['total'] for cell in tally.values())
    failed = sum(cell['failed'] for cell in tally.values())
    return {'total': total, 'failed': failed}


def adjudicate(observed, policy):
    """Decide the lane and the sanctioned groups/adapters from outcomes.

    The lane switches only when the pooled dispatch cohort has enough evidence
    AND its lower-bound failure rate crosses the threshold. Group and adapter
    penalties are then scoped independently so failures concentrated in one
    group never punish unrelated cohorts; whether a candidate sharing a
    connector chain is affected is resolved later against the actual adapter
    graph rather than by name similarity.
    """
    config = ConservativePolicy.load(policy)
    route_stats = _stats(observed.get('routes', {}), config)
    group_stats = _stats(observed.get('groups', {}), config)
    adapter_stats = _stats(observed.get('adapters', {}), config)
    lane_stat = _stats({'dispatch': _pool(observed.get('routes', {}))}, config)['dispatch']

    breach = lane_stat['out_of_tolerance']
    risky_groups = frozenset(name for name, cell in group_stats.items() if cell['out_of_tolerance'])
    risky_adapters = frozenset(name for name, cell in adapter_stats.items() if cell['out_of_tolerance'])

    if lane_stat['total'] == 0:
        reason = 'NO_OBSERVATIONS'
    elif not lane_stat['sufficient_sample']:
        reason = 'INSUFFICIENT_SAMPLE'
    elif not breach:
        reason = 'WITHIN_TOLERANCE'
    else:
        reason = 'FAILURE_RATE_BREACH'
    lane = 'conservative' if breach else 'standard'
    return RiskVerdict(lane, reason, risky_groups, risky_adapters,
                       lane_stat, route_stats, group_stats, adapter_stats)

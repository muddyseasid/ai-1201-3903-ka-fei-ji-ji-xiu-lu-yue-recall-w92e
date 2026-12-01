from .contracts import ConservativePolicy, adjudicate


def validate(policy):
    return ConservativePolicy.load(policy)


def decide_lane(snapshot, observed):
    """Return the risk verdict for the current point-in-time observations."""
    return adjudicate(observed, snapshot.policy)


def to_cohort(verdict):
    from ..technician_load.contracts import Cohort
    if not verdict.conservative:
        return Cohort(lane='standard', reason=verdict.reason)
    return Cohort(lane='conservative',
                  experiment=';'.join(sorted(verdict.risky_groups)) or 'route',
                  reason=verdict.reason)

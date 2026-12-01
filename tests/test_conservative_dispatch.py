from brewrescue.conservative_dispatch.contracts import (
    ConservativePolicy,
    adjudicate,
    wilson_lower_bound,
)
from brewrescue.conservative_dispatch.service import decide_lane, to_cohort
from tests.fixture import Base


POLICY = {'conservative': {'min_samples': 6, 'failure_rate': .35, 'confidence': .9}}


def tally(total, failed):
    return {'standard': {'total': total, 'failed': failed}}


class TestSmallSampleGuard(Base):
    def test_empty_observations_keep_standard_lane(self):
        verdict = adjudicate({'routes': {}, 'groups': {}, 'adapters': {}}, POLICY)
        self.assertEqual(verdict.lane, 'standard')
        self.assertEqual(verdict.reason, 'NO_OBSERVATIONS')

    def test_all_failing_but_below_minimum_sample_is_not_downgraded(self):
        # Even a 100% raw failure rate must not trip the guard while the cohort
        # is smaller than the minimum evidence size.
        observed = {'routes': tally(3, 3), 'groups': {}, 'adapters': {}}
        verdict = adjudicate(observed, POLICY)
        self.assertEqual(verdict.lane, 'standard')
        self.assertEqual(verdict.reason, 'INSUFFICIENT_SAMPLE')
        self.assertGreater(verdict.route_stats['standard']['wilson_lower'], .35)

    def test_wilson_bound_shrinks_with_small_samples(self):
        self.assertLess(wilson_lower_bound(3, 3, .9), wilson_lower_bound(10, 10, .9))

    def test_breach_requires_enough_evidence_and_crossing_bound(self):
        verdict = adjudicate({'routes': tally(8, 8), 'groups': {}, 'adapters': {}}, POLICY)
        self.assertEqual(verdict.lane, 'conservative')
        self.assertEqual(verdict.reason, 'FAILURE_RATE_BREACH')

    def test_moderate_rate_with_large_sample_stays_standard(self):
        verdict = adjudicate({'routes': tally(20, 4), 'groups': {}, 'adapters': {}}, POLICY)
        self.assertEqual(verdict.lane, 'standard')
        self.assertEqual(verdict.reason, 'WITHIN_TOLERANCE')

    def test_cohort_matches_verdict(self):
        verdict = adjudicate({'routes': tally(8, 8),
                              'groups': {'onsite': {'total': 8, 'failed': 8}},
                              'adapters': {}}, POLICY)
        cohort = to_cohort(verdict)
        self.assertEqual(cohort.lane, 'conservative')
        self.assertEqual(cohort.experiment, 'onsite')
        self.assertEqual(to_cohort(adjudicate({'routes': {}, 'groups': {}, 'adapters': {}}, POLICY)).lane,
                         'standard')

    def test_policy_defaults_validate_on_empty_mapping(self):
        config = ConservativePolicy.load({})
        self.assertEqual(config.min_samples, 6)
        self.assertEqual(config.failure_rate, .35)
        self.assertEqual(config.load_tightening, .25)

    def test_decide_lane_reads_snapshot_policy(self):
        self.publish()
        verdict = decide_lane(self.desk.catalog.read(),
                              {'routes': {}, 'groups': {}, 'adapters': {}})
        self.assertEqual(verdict.lane, 'standard')


class TestGroupScoping(Base):
    def test_failure_concentrated_in_one_group_only_penalises_that_group(self):
        observed = {'routes': tally(8, 8),
                    'groups': {'onsite': {'total': 8, 'failed': 8},
                               'depot': {'total': 8, 'failed': 1}},
                    'adapters': {}}
        verdict = adjudicate(observed, POLICY)
        self.assertEqual(verdict.lane, 'conservative')
        self.assertEqual(set(verdict.risky_groups), {'onsite'})
        self.assertFalse(verdict.group_stats['depot']['out_of_tolerance'])

    def test_adapter_penalty_is_independent_of_group_penalty(self):
        observed = {'routes': tally(8, 8),
                    'groups': {},
                    'adapters': {'coupler12': {'total': 8, 'failed': 8}}}
        verdict = adjudicate(observed, POLICY)
        self.assertEqual(set(verdict.risky_adapters), {'coupler12'})
        self.assertEqual(set(verdict.risky_groups), set())

    def test_small_sample_group_is_never_sanctioned(self):
        observed = {'routes': tally(8, 8),
                    'groups': {'onsite': {'total': 2, 'failed': 2}},
                    'adapters': {}}
        verdict = adjudicate(observed, POLICY)
        self.assertEqual(set(verdict.risky_groups), set())

    def test_gate_pools_lane_labels_so_cohort_can_recover(self):
        # Eight failures stranded under 'standard', then successes recorded
        # under 'conservative' after the switch. Pooling must dilute the rate
        # instead of treating the two labels as unrelated, unrecoverable queues.
        split = {'standard': {'total': 8, 'failed': 8},
                 'conservative': {'total': 40, 'failed': 0}}
        verdict = adjudicate({'routes': split, 'groups': {}, 'adapters': {}}, POLICY)
        self.assertEqual(verdict.lane_stat['total'], 48)
        self.assertEqual(verdict.lane_stat['failed'], 8)
        self.assertEqual(verdict.lane, 'standard')
        self.assertEqual(verdict.reason, 'WITHIN_TOLERANCE')
        self.assertEqual(set(verdict.route_stats), {'standard', 'conservative'})

    def test_breach_visible_in_pool_even_when_split_across_labels(self):
        split = {'standard': {'total': 5, 'failed': 4},
                 'conservative': {'total': 5, 'failed': 4}}
        verdict = adjudicate({'routes': split, 'groups': {}, 'adapters': {}}, POLICY)
        self.assertEqual(verdict.lane, 'conservative')
        self.assertEqual(verdict.lane_stat['total'], 10)

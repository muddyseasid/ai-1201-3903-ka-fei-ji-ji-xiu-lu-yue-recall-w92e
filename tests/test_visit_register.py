from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from brewrescue.visit_register.contracts import RunKey
from brewrescue.model import Conflict, ContractError, Missing, Request
from tests.fixture import Base, QUERY


class TestReceipt(Base):
    def setUp(self):
        super().setUp()
        self.publish()
        self.results = self.desk.receipts
        self.key = RunKey.build(Request.parse(QUERY), self.desk.catalog.read())

    def initial(self):
        return self.results.save(self.key, 'pilot', {'items': [], 'filtered':{'SLOT_IN_USE':2}})

    def event(self, **updates):
        payload = {'event':'visit-failed', 'run':self.key.request_id, 'epoch':self.key.epoch, 'at':12100, 'failed':True}
        return payload | updates

    def test_write_once_across_concurrent_retries(self):
        with ThreadPoolExecutor(2) as workers:
            results = list(workers.map(lambda _: self.initial(), (0,1)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(self.results.summary(self.key.epoch)['requests'], 1)
        self.assertEqual(self.results.summary(self.key.epoch)['filtered']['SLOT_IN_USE'], 2)

    def test_reused_request_must_match_signature(self):
        self.initial()
        alt = RunKey.build(Request.parse(QUERY | {'limit': 1}), self.desk.catalog.read())
        with self.assertRaisesRegex(Conflict, 'REUSED_REQUEST_ID'):
            self.results.replay(alt)

    def test_outcome_is_idempotent_if_identical(self):
        self.initial()
        self.assertFalse(self.results.record_outcome(self.event())['duplicate'])
        self.assertTrue(self.results.record_outcome(self.event())['duplicate'])
        self.assertEqual(self.results.observations(1, 1, 12101), {'pilot':{'total':1,'failed':1}})

    def test_event_at_end_not_visible_to_same_time_request(self):
        self.initial()
        self.results.record_outcome(self.event())
        self.assertEqual(self.results.observations(1, 1, 12100), {})
        self.assertEqual(self.results.observations(2, 1, 13000), {})

    def test_conflicting_outcome_rejected(self):
        self.initial()
        self.results.record_outcome(self.event())
        with self.assertRaisesRegex(Conflict, 'OUTCOME_ALREADY_RECORDED'):
            self.results.record_outcome(self.event(failed=False))

    def test_unlinked_event_cannot_move_metric(self):
        with self.assertRaisesRegex(Missing, 'EXPOSURE_NOT_FOUND'):
            self.results.record_outcome(self.event())
        self.assertEqual(self.results.observations(1, 1, 20000), {})

    def test_earlier_outcome_refused_by_contract(self):
        self.initial()
        with self.assertRaisesRegex(ContractError, 'OUTCOME_PRECEDES_REQUEST'):
            self.results.record_outcome(self.event(at=10000))

    def test_ordered_timeline_survives_reopen(self):
        expected = self.initial()
        renewed = self.restart().receipts
        self.assertEqual(renewed.recall_decision(1, self.key.request_id)['response'], expected)
        self.assertEqual(len(renewed.timeline(1, 12000, 1)), 1)
        self.assertEqual(renewed.timeline(1, 12001, 1), [])

    def test_outcome_attribution_is_persisted_per_group_and_adapter(self):
        self.initial()
        payload = self.event() | {'groups': ['onsite'], 'adapters': ['coupler12']}
        self.results.record_outcome(payload)
        risk = self.results.risk_observations(1, 1, 12101)
        self.assertEqual(risk['groups'], {'onsite': {'total': 1, 'failed': 1}})
        self.assertEqual(risk['adapters'], {'coupler12': {'total': 1, 'failed': 1}})
        # The legacy route-level view keeps its original contract.
        self.assertEqual(self.results.observations(1, 1, 12101),
                         {'pilot': {'total': 1, 'failed': 1}})

    def test_attribution_defaults_to_groups_shown_on_the_decision(self):
        self.initial()
        self.results.record_outcome(self.event())
        risk = self.results.risk_observations(1, 1, 12101)
        # The manually saved run has no displayed items, so no group tally.
        self.assertEqual(risk['groups'], {})

    def test_successful_outcome_counts_toward_group_total(self):
        self.initial()
        other = replace(self.key, request_id='second-run')
        self.results.save(other, 'pilot', {'items': [], 'filtered': {}})
        good = {'event': 'visit-good', 'run': self.key.request_id, 'epoch': self.key.epoch,
                'at': 12100, 'failed': False, 'groups': ['onsite']}
        bad = {'event': 'visit-bad', 'run': other.request_id, 'epoch': other.epoch,
               'at': 12101, 'failed': True, 'groups': ['onsite']}
        self.results.record_outcome(good)
        self.results.record_outcome(bad)
        risk = self.results.risk_observations(1, 1, 12102)
        self.assertEqual(risk['groups']['onsite'], {'total': 2, 'failed': 1})

    def test_explicit_empty_groups_is_not_backfilled_with_shown_groups(self):
        # A run that displayed groups, but an adapter-only outcome that
        # deliberately sends an empty group list, must not attribute blame.
        run = replace(self.key, request_id='adapter-only')
        shown = {'items': [{'key': 'first', 'group': 'onsite'}], 'filtered': {}}
        self.results.save(run, 'standard', shown)
        payload = {'event': 'adapter-fail', 'run': run.request_id, 'epoch': run.epoch,
                   'at': 12100, 'failed': True, 'groups': [], 'adapters': ['coupler12']}
        self.results.record_outcome(payload)
        risk = self.results.risk_observations(1, 1, 12101)
        self.assertEqual(risk['groups'], {})
        self.assertEqual(risk['adapters'], {'coupler12': {'total': 1, 'failed': 1}})

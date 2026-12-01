from brewrescue.model import Request
from brewrescue.visit_register.contracts import RunKey
from tests.fixture import Base, QUERY


class TestConservativeFlow(Base):
    def setUp(self):
        super().setUp()
        self.publish()

    def _decision(self, run_id, at):
        ask = dict(QUERY, request_id=run_id, at=at)
        return self.desk.find(ask), ask

    def _record(self, run_id, at, failed, groups=(), adapters=()):
        key = RunKey.build(Request.parse(dict(QUERY, request_id=run_id, at=at)),
                           self.desk.catalog.read())
        payload = {'event': f'evt-{run_id}', 'run': key.request_id, 'epoch': key.epoch,
                   'at': at + 10, 'failed': failed, 'groups': list(groups),
                   'adapters': list(adapters)}
        self.desk.receipts.record_outcome(payload)

    def test_fresh_shift_without_records_returns_executable_list(self):
        answer, _ = self._decision('fresh', 12050)
        self.assertEqual(answer['route'], 'standard')
        self.assertEqual(answer['route_reason'], 'NO_OBSERVATIONS')
        self.assertTrue(answer['items'])
        self.assertEqual(answer['status'], 'ready')

    def test_small_sample_failures_do_not_empty_the_list(self):
        for k in range(3):
            run_id, at = f'small-{k}', 12050 + k
            self._decision(run_id, at)
            self._record(run_id, at, True, groups=['onsite'])
        answer, _ = self._decision('small-view', 12100)
        self.assertEqual(answer['route'], 'standard')
        self.assertEqual(answer['route_reason'], 'INSUFFICIENT_SAMPLE')
        self.assertTrue(answer['items'], 'small sample must not produce an empty list')

    def test_breach_switches_lane_and_scopes_group_penalty(self):
        for k in range(8):
            run_id, at = f'big-{k}', 12150 + k
            self._decision(run_id, at)
            self._record(run_id, at, True, groups=['onsite'])
        answer, _ = self._decision('breach-view', 12300)
        self.assertEqual(answer['route'], 'conservative')
        self.assertEqual(answer['route_reason'], 'FAILURE_RATE_BREACH')
        self.assertEqual(answer['risk']['risky_groups'], ['onsite'])
        kept = {item['key']: item['group'] for item in answer['items']}
        self.assertNotIn('first', kept)  # onsite candidate removed
        self.assertTrue(kept)            # other groups remain executable
        self.assertEqual(answer['filtered'].get('GROUP_UNDER_CONSERVATIVE_HOLD'), 1)
        self.assertTrue(all(group != 'onsite' for group in kept.values()))

    def test_replay_returns_identical_decision(self):
        answer, ask = self._decision('idempotent', 12050)
        again = self.desk.find(ask)
        self.assertEqual(again, answer)

    def test_recovered_cohort_can_return_to_standard(self):
        # Eight failures trip the guard, then enough successful visits dilute
        # the lower-bound rate back under tolerance within the signal window.
        for k in range(8):
            run_id, at = f'fail-{k}', 12100 + k
            self._decision(run_id, at)
            self._record(run_id, at, True, groups=['onsite'])
        hot, _ = self._decision('hot-view', 12200)
        self.assertEqual(hot['route'], 'conservative')
        # 40 successes vs 8 failures -> lower bound well below 35%.
        for k in range(40):
            run_id, at = f'ok-{k}', 12250 + k
            self._decision(run_id, at)
            self._record(run_id, at, False, groups=['onsite'])
        cooled, _ = self._decision('cool-view', 12400)
        self.assertEqual(cooled['route'], 'standard')
        self.assertEqual(cooled['route_reason'], 'WITHIN_TOLERANCE')

    def test_all_groups_held_returns_deterministic_no_match(self):
        groups = ('onsite', 'depot', 'bench')
        index = 0
        for group in groups:
            for _ in range(8):
                run_id, at = f'r{index}', 12000 + index
                self._decision(run_id, at)
                self._record(run_id, at, True, groups=[group])
                index += 1
        answer, _ = self._decision('all-held', 12400)
        self.assertEqual(answer['route'], 'conservative')
        self.assertEqual(answer['status'], 'no_match')
        self.assertEqual(answer['items'], [])
        self.assertIsNone(answer['selection_metrics']['mean_score'])
        self.assertEqual(set(answer['risk']['risky_groups']), set(groups))
        # Replaying the same request id returns the identical deterministic result.
        self.assertEqual(self._decision('all-held', 12400)[0], answer)

    def test_shared_transfer_chain_is_judged_on_the_actual_adapter_path(self):
        # Eight failures attributed to the coupler12 transfer chain breach the
        # route gate without sanctioning any group. A request needing connector
        # r14 reaches it through coupler12, so that path is refused; an adapter
        # not on the path would not affect eligibility.
        for k in range(8):
            run_id, at = f'chain-{k}', 12100 + k
            self._decision(run_id, at)
            self._record(run_id, at, True, adapters=['coupler12'])
        ask = dict(QUERY, request_id='chain-view', at=12300,
                   facets={'class': '急修', 'connector': 'r14'})
        answer = self.desk.find(ask)
        self.assertEqual(answer['route'], 'conservative')
        self.assertEqual(answer['risk']['risky_adapters'], ['coupler12'])
        self.assertEqual(answer['risk']['risky_groups'], [])
        self.assertIn('TRANSFER_CHAIN_UNDER_HOLD', answer['filtered'])
        self.assertTrue(all(item['key'] != 'first' for item in answer['items']))

"""DP prefill cost balancing of the ATOM prefill delayer port.

Ranks exchange the estimated cost of their next chunk on the delayer's reduce
and, on a FIRE, aim at min(costliest, mean x (1 + slack)): a costlier rank cuts
its chunk to the largest that fits the cost left, never below the floor.

Cases ported from ATOM's tests/test_prefill_cost_balance.py (d4330b2) keep its
numbers: with weight 0 a chunk of k new tokens after `start` cached ones costs
k * (start + k / 2), so 64 tokens from position 0 cost 2048. The rest test the
SGLang wiring: the adder mixin (its dry run, the narrowed budget, the stop),
the gate pass, the scheduler's estimate, how it builds the balancer and the cost
gate, which reads the same costs, and two DP ranks in lockstep.
"""

import math
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.atom_prefill_cost_balance import (
    ATOMCostBalance,
    ATOMCostBalanceMixin,
    ATOMCostBalancer,
    balance_target,
    chunk_cost,
    cost_balanced_adder_class,
    prefill_room,
)
from sglang.srt.managers.atom_prefill_delayer import (
    _FIXED_SLOTS,
    ATOMPrefillDelayer,
    ATOMPrefillGatePass,
    ATOMPrefillSignals,
)
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefResult,
    IncLockRefResult,
    TreeLock,
)
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------
# ATOM's functions
# ---------------------------------------------------------------------------


class TestCostFunctions(CustomTestCase):
    def test_room_is_the_largest_chunk_within_the_cost_left(self):
        left = 5e8 - 1e8
        for start in (0, 1000, 250_000):
            with self.subTest(start=start):
                room = prefill_room(4096, start, left, batched=0, min_tokens=0)
                self.assertLessEqual(chunk_cost(4096, start, room), left)
                self.assertGreater(chunk_cost(4096, start, room + 1), left)

    def test_room_never_goes_below_the_floor_or_zero(self):
        self.assertEqual(prefill_room(0, 0, -5.0, batched=10, min_tokens=32), 22)
        self.assertEqual(prefill_room(0, 0, -5.0, batched=40, min_tokens=32), 0)
        self.assertEqual(prefill_room(0, 0, 282.5, batched=0, min_tokens=32), 32)

    def test_costliest_rank_shrinks_to_the_target(self):
        # Own 64-token chunk costs 2048; seven ranks at 512: target =
        # min(2048, 1.1 * 704) = 774.4, i.e. 39 tokens.
        target = balance_target([2048.0] + [512.0] * 7, 0.1)
        self.assertAlmostEqual(target, 774.4)
        self.assertEqual(prefill_room(0, 0, target, 0, 0), 39)

    def test_cheaper_rank_keeps_its_chunk(self):
        target = balance_target([2048.0] + [1e9] * 7, 0.1)
        self.assertGreater(prefill_room(0, 0, target, 0, 0), 64)

    def test_no_rank_with_prefill_work_balances_nothing(self):
        self.assertEqual(balance_target([0.0] * 8, 0.1), math.inf)
        self.assertEqual(balance_target([], 0.1), math.inf)

    def test_balance_state(self):
        balance = ATOMCostBalance(token_weight=0, slack=0.1, min_tokens=8)
        self.assertFalse(balance.active)
        self.assertIsNone(balance.room(0))
        self.assertFalse(balance.exhausted)
        balance.set_target([2048.0] + [512.0] * 7, own_cost=2048.0)
        self.assertEqual(balance.room(0), 39)
        balance.charge(0, 39)
        self.assertEqual((balance.spent, balance.batched), (760.5, 39))
        self.assertFalse(balance.exhausted)
        balance.charge(0, 4)
        balance.charge(0, 4)
        self.assertTrue(balance.exhausted)

    def test_balancer_counts_balanced_passes_and_logs_every_n(self):
        balancer = ATOMCostBalancer(
            token_weight=0, slack=0.1, min_tokens=8, cap_tokens=64, log_every=2
        )
        balancer.end_pass(balancer.begin_pass())  # no FIRE target: not counted
        self.assertEqual(balancer.steps, 0)
        passes = []
        for own in (2048.0, 512.0):
            balance = balancer.begin_pass()
            balance.set_target([2048.0] + [512.0] * 7, own_cost=own)
            balance.charge(0, 39)
            passes.append(balance)
        balancer.end_pass(passes[0])
        with self.assertLogs(
            "sglang.srt.managers.atom_prefill_cost_balance", "INFO"
        ) as logs:
            balancer.end_pass(passes[1])
        self.assertIn("[ATOMPrefillDelayer balance] steps=2", logs.output[0])
        # Only the rank above the target shrank.
        self.assertEqual((balancer.steps, balancer.tokens, balancer.shrunk), (2, 78, 1))


# ---------------------------------------------------------------------------
# The adder mixin, on a real PrefillAdder
# ---------------------------------------------------------------------------


class _Gate:
    """``ATOMPrefillGatePass``'s interface to the adder: the first
    negotiation decides, and a FIRE sets the balance's target."""

    def __init__(self, balance, *, allow=True, rank_costs=(), own_cost=0.0):
        self.balance = balance
        self.allow = allow
        self.rank_costs = list(rank_costs)
        self.own_cost = own_cost
        self.decision = None
        self.calls = []
        self.decisions = 0

    def negotiate_should_allow_prefill(self, local_prefillable, **_):
        self.calls.append(local_prefillable)
        if self.decision is None:
            # Later calls (the adder's own site) take this verdict.
            self.decisions += 1
            self.decision = SimpleNamespace(allow=self.allow)
            if self.allow:
                self.balance.set_target(self.rank_costs, own_cost=self.own_cost)
        return self.decision.allow


def _tree_cache():
    tree_cache = MagicMock()
    tree_cache.full_evictable_size.return_value = 0
    tree_cache.window_evictable_size.return_value = 0
    tree_cache.evictable_size.return_value = 0
    tree_cache.disable = False
    tree_cache.inc_lock_ref.return_value = IncLockRefResult()
    tree_cache.dec_lock_ref.return_value = DecLockRefResult()
    tree_cache.lock.side_effect = lambda node: TreeLock(
        node, tree_cache.inc_lock_ref(node).to_dec_params()
    )
    tree_cache.unlock.side_effect = lambda lock: (
        lock is not None and tree_cache.dec_lock_ref(lock.node, lock.receipt)
    )
    tree_cache.buffer_pipeline = None
    tree_cache.window_checkpoint_interval.return_value = 0
    tree_cache.logical_page_size = 1
    tree_cache.supports_mamba.return_value = False
    tree_cache.supports_prefix_sharing.return_value = False
    tree_cache.transfers_in_flight.return_value = False
    return tree_cache


def _allocator(available):
    allocator = MagicMock()
    allocator.pools_share_memory = False
    allocator.has_window_pool = False
    allocator.full_available_size.return_value = 0
    allocator.swa_available_size.return_value = 0
    allocator.available_size.return_value = available
    allocator.size_swa = 1_000_000
    allocator.swa_req_ring = False
    allocator.request_slot_reserve.return_value = 0
    allocator.page_size = 1
    allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
        PrefillBudget(allocator, tree_cache, **kwargs)
    )
    return allocator


def _request(num_tokens, *, rid="req", prefix_len=0, max_new_tokens=8):
    req = MagicMock(spec=Req)
    req.kv = ReqKvInfo()
    req.rid = rid
    req.cache_request_handle = CacheRequestHandle(rid, 0)
    req.priority = 0
    req.prefix_len = prefix_len
    type(req).extend_len = Req.extend_len
    req.extend_end = None
    req.full_untruncated_fill_ids = list(range(num_tokens))
    req.origin_input_ids = list(range(num_tokens))
    req.output_ids = []
    req.sampling_params = SimpleNamespace(
        max_new_tokens=max_new_tokens, ignore_eos=False
    )
    req.time_stats = SimpleNamespace(wait_queue_entry_time=0)
    req.arrival_processed_tokens = 0
    req.retracted_stain = False
    req.host_hit_length = 0
    req.window_host_hit_lengths = {}
    req.mamba_host_hit_length = 0
    req.storage_hit_length = 0
    req.storage_hit_start = None
    req.host_hit_is_storage = False
    req.host_loaded_length = 0
    req.materialized_host_hit_len.return_value = 0
    req.fulfilled_storage_hit_len.return_value = 0
    req.finished.return_value = False
    req.needs_host_load_back.return_value = False
    req.beam_group = None
    req.last_node = MagicMock()
    return req


class _AdderCase(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.tree_cache = _tree_cache()

    def adder(
        self, *, chunk=64, gate=None, balance=None, available=100_000, page_size=1
    ):
        cls = (
            PrefillAdder if balance is None else cost_balanced_adder_class(PrefillAdder)
        )
        batch = MagicMock()
        batch.reqs = []
        adder = cls(
            page_size=page_size,
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=_allocator(available),
            running_batch=batch,
            new_token_ratio=1.0,
            rem_input_tokens=10_000,
            rem_chunk_tokens=chunk,
            prefill_delayer_single_pass=gate,
        )
        if balance is not None:
            adder.atom_balance = balance
        return adder

    @staticmethod
    def add(adder, req, has_chunked_req=False):
        return adder.add_one_req(
            req, has_chunked_req=has_chunked_req, truncation_align_size=None
        )


class TestBalancedAdmission(_AdderCase):
    def balanced(self, *, others, own=2048.0, min_tokens=8, **kwargs):
        balance = ATOMCostBalance(token_weight=0, slack=0.1, min_tokens=min_tokens)
        gate = _Gate(balance, rank_costs=[own, *others], own_cost=own)
        return self.adder(gate=gate, balance=balance, **kwargs), gate, balance

    def test_a_long_prompt_is_cut_at_the_cost_room(self):
        # Target 774.4: 39 tokens of the 96-token prompt, then the 4-token
        # prompt in what is left (ATOM: [39, 4]).
        adder, gate, balance = self.balanced(others=[512.0] * 7)
        long_req, short_req = _request(96, rid="long"), _request(4, rid="short")
        self.assertEqual(self.add(adder, long_req), AddReqResult.CONTINUE)
        self.assertEqual(long_req.extend_end, 39)
        self.assertIs(adder.new_chunked_req, long_req)
        # Restored less what the chunk spent, not left at the narrowed room.
        self.assertEqual(adder.rem_chunk_tokens, 64 - 39)
        self.assertEqual(adder.rem_input_tokens, 10_000 - 39)
        self.add(adder, short_req)
        self.assertEqual(short_req.extend_end, 4)
        self.assertEqual(adder.can_run_list, [long_req, short_req])
        self.assertEqual(gate.decisions, 1)
        self.assertTrue(all(gate.calls))
        self.assertEqual(balance.spent, chunk_cost(0, 0, 39) + chunk_cost(0, 0, 4))

    def test_shrinking_never_goes_below_the_floor_and_then_stops(self):
        # Target 282.6 (seven ranks at cost 1): 23 tokens, under the 32-token
        # floor. The floor's chunk spends past the target, so admission stops.
        adder, _, balance = self.balanced(others=[1.0] * 7, min_tokens=32)
        req = _request(96)
        self.assertEqual(self.add(adder, req), AddReqResult.OTHER)
        self.assertEqual(req.extend_end, 32)
        self.assertTrue(balance.exhausted)
        self.assertEqual(adder.budget_state(), AddReqResult.OTHER)
        self.assertEqual(self.add(adder, _request(4, rid="next")), AddReqResult.OTHER)
        self.assertEqual(len(adder.can_run_list), 1)

    def test_cheaper_rank_keeps_its_chunk_without_room_to_grow(self):
        adder, _, _ = self.balanced(others=[1e9] * 7)
        req = _request(96)
        self.add(adder, req)
        self.assertEqual(req.extend_end, 64)
        self.assertEqual(adder.rem_chunk_tokens, 0)

    def test_the_cut_chunk_reserves_what_an_unbalanced_chunk_of_its_size_does(self):
        balanced, _, _ = self.balanced(others=[512.0] * 7)
        plain = self.adder(chunk=39)
        for adder in (balanced, plain):
            self.add(adder, _request(96))
        self.assertEqual(balanced.can_run_list[0].extend_end, 39)
        self.assertEqual(plain.can_run_list[0].extend_end, 39)
        self.assertEqual(
            (
                balanced.memory_budget.total_offset,
                balanced.memory_budget.current_offset,
            ),
            (plain.memory_budget.total_offset, plain.memory_budget.current_offset),
        )

    def test_a_continuing_chunk_is_cut_from_its_start(self):
        # Own chunk of 64 after 32 cached costs 4096, seven ranks at 512:
        # target = 1.1 * 960 = 1056, i.e. 24 tokens after the 32 (ATOM's
        # cached-prefix case).
        adder, gate, balance = self.balanced(others=[512.0] * 7, own=4096.0)
        req = _request(96, prefix_len=32)
        self.assertIs(adder.add_chunked_req(req), req)
        self.assertEqual(req.extend_end, 32 + 24)
        self.assertEqual(gate.calls[0], True)
        self.assertEqual(balance.spent, chunk_cost(0, 32, 24))
        self.assertEqual(adder.rem_chunk_tokens, 64 - 24)
        self.assertEqual(adder.budget_state(), AddReqResult.OTHER)


    def check_one_cut(self, adder, first, second):
        """The scheduler tracks one unfinished prompt: a second one would replace
        it, and the first would decode with part of its prompt never prefilled."""
        self.add(adder, first)
        self.assertIs(adder.new_chunked_req, first)
        self.assertLess(first.extend_end, len(first.full_untruncated_fill_ids))
        self.assertEqual(self.add(adder, second), AddReqResult.OTHER)
        self.assertIs(adder.new_chunked_req, first)
        self.assertEqual(adder.can_run_list, [first])

    def test_a_second_prompt_is_not_cut_on_a_hybrid_model(self):
        # A model with recurrent states cuts on pages: the 39-token room gives a
        # 32-token chunk, and the 7 tokens' cost left would cut the next prompt.
        self.tree_cache.supports_mamba.return_value = True
        self.tree_cache.supports_prefix_sharing.return_value = True
        adder, _, balance = self.balanced(others=[512.0] * 7, page_size=8)
        self.check_one_cut(adder, _request(96, rid="1"), _request(96, rid="2"))
        self.assertFalse(balance.exhausted)

    def test_a_second_prompt_is_not_cut_after_an_exact_cut(self):
        # 9 tokens after 80 cached ones leave cost for one more of them not, but
        # for several at the start of another prompt.
        adder, _, balance = self.balanced(others=[512.0] * 7)
        first = _request(200, rid="1", prefix_len=80)
        self.check_one_cut(adder, first, _request(96, rid="2"))
        self.assertFalse(balance.exhausted)


class TestDryRun(_AdderCase):
    def test_a_refusal_before_the_site_is_the_call_itself(self):
        results = []
        for balanced in (False, True):
            balance = ATOMCostBalance(0, 0.1, 8) if balanced else None
            gate = _Gate(balance or ATOMCostBalance(0, 0.1, 8))
            adder = self.adder(gate=gate, balance=balance, available=0)
            with patch.object(
                PrefillAdder, "_defer_staged_for_capacity_if_idle"
            ) as defer:
                results.append((self.add(adder, _request(96)), defer.call_count))
            self.assertEqual(gate.calls, [])
            self.assertIsNone(gate.decision)
            self.assertEqual(adder.can_run_list, [])
        self.assertEqual(results[0], results[1])

    def test_a_fire_admits_once(self):
        balance = ATOMCostBalance(0, 0.1, 8)
        gate = _Gate(balance)  # no rank reports a cost: no target
        adder = self.adder(gate=gate, balance=balance)
        plain = self.adder()
        req, plain_req = _request(40), _request(40, rid="plain")
        self.assertEqual(self.add(adder, req), self.add(plain, plain_req))
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(gate.decisions, 1)
        self.assertTrue(all(gate.calls))
        self.assertEqual(
            adder.memory_budget.total_offset, plain.memory_budget.total_offset
        )
        self.assertEqual(adder.rem_chunk_tokens, plain.rem_chunk_tokens)

    def test_a_hold_admits_and_reserves_nothing(self):
        balance = ATOMCostBalance(0, 0.1, 8)
        gate = _Gate(balance, allow=False)
        adder = self.adder(gate=gate, balance=balance)
        before = (adder.memory_budget.total_offset, adder.rem_chunk_tokens)
        self.assertEqual(self.add(adder, _request(96)), AddReqResult.OTHER)
        self.assertEqual(gate.decisions, 1)
        self.assertTrue(all(gate.calls))
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(
            (adder.memory_budget.total_offset, adder.rem_chunk_tokens), before
        )

    def test_the_ignore_eos_path_keeps_its_ranking_and_is_cut(self):
        self.tree_cache.disable = True
        balance = ATOMCostBalance(0, 0.1, 8)
        gate = _Gate(balance, rank_costs=[2048.0] + [512.0] * 7)
        adder = self.adder(gate=gate, balance=balance)
        req = _request(96)
        req.sampling_params.ignore_eos = True
        self.add(adder, req)
        self.assertEqual(req.extend_end, 39)
        # One entry for the request: the dry run's ranking was dropped.
        self.assertEqual(len(adder.req_states), 1)

    def test_without_a_balance_the_adder_is_unchanged(self):
        adder = self.adder(gate=_Gate(ATOMCostBalance(0, 0.1, 8)))
        self.assertNotIsInstance(adder, ATOMCostBalanceMixin)
        balanced_class = cost_balanced_adder_class(PrefillAdder)
        self.assertIs(balanced_class, cost_balanced_adder_class(PrefillAdder))
        self.assertTrue(issubclass(balanced_class, PrefillAdder))


# ---------------------------------------------------------------------------
# The gate pass
# ---------------------------------------------------------------------------


class _Recorder:
    """all_reduce stand-in: records this rank's contribution, then adds the
    other ranks' (slot -> value)."""

    def __init__(self, others=None, fail=False):
        self.others = others or {}
        self.fail = fail
        self.contributed = []

    def __call__(self, tensor, op=None, group=None):
        self.contributed.append(tensor.tolist())
        if self.fail:
            raise RuntimeError("peer down")
        for slot, value in self.others.items():
            tensor[slot] += value
        return tensor


def _signals(**kw):
    defaults = dict(
        running_decode_batch=8,
        kv_usage=0.5,
        has_partial=False,
        pending_tokens=lambda cap: cap,
        oldest_waiting_age_ms=0.0,
        waiting_requests=1,
        arrived_requests=0,
        next_completion_steps=None,
    )
    defaults.update(kw)
    return ATOMPrefillSignals(**defaults)


def _cost_delayer(dp_size=8, dp_rank=0):
    return ATOMPrefillDelayer(
        dp_size=dp_size,
        cpu_group=object(),
        max_num_batched_tokens=64,
        exchange_prefill_costs=True,
        dp_rank=dp_rank,
    )


class TestGatePassCosts(CustomTestCase):
    def test_a_prefillable_rank_reports_its_cost_and_a_fire_sets_the_target(self):
        delayer = _cost_delayer()
        balance = ATOMCostBalance(0, 0.1, 8)
        asked = []
        gate = ATOMPrefillGatePass(
            delayer,
            _signals(prefill_cost=lambda cap: asked.append(cap) or 2048.0),
            balance=balance,
        )
        gate.set_prefill_budget(64)
        others = {_FIXED_SLOTS + r: 512 for r in range(1, 8)}
        reduce = _Recorder(others)
        with patch("torch.distributed.all_reduce", reduce):
            self.assertTrue(gate.negotiate_should_allow_prefill(local_prefillable=True))
        self.assertEqual(asked, [64])
        self.assertEqual(reduce.contributed[0][_FIXED_SLOTS], 2048)
        self.assertEqual(delayer.rank_prefill_costs, [2048.0] + [512.0] * 7)
        self.assertAlmostEqual(balance.target, 774.4)
        self.assertEqual(balance.own_cost, 2048.0)

    def test_a_rank_without_prefill_reports_no_cost(self):
        delayer = _cost_delayer()
        balance = ATOMCostBalance(0, 0.1, 8)
        asked = []
        gate = ATOMPrefillGatePass(
            delayer,
            _signals(prefill_cost=lambda cap: asked.append(cap) or 1.0),
            balance=balance,
        )
        gate.set_prefill_budget(64)
        reduce = _Recorder({_FIXED_SLOTS + 1: 512})
        with patch("torch.distributed.all_reduce", reduce):
            gate.finalize(actual_prefill_bs=0)
        self.assertEqual(asked, [])
        self.assertEqual(reduce.contributed[0][_FIXED_SLOTS], 0)
        # The first decision fires: the target comes from the peer's cost.
        self.assertEqual(balance.target, 512.0)

    def test_a_hold_sets_no_target(self):
        delayer = _cost_delayer()
        delayer._first = False
        balance = ATOMCostBalance(0, 0.1, 8)
        gate = ATOMPrefillGatePass(
            delayer,
            _signals(prefill_cost=lambda cap: 2048.0, pending_tokens=lambda cap: 1),
            balance=balance,
        )
        gate.set_prefill_budget(64)
        # The peers have nothing to prefill but are reachable: wait for them.
        with patch("torch.distributed.all_reduce", _Recorder()):
            self.assertFalse(
                gate.negotiate_should_allow_prefill(local_prefillable=True)
            )
        self.assertFalse(balance.active)

    def test_a_failed_reduce_balances_nothing(self):
        delayer = _cost_delayer()
        balance = ATOMCostBalance(0, 0.1, 8)
        gate = ATOMPrefillGatePass(
            delayer, _signals(prefill_cost=lambda cap: 2048.0), balance=balance
        )
        gate.set_prefill_budget(64)
        with patch("torch.distributed.all_reduce", _Recorder(fail=True)):
            self.assertTrue(gate.negotiate_should_allow_prefill(local_prefillable=True))
        self.assertEqual(delayer.rank_prefill_costs, [])
        self.assertFalse(balance.active)

    def test_without_a_balance_the_cost_rides_the_reduce_and_sets_no_target(self):
        # The cost gate alone: exchanged costs, nothing to cut.
        delayer = _cost_delayer()
        gate = ATOMPrefillGatePass(delayer, _signals(prefill_cost=lambda cap: 2048.0))
        gate.set_prefill_budget(64)
        reduce = _Recorder({_FIXED_SLOTS + 1: 512})
        with patch("torch.distributed.all_reduce", reduce):
            self.assertTrue(gate.negotiate_should_allow_prefill(local_prefillable=True))
        self.assertEqual(reduce.contributed[0][_FIXED_SLOTS], 2048)
        self.assertEqual(delayer.rank_prefill_costs[:2], [2048.0, 512.0])
        self.assertIsNone(gate.balance)

    def test_without_an_estimator_no_cost_is_reported(self):
        delayer = ATOMPrefillDelayer(
            dp_size=8, cpu_group=object(), max_num_batched_tokens=64
        )
        gate = ATOMPrefillGatePass(delayer, _signals())
        gate.set_prefill_budget(64)
        with patch("torch.distributed.all_reduce", _Recorder()):
            self.assertTrue(gate.negotiate_should_allow_prefill(local_prefillable=True))
        self.assertEqual(delayer.rank_prefill_costs, [])


# ---------------------------------------------------------------------------
# The scheduler: estimate, prefix lookup, build, adder class
# ---------------------------------------------------------------------------


class _Req:
    def __init__(self, seqlen, *, prefix_len=0, matched=0):
        self.origin_input_ids = list(range(seqlen))
        self.output_ids = []
        self.prefix_len = prefix_len
        self.num_matched_prefix_tokens = matched
        self.extra_key = None
        self.cache_salt = None

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)

    def _compute_max_prefix_len(self, input_len):
        return input_len - 1


class _TreeCache:
    """match_prefix over fixed cached lengths per prompt length."""

    disable = False

    def __init__(self, cached, host=None):
        self.cached = cached
        self.host = host or {}
        self.keys = []

    def window_reprefill_tail_tokens(self, req):
        return 0

    def match_prefix(self, params):
        self.keys.append(params.key)
        n = len(params.key.token_ids)
        return SimpleNamespace(
            device_prefix_len=self.cached.get(n, 0), host_hit_length=self.host.get(n, 0)
        )


def _estimating_scheduler(*, waiting=(), chunked=None, matched=False, tree_cache=None):
    s = Scheduler.__new__(Scheduler)
    # No balancer: the cost gate needs the estimate without one too.
    s.atom_cost_token_weight = 10
    s.waiting_queue = list(waiting)
    s.chunked_reqs = [chunked] if chunked is not None else []
    s.policy = SimpleNamespace(waiting_queue_prefix_matched=lambda queue: matched)
    s.tree_cache = tree_cache
    s.max_running_requests = 64
    return s


class TestEstimate(CustomTestCase):
    def test_the_chunk_first_then_waiting_requests_from_their_cached_prefix(self):
        # A 9000-token request with 8000 cached, then a fresh 3000-token one.
        tree_cache = _TreeCache({9000: 6000, 3000: 0}, host={9000: 2000})
        s = _estimating_scheduler(
            chunked=_Req(5000, prefix_len=4500),
            waiting=[_Req(9000), _Req(3000)],
            tree_cache=tree_cache,
        )
        cost = s._atom_estimate_prefill_cost(2000)
        expected = (
            chunk_cost(10, 4500, 500)
            + chunk_cost(10, 8000, 1000)
            + chunk_cost(10, 0, 500)
        )
        self.assertEqual(cost, expected)
        self.assertEqual([k.limit for k in tree_cache.keys], [8999, 2999])

    def test_the_lookup_adopts_nothing(self):
        req = _Req(9000)
        s = _estimating_scheduler(waiting=[req], tree_cache=_TreeCache({9000: 8000}))
        s._atom_estimate_prefill_cost(4096)
        self.assertEqual((req.prefix_len, req.num_matched_prefix_tokens), (0, 0))

    def test_matched_prefixes_are_taken_without_a_lookup(self):
        tree_cache = _TreeCache({})
        s = _estimating_scheduler(
            waiting=[_Req(9000, matched=8000)], matched=True, tree_cache=tree_cache
        )
        self.assertEqual(
            s._atom_estimate_prefill_cost(4096), chunk_cost(10, 8000, 1000)
        )
        self.assertEqual(tree_cache.keys, [])

    def test_the_chunk_alone_fills_the_budget(self):
        tree_cache = _TreeCache({})
        s = _estimating_scheduler(
            chunked=_Req(9000, prefix_len=1000),
            waiting=[_Req(100)],
            tree_cache=tree_cache,
        )
        self.assertEqual(s._atom_estimate_prefill_cost(512), chunk_cost(10, 1000, 512))
        self.assertEqual(tree_cache.keys, [])

    def test_no_cache_or_a_forced_miss_starts_at_zero(self):
        for tree_cache, force_miss in (
            (None, False),
            (SimpleNamespace(disable=True), False),
            (_TreeCache({100: 99}), True),
        ):
            with self.subTest(tree_cache=tree_cache, force_miss=force_miss):
                s = _estimating_scheduler(tree_cache=tree_cache)
                with patch(
                    "sglang.srt.managers.scheduler.envs.SGLANG_RADIX_FORCE_MISS.get",
                    return_value=force_miss,
                ):
                    self.assertEqual(s._atom_cached_prefix_len(_Req(100)), 0)


class _BuildCase(CustomTestCase):
    def _make(
        self, *, chunked_prefill_size=4096, world_rank=0, enable_overlap=True, **fields
    ):
        with published_topology(ranks={"world_rank": world_rank}, **fields):
            from sglang.srt.runtime_context import get_parallel

            s = Scheduler.__new__(Scheduler)
            s.max_prefill_tokens = 16384
            s.chunked_prefill_size = chunked_prefill_size
            s.enable_overlap = enable_overlap
            self.scheduler = s
            group = SimpleNamespace(cpu_group=object(), device_group=None)
            with (
                get_parallel().override(tp_group=group),
                patch(
                    "sglang.srt.managers.scheduler.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="null"),
                ),
            ):
                delayer = s._build_atom_prefill_delayer()
            return delayer, s.atom_cost_balancer


class TestBuildBalancer(_BuildCase):
    def test_on_with_dp_attention_and_its_costs_ride_the_reduce(self):
        delayer, balancer = self._make(tp_size=4, attn_dp_size=4)
        self.assertEqual(delayer._cost_slots, 4)
        self.assertEqual(balancer.token_weight, 360000)
        self.assertEqual(balancer.slack, 0.1)
        # A quarter of the chunk budget.
        self.assertEqual((balancer.min_tokens, balancer.cap_tokens), (1024, 4096))

    def test_knobs(self):
        _, balancer = self._make(
            tp_size=4,
            attn_dp_size=4,
            atom_prefill_delayer_balance_token_weight=10_000,
            atom_prefill_delayer_balance_slack=0.2,
            atom_prefill_delayer_balance_min_tokens=128,
        )
        self.assertEqual(
            (balancer.token_weight, balancer.slack, balancer.min_tokens),
            (10_000, 0.2, 128),
        )

    def test_off(self):
        cases = [
            dict(
                tp_size=4,
                attn_dp_size=4,
                atom_prefill_delayer_disable_cost_balance=True,
            ),
            dict(tp_size=2, atom_prefill_delayer_decode_interval=4),
        ]
        for fields in cases:
            with self.subTest(**fields):
                delayer, balancer = self._make(**fields)
                self.assertIsNone(balancer)
                self.assertEqual(delayer._cost_slots, 0)
        with self.assertLogs("sglang.srt.managers.scheduler", "WARNING"):
            delayer, balancer = self._make(
                chunked_prefill_size=None, tp_size=4, attn_dp_size=4
            )
        self.assertIsNone(balancer)
        self.assertEqual(delayer._cost_slots, 0)


class TestBuildCostGate(_BuildCase):
    """--atom-prefill-delayer-cost-gate, and what it exchanges and times."""

    def test_modes_with_and_without_balancing(self):
        # (mode, balancing) -> (gate, costs exchanged)
        cases = {
            ("auto", True): (True, True),
            ("auto", False): (False, False),
            ("on", True): (True, True),
            ("on", False): (True, True),
            ("off", True): (False, True),
            ("off", False): (False, False),
        }
        for (mode, balancing), (gate, exchanged) in cases.items():
            with self.subTest(mode=mode, balancing=balancing):
                delayer, balancer = self._make(
                    tp_size=4,
                    attn_dp_size=4,
                    atom_prefill_delayer_cost_gate=mode,
                    atom_prefill_delayer_disable_cost_balance=not balancing,
                    atom_prefill_delayer_balance_token_weight=5000,
                )
                self.assertEqual(delayer._cost_gate, gate)
                self.assertEqual(delayer._cost_slots, 4 if exchanged else 0)
                # Chunks are cut by a balancer only.
                self.assertEqual(balancer is not None, balancing)
                self.assertEqual(
                    self.scheduler.atom_cost_token_weight, 5000 if exchanged else None
                )

    def test_auto_is_the_default(self):
        delayer, _ = self._make(tp_size=4, attn_dp_size=4)
        self.assertTrue(delayer._cost_gate)

    def test_the_signals_carry_an_estimator_when_costs_are_exchanged(self):
        running = SimpleNamespace(
            is_empty=lambda: False, is_prefill_only=False, batch_size=lambda: 3
        )
        for mode, exchanged in (("on", True), ("off", False)):
            with self.subTest(mode=mode):
                delayer, _ = self._make(
                    tp_size=4,
                    attn_dp_size=4,
                    atom_prefill_delayer_cost_gate=mode,
                    atom_prefill_delayer_disable_cost_balance=True,
                    atom_prefill_delayer_balance_token_weight=10,
                )
                s = self.scheduler
                s.atom_prefill_delayer = delayer
                s.waiting_queue = [_Req(100)]
                s.chunked_reqs = []
                s.policy = SimpleNamespace(waiting_queue_prefix_matched=lambda q: False)
                s.tree_cache = None
                s.max_running_requests = 64
                s.pool_stats_observer = SimpleNamespace(
                    get_pool_stats=lambda: SimpleNamespace(
                        get_max_pool_usage=lambda: 0.5
                    )
                )
                signals = s._atom_prefill_signals(running)
                if exchanged:
                    self.assertEqual(signals.prefill_cost(64), chunk_cost(10, 0, 64))
                else:
                    self.assertIsNone(signals.prefill_cost)

    def test_on_is_ignored_with_a_warning_where_it_cannot_run(self):
        cases = [
            dict(tp_size=2, atom_prefill_delayer_decode_interval=4),
            dict(tp_size=4, attn_dp_size=4, chunked_prefill_size=None),
        ]
        for fields in cases:
            with self.subTest(**fields):
                with self.assertLogs(
                    "sglang.srt.managers.scheduler", "WARNING"
                ) as logs:
                    delayer, _ = self._make(
                        atom_prefill_delayer_cost_gate="on", **fields
                    )
                self.assertIn("cost-gate", "".join(logs.output))
                self.assertFalse(delayer._cost_gate)
                self.assertEqual(delayer._cost_slots, 0)

    def test_steps_are_timed_one_decision_late_under_overlap(self):
        for enable_overlap, lag in ((True, 1), (False, 0)):
            with self.subTest(enable_overlap=enable_overlap):
                delayer, _ = self._make(
                    tp_size=4, attn_dp_size=4, enable_overlap=enable_overlap
                )
                self.assertEqual(delayer._step_lag, lag)

    def test_warns_when_the_overlap_loop_waits_unevenly(self):
        with (
            patch(
                "sglang.srt.managers.scheduler.envs."
                "SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get",
                return_value=True,
            ),
            self.assertLogs("sglang.srt.managers.scheduler", "WARNING") as logs,
        ):
            self._make(tp_size=4, attn_dp_size=4)
        self.assertIn("mistimes", "".join(logs.output))


class _Queue(list):
    def reorder(self, order):
        self[:] = list(order)


class TestAdderComposition(CustomTestCase):
    def test_a_balanced_pass_builds_the_balanced_adder(self):
        """_get_new_batch_prefill_raw composes the scheduler's adder class with
        the mixin and attaches the pass's balance before admission."""
        built = []

        class _Stop(Exception):
            pass

        class _Base(PrefillAdder):
            def __init__(self, *args, **kwargs):
                built.append(self)
                self.rem_input_tokens = 6000
                self.rem_chunk_tokens = 4000

        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = _Queue([_Req(100)])
        s.chunked_reqs = []
        s.min_free_slots_delayer = None
        s.get_num_allocatable_reqs = lambda *args, **kwargs: 4
        s._ack_waiting_health_checks = lambda: None
        s.policy = MagicMock()
        s.policy.calc_priority.side_effect = lambda waiting, *a, **k: list(waiting)
        s.policy.prefill_token_budget.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 4000
        s.dynamic_chunk_sizer = None
        s.max_prefill_tokens = 6000
        s.is_mixed_chunk = False
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: _Base
        s.page_size = 1
        s.tree_cache = None
        s.token_to_kv_pool_allocator = None
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 4
        s.dllm_config = None
        s.request_retirer = None
        s.disagg_prefill_transfer_queue = []
        s.disagg_prefill_bootstrap_queue = None
        balance = ATOMCostBalance(0, 0.1, 8)
        gate = ATOMPrefillGatePass(_cost_delayer(), _signals(), balance=balance)
        running_batch = SimpleNamespace(
            reqs=[], batch_is_full=False, is_empty=lambda: True
        )
        with (
            get_context().override_server_args(),
            patch.object(ATOMPrefillGatePass, "set_prefill_budget", side_effect=_Stop),
            patch("sglang.srt.managers.scheduler.TEST_RETRACT", False),
            self.assertRaises(_Stop),
        ):
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=gate, running_batch=running_batch
            )
        (adder,) = built
        self.assertIsInstance(adder, ATOMCostBalanceMixin)
        self.assertIsInstance(adder, _Base)
        self.assertIs(adder.atom_balance, balance)


# ---------------------------------------------------------------------------
# Two DP ranks: real adders, a real two-thread reduce
# ---------------------------------------------------------------------------


class _CpuGroup:
    """One thread per DP rank; a collective completes when every rank enters."""

    def __init__(self, world_size):
        self._barrier = threading.Barrier(world_size, timeout=10)
        self._rows = [None] * world_size
        self._thread = threading.local()
        self.calls = [0] * world_size

    def run(self, steps):
        errors = [None] * len(steps)

        def target(rank):
            self._thread.rank = rank
            try:
                steps[rank]()
            except Exception as e:  # noqa: BLE001 - reported by the test
                errors[rank] = e

        threads = [
            threading.Thread(target=target, args=(r,)) for r in range(len(steps))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return errors

    def all_reduce(self, tensor, op=None, group=None):
        rank = self._thread.rank
        self.calls[rank] += 1
        self._rows[rank] = tensor.clone()
        self._barrier.wait()
        total = torch.stack(self._rows).sum(dim=0)
        self._barrier.wait()
        tensor.copy_(total)


class TestTwoDpRanks(_AdderCase):
    def test_the_long_context_rank_shrinks_to_the_common_target(self):
        """Each rank appends 512 new tokens; rank 0 after 4096 cached, rank 1
        after none. With weight 1024 rank 0's chunk costs 3.5x rank 1's: it is
        cut, rank 1 keeps its chunk, both from the same target and one reduce."""
        group = _CpuGroup(2)
        weight, starts, results = 1024, (4096, 0), {}

        def rank_pass(rank):
            balance = ATOMCostBalance(weight, 0.1, min_tokens=64)
            start = starts[rank]
            req = _request(start + 512, prefix_len=start)
            gate = ATOMPrefillGatePass(
                ATOMPrefillDelayer(
                    dp_size=2,
                    cpu_group=object(),
                    max_num_batched_tokens=512,
                    exchange_prefill_costs=True,
                    dp_rank=rank,
                ),
                _signals(prefill_cost=lambda cap: chunk_cost(weight, start, cap)),
                balance=balance,
            )
            adder = self.adder(chunk=512, gate=gate, balance=balance)
            gate.set_prefill_budget(512)
            self.add(adder, req)
            gate.finalize(actual_prefill_bs=len(adder.can_run_list))
            results[rank] = (req.extend_end - start, balance.target)

        with patch("torch.distributed.all_reduce", side_effect=group.all_reduce):
            errors = group.run([lambda: rank_pass(0), lambda: rank_pass(1)])
        self.assertEqual(errors, [None, None])
        self.assertEqual(group.calls, [1, 1])
        (long_chunk, target0), (short_chunk, target1) = results[0], results[1]
        self.assertEqual(target0, target1)
        costs = [chunk_cost(weight, 4096, 512), chunk_cost(weight, 0, 512)]
        self.assertAlmostEqual(target0, sum(costs) / 2 * 1.1, delta=1.0)
        self.assertEqual(short_chunk, 512)
        self.assertLess(long_chunk, 512)
        self.assertLessEqual(chunk_cost(weight, 4096, long_chunk), target0)
        self.assertGreater(chunk_cost(weight, 4096, long_chunk + 1), target0)


class TestAloneRankKeepsItsChunk(_AdderCase):
    """A rank that prefills alone is the costliest, so the target is its own
    chunk's cost and nothing is cut. The cost of an odd number of tokens ends in
    .5 and the reduce is in integers: rounded down there, it cut the chunk's last
    token, which then took a prefill pass of its own."""

    WEIGHT = 5235

    def alone(self, chunk):
        """An adder for rank 0 of two behind the real gate pass, the other rank
        without prefill, and ``requests -> balance`` once their cost is known."""
        balance = ATOMCostBalance(self.WEIGHT, 0.1, min_tokens=max(1, chunk // 4))
        delayer = _cost_delayer(dp_size=2)
        costs = []
        gate = ATOMPrefillGatePass(
            delayer, _signals(prefill_cost=lambda cap: sum(costs)), balance=balance
        )
        gate.set_prefill_budget(chunk)
        return self.adder(chunk=chunk, gate=gate, balance=balance), balance, costs

    def test_a_prompts_last_chunk_is_not_cut(self):
        for start in (0, 4096, 48_001, 99_488):
            for tokens in (1, 2, 63, 64, 301, 511, 512):
                for continuing in (False, True):
                    with self.subTest(
                        start=start, tokens=tokens, continuing=continuing
                    ):
                        adder, balance, costs = self.alone(chunk=512)
                        costs.append(chunk_cost(self.WEIGHT, start, tokens))
                        req = _request(start + tokens, prefix_len=start)
                        with patch("torch.distributed.all_reduce", _Recorder()):
                            if continuing:
                                self.assertIsNone(adder.add_chunked_req(req))
                            else:
                                self.add(adder, req)
                        self.assertEqual(req.extend_end, start + tokens)
                        self.assertIsNone(adder.new_chunked_req)
                        # nor counted as shrunk
                        self.assertLessEqual(balance.own_cost, balance.target)

    def test_an_odd_chunk_budget_is_filled(self):
        # Mixed batching takes the decode rows off the chunk budget.
        adder, _, costs = self.alone(chunk=509)
        costs.append(chunk_cost(self.WEIGHT, 48_000, 509))
        req = _request(60_000, prefix_len=48_000)
        with patch("torch.distributed.all_reduce", _Recorder()):
            self.add(adder, req)
        self.assertEqual(req.extend_end, 48_000 + 509)
        self.assertEqual(adder.rem_chunk_tokens, 0)

    def test_several_prompts_in_one_step_are_not_cut(self):
        for sizes in ((101, 200), (101, 201), (100, 201), (1, 1, 1)):
            with self.subTest(sizes=sizes):
                adder, _, costs = self.alone(chunk=512)
                reqs = [
                    _request(48_000 + k, rid=f"r{i}", prefix_len=48_000)
                    for i, k in enumerate(sizes)
                ]
                costs.extend(chunk_cost(self.WEIGHT, 48_000, k) for k in sizes)
                with patch("torch.distributed.all_reduce", _Recorder()):
                    for req in reqs:
                        self.add(adder, req)
                self.assertEqual(adder.can_run_list, reqs)
                self.assertEqual(
                    [req.extend_end - req.prefix_len for req in reqs], list(sizes)
                )
                self.assertIsNone(adder.new_chunked_req)


if __name__ == "__main__":
    unittest.main()

"""SGLang wiring of the ATOM prefill delayer (--enable-atom-prefill-delayer).

The decision logic is ATOM's and is tested by the ported
``test_atom_prefill_delayer.py`` and ``test_atom_prefill_delayer_adaptive.py``.
This file tests what the port adds: the leader-only reduce over SGLang's TP
group, the DP rank argument, the per-pass gate the scheduler hands to
``PrefillAdder``, the scheduler's signals and execution notice, holding a
chunked request, and two DP ranks staying in lockstep.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.atom_prefill_delayer import (
    _FIXED_SLOTS,
    ATOMPrefillDelayer,
    ATOMPrefillGatePass,
    ATOMPrefillSignals,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# reduce-buffer slots (ATOMPrefillDelayer.__init__)
PREFILLABLE, PENDING, RUNNING_DEC, HAS_PARTIAL, ARRIVED, BLOCKED = 0, 1, 2, 5, 8, 9
PREFILL_BUDGET = 12


def _delayer(**kw):
    defaults = dict(
        dp_size=1,
        cpu_group=None,
        max_num_batched_tokens=8192,
        target_fill=0.9,
        ttft_max_ticks=30,
        stall_ticks=3,
    )
    defaults.update(kw)
    return ATOMPrefillDelayer(**defaults)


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


class _Recorder:
    """all_reduce stand-in: records what this rank contributes, then adds
    `others` (slot -> value), the sum of the other ranks' contributions."""

    def __init__(self, others=None):
        self.others = others or {}
        self.contributed = []

    def __call__(self, tensor, op=None, group=None):
        self.contributed.append(tensor.tolist())
        for slot, value in self.others.items():
            tensor[slot] += value
        return tensor


class TestLeaderOnlyReduce(CustomTestCase):
    def test_non_leader_contributes_zeros_and_decides_from_the_sum(self):
        d = _delayer(dp_size=2, cpu_group=object(), dp_rank=1, is_leader=False)
        d._first = False
        # This DP rank's leader reported what this rank sees: prefill, 4000
        # pending tokens of an 8000 budget, 8 decodes. The peer DP rank has none
        # of it, so the group is unaligned and holds.
        leaders = {PREFILLABLE: 1, PENDING: 4000, RUNNING_DEC: 8, PREFILL_BUDGET: 8000}
        reduce = _Recorder(leaders)
        with patch("torch.distributed.all_reduce", reduce):
            decision = d.should_allow_prefill(
                prefillable=True,
                pending_tokens=4000,
                running_decode_batch=8,
                prefill_budget=8000,
            )
        self.assertTrue(all(v == 0 for v in reduce.contributed[0]))
        self.assertEqual(decision.prefillable_ranks, 1)
        self.assertFalse(decision.allow)

    def test_leader_contributes_its_values(self):
        d = _delayer(dp_size=2, cpu_group=object(), dp_rank=1, is_leader=True)
        reduce = _Recorder()
        with patch("torch.distributed.all_reduce", reduce):
            d.should_allow_prefill(
                prefillable=True,
                pending_tokens=300,
                running_decode_batch=8,
                prefill_budget=8000,
            )
        self.assertEqual(reduce.contributed[0][PENDING], 300)
        self.assertEqual(reduce.contributed[0][PREFILL_BUDGET], 8000)

    def test_dp_rank_indexes_the_cost_slot(self):
        d = _delayer(
            dp_size=2, cpu_group=object(), dp_rank=1, exchange_prefill_costs=True
        )
        reduce = _Recorder()
        with patch("torch.distributed.all_reduce", reduce):
            d.should_allow_prefill(
                prefillable=True, pending_tokens=1, prefill_cost=77, prefill_budget=10
            )
        costs = reduce.contributed[0][_FIXED_SLOTS : _FIXED_SLOTS + 2]
        self.assertEqual(costs, [0, 77])
        self.assertEqual(d.rank_prefill_costs, [0.0, 77.0])

    def test_single_dp_rank_with_a_group_reduces_and_is_local(self):
        d = _delayer(dp_size=1, cpu_group=object())
        reduce = _Recorder()
        with patch("torch.distributed.all_reduce", reduce):
            d.should_allow_prefill(
                prefillable=True, pending_tokens=1, prefill_budget=10
            )
        self.assertTrue(d.is_local)
        self.assertEqual(len(reduce.contributed), 1)

    def test_dp_rank_outside_dp_size_is_rejected(self):
        with self.assertRaises(ValueError):
            _delayer(dp_size=2, cpu_group=object(), dp_rank=2)


class TestGatePass(CustomTestCase):
    def test_negotiates_once_per_pass(self):
        d = _delayer(dp_size=1, cpu_group=object())
        reduce = _Recorder()
        gate = ATOMPrefillGatePass(d, _signals())
        gate.set_prefill_budget(8000)
        with patch("torch.distributed.all_reduce", reduce):
            first = gate.negotiate_should_allow_prefill(
                local_prefillable=True, running_batch=3, waiting_queue_len=1
            )
            again = gate.negotiate_should_allow_prefill(local_prefillable=False)
            gate.finalize(actual_prefill_bs=1)
        self.assertEqual(len(reduce.contributed), 1)
        self.assertEqual(first, again)
        self.assertIs(gate.decision.allow, first)

    def test_finalize_without_a_call_site_votes_not_prefillable(self):
        d = _delayer()
        asked = []
        gate = ATOMPrefillGatePass(
            d, _signals(pending_tokens=lambda cap: asked.append(cap) or cap)
        )
        gate.set_prefill_budget(8000)
        gate.finalize(actual_prefill_bs=0)
        buf = d._reduce_np
        self.assertEqual(buf[PREFILLABLE], 0)
        # Waiting work it could not admit: blocked, adding no pending tokens.
        self.assertEqual(buf[BLOCKED], 1)
        self.assertEqual(buf[PENDING], 0)
        self.assertEqual(buf[PREFILL_BUDGET], 0)
        self.assertEqual(asked, [])

    def test_pending_tokens_are_asked_at_the_budget_and_capped(self):
        d = _delayer()
        asked = []
        gate = ATOMPrefillGatePass(
            d,
            _signals(
                pending_tokens=lambda cap: asked.append(cap) or 2 * cap,
                running_decode_batch=5,
                has_partial=True,
                arrived_requests=3,
            ),
        )
        gate.set_prefill_budget(6000)
        gate.negotiate_should_allow_prefill(local_prefillable=True)
        buf = d._reduce_np
        self.assertEqual(asked, [6000])
        self.assertEqual(buf[PENDING], 6000)
        self.assertEqual(buf[PREFILL_BUDGET], 6000)
        self.assertEqual(buf[RUNNING_DEC], 5)
        self.assertEqual(buf[HAS_PARTIAL], 1)
        self.assertEqual(buf[ARRIVED], 3)


def _req(seqlen, *, matched=0, prefix_len=0, max_new_tokens=None, output_len=0):
    return SimpleNamespace(
        seqlen=seqlen,
        num_matched_prefix_tokens=matched,
        prefix_len=prefix_len,
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        output_ids=[0] * output_len,
        time_stats=SimpleNamespace(scheduler_recv_time=0.0),
    )


def _bare_scheduler(*, waiting=(), chunked=None, matched=False, hit_rate=0.0):
    s = Scheduler.__new__(Scheduler)
    s.waiting_queue = list(waiting)
    s.chunked_reqs = [chunked] if chunked is not None else []
    s.policy = SimpleNamespace(waiting_queue_prefix_matched=lambda queue: matched)
    s.metrics_reporter = SimpleNamespace(recent_cache_hit_rate=hit_rate)
    s.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    s.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(get_max_pool_usage=lambda: 0.25)
    )
    return s


def _batch(mode, *, extend_num_tokens=0, decoding=0, num_reqs=1):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: mode),
        extend_num_tokens=extend_num_tokens,
        decoding_reqs=[object()] * decoding if decoding else None,
        batch_size=lambda: num_reqs,
    )


class TestSchedulerSignals(CustomTestCase):
    def test_pending_tokens_take_the_chunk_rest_and_the_queue(self):
        s = _bare_scheduler(
            waiting=[_req(1000, matched=400), _req(500)],
            chunked=_req(3000, prefix_len=2000),
            matched=True,
        )
        self.assertEqual(s._atom_pending_prefill_tokens(10_000), 1000 + 600 + 500)

    def test_pending_tokens_use_the_hit_rate_without_matches(self):
        s = _bare_scheduler(waiting=[_req(1000)], hit_rate=0.25)
        self.assertEqual(s._atom_pending_prefill_tokens(10_000), 750)

    def test_pending_scan_stops_at_the_cap(self):
        s = _bare_scheduler(waiting=[_req(1000) for _ in range(100)])
        self.assertEqual(s._atom_pending_prefill_tokens(2500), 2500)

    def test_next_completion_counts_draft_tokens_per_step(self):
        s = _bare_scheduler()
        running = SimpleNamespace(
            reqs=[
                _req(1, max_new_tokens=100, output_len=10),
                _req(1, max_new_tokens=50, output_len=30),
                _req(1, max_new_tokens=None),
            ]
        )
        self.assertEqual(s._next_decode_completion_steps(running), 20)
        s.spec_algorithm = SimpleNamespace(is_none=lambda: False)
        with patch(
            "sglang.srt.managers.scheduler.get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=4),
        ):
            self.assertEqual(s._next_decode_completion_steps(running), 5)

    def test_signals_consume_the_arrivals(self):
        s = _bare_scheduler(waiting=[_req(10)])
        s.atom_prefill_delayer = SimpleNamespace(max_queue_ms=None)
        s._atom_arrived_requests = 4
        running = SimpleNamespace(
            is_empty=lambda: False, is_prefill_only=False, batch_size=lambda: 3
        )
        signals = s._atom_prefill_signals(running)
        self.assertEqual(signals.arrived_requests, 4)
        self.assertEqual(s._atom_arrived_requests, 0)
        self.assertEqual(signals.running_decode_batch, 3)
        self.assertEqual(signals.kv_usage, 0.25)
        self.assertEqual(signals.waiting_requests, 1)
        # A rank with waiting work reports no completion bound.
        self.assertIsNone(signals.next_completion_steps)

    def test_queue_age_only_with_max_queue_ms(self):
        s = _bare_scheduler(waiting=[_req(10)])
        s.atom_prefill_delayer = SimpleNamespace(max_queue_ms=100.0)
        running = SimpleNamespace(
            is_empty=lambda: True, is_prefill_only=False, batch_size=lambda: 0
        )
        with patch("sglang.srt.managers.scheduler.time.perf_counter", return_value=2.0):
            signals = s._atom_prefill_signals(running)
        self.assertEqual(signals.oldest_waiting_age_ms, 2000.0)
        self.assertEqual(signals.running_decode_batch, 0)


class TestExecutionNotice(CustomTestCase):
    def _notified(self, batch):
        s = Scheduler.__new__(Scheduler)
        s.atom_prefill_delayer = Mock()
        s._notify_atom_prefill_delayer(batch)
        return s.atom_prefill_delayer.notify_prefill_executed.call_args_list

    def test_prefill_only_batch(self):
        calls = self._notified(_batch(True, extend_num_tokens=900))
        self.assertEqual([c.args for c in calls], [(900,)])
        self.assertEqual(calls[0].kwargs, {"decoded": False})

    def test_mixed_batch_reports_its_prefill_tokens(self):
        calls = self._notified(_batch(True, extend_num_tokens=900, decoding=100))
        self.assertEqual([c.args for c in calls], [(800,)])
        self.assertEqual(calls[0].kwargs, {"decoded": True})

    def test_decode_batch_converted_to_extend_reports_nothing(self):
        self.assertEqual(
            self._notified(_batch(True, extend_num_tokens=64, decoding=64)), []
        )

    def test_decode_or_idle_batch_reports_nothing(self):
        self.assertEqual(self._notified(_batch(False, extend_num_tokens=5)), [])
        self.assertEqual(self._notified(None), [])

    def test_no_delayer_is_a_no_op(self):
        s = Scheduler.__new__(Scheduler)
        s._notify_atom_prefill_delayer(_batch(True, extend_num_tokens=900))


class TestBuild(CustomTestCase):
    def _make(self, *, world_rank=0, mode="null", chunked_prefill_size=4096, **fields):
        with published_topology(ranks={"world_rank": world_rank}, **fields):
            from sglang.srt.runtime_context import get_parallel

            s = Scheduler.__new__(Scheduler)
            s.max_prefill_tokens = 8192
            s.chunked_prefill_size = chunked_prefill_size
            group = SimpleNamespace(cpu_group=object(), device_group=None)
            with (
                get_parallel().override(tp_group=group),
                patch(
                    "sglang.srt.managers.scheduler.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=mode),
                ),
            ):
                self.scheduler = s
                return s._build_atom_prefill_delayer(), group

    def test_dp_attention_rank(self):
        # tp 4 = attention DP 2 x attention TP 2: TP rank 3 is DP rank 1's
        # second attention-TP rank, not its leader.
        d, group = self._make(world_rank=3, tp_size=4, attn_dp_size=2)
        self.assertEqual((d.dp_size, d._rank, d._is_leader), (2, 1, False))
        self.assertIs(d.cpu_group, group.cpu_group)
        d, _ = self._make(world_rank=2, tp_size=4, attn_dp_size=2)
        self.assertEqual((d.dp_size, d._rank, d._is_leader), (2, 1, True))

    def test_tp_only_needs_a_decode_interval(self):
        d, _ = self._make(world_rank=1, tp_size=2)
        self.assertIsNone(d)
        d, _ = self._make(
            world_rank=1, tp_size=2, atom_prefill_delayer_decode_interval=4
        )
        self.assertEqual((d.dp_size, d._rank, d._is_leader), (1, 0, False))
        self.assertEqual(d.prefill_decode_interval, 4)

    def test_disaggregated_engines_skip_it(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                d, _ = self._make(mode=mode, tp_size=4, attn_dp_size=2)
                self.assertIsNone(d)


# ---------------------------------------------------------------------------
# Holding a chunked request, through the real _get_new_batch_prefill_raw
# ---------------------------------------------------------------------------


class _Req:
    owner_list = None

    def __init__(self, input_len=0):
        self.rid = None
        self.origin_input_ids = [0] * input_len
        self.output_ids = []
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.num_matched_prefix_tokens = 0
        self.prefix_len = 0
        self.arrival_processed_tokens = 0
        self.cache_request_handle = None
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv = SimpleNamespace(holds_kv=False)
        self.beam_group = None
        self.token_indices_to_pool = None

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)

    def init_next_round_input(self, tree_cache=None, **_):
        pass


class _Adder(PrefillAdder):
    """Admits what reaches it; the chunk continues. Records its budgets."""

    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_input_tokens = 6000
        self.rem_chunk_tokens = 4000
        self.chunked_req_limit = None
        self.chunks_added = 0

    def add_chunked_req(self, req):
        self.chunks_added += 1
        self.can_run_list.append(req)
        return req

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _BatchBuilt(Exception):
    pass


class TestChunkHold(CustomTestCase):
    def _scheduler(self, chunk, waiting):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.policy = Mock(
            _bounded_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.policy.prefill_token_budget.return_value = None
        s.policy.can_join_continuing_chunk.return_value = True
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 4000
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        self.adders = []

        def make_adder(*args, **kwargs):
            adder = _Adder()
            self.adders.append(adder)
            return adder

        s.get_prefill_adder_class = lambda: make_adder
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 6000
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 4
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = DisaggregationMode.NULL
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 2)
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def _pass(self, allow):
        chunk, waiting = _Req(input_len=9000), _Req(input_len=100)
        s = self._scheduler(chunk, [waiting])
        gate = Mock(spec=ATOMPrefillGatePass)
        gate.negotiate_should_allow_prefill.return_value = allow
        gate.balance = None
        gate.__class__ = ATOMPrefillGatePass
        running_batch = ScheduleBatch(reqs=[])
        built = []

        def capture(can_run_list, *args, **kwargs):
            built.append(list(can_run_list))
            raise _BatchBuilt

        with (
            get_context().override_server_args(pp_max_micro_batch_size=4),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            try:
                new_batch, _ = s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=gate, running_batch=running_batch
                )
            except _BatchBuilt:
                new_batch = "built"
        return s, gate, chunk, waiting, new_batch, built

    def test_hold_parks_the_chunk_and_admits_nobody(self):
        s, gate, chunk, waiting, new_batch, built = self._pass(allow=False)
        gate.set_prefill_budget.assert_called_once_with(4000)
        gate.negotiate_should_allow_prefill.assert_called_once_with(
            local_prefillable=True
        )
        self.assertEqual(self.adders[0].chunks_added, 0)
        self.assertIsNone(new_batch)
        self.assertEqual(built, [])
        self.assertIs(s.chunked_req, chunk)
        self.assertEqual(list(s.waiting_queue), [waiting])

    def test_fire_continues_the_chunk_beside_new_requests(self):
        s, gate, chunk, waiting, new_batch, built = self._pass(allow=True)
        self.assertEqual(self.adders[0].chunks_added, 1)
        self.assertEqual(new_batch, "built")
        self.assertEqual(built, [[chunk, waiting]])


# ---------------------------------------------------------------------------
# Two DP ranks through get_next_batch_to_run
# ---------------------------------------------------------------------------


class _CpuGroup:
    """A CPU group of DP ranks, one thread per rank. A collective completes
    only when every rank enters the same one, otherwise all of them fail, as a
    mismatched gloo collective does."""

    def __init__(self, world_size: int):
        self._barrier = threading.Barrier(world_size, timeout=10)
        self._entered = [None] * world_size
        self._thread = threading.local()
        self.log = [[] for _ in range(world_size)]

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

    def collective(self, name, local):
        rank = self._thread.rank
        self.log[rank].append(name)
        self._entered[rank] = (name, local)
        self._barrier.wait()
        entered = list(self._entered)
        self._barrier.wait()
        if len({n for n, _ in entered}) > 1:
            raise RuntimeError(f"collective mismatch: {[n for n, _ in entered]}")
        return [row for _, row in entered]

    def all_reduce(self, tensor, op=None, group=None):
        rows = self.collective("atom_prefill_delayer", tensor.clone())
        tensor.copy_(torch.stack(rows).sum(dim=0))


class _DecodingBatch:
    """Decoding requests that each finish within a few steps."""

    def __init__(self, num_reqs: int):
        self.reqs = [_req(1, max_new_tokens=8, output_len=4) for _ in range(num_reqs)]
        self.forward_mode = SimpleNamespace(
            is_extend=lambda: False, is_extend_without_speculative=lambda: False
        )
        self.is_extend_in_batch = False
        self.is_prefill_only = False
        self.batch_is_full = False

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=()):
        pass


def _make_dp_rank(group, delayer, *, waiting=0, prompt_len=1000):
    """A DP-attention rank whose prefill planning stands in for PrefillAdder:
    with `waiting` requests it asks the gate as the adder does, and when
    allowed launches a prefill-only batch of their prompts."""
    s = Scheduler.__new__(Scheduler)
    s.prefill_decode_interval = 0
    s._prefill_decode_interval_remaining = 0
    s.prefill_decode_interval_min_bs = 0
    s.require_mlp_sync = True
    s.scheduler_stage_metrics = None
    s.disaggregation_mode = DisaggregationMode.NULL
    s.process_pending_chunked_abort = Mock()
    s._process_hicache_events = Mock()
    s.enable_fpm = False
    s.dllm_config = None
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.enable_hisparse = False
    s.invariant_checker = Mock()
    s.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    s.prefill_delayer = None
    s.atom_prefill_delayer = delayer
    s.waiting_queue = [_req(prompt_len) for _ in range(waiting)]
    s.policy = SimpleNamespace(waiting_queue_prefix_matched=lambda queue: False)
    s.metrics_reporter = SimpleNamespace(recent_cache_hit_rate=0.0)
    s.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(get_max_pool_usage=lambda: 0.5)
    )
    s.max_running_requests = 8
    s.admitted = []

    def plan_prefill(prefill_delayer_single_pass, running_batch):
        gate = prefill_delayer_single_pass
        gate.set_prefill_budget(prompt_len)
        if s.waiting_queue and gate.negotiate_should_allow_prefill(
            local_prefillable=True
        ):
            s.admitted.append(len(s.waiting_queue))
            tokens = sum(req.seqlen for req in s.waiting_queue)
            s.waiting_queue = []
            return _batch(True, extend_num_tokens=tokens), running_batch
        return None, running_batch

    def mlp_sync(batch, need_sync=None):
        group.collective("mlp_sync", None)
        return batch

    s._get_new_batch_prefill_raw = Mock(side_effect=plan_prefill)
    s.update_running_batch = lambda batch: batch
    s.dp_attn_adapter = Mock()
    s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = mlp_sync
    s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: b
    s.ngram_embedding_manager = Mock()
    s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
    return s


class TestTwoDpRanks(CustomTestCase):
    """Each pass of each DP rank runs exactly one delayer reduce before the
    MLP sync, and both ranks take the same decision from it."""

    def setUp(self):
        super().setUp()
        self.enterContext(published_topology(tp_size=2, attn_dp_size=2))
        self.group = _CpuGroup(world_size=2)
        self.enterContext(
            patch("torch.distributed.all_reduce", side_effect=self.group.all_reduce)
        )
        self.enterContext(
            patch("sglang.srt.managers.scheduler.set_schedule_time_batch")
        )

    def _ranks(self, waiting, **kw):
        self.delayers = [
            _delayer(dp_size=2, cpu_group=object(), dp_rank=r, **kw) for r in range(2)
        ]
        return [
            _make_dp_rank(self.group, d, waiting=w)
            for d, w in zip(self.delayers, waiting)
        ]

    def _pass(self, ranks, running=(4, 4)):
        steps = [
            (lambda s=s, n=n: s.get_next_batch_to_run(_DecodingBatch(n), None))
            for s, n in zip(ranks, running)
        ]
        self.assertEqual(self.group.run(steps), [None, None])

    def test_one_reduce_per_pass_with_or_without_work(self):
        ranks = self._ranks(waiting=(0, 0))
        self._pass(ranks)
        self._pass(ranks)
        expected = ["atom_prefill_delayer", "mlp_sync"] * 2
        self.assertEqual(self.group.log, [expected, expected])

    def test_unaligned_prefill_is_held_on_both_ranks(self):
        ranks = self._ranks(waiting=(0, 0))
        self._pass(ranks)  # the first decision always fires
        ranks[0].waiting_queue = [_req(1000)]
        self._pass(ranks)
        # Rank 1 has no prefill but completes a decode within the TTFT bound:
        # the group waits for it to align.
        self.assertEqual(ranks[0].admitted, [])
        self.assertEqual([d._hold_ticks for d in self.delayers], [1, 1])

    def test_aligned_full_prefill_fires_on_both_ranks(self):
        ranks = self._ranks(waiting=(0, 0))
        self._pass(ranks)
        for s in ranks:
            s.waiting_queue = [_req(1000)]
        self._pass(ranks)
        self.assertEqual([s.admitted for s in ranks], [[1], [1]])

    def test_a_prefill_on_one_rank_arms_the_decode_interval_on_both(self):
        ranks = self._ranks(waiting=(1, 0), prefill_decode_interval=2)
        self._pass(ranks)  # first decision fires; rank 0 launches its prefill
        self.assertEqual(ranks[0].admitted, [1])
        for s in ranks:
            s.waiting_queue = [_req(1000)]
        self._pass(ranks)
        self.assertEqual([s.admitted for s in ranks], [[1], []])
        self.assertEqual([d._decode_interval_remaining for d in self.delayers], [1, 1])


if __name__ == "__main__":
    unittest.main()

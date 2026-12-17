"""sarathi-tcp-slo in the scheduler (managers/tcp_slo_prefill.py).

Whole runs of ``event_loop_overlap`` over two DP ranks of two TP ranks, one thread
each: the scheduler, prefix cache, KV pool, batches and result processing are
SGLang's own. Only the request intake, the forward (its duration is the cost
model's, its tokens are constant) and the MLP sync are stand-ins. Every pass, the
ranks must plan the same chunks and run them, beside all their decodes; every
request must end with the tokens it asked for, and the KV must come back.

The policy itself is checked against thunderagent-replay's simulator, in that
repository (tests/test_tcp_slo_port.py).
"""

import json
import random
import tempfile
import threading
import unittest
from array import array
from collections import Counter
from math import inf
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import WAITING_PREFIX_REFRESH_INTERVAL
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.dp_attn import SchedulerDPAttnAdapter
from sglang.srt.managers.scheduler_components.request_list import KeyedReqList, ListKind
from sglang.srt.managers.tcp_slo_planner import (
    DECISIONS,
    PassCosts,
    Prefill,
    RankState,
    TCPSLOPlanner,
)
from sglang.srt.managers.tcp_slo_prefill import (
    TCPSLOPrefill,
    pack_state,
    request_key,
    unpack_state,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.registry import create_unified_radix_cache
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MODULE = "sglang.srt.managers.tcp_slo_prefill"

# A pass of 100 decodes takes ~13 ms, a 2,048-token chunk ~60 ms more.
CONSTANTS = dict(
    alpha=2e-6,
    beta=2e-6,
    beta_decode=2e-6,
    attn_scale=1.0,
    gamma=0.01,
    latency=5.0,
    latency_prefill=2.0,
    moe_intercept=2.0,
    moe_per_token=0.03,
    moe_staircase_width=256,
    moe_per_unpadded_token=0.01,
    moe_replicated_intercept=0.2,
    moe_replicated_per_token=0.001,
    ep_transfer_intercept=0.5,
    ep_transfer_per_token=0.001,
    prefill_graph_padding=True,
    decode_graph_padding=True,
    decode_graph_max_bs=128,
    attn_tile_tokens=64,
    attn_wave_slots=0,
    attn_kv_heads=4,
    beta_wave=0.0,
    alpha_wave=0.0,
    omega_wave=0.0,
    attn_split_tiles=0,
    attn_min_kv_chunk=1,
    attn_tp_transfer_intercept=0.1,
    attn_tp_transfer_per_token=0.001,
    attn_tp=2,
    ep_size=4,
)
TP_SIZE, RANKS_PER_DP = 4, 2


def _cost_model(test, **changes):
    """The path of a cost model file, deleted after the test."""
    file = tempfile.NamedTemporaryFile("w", suffix=".json")
    test.addCleanup(file.close)
    json.dump({"constants": CONSTANTS | changes}, file)
    file.flush()
    return file.name


class _Null:
    """Takes any attribute and any call: what only reports."""

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return self


def _scheduler(server_args, *, kv_tokens, rows):
    """A scheduler built from its own init steps, over CPU pools."""
    s = Scheduler.__new__(Scheduler)
    s.server_args = server_args
    s.device = "cpu"
    s.page_size = s.logical_page_size = 1
    s.max_running_requests = rows
    s.max_prefill_tokens = server_args.max_prefill_tokens
    s.max_total_num_tokens = s.full_tokens_per_layer = kv_tokens
    s.schedule_policy = "fcfs"
    s.disaggregation_mode = DisaggregationMode.NULL
    s.spec_algorithm = SpeculativeAlgorithm.NONE
    s.is_generation = True
    s.enable_overlap = True
    s.require_mlp_sync = True
    s.model_config = SimpleNamespace(
        vocab_size=32,
        token_id_vocab_size=32,
        is_multimodal=False,
        is_encoder_decoder=False,
        self_opened_think_start_ids=None,
        think_end_ids=None,
        hf_eos_token_id=None,
    )
    for name in (
        "is_hybrid_ssm",
        "is_hybrid_swa",
        "enable_fpm",
        "enable_hierarchical_cache",
        "enable_hicache_storage",
        "enable_hisparse",
        "enable_lmcache",
        "enable_lora",
        "enable_priority_scheduling",
        "enable_unified_cache_external_linker",
        "enable_unified_memory",
        "schedule_low_priority_values_first",
        "abort_on_priority_when_disabled",
    ):
        setattr(s, name, False)
    for name in (
        "dllm_config",
        "dynamic_chunk_sizer",
        "decode_offload_manager",
        "disagg_decode_prealloc_queue",
        "disagg_decode_transfer_queue",
        "disagg_prefill_bootstrap_queue",
        "draft_worker",
        "hisparse_coordinator",
        "kv_weight_version_tracker",
        "max_queued_requests",
        "min_free_slots_delayer",
        "model_worker",
        "scheduler_stage_metrics",
        "scripted_scheduler_hook",
        "sliding_window_size",
        "swa_tokens_per_layer",
    ):
        setattr(s, name, None)
    for name in (
        "load_inquirer",
        "load_publisher",
        "metrics_collector",
        "metrics_reporter",
        "output_streamer",
        "profiler_manager",
        "sampling_params_pool",
        "send_abort_output",
    ):
        setattr(s, name, _Null())
    s.disagg_prefill_transfer_queue = KeyedReqList(ListKind.PD_SENDING)
    s.priority_scheduling_preemption_threshold = 0
    s.processed_tokens_counter = 0
    s._sched_idled = False
    s.deferred_responses = SimpleNamespace(
        request_lists=dict, stream_released=lambda: None
    )
    s.grammar_manager = SimpleNamespace(
        grammar_queue=KeyedReqList(ListKind.GRAMMAR), has_waiting_grammars=lambda: False
    )
    s.metrics_reporter.enable_metrics = False
    s.metrics_reporter.num_generated_tokens = s.metrics_reporter.forward_ct_decode = 0
    s.ngram_embedding_manager = SimpleNamespace(prepare_for_forward=lambda b, **_: b)
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(prefill_aware_swa=False, attn_backend=None)
    )

    s.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
        size=kv_tokens,
        dtype=torch.float16,
        device="cpu",
        kvcache=MHATokenToKVPool(
            size=kv_tokens,
            page_size=1,
            dtype=torch.float16,
            head_num=1,
            head_dim=1,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        ),
        need_sort=False,
    )
    s.req_to_token_pool = ReqToTokenPool(
        size=rows, row_width=kv_tokens, device="cpu", enable_memory_saver=False
    )
    s.tree_cache = create_unified_radix_cache(
        SimpleNamespace(
            server_args=server_args,
            params=CacheInitParams(
                disable=False,
                req_to_token_pool=s.req_to_token_pool,
                token_to_kv_pool_allocator=s.token_to_kv_pool_allocator,
                page_size=1,
            ),
            model_config=s.model_config,
            is_hybrid_swa=False,
            is_hybrid_ssm=False,
            enable_hierarchical_cache=False,
        )
    )
    s.init_running_status()
    s.init_pause_state()
    with patch("sglang.srt.managers.scheduler.get_resolved_model_impl"):
        s.init_chunked_prefill()
    s.init_schedule_policy()
    s.beam_coordinator = _Null()
    s.beam_coordinator.pending_member_rows = lambda batch: 0
    s.beam_coordinator.pending_member_rows_of = lambda reqs: 0
    s.init_request_retirer()
    s.init_batch_result_processor()
    s.init_pool_stats_observer()
    s.init_invariant_checker()
    s.maybe_init_tcp_slo_prefill()
    return s


class _Request:
    """A request of a test, on one DP rank; ``abort`` after its arrival, in ms.
    ignore_eos: the scheduler reserves all its outputs, not a part of them."""

    def __init__(
        self, rid, dp_rank, arrival, prompt, outputs, abort=None, ignore_eos=True
    ):
        self.rid, self.dp_rank, self.arrival = rid, dp_rank, arrival
        self.prompt, self.outputs = array("q", prompt), outputs
        self.abort = inf if abort is None else arrival + abort
        self.ignore_eos = ignore_eos

    def req(self):
        """It, as one TP rank's scheduler holds it."""
        params = SamplingParams(max_new_tokens=self.outputs, ignore_eos=self.ignore_eos)
        params.normalize(None)
        return Req(self.rid, "", self.prompt, params)


class _Engine:
    """Every TP rank's scheduler in its own ``event_loop_overlap``, on one
    simulated clock. The ranks meet at the top of each iteration (``_tick``),
    in the policy's exchange and in the MLP sync.

    noise: the most a pass departs from the cost model, as a fraction of it.
    cpu: ms an iteration takes beside the forward it waits for."""

    def __init__(
        self, test, requests, *, kv_tokens=100_000, rows=16, noise=0.0, cpu=0.0, **args
    ):
        self.requests = sorted(requests, key=lambda r: r.arrival)
        self.noise, self.cpu, self.rng = noise, cpu, random.Random(0)
        self.plans, self.batches = [None] * TP_SIZE, [None] * TP_SIZE
        self.states = [None] * TP_SIZE
        self.count = Counter()  # what happened, for the tests' coverage
        self.passes = []  # every plan run, with the bins left after it
        # The clock (ms), when the last pass launched ends, and the one before it.
        self.clock, self.end, self.waited = 0.0, 0.0, 0.0
        self.delivered, self.stalled, self.as_planned = 0, 0, True
        self.arrivals, self.aborts, self.done = [], [], False
        self.reqs = [{} for _ in range(TP_SIZE)]
        self.entered = [None] * TP_SIZE
        self.barrier = threading.Barrier(TP_SIZE, action=self._collect, timeout=60)
        self.top = threading.Barrier(TP_SIZE, action=self._tick, timeout=60)
        self.thread = threading.local()
        fields = dict(
            tp_size=TP_SIZE,
            attn_dp_size=TP_SIZE // RANKS_PER_DP,
            pp_max_micro_batch_size=rows,
            chunked_prefill_size=1024,
            enable_mixed_chunk=True,
            tcp_slo_cost_model=_cost_model(test),
            tcp_slo_ttft_ms=1000.0,
        )
        server_args = test.enterContext(published_topology(**fields | args))
        for target, stand_in in (
            (f"{MODULE}.exchange_sync_rows", self._exchange),
            (f"{MODULE}.time", SimpleNamespace(perf_counter_ns=self._clock_ns)),
            ("sglang.srt.managers.scheduler.set_schedule_time_batch", _Null()),
        ):
            test.enterContext(patch(target, stand_in))
        test.enterContext(
            envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.STRICT)
        )
        self.ranks = []
        for rank in range(TP_SIZE):
            placement = dict(
                tp_rank=rank,
                attn_dp_rank=rank // RANKS_PER_DP,
                attn_tp_rank=rank % RANKS_PER_DP,
                tp_group=SimpleNamespace(cpu_group=object()),
            )
            with get_parallel().override(**placement):
                s = _scheduler(server_args, kv_tokens=kv_tokens, rows=rows)
            self._stand_in(s, rank)
            self.ranks.append(s)
        self.policy = [s.tcp_slo_prefill for s in self.ranks]
        self.planner = self.policy[0].planner

    def _stand_in(self, s, rank):
        policy = s.tcp_slo_prefill
        begin_pass, state_of = policy.begin_pass, policy._state

        def recorded_plan(running_batch):
            self.plans[rank] = begin_pass(running_batch)
            return self.plans[rank]

        def recorded_state(running_batch):
            state, rids = state_of(running_batch)
            self.states[rank] = state
            return state, rids

        policy.begin_pass, policy._state = recorded_plan, recorded_state
        s.ingest_requests = lambda: self._ingest(s, rank)
        s.run_batch = lambda batch: self._run_batch(s, rank, batch)
        s.on_idle = lambda: None
        s._apply_war_barrier = lambda: None
        s.publish_load_snapshot = s._record_step_counters = _Null()
        s.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda b, need_sync=None: self._sync(s, b),
            maybe_convert_decode_to_extend=lambda b: (
                SchedulerDPAttnAdapter.maybe_convert_decode_to_extend(None, b)
            ),
        )

    def run(self):
        """Runs every request to its end; raises the first rank's error."""
        errors = []

        def loop(rank):
            self.thread.rank = rank
            try:
                self.ranks[rank].event_loop_overlap()
            except Exception as e:  # noqa: BLE001 - raised below
                errors.append(e)
                self.barrier.abort()
                self.top.abort()

        threads = [threading.Thread(target=loop, args=(r,)) for r in range(TP_SIZE)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for e in errors:
            if not isinstance(e, threading.BrokenBarrierError):
                raise e
        return self

    # ------------------------------------------------------------ the stand-ins

    def _gather(self, value):
        self.entered[self.thread.rank] = value
        self.barrier.wait()
        return self.gathered

    def _collect(self):
        self.gathered = list(self.entered)

    def _exchange(self, rows, row, group):
        rows.copy_(torch.cat(self._gather(row.clone())))

    def _clock_ns(self):
        # The ranks' clocks differ: only rank 0's may count.
        return round(self.clock * 1e6) + 7_000_000 * self.thread.rank

    def _sync(self, s, batch):
        modes = self._gather(batch and (batch.forward_mode, len(batch.reqs)))
        if not any(modes):
            return None
        if batch is None:
            batch = ScheduleBatch.init_new(
                [],
                s.req_to_token_pool,
                s.token_to_kv_pool_allocator,
                s.tree_cache,
                s.model_config,
                s.enable_overlap,
                s.spec_algorithm,
            )
            batch.prepare_for_idle()
        batch.is_extend_in_batch = any(mode and mode[0].is_extend() for mode in modes)
        batch.can_run_dp_prefill_cuda_graph = True  # decodes run as extends then
        batch.global_num_tokens = [mode[1] if mode else 0 for mode in modes]
        return batch

    def _ingest(self, s, rank):
        self.top.wait()
        s.gracefully_exit = self.done
        # Set by a refusal, until a request leaves: the plan must not wait for it.
        s.running_batch.batch_is_full = True
        dp_rank = rank // RANKS_PER_DP
        for r in self.arrivals:
            if r.dp_rank == dp_rank:
                req = self.reqs[rank][r.rid] = r.req()
                # A rank stamps its own clock: only its DP rank's leader's counts.
                req.time_stats.scheduler_recv_time = r.arrival / 1000 + rank % 2
                s._add_request_to_queue(req)
        for r in self.aborts:
            if r.dp_rank == dp_rank:
                s.abort_request(AbortReq(rid=r.rid))

    def _run_batch(self, s, rank, batch):
        s._on_step_launch(batch)
        decoding = (
            set(batch.decoding_reqs or ())
            if batch.forward_mode.is_extend()
            else set(batch.reqs)
        )
        lens = (
            zip(batch.reqs, batch.prefix_lens, batch.extend_lens)
            if batch.forward_mode.is_extend()
            else ()
        )
        chunks = [(r.rid, n, prefix) for r, prefix, n in lens if r not in decoding]
        # seq_lens count the token a decode runs, not only the cached ones
        seq_lens = batch.seq_lens_cpu.tolist()
        kv = [n - 1 for r, n in zip(batch.reqs, seq_lens) if r in decoding]
        self.batches[rank] = (chunks, kv)
        batch.input_ids = None
        return GenerationBatchResult(
            next_token_ids=torch.ones(len(batch.reqs), dtype=torch.int64)
        )

    # ------------------------------------------------------- between iterations

    def _tick(self):
        """The iteration just done: checks it, times its pass and moves the clock
        to the next one, when the result it waited for came."""
        batches, self.batches = self.batches, [None] * TP_SIZE
        plans, self.plans = self.plans, [None] * TP_SIZE
        ran = batches[0] is not None
        ended, self.waited = self.waited, 0.0
        if ran:
            start = max(self.clock, self.end)
            latency = self._check(plans, batches, start)
            self.end = start + latency * (1 + self.noise * self.rng.uniform(-1, 1))
            self.waited = self.end
            self.stalled = 0
        else:
            self.stalled += 1
        self.clock = max(self.clock + self.cpu, ended)
        if ran and envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get():
            if any(chunks for chunks, _ in batches):
                self.clock, self.waited = max(self.clock, self.end), 0.0
        unfinished = [
            r for r in self.requests[: self.delivered] if not self._finished(r)
        ]
        if not unfinished and not ran and not ended:
            if self.delivered == len(self.requests):
                self.done = True
            else:
                self.clock = max(self.clock, self.requests[self.delivered].arrival)
        assert self.stalled < 10, f"stuck with {[r.rid for r in unfinished]}"
        due = self.requests[self.delivered :]
        self.arrivals = [r for r in due if r.arrival <= self.clock]
        self.delivered += len(self.arrivals)
        self.aborts = [r for r in unfinished if r.abort <= self.clock]
        for r in self.aborts:
            r.abort = inf

    def _finished(self, r):
        return self.reqs[r.dp_rank * RANKS_PER_DP][r.rid].finished()

    def _check(self, plans, batches, start):
        """The ranks planned the same pass and ran it; returns its latency."""
        assert all(p == plans[0] for p in plans), plans
        leaders = batches[::RANKS_PER_DP]
        assert batches == [b for b in leaders for _ in range(RANKS_PER_DP)], batches
        plan, as_planned = plans[0], True
        self.count[DECISIONS[plan.decision]] += 1
        self.passes.append((plan, len(self.planner._bins)))
        states = self.states[::RANKS_PER_DP]
        for state, planned, (chunks, kv) in zip(states, plan.chunks, leaders):
            planned = [(c.prefill.key, c.tokens, c.prefix) for c in planned]
            chunks = [(request_key(rid), n, prefix) for rid, n, prefix in chunks]
            if chunks != planned:
                as_planned = False
                self.count["chunks not as planned"] += 1
            if len(kv) != len(state.decode_kv):
                as_planned = False
                self.count["decodes not as planned"] += 1
        costs = self.planner.costs
        pre_barrier = max(
            costs.pre_barrier_latency([c[1:] for c in chunks], kv)
            for chunks, kv in leaders
        )
        tokens = [sum(n for _, n, _ in chunks) + len(kv) for chunks, kv in leaders]
        latency = costs.iteration_latency(
            pre_barrier, tokens, any(c for c, _ in leaders)
        )
        if not self.noise and not self.cpu:
            # The plan times its pass from the predicted end of the one before.
            assert abs(plan.start - start) < 1e-3 or not self.as_planned, (plan, start)
            assert abs(plan.latency - latency) < 1e-6 or not as_planned, (plan, leaders)
        self.as_planned = as_planned
        return latency


def _prompt(rng, tokens):
    return [rng.randrange(1 << 30) for _ in range(tokens)]  # no shared prefix


class TestRuns(CustomTestCase):
    def _run(self, requests, **args):
        """Runs the requests; each must end with its tokens or aborted, and every
        rank must have its KV back."""
        engine = _Engine(self, requests, **args).run()
        aborted = set()
        for rank, s in enumerate(engine.ranks):
            for r in requests:
                if r.dp_rank != rank // RANKS_PER_DP:
                    continue
                req = engine.reqs[rank][r.rid]
                if isinstance(req.finished_reason, FINISH_ABORT):
                    aborted.add(r.rid)
                else:
                    self.assertTrue(req.finished(), r.rid)
                    self.assertEqual(len(req.output_ids), r.outputs, r.rid)
            allocator = s.token_to_kv_pool_allocator
            held = allocator.size - allocator.available_size()
            self.assertEqual(held, s.tree_cache.evictable_size())
        engine.count["aborted"] = len(aborted)
        engine.count["retracted"] = sum(p.retractions for p in engine.policy)
        return engine

    def test_passes_run_as_planned_when_predicted(self):
        rng = random.Random(0)
        requests = [
            _Request(
                f"r{i}",
                rng.randrange(2),
                rng.uniform(0, 1500),
                _prompt(rng, rng.choice([40, 400, 3000])),
                rng.choice([1, 10, 60]),
            )
            for i in range(50)
        ]
        engine = self._run(requests, tcp_slo_ttft_ms=300.0)
        for decision in ("idle", "none", "held", "ski_rental", "deadline"):
            self.assertGreater(engine.count[decision], 0, decision)
        self.assertEqual(engine.count["chunks not as planned"], 0)
        self.assertEqual(engine.count["decodes not as planned"], 0)
        self.assertEqual(engine.planner.replans, 1)

    def test_the_horizon_changes_no_pass(self):
        # A backlog of some 3 s, with deadlines of 0.3 s: planned as far as they
        # matter, then on from there, or whole from the start.
        rng = random.Random(8)
        requests = [
            _Request(f"r{i}", i % 2, 0.0, _prompt(rng, rng.choice([300, 3000])), 40)
            for i in range(30)
        ]
        plans, bins = [], []
        for horizon in (None, inf):
            engine = _Engine(self, requests, rows=32, tcp_slo_ttft_ms=300.0)
            for policy in engine.policy if horizon else ():
                policy.planner.horizon = horizon
            engine.run()
            plans.append([plan for plan, _ in engine.passes])
            bins.append(max(n for _, n in engine.passes))
        self.assertEqual(*plans)
        self.assertLess(bins[0], bins[1] / 2)

    def test_retractions_and_refusals(self):
        # Outputs reserved in part (no ignore_eos): the KV runs out.
        rng = random.Random(1)
        requests = [
            _Request(
                f"r{i}",
                i % 2,
                4.0 * i,
                _prompt(rng, rng.choice([20, 200, 900])),
                rng.choice([20, 200]),
                ignore_eos=False,
            )
            for i in range(40)
        ]
        engine = self._run(
            requests, kv_tokens=2500, rows=32, schedule_conservativeness=0.1
        )
        self.assertGreater(engine.count["retracted"], 0)
        self.assertGreater(engine.count["chunks not as planned"], 0)

    def test_hits_that_change_while_a_request_waits(self):
        # Turns of sessions: their prefixes get cached, locked and evicted.
        rng = random.Random(2)
        sessions = [_prompt(rng, 1500) for _ in range(6)]
        requests = []
        for i in range(48):
            session = rng.choice(sessions)
            session += _prompt(rng, rng.choice([30, 300]))
            requests.append(_Request(f"r{i}", i % 2, 12.0 * i, list(session), 8))
        engine = self._run(requests, kv_tokens=9000, rows=8)
        self.assertGreater(engine.count["chunks not as planned"], 0)
        self.assertGreater(engine.planner.replans, 1)

    def test_no_refusal_when_the_kv_is_known(self):
        # Rank 0: b's prefix is cached but unlocked, and takes the KV that a leaves.
        # Rank 1: the unfinished d still needs the KV that e would fit in.
        rng = random.Random(4)
        prefix = _prompt(rng, 3000)
        requests = [
            _Request("prefix", 0, 0.0, prefix, 1),
            _Request("a", 0, 400.0, _prompt(rng, 2500), 100),
            _Request("b", 0, 500.0, prefix + _prompt(rng, 400), 5),
            _Request("d", 1, 0.0, _prompt(rng, 4500), 50),
            _Request("e", 1, 1.0, _prompt(rng, 1500), 5),
        ]
        engine = self._run(requests, kv_tokens=5900)
        self.assertEqual(engine.count["chunks not as planned"], 0)

    def test_a_refused_rank_waits_for_a_change(self):
        # The planner is told of no output token: it plans requests the adder
        # refuses, but not again in every pass.
        rng = random.Random(5)
        requests = [_Request(f"r{i}", 0, 0.0, _prompt(rng, 500), 400) for i in range(6)]
        with patch(f"{MODULE}.CLIP_MAX_NEW_TOKENS", 0):
            engine = self._run(requests, kv_tokens=3600)
        self.assertIn(engine.count["chunks not as planned"], range(1, 10))

    def test_a_blocked_rank_is_planned_when_its_room_grows(self):
        # The scheduler reserves less for a's outputs as the run goes on: b must
        # fit long before a ends (~2,500 ms), which is when a request leaves.
        rng = random.Random(6)
        requests = [
            _Request("a", 0, 0.0, _prompt(rng, 500), 400, ignore_eos=False),
            _Request("b", 0, 50.0, _prompt(rng, 400), 10, abort=1500.0),
        ]
        with envs.SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS.override(100):
            engine = self._run(requests, kv_tokens=1100)
        self.assertEqual(engine.count["aborted"], 0)
        self.assertEqual(engine.count["chunks not as planned"], 0)

    def _admit(self, plan, **args):
        """One rank's scheduler given ``plan`` for its waiting requests, 96 tokens
        each, and the chunks of the batch it makes."""
        s = _Engine(self, [], **args).ranks[0]
        policy = s.tcp_slo_prefill
        for i, rid in enumerate(plan):
            s._add_request_to_queue(_Request(rid, 0, 0.0, [i] * 96, 8).req())
        policy.begin_pass = lambda running_batch: policy.chunks.update(plan)
        batch = s.get_new_batch_prefill(s.running_batch).batch_to_run
        return s, [(r.rid, r.extend_len) for r in batch.reqs]

    def test_a_request_cut_short_ends_the_batch(self):
        # a was planned to its end with a larger cache hit than it has now.
        s, chunks = self._admit({"a": 40, "b": 96})
        self.assertEqual(chunks, [("a", 40)])
        self.assertEqual(s.chunked_req.rid, "a")
        self.assertEqual([r.rid for r in s.waiting_queue], ["b"])
        self.assertEqual(s.tcp_slo_prefill.chunks, {"b": 96})
        self.assertTrue(s.tcp_slo_prefill._refused)

    def test_the_plan_is_the_chunk_budget(self):
        # The adder's own budget also pays for decodes that end with the pass in
        # flight: here it would be spent on a.
        plan = {"a": 96, "b": 96}
        s, chunks = self._admit(plan, chunked_prefill_size=96, tcp_slo_min_chunk=16)
        self.assertEqual(chunks, list(plan.items()))
        self.assertFalse(s.tcp_slo_prefill._refused)

    def test_a_delayed_request_keeps_its_prefix(self):
        # Passes that delay a request still make its cached prefix recent, as the
        # scheduler does every so many passes: the cache evicts the prefix of no
        # one first, though that one is newer.
        rng = random.Random(7)
        old, new = _prompt(rng, 600), _prompt(rng, 600)
        requests = [_Request("a", 0, 0.0, old, 1), _Request("b", 0, 500.0, new, 1)]
        s = self._run(requests).ranks[0]
        policy = s.tcp_slo_prefill
        policy.begin_pass = lambda running_batch: None  # no chunk planned
        turn, idle = (_Request("t", 0, 0.0, p + [2] * 9, 8).req() for p in (old, new))
        s._add_request_to_queue(turn)
        for _ in range(WAITING_PREFIX_REFRESH_INTERVAL):
            self.assertIsNone(s.get_new_batch_prefill(s.running_batch).batch_to_run)
        s.tree_cache.evict(EvictParams(num_tokens=600))
        self.assertEqual(policy.cached_prefix(turn)[0], 600)
        self.assertEqual(policy.cached_prefix(idle)[0], 0)

    def test_aborts_and_passes_off_the_model(self):
        # Waiting, unfinished and running requests aborted; passes up to 20% off
        # their predicted time; with a prefill's result processed before and
        # after the next pass is scheduled.
        for early in (False, True):
            rng = random.Random(3)
            requests = [
                _Request(
                    f"r{i}",
                    rng.randrange(2),
                    8.0 * i,
                    _prompt(rng, rng.choice([100, 1500, 4000])),
                    rng.choice([5, 40]),
                    abort=rng.choice([None, 5.0, 60.0, 200.0]),
                )
                for i in range(40)
            ]
            with (
                self.subTest(early=early),
                envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(early),
            ):
                engine = self._run(requests, noise=0.2, cpu=0.5)
                self.assertGreater(engine.count["aborted"], 10)

    def test_ranks_that_plan_differently_stop(self):
        requests = [_Request(f"r{i}", i % 2, 0.0, [3 + i] * 900, 9) for i in range(8)]
        engine = _Engine(self, requests)
        engine._check = lambda plans, batches, start: 20.0
        engine.policy[3].planner.token_budget = 500
        with self.assertRaisesRegex(RuntimeError, "planned different passes"):
            engine.run()


def _after(ranks, plan):
    """The states after ``plan`` ran, its decodes going on and none ending."""
    done = {c.prefill.key: c.tokens for slot in plan.chunks for c in slot}
    states = []
    for s in ranks:
        prefills, decode_kv, room, n = [], list(s.decode_kv), s.room, s.n_resident
        for p in s.prefills:
            tokens = done.get(p.key, 0)
            if tokens and not p.admitted:
                room, n, p = room - p.need, n + 1, p._replace(admitted=True)
            if tokens == p.left:
                decode_kv.append(p.context)
            else:
                p = p._replace(left=p.left - tokens, prefix=p.prefix + tokens)
                prefills.append(p)
        states.append(RankState(decode_kv, prefills, room, n))
    return states


class TestParts(CustomTestCase):
    def test_the_next_pass_is_the_whole_plans(self):
        # Backlogs far beyond the deadlines, then arrivals on one rank: up to the
        # pass after them, planning to the horizon gives the whole plan's passes.
        costs, rng, cut = PassCosts.load(_cost_model(self)), random.Random(9), 0
        for _ in range(40):
            planners = [
                TCPSLOPlanner(costs, token_budget=1024, max_resident=64, **args)
                for args in (dict(ttft_slo=300.0), dict(ttft_slo=300.0, horizon=inf))
            ]
            ranks, clock = [], 0.0
            for rank in range(2):
                decode_kv = [rng.randrange(100, 9000) for _ in range(rng.randrange(30))]
                prefills = [
                    Prefill(
                        100 * rank + i,
                        -rng.uniform(0, 400),
                        rng.randrange(1, 4000),
                        0,
                        5000,
                    )
                    for i in range(rng.choice([0, 3, 12]))
                ]
                ranks.append(RankState(decode_kv, prefills, 10**9, len(decode_kv)))
            for step in range(4):
                plans = [planner.plan(clock, ranks) for planner in planners]
                self.assertEqual(*plans)
                cut += step == 0 and len(planners[0]._bins) < len(planners[1]._bins)
                clock += plans[0].latency
                ranks = _after(ranks, plans[0])
                if step == 2:
                    arrivals = [
                        Prefill(1000 + i, clock, rng.randrange(1, 2000), 0, 3000)
                        for i in range(rng.randrange(1, 4))
                    ]
                    s = rng.choice(ranks)
                    s.prefills.extend(arrivals)
        self.assertGreater(cut, 10)

    def test_a_packed_state_comes_back(self):
        prefills = [
            Prefill(request_key("a"), 1.5, 900, 100, 1200, admitted=True),
            Prefill(request_key("b"), 2.25, 10, 0, 40, started=True),
        ]
        for state in (
            RankState([], [], 0, 0),
            RankState([7, 8, 9], prefills, 5000, 4, retractions=2, refused=True),
        ):
            row = pack_state(state) + [0] * 5
            self.assertEqual(unpack_state(row), state)

    def test_build_refuses_what_the_plan_does_not_model(self):
        path = _cost_model(self)
        model = dict(
            is_mixed_chunk=True,
            page_size=1,
            truncation_align_size=None,
            min_free_slots_delayer=None,
            is_hybrid_swa=False,
            tree_cache=SimpleNamespace(supports_mamba=lambda: False),
            prefill_decode_interval=0,
            chunked_prefill_size=1024,
            max_prefill_tokens=16384,
            max_running_requests=8,
        )
        layout = dict(
            tp_size=TP_SIZE,
            attn_dp_size=2,
            chunked_prefill_size=1024,
            enable_mixed_chunk=True,
            tcp_slo_cost_model=path,
        )
        for changes, topology, message in (
            ({}, dict(layout, attn_dp_size=4), "2 DP ranks of 2 GPUs, on 4 of 1"),
            (dict(is_mixed_chunk=False), layout, "unchunked prefill"),
            (dict(page_size=64), layout, "page size"),
            (dict(truncation_align_size=64), layout, "cut to blocks"),
            (dict(is_hybrid_swa=True), layout, "sliding window"),
            (dict(prefill_decode_interval=4), layout, "prefill-decode-interval"),
        ):
            with (
                self.subTest(message=message),
                published_topology(**topology),
                self.assertRaisesRegex(ValueError, message),
            ):
                TCPSLOPrefill.build(SimpleNamespace(**model | changes))


if __name__ == "__main__":
    unittest.main()

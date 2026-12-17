"""
Connects the sarathi-tcp-slo policy (tcp_slo_planner.py) to the scheduler.

Every pass, before admission, each rank writes its state (decodes, first waiting
prefills, KV room) in a row, the ranks exchange their rows, and each computes the
same plan from them. ``PrefillAdder`` then admits the chunks planned for its rank,
at their planned tokens, and nothing else (``PlannedAdderMixin``). It still checks
the KV: the next row reports a chunk it refused, and every rank plans again.

* Every TP rank runs its own scheduler. The plan uses the rows of each DP rank's
  first TP rank and rank 0's clock, so no clock can set two ranks apart. They all
  write their row, since looking a prefix up moves it in the cache's LRU order,
  which must stay the same on a DP rank's TP ranks.
* A row also carries a checksum of the plans so far. Ranks that planned
  differently would hang in the next collective: they raise instead.
"""

from __future__ import annotations

import functools
import logging
import math
import time
import zlib
from hashlib import blake2b
from itertools import islice
from typing import TYPE_CHECKING

import numpy as np
import torch

from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS, AddReqResult
from sglang.srt.managers.scheduler_components.dp_attn import exchange_sync_rows
from sglang.srt.managers.tcp_slo_planner import (
    PassCosts,
    PassPlan,
    Prefill,
    RankState,
    TCPSLOPlanner,
)
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.runtime_context import get_parallel, get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# A row: checksum, clock (ns), whether a pass is in flight, then the RankState
# (pack_state): its counts, its decodes, its prefills.
_STATE = 3
_STATE_COUNTS = 6
_PREFILL_FIELDS = len(Prefill._fields)


def pack_state(state: RankState) -> list[int]:
    """``state`` as integers, its arrivals (ms) in ns."""
    values = [
        state.room,
        state.n_resident,
        state.retractions,
        state.refused,
        len(state.decode_kv),
        len(state.prefills),
        *state.decode_kv,
    ]
    for p in state.prefills:
        values += p._replace(arrival=round(p.arrival * 1e6))
    return values


def unpack_state(values: list[int]) -> RankState:
    """The state packed at the start of ``values``."""
    room, n_resident, retractions, refused, n_decodes, n_prefills = values[
        :_STATE_COUNTS
    ]
    first = _STATE_COUNTS + n_decodes
    prefills = []
    for i in range(first, first + n_prefills * _PREFILL_FIELDS, _PREFILL_FIELDS):
        p = Prefill(*values[i : i + _PREFILL_FIELDS])
        prefills.append(
            p._replace(
                arrival=p.arrival / 1e6,
                admitted=bool(p.admitted),
                started=bool(p.started),
            )
        )
    return RankState(
        values[_STATE_COUNTS:first],
        prefills,
        room,
        n_resident,
        retractions,
        bool(refused),
    )


@functools.lru_cache(maxsize=4096)
def request_key(rid: str) -> int:
    """A request's identity in the rows."""
    digest = blake2b(rid.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


class TCPSLOPrefill:
    """One scheduler's side of the policy. The scheduler calls ``begin_pass`` and
    ``end_pass`` around the admission of every pass, with or without work."""

    def __init__(
        self,
        scheduler: Scheduler,
        planner: TCPSLOPlanner,
        *,
        group: torch.distributed.ProcessGroup | None,
        tp_size: int,
        tp_rank: int,
        max_planned: int,
    ):
        self.scheduler = scheduler
        self.planner = planner
        self.group = group
        self.ranks_per_dp = planner.costs.attn_tp
        self.dp_rank = tp_rank // self.ranks_per_dp
        self.max_planned = max_planned
        # requests this rank retracted since the start
        self.retractions = 0
        # The tokens planned in this pass for each request of this rank, by rid, in
        # admission order, less those admitted.
        self.chunks: dict[str, int] = {}

        self._refused = False
        self._checksum = 0
        # by rid, cached_prefix of the waiting requests in the plan
        self._cached: dict[str, tuple[int, int]] = {}
        size = _STATE + _STATE_COUNTS + planner.max_resident
        self._row = np.zeros(size + _PREFILL_FIELDS * max_planned, dtype=np.int64)
        self._rows = np.zeros((tp_size, len(self._row)), dtype=np.int64)

    @classmethod
    def build(cls, scheduler: Scheduler) -> TCPSLOPrefill:
        """The policy of --tcp-slo-cost-model. Refuses what only the loaded model
        or its resolved options tell; validation_hook.validate_tcp_slo refused the
        rest."""
        schedule, parallel = get_schedule(), get_parallel()
        path = schedule.tcp_slo_cost_model
        costs = PassCosts.load(path)
        layout = (parallel.tp_size // parallel.attn_tp_size, parallel.attn_tp_size)
        refusals = {
            f"constants for {costs.dp_size} DP ranks of {costs.attn_tp} GPUs, "
            f"on {layout[0]} of {layout[1]}": (costs.dp_size, costs.attn_tp) != layout,
            "unchunked prefill": not scheduler.is_mixed_chunk,
            "a page size other than 1": scheduler.page_size != 1,
            "prefill chunks cut to blocks": scheduler.truncation_align_size is not None,
            "--min-free-slots-delay": scheduler.min_free_slots_delayer is not None,
            "a sliding window or state cache": scheduler.is_hybrid_swa
            or scheduler.tree_cache.supports_mamba(),
            "--prefill-decode-interval": scheduler.prefill_decode_interval,
        }
        for what, refused in refusals.items():
            if refused:
                raise ValueError(
                    f"--tcp-slo-cost-model {path} does not support {what}."
                )
        logger.info(
            "Prefill chunks planned by sarathi-tcp-slo with the costs of %s", path
        )
        return cls(
            scheduler,
            TCPSLOPlanner(
                costs,
                token_budget=min(
                    scheduler.chunked_prefill_size, scheduler.max_prefill_tokens
                ),
                max_resident=scheduler.max_running_requests,
                ttft_slo=schedule.tcp_slo_ttft_ms,
                tbt_slo=schedule.tcp_slo_tbt_ms,
                tbt_ratio=schedule.tcp_slo_tbt_ratio or None,
                min_chunk=schedule.tcp_slo_min_chunk,
                late_tolerance=schedule.tcp_slo_late_tolerance,
            ),
            group=parallel.tp_group.cpu_group if parallel.tp_size > 1 else None,
            tp_size=parallel.tp_size,
            tp_rank=parallel.tp_rank,
            max_planned=schedule.tcp_slo_max_planned,
        )

    def begin_pass(self, running_batch: ScheduleBatch) -> PassPlan:
        """Plans this pass with the other ranks and sets this rank's ``chunks``."""
        scheduler = self.scheduler
        # Probes the scheduler answers without running them must not be planned.
        scheduler._ack_waiting_health_checks()
        state, rids = self._state(running_batch)
        values = [
            self._checksum,
            time.perf_counter_ns(),
            scheduler.enable_overlap and len(scheduler.result_queue) > 0,
            *pack_state(state),
        ]
        self._row[: len(values)] = values
        self._exchange()

        _, clock_ns, in_flight = self._rows[0, :_STATE].tolist()
        leaders = self._rows[:: self.ranks_per_dp, _STATE:].tolist()
        replans = self.planner.replans
        plan = self.planner.plan(
            clock_ns / 1e6, [unpack_state(row) for row in leaders], bool(in_flight)
        )
        if self.planner.replans != replans:
            # The cache may no longer hold what it did.
            self._cached.clear()
        planned = [[(c.prefill.key, c.tokens) for c in slot] for slot in plan.chunks]
        self._checksum = zlib.crc32(
            repr((plan.decision, planned)).encode(), self._checksum
        )
        self.chunks = {rids[key]: tokens for key, tokens in planned[self.dp_rank]}
        return plan

    def end_pass(self) -> None:
        """After admission: ``chunks`` holds the planned ones it did not take."""
        self._refused = bool(self.chunks)
        if self._refused:
            # A request needed more KV than when its prefix was looked up.
            self._cached.clear()

    def _exchange(self) -> None:
        """Fills ``_rows`` with every TP rank's row."""
        if self.group is None:
            self._rows[0] = self._row
            return
        exchange_sync_rows(
            torch.from_numpy(self._rows).view(-1),
            torch.from_numpy(self._row),
            self.group,
        )
        if (self._rows[:, 0] != self._checksum).any():
            raise RuntimeError(
                "sarathi-tcp-slo: the ranks planned different passes "
                f"(checksum per TP rank: {self._rows[:, 0].tolist()})"
            )

    def _state(self, running_batch: ScheduleBatch) -> tuple[RankState, dict[int, str]]:
        """This rank's state before the pass, and the rid of each prefill's key."""
        scheduler = self.scheduler
        finishing = set(scheduler._reqs_finishing_inflight(running_batch))
        decode_kv = [
            # its last token, perhaps still in flight, is this pass's input
            req.seqlen + req.inflight_steps - 1
            for req in running_batch.reqs
            if req not in finishing
        ]
        unfinished = scheduler.chunked_req
        prefills, reqs = [], []
        if unfinished is not None:
            reqs.append(unfinished)
            prefills.append(self._prefill(unfinished, unfinished.prefix_len, 0, True))
        waiting = list(islice(scheduler.waiting_queue, self.max_planned - len(reqs)))
        self._cached = {
            req.rid: self._cached.get(req.rid) or self.cached_prefix(req)
            for req in waiting
        }
        prefills += [self._prefill(req, *self._cached[req.rid]) for req in waiting]
        room = 0
        if waiting:
            adder = scheduler.get_prefill_adder_class()(
                scheduler.page_size,
                scheduler.tree_cache,
                scheduler.token_to_kv_pool_allocator,
                running_batch,
                scheduler.new_token_ratio_tracker.current,
                scheduler.max_prefill_tokens,
                scheduler.chunked_prefill_size,
                len(decode_kv),
            )
            room = math.ceil(adder.rem_total_tokens)
            if unfinished is not None:
                room -= prefills[0].need
        state = RankState(
            decode_kv,
            prefills,
            room,
            len(running_batch.reqs) + len(reqs),
            self.retractions,
            self._refused,
        )
        return state, {p.key: r.rid for p, r in zip(prefills, reqs + waiting)}

    def _prefill(
        self, req: Req, cached: int, locked: int, admitted: bool = False
    ) -> Prefill:
        """``req`` as the planner sees it, ``cached`` of its tokens in the KV
        cache. Its need is PrefillAdder's charge plus the ``locked`` tokens."""
        left = req.seqlen - cached
        outputs = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
        need = left + min(outputs, CLIP_MAX_NEW_TOKENS) + self.scheduler.page_size
        return Prefill(
            key=request_key(req.rid),
            arrival=req.time_stats.scheduler_recv_time * 1000,
            left=left,
            prefix=cached,
            need=need + locked,
            admitted=admitted,
            started=len(req.output_ids) > 0,
        )

    def cached_prefix(self, req: Req) -> tuple[int, int]:
        """(tokens of a waiting request the cache holds, those of them that its
        admission takes from the KV room: no running request locks them yet). A
        lookup only: admission matches the request again."""
        tree_cache = self.scheduler.tree_cache
        token_ids = req.origin_input_ids + req.output_ids
        max_len = req._compute_max_prefix_len(len(token_ids))
        key = _req_radix_key(tree_cache, req, token_ids, max_len)
        match = tree_cache.match_prefix(MatchPrefixParams(key=key))
        evictable = tree_cache.evictable_size()
        lock = tree_cache.lock(match.last_device_node)
        locked = evictable - tree_cache.evictable_size()
        tree_cache.unlock(lock)
        return match.device_prefix_len, locked


class PlannedAdderMixin:
    """``PrefillAdder`` admitting the chunks of ``planned`` and nothing else;
    composed with the scheduler's adder class by ``planned_adder_class``."""

    def set_plan(self, chunks):
        """``chunks``: TCPSLOPrefill.chunks, which loses the requests admitted."""
        self.planned = chunks
        self.rem_chunk_tokens = sum(chunks.values())  # the plan counted the decodes

    def add_chunked_req(self, req):
        if req.rid not in self.planned:
            return req  # parked, as when no budget fits its next chunk
        return self._add_planned(super().add_chunked_req, req)

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        if req.rid not in self.planned:
            return AddReqResult.OTHER
        result = self._add_planned(
            super().add_one_req, req, has_chunked_req, truncation_align_size
        )
        # An admitted request's verdict is on its planned tokens, now spent.
        return result if req.rid in self.planned else self.budget_state()

    def _add_planned(self, add, req, *args):
        """Runs ``add`` with the request's planned tokens as the chunk budget."""
        tokens = self.planned[req.rid]
        others = self.rem_chunk_tokens - tokens
        self.rem_chunk_tokens = tokens
        result = add(req, *args)
        self.rem_chunk_tokens += others
        if self.can_run_list and self.can_run_list[-1] is req:
            del self.planned[req.rid]
        return result

    def budget_state(self):
        # A request cut before its planned end (a smaller cache hit) is the one
        # unfinished prefill a batch can hold: the rest of the plan is void.
        if self.new_chunked_req is not None:
            return AddReqResult.OTHER
        return super().budget_state()


@functools.lru_cache(maxsize=None)
def planned_adder_class(base: type) -> type:
    """``base`` (``PrefillAdder`` or a subclass) admitting planned chunks only."""
    return type(
        f"Planned{base.__name__}", (PlannedAdderMixin, base), {"__module__": __name__}
    )

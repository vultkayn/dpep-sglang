"""
sarathi-tcp-slo: Sarathi's batches (decodes run in every pass, prefill chunks
beside them), with the chunks of all DP ranks packed into shared passes and each
such pass delayed as in dynamic TCP acknowledgment, within a TTFT and a TBT
objective.

This module is the policy alone: standard library only, no SGLang import, so
thunderagent-replay's simulator, where the policy comes from
(policies/sarathi_tcp_slo.py), runs the same code and checks it pass by pass.
managers/tcp_slo_prefill.py connects it to the scheduler. Times are in ms.

Under DP attention the ranks run their forwards in lockstep: a pass lasts as long
as its slowest rank, and one rank's prefill chunk stalls every rank's decodes.
The chunks of one pass, at most one set per rank, are a *bin*. Every pass, each
rank calls ``TCPSLOPlanner.plan`` with the same states of all ranks, so each
computes the same plan.

PLAN (_assign), over the queued prefills:
  1. A rank's prefills keep the order its state gives (by arrival, so by TTFT
     deadline; the unfinished one first). For each, the latest time it may start
     for it and those behind it to meet their deadlines, in chunks at the full
     token budget within the TBT cap (_dispatch_times).
  2. The prefill with the earliest latest start, over all ranks, goes first: into
     the open bins its rank may still add to (first fit), then into a new bin,
     whose capacity is the latency before the barrier of its chunk alone. Every
     other rank then fills that capacity with its own prefills, each chunk the
     largest that fits, at least min_chunk tokens (or what the prefill has left).
  3. Again, until every prefill is in a bin or its rank is blocked (no token
     budget, or no KV room to admit it), or the open bins, back to back, outlast
     the horizon: by default (1 + late_tolerance) x ttft_slo, beyond which no
     deadline counts (_latest_starts). The rest is planned as bins run: the next
     pass is the one a whole plan gives, and planning time stays bounded.
TBT CAP (_tbt_cap): the most latency before the barrier a chunk may give its
  rank, decodes included: tbt_slo, and tbt_ratio x the mean of the last TBT_WINDOW
  decode-only passes, the least of those given.
CHANGES (_update_plan): arrivals are added to the open bins, or to new ones, and
  the plan goes on to the horizon as bins run. A blocked rank is tried again once
  its decodes or residents change or it has room.
  Everything is planned again when a rank retracted a request or a prefill is not
  where the plan left it: refused, aborted, or admitted with another cache hit.
WAIT (_first_wait): a bin costs the decodes its latency beyond that of the same
  work spread evenly over the ranks (nothing if balanced). The prefills planned,
  or to plan beyond the horizon, pay for it by waiting, as in ski rental: the bin
  runs once they have paid its cost, at its TTFT deadline (_latest_starts), or at
  once if no rank decodes. A prefill already late by more than late_tolerance x
  ttft_slo sets no deadline: it would hold every wait at 0 and starve the decodes.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from itertools import accumulate, islice
from math import ceil, inf
from typing import Iterator, NamedTuple, Optional, Sequence

# A prefill chunk as the cost model sees it: (its tokens, the cached tokens before it).
ChunkShape = tuple[int, int]


@dataclass(frozen=True)
class PassCosts:
    """The predicted latency of a pass: thunderagent-replay's ``CostModel``
    (simulator.py, which documents each constant), reduced to what the policy
    uses and to constants already resolved for this model, GPU and layout. The
    formulas and their order of operations are the simulator's, so both give the
    same floats. Export the constants with its export_tcp_slo_costs.py."""

    # Attention without the wave model, and a decode's: new x new, new x cached,
    # cached tokens a decode reads
    alpha: float
    beta: float
    beta_decode: float
    attn_scale: float
    # per token on its rank, and per pass (more when one runs prefill tokens)
    gamma: float
    latency: float
    latency_prefill: float
    # MoE: expert compute shared by ep_size GPUs, and routing that every GPU repeats
    moe_intercept: float
    moe_per_token: float
    moe_staircase_width: int
    moe_per_unpadded_token: float
    moe_replicated_intercept: float
    moe_replicated_per_token: float
    # the gather and combine around the MoE
    ep_transfer_intercept: float
    ep_transfer_per_token: float
    # CUDA graphs pad every rank's rows to a capture size
    prefill_graph_padding: bool
    decode_graph_padding: bool
    decode_graph_max_bs: int
    # the wave model of a batch holding a prefill chunk (attn_wave_slots 0: none)
    attn_tile_tokens: int
    attn_wave_slots: int
    attn_kv_heads: int
    beta_wave: float
    alpha_wave: float
    omega_wave: float
    attn_split_tiles: int
    attn_min_kv_chunk: int
    # attention TP inside a rank
    attn_tp_transfer_intercept: float
    attn_tp_transfer_per_token: float
    # the layout the constants hold for: GPUs per DP rank, and over all ranks
    attn_tp: int
    ep_size: int

    @classmethod
    def load(cls, path: str) -> PassCosts:
        """The constants of a JSON file written by export_tcp_slo_costs.py."""
        with open(path) as f:
            constants = json.load(f)["constants"]
        names = {f.name for f in fields(cls)}
        if names != constants.keys():
            raise ValueError(
                f"{path}: missing constants {sorted(names - constants.keys())}, "
                f"unknown ones {sorted(constants.keys() - names)}"
            )
        return cls(**constants)

    @property
    def dp_size(self) -> int:
        return self.ep_size // self.attn_tp

    def _attention(self, n: int, prefix: int) -> float:
        return self.attn_scale * (self.alpha * n * (n + 1) / 2 + self.beta * n * prefix)

    def _decode_attention(self, kv_tokens: int) -> float:
        return self.attn_scale * (self.alpha + self.beta_decode * kv_tokens)

    def _attn_tp_transfer(self, tokens: int) -> float:
        if self.attn_tp == 1 or not tokens:
            return 0.0
        return (
            self.attn_tp_transfer_intercept
            + self.attn_tp_transfer_per_token * (1 - 1 / self.attn_tp) * tokens
        )

    def _kv_chunk_tokens(self, tiles_and_walks: list[tuple[int, int]]) -> int:
        """FlashInfer's KV split: the shortest KV chunk, at least
        attn_min_kv_chunk tokens, keeping the query tiles x KV chunks within
        attn_split_tiles."""
        low, high = (
            self.attn_min_kv_chunk,
            max(max(walk for _, walk in tiles_and_walks), 1),
        )
        if not self.attn_split_tiles or low >= high:
            return high if not self.attn_split_tiles else low
        split = self.attn_split_tiles
        walks = [(tiles, max(walk, 1)) for tiles, walk in tiles_and_walks]
        total_tiles = sum(tiles for tiles, _ in walks)
        if total_tiles > split:
            return high
        # Bounds on the answer, which only shorten the bisection.
        area = sum(tiles * walk for tiles, walk in walks)
        low = min(max(low, -(-area // split)), high)
        if split > total_tiles:
            high = min(high, max(-(-area // (split - total_tiles)), low))
        while low < high:
            middle = (low + high) // 2
            units = sum(tiles * ceil(walk / middle) for tiles, walk in walks)
            low, high = (middle + 1, high) if units > split else (low, middle)
        return low

    def _wave_walk(self, ctas_by_walk: list[tuple[int, int]]) -> tuple[int, int]:
        """(sum over waves of the longest walk, waves) of CTAs given as (tokens
        walked, CTAs), longest first into waves of attn_wave_slots."""
        walk_sum = waves = free_slots = 0
        for walk, ctas in sorted(ctas_by_walk, reverse=True):
            if not walk:
                break
            in_open_wave = min(free_slots, ctas)
            new_waves = ceil((ctas - in_open_wave) / self.attn_wave_slots)
            walk_sum, waves = walk_sum + walk * new_waves, waves + new_waves
            free_slots += new_waves * self.attn_wave_slots - ctas
        return walk_sum, waves

    def _mixed_batch_attention(
        self, chunks: Sequence[ChunkShape], decode_kv: Sequence[int]
    ) -> float:
        """The wave model of a batch holding a prefill chunk."""
        tiles_and_walks = [
            (ceil(tokens / self.attn_tile_tokens), prefix) for tokens, prefix in chunks
        ] + [(1, kv_tokens) for kv_tokens in decode_kv]
        chunk_tokens = self._kv_chunk_tokens(tiles_and_walks)
        ctas = []
        for tiles, walk in tiles_and_walks:
            full_chunks = ceil(max(walk, 1) / chunk_tokens) - 1
            ctas += [
                (chunk_tokens, self.attn_kv_heads * tiles * full_chunks),
                (walk - full_chunks * chunk_tokens, self.attn_kv_heads * tiles),
            ]
        prefix_walk, prefix_waves = self._wave_walk(ctas)
        new_ctas = self.attn_kv_heads * (
            sum(ceil(tokens / self.attn_tile_tokens) for tokens, _ in chunks)
            + len(decode_kv)
        )
        new_waves = ceil(new_ctas / self.attn_wave_slots)
        new_walk = max(tokens for tokens, _ in chunks) * new_waves
        return self.attn_scale * (
            self.beta_wave * prefix_walk
            + self.alpha_wave * new_walk
            + self.omega_wave * (prefix_waves + new_waves)
        )

    def pre_barrier_latency(
        self, chunks: Sequence[ChunkShape], decode_kv: Sequence[int]
    ) -> float:
        """A rank's own time, which the other ranks wait for at the MoE: its
        batch of chunks and decodes (their KV tokens). 0 for an empty one. Not
        monotone in a chunk's tokens (the KV split)."""
        if chunks and self.attn_wave_slots:
            attention = self._mixed_batch_attention(chunks, decode_kv)
        else:
            attention = sum(
                [self._decode_attention(kv_tokens) for kv_tokens in decode_kv]
                + [self._attention(tokens, prefix) for tokens, prefix in chunks]
            )
        tokens = sum(tokens for tokens, _ in chunks) + len(decode_kv)
        return attention + self.gamma * tokens + self._attn_tp_transfer(tokens)

    def _moe(self, tokens: int) -> float:
        if not tokens:
            return 0.0
        padded = ceil(tokens / self.moe_staircase_width) * self.moe_staircase_width
        return (
            (
                self.moe_intercept
                + self.moe_per_token * padded
                + self.moe_per_unpadded_token * tokens
            )
            / self.ep_size
            + self.moe_replicated_intercept
            + self.moe_replicated_per_token * tokens
        )

    def _ep_transfer(self, tokens: int) -> float:
        if not tokens:
            return 0.0
        return self.ep_transfer_intercept + self.ep_transfer_per_token * tokens

    @staticmethod
    def _prefill_capture_size(tokens: int) -> int:
        """The smallest prefill CUDA graph holding ``tokens`` > 0."""
        steps = ((32, 4), (256, 16), (512, 32), (1024, 64), (4096, 256))
        step = next((s for limit, s in steps if tokens <= limit), 512)
        return -(-tokens // step) * step

    def _decode_capture_size(self, decodes: int) -> Optional[int]:
        """The smallest decode CUDA graph holding ``decodes`` > 0, None past the
        largest (eager)."""
        sizes = _decode_capture_sizes(self.decode_graph_max_bs, self.attn_tp)
        i = bisect_left(sizes, decodes)
        return sizes[i] if i < len(sizes) else None

    def _gathered_tokens(self, rank_tokens: list[int], prefill: bool) -> int:
        """The rows of a pass's MoE, every rank's padding included."""
        t = self.attn_tp
        if (
            self.prefill_graph_padding
            and prefill
            and all(self._prefill_capture_size(n) <= 2 * n for n in rank_tokens if n)
        ):
            largest = -(-max(rank_tokens) // t) * t
            return len(rank_tokens) * self._prefill_capture_size(largest)
        aligned = [-(-n // t) * t for n in rank_tokens] if t > 1 else rank_tokens
        total = sum(aligned)
        if self.decode_graph_padding and not prefill and total:
            largest = max(aligned)
            size = self._decode_capture_size(largest)
            if size is not None:
                return len(aligned) * size
            if total * 2 >= largest * len(aligned):
                return len(aligned) * largest
        return total

    def iteration_latency(
        self, pre_barrier: float, rank_tokens: list[int], prefill: bool
    ) -> float:
        """A pass's latency from its slowest rank's latency before the barrier
        and each rank's tokens. ``prefill``: a rank runs a chunk."""
        gathered = self._gathered_tokens(rank_tokens, prefill)
        return (
            self.latency
            + (self.latency_prefill if prefill else 0.0)
            + pre_barrier
            + self._ep_transfer(gathered)
            + self._moe(gathered)
        )


@lru_cache(maxsize=None)
def _decode_capture_sizes(max_bs: int, align: int) -> tuple[int, ...]:
    sizes = [1, 2, 4, 8, 12, *range(16, 257, 8), *range(272, 512, 16)]
    sizes += [*range(512, max_bs + 1, 32), max_bs]
    return tuple(sorted({s for s in sizes if s <= max_bs and s % align == 0}))


class Prefill(NamedTuple):
    """A prefill waiting on a rank, or unfinished there, as of this pass."""

    key: int  # its identity from pass to pass
    arrival: float
    left: int  # tokens still to prefill
    prefix: int  # cached tokens before them
    need: int  # KV tokens its admission takes from its rank's room
    admitted: bool = False  # it holds its KV: nothing to admit
    started: bool = False  # it gave a token before it was retracted: no TTFT to meet

    @property
    def context(self) -> int:
        """Its KV tokens once prefilled."""
        return self.prefix + self.left


class RankState(NamedTuple):
    """A DP rank before a pass."""

    decode_kv: list[int]  # KV tokens of each request decoding in this pass
    prefills: list[Prefill]  # the unfinished one first, then in admission order
    room: int  # KV tokens left for admissions (one needs less than this)
    n_resident: int  # requests holding KV
    retractions: int = 0  # since the start
    refused: bool = False  # the last pass did not take a chunk planned for it


class Chunk(NamedTuple):
    prefill: Prefill  # as of its planning
    tokens: int
    prefix: int  # cached tokens before this chunk
    completes: bool  # it ends the prefill

    @property
    def shape(self) -> ChunkShape:
        return self.tokens, self.prefix


# Why a pass ran a bin (IDLE, NO_WAIT, SKI_RENTAL, DEADLINE) or none. The codes
# are the simulator's.
IDLE, NO_PREFILL, HELD, NO_WAIT, SKI_RENTAL, DEADLINE = 5, 7, 8, 10, 11, 12
DECISIONS = {
    IDLE: "idle",  # no rank decodes
    NO_PREFILL: "none",  # no rank has a chunk ready
    HELD: "held",  # the next bin waits
    NO_WAIT: "no_wait",  # the bin costs the decodes nothing beyond a balanced one
    SKI_RENTAL: "ski_rental",  # the prefills paid the bin's cost by waiting
    DEADLINE: "deadline",  # a TTFT deadline came first
}


class PassPlan(NamedTuple):
    """What every rank runs in a pass, beside all its decodes."""

    decision: int  # a key of DECISIONS
    chunks: list[list[Chunk]]  # per rank, in admission order
    start: float  # when the pass is expected to start
    latency: float  # the pass's predicted latency (0: it runs nothing)


@dataclass(eq=False)
class _Work:
    """A prefill's part not yet in a bin."""

    prefill: Prefill
    left: int
    prefix: int
    admitted: bool  # resident, or admitted by a bin of the plan
    dispatch: float = inf  # the latest time it may start


@dataclass(eq=False)
class _Lane:
    """A rank's side of the plan, as of its last chunk in a bin."""

    rank: int
    key: tuple[int, int]  # _block_key of the state it was made from
    work: list[_Work]  # its prefills not wholly in a bin
    decode_kv: list[int]  # its decodes', and the prefills' its bins complete
    decode_cost: float  # their latency before the barrier
    room: int  # its KV room, less what its bins' admissions take
    n_resident: int  # with those admissions
    frontier: int = -1  # absolute index of the bin of its last chunk (-1: none)
    open: bool = True  # that chunk ends its prefill: the bin may take the next one
    blocked: Optional[tuple[int, int]] = None  # key, once nothing more fits


@dataclass(eq=False)
class _Bin:
    """The chunks every rank runs in one pass."""

    capacity: float  # the latency before the barrier each rank stays within
    slots: list[list[Chunk]]  # per rank
    decode_kv: list[list[int]]  # per rank, the decodes running beside them
    latency: Optional[float] = None  # None: to measure (_measure)
    cost: float = 0.0
    completes: int = 0  # prefills it ends
    ttfts: list[float] = field(default_factory=list)  # their deadlines
    # Per rank, the inputs of the last chunk refused for lack of capacity, which
    # is refused again while they stand. Only saves time.
    refused: dict = field(default_factory=dict)


class TCPSLOPlanner:
    """The policy's state and plan over all ranks. ``plan`` must be called once
    per pass, with the same arguments on every rank that keeps a copy.

    token_budget: a rank's most tokens per pass, its decodes included.
    max_resident: a rank's most requests holding KV.
    ttft_slo, tbt_slo: the objectives in ms (None: no deadline, no such cap).
    tbt_ratio: the TBT cap over the mean decode-only pass (None or inf: none).
    horizon: the ms of bins, back to back, planned ahead. By default those before
        which a deadline may fall (inf: every bin, as the simulator's policy).
    """

    TBT_WINDOW = 50  # decode-only passes in tbt_ratio's mean

    def __init__(
        self,
        costs: PassCosts,
        *,
        token_budget: int,
        max_resident: int,
        ttft_slo: Optional[float] = None,
        tbt_slo: Optional[float] = None,
        tbt_ratio: Optional[float] = 10.0,
        min_chunk: int = 128,
        late_tolerance: float = 0.2,
        horizon: Optional[float] = None,
    ):
        if not 0 < min_chunk <= token_budget:
            raise ValueError(f"min_chunk must be in (0, {token_budget}]")
        if tbt_ratio is not None and not tbt_ratio >= 2:
            raise ValueError("tbt_ratio must be at least 2 (inf: no such cap)")
        if not late_tolerance >= 0:
            raise ValueError("late_tolerance must be at least 0")
        self.costs = costs
        self.token_budget = token_budget
        self.max_resident = max_resident
        self.ttft_slo = ttft_slo
        self.tbt_slo = tbt_slo
        self.tbt_ratio = tbt_ratio
        self.min_chunk = min_chunk
        self.late_tolerance = late_tolerance
        if horizon is None:
            # A request arrived by now, so its deadline is at most ttft_slo away, and
            # one missed by more than late_tolerance x ttft_slo counts no more.
            horizon = (1 + late_tolerance) * ttft_slo if ttft_slo else 0.0
        self.horizon = horizon

        # The last call's time, whether a pass was then in flight, and the latency
        # of the pass it planned.
        self._clock: Optional[float] = None
        self._was_in_flight = False
        self._latency = 0.0
        # Whether each of the last two passes ran decodes and no chunk, and the
        # latencies of the last decode-only passes.
        self._decode_only: deque[bool] = deque(maxlen=2)
        self._decode_latencies: deque[float] = deque(maxlen=self.TBT_WINDOW)
        self._cap = inf  # the TBT cap of the bins opened now

        # The plan.
        self._bins: Optional[list[_Bin]] = None  # the next one first (None: no plan)
        self._launched = 0  # bins run since the plan: the absolute index of _bins[0]
        self._lanes: list[_Lane] = []
        # Tokens each planned prefill should have left now, by key (0: ended).
        self._known: dict[int, int] = {}
        self._retractions: list[int] = []
        # Per rank, _block_key at the last pass, and when a planned chunk was refused.
        self._keys: list[tuple[int, int]] = []
        self._refused_at: dict[int, tuple[int, int]] = {}
        self.replans = 0  # times everything was planned again

        # The wait before the next bin: the requests x time paid for it and up to
        # when, per open bin the planned prefills waiting for it (then: once all
        # ran), when it starts (None: to compute), and when it would without its
        # deadline.
        self._paid = 0.0
        self._paid_at: Optional[float] = None
        self._payers = [0]
        self._start: Optional[float] = None
        self._ski_start = 0.0

    def plan(
        self, clock: float, ranks: Sequence[RankState], in_flight: bool = False
    ) -> PassPlan:
        """The next pass. ``clock``: the time now. ``in_flight``: the last pass
        planned still runs (the overlap loop schedules a pass during the one
        before), so this one starts at that pass's predicted end."""
        self._time_pass(clock, in_flight)
        now = clock + self._latency if in_flight else clock
        if self._paid_at is None:
            self._paid_at = now
        # A pass predicted too long may put now before the last one: no time is
        # paid twice.
        paid_at = max(now, self._paid_at)
        self._paid += (paid_at - self._paid_at) * self._payers[0]
        self._paid_at = paid_at
        self._update_plan(ranks, now)

        planned = len(self._bins) > 0
        if planned and self._start is None:
            self._measure_next(ranks)
            deadline = max(0.0, self._latest_starts(now)[0] - now)
            wait, ski_wait = self._first_wait(deadline)
            self._start, self._ski_start = now + wait, now + ski_wait

        # Wait only while the pass after this one would not come late. Without
        # decodes there is nothing to wait for.
        idle = not any(s.decode_kv for s in ranks)
        decode_latency = 0.0 if idle else self._pass_latency(ranks, None)
        chunks: list[list[Chunk]] = [[] for _ in ranks]
        latency = decode_latency
        if planned and (idle or now + decode_latency > self._start):
            if idle:
                decision = IDLE
            elif self._bins[0].cost == 0:
                decision = NO_WAIT
            elif now + decode_latency > self._ski_start:
                decision = SKI_RENTAL
            else:
                decision = DEADLINE
            chunks = self._bins.pop(0).slots
            latency = self._pass_latency(ranks, chunks)
            self._launched += 1
            self._paid, self._payers, self._start = 0.0, self._payers[1:], None
            for chunk in (c for slot in chunks for c in slot):
                self._known[chunk.prefill.key] -= chunk.tokens
        elif planned:
            decision = HELD
        else:
            decision = NO_PREFILL
            self._paid, self._payers = 0.0, [0]
        self._latency = latency
        self._decode_only.append(not idle and not any(chunks))
        self._keys = [self._block_key(s) for s in ranks]
        return PassPlan(decision, chunks, now, latency)

    def _time_pass(self, clock: float, in_flight: bool) -> None:
        """The time since the last call is the latency of the pass that ended in
        between: the last one planned, or the one before it when the last is still
        in flight. Keeps those of decode-only passes, for the TBT cap."""
        lag = 1 if in_flight else 0
        if (
            self._clock is not None
            and in_flight == self._was_in_flight
            and len(self._decode_only) > lag
            and self._decode_only[-1 - lag]
        ):
            self._decode_latencies.append(clock - self._clock)
        self._clock, self._was_in_flight = clock, in_flight

    def _pass_latency(
        self, ranks: Sequence[RankState], chunks: Optional[list[list[Chunk]]]
    ) -> float:
        """The latency of a pass running every decode, beside ``chunks`` if given."""
        shapes = (
            [[c.shape for c in slot] for slot in chunks]
            if chunks
            else [[]] * len(ranks)
        )
        pre_barrier = max(
            self.costs.pre_barrier_latency(slot, s.decode_kv)
            for slot, s in zip(shapes, ranks)
        )
        tokens = [
            sum(n for n, _ in slot) + len(s.decode_kv) for slot, s in zip(shapes, ranks)
        ]
        return self.costs.iteration_latency(pre_barrier, tokens, any(shapes))

    def _priority(self, p: Prefill) -> float:
        return p.arrival + (self.ttft_slo or 0.0)

    def _ttft_deadline(self, p: Prefill) -> float:
        if self.ttft_slo is None or p.started:
            return inf
        return p.arrival + self.ttft_slo

    # ---------------------------------------------------------------- the plan

    def _update_plan(self, ranks: Sequence[RankState], now: float) -> None:
        """Plans every prefill again if one is not where the plan left it or a
        rank retracted a request; else plans the arrivals into the open bins, and
        the blocked ranks whose state changed, and goes on to the horizon once a
        bin ran."""
        retractions = [s.retractions for s in ranks]
        left = {p.key: p.left for s in ranks for p in s.prefills}
        for rank, s in enumerate(ranks):
            if s.refused:
                self._refused_at[rank] = self._keys[rank]
        replan = (
            self._bins is None
            or retractions != self._retractions
            or any(left.get(key, 0) != n for key, n in self._known.items())
        )
        if not replan:
            arrivals = [
                [p for p in s.prefills if p.key not in self._known] for s in ranks
            ]
            # Planned ones keep their bins, so an arrival must come after them.
            replan = any(
                a and s.prefills[-len(a) :] != a for s, a in zip(ranks, arrivals)
            )
        if replan:
            self.replans += 1
            self._bins, self._launched, self._retractions = [], 0, retractions
            self._lanes = [None] * len(ranks)
            touched = list(range(len(ranks)))
        else:
            touched = [
                rank
                for rank, (s, lane) in enumerate(zip(ranks, self._lanes))
                if arrivals[rank] or self._retries(rank, s, lane)
            ]
        self._known = left
        if touched:
            self._cap = self._tbt_cap()
            for rank in touched:
                self._lanes[rank] = self._lane(rank, ranks[rank])
            for rank in touched:
                self._dispatch_times(rank, now)
        elif self._start is not None or not self._pending() or self._far_enough():
            return  # no bin ran since the last plan, or enough of them are left
        self._assign()
        self._derive()

    @staticmethod
    def _block_key(s: RankState) -> tuple[int, int]:
        """What frees token budget or KV room on a rank, by changing."""
        return len(s.decode_kv), s.n_resident

    def _retries(self, rank: int, s: RankState, lane: _Lane) -> bool:
        """Whether to plan a blocked rank again: its decodes or residents changed,
        or it has none left to change and no chunk planned, or it has room now."""
        if lane.blocked is None:
            return False
        stuck = not s.decode_kv and lane.frontier < self._launched
        return stuck or lane.blocked != self._block_key(s) or self._has_room(rank, s)

    def _has_room(self, rank: int, s: RankState) -> bool:
        """Whether a blocked rank could now run its next prefill. Its KV room also
        grows while it has as many decodes and residents: one request ends as
        another takes its place, and the scheduler reserves fewer output tokens as
        the run goes on."""
        lane = self._lane(rank, s)
        return lane.blocked is None and self._next_fits(lane)

    def _lane(self, rank: int, s: RankState) -> _Lane:
        """A rank's lane from its state now and its chunks in the open bins."""
        key = self._block_key(s)
        lane = _Lane(rank, key, [], list(s.decode_kv), 0.0, s.room, s.n_resident)
        resident = {p.key for p in s.prefills if p.admitted}
        planned: dict[int, int] = {}
        for j, b in enumerate(self._bins):
            for p, tokens, _, completes in b.slots[rank]:
                if p.key not in planned and p.key not in resident:
                    self._admit(lane, p)
                planned[p.key] = planned.get(p.key, 0) + tokens
                if completes:
                    lane.decode_kv.append(p.context)
                lane.frontier, lane.open = self._launched + j, completes
        lane.decode_cost = self.costs.pre_barrier_latency([], lane.decode_kv)
        lane.work = [
            _Work(p, p.left - n, p.prefix + n, p.admitted or p.key in planned)
            for p in s.prefills
            if (n := planned.get(p.key, 0)) < p.left
        ]
        # The rank refused what `room` allowed: wait for a change, if one can come.
        if self._refused_at.get(rank) == key and s.decode_kv:
            lane.blocked = key
        else:
            self._refused_at.pop(rank, None)
        return lane

    def _dispatch_times(self, rank: int, now: float) -> None:
        """The latest time each prefill not yet in a bin may start: each alone
        beside its rank's decodes, the other ranks running theirs only."""
        lane = self._lanes[rank]
        if self.ttft_slo is None:
            for item in lane.work:
                item.dispatch = inf
            return
        others = [l for l in self._lanes if l is not lane]
        other_cost = max((l.decode_cost for l in others), default=0.0)
        other_tokens = [len(l.decode_kv) for l in others]
        contexts = [item.prefill.context for item in lane.work]
        start = inf
        for i in reversed(range(len(lane.work))):
            item, decode_kv = lane.work[i], lane.decode_kv + contexts[:i]
            end = min(self._ttft_deadline(item.prefill), start)
            left, prefix, duration = item.left, item.prefix, 0.0
            c = budget = self.token_budget - len(decode_kv)
            # Without a deadline the start is inf, and once a start is past, so are
            # those before it: more chunks would tell nothing.
            while left > 0 and budget > 0 and now < end - duration < inf:
                # A prefill's chunks shrink as its prefix grows: the previous one
                # bounds the next one.
                c = self._capped_chunk(prefix, min(left, c), decode_kv)
                pre_barrier = self.costs.pre_barrier_latency([(c, prefix)], decode_kv)
                duration += self.costs.iteration_latency(
                    max(pre_barrier, other_cost),
                    [c + len(decode_kv)] + other_tokens,
                    True,
                )
                left, prefix = left - c, prefix + c
            start = end - duration
            item.dispatch = max(now, start)

    def _pending(self) -> list[int]:
        """The ranks with a prefill yet to put in a bin, and not blocked."""
        return [
            rank for rank, l in enumerate(self._lanes) if l.work and l.blocked is None
        ]

    def _far_enough(self) -> bool:
        """Whether the open bins, back to back, outlast the horizon."""
        ahead = 0.0
        for b in self._bins if self.horizon < inf else ():
            if b.latency is None:
                self._measure(b)
            ahead += b.latency
            if ahead >= self.horizon:
                return True
        return False

    def _assign(self) -> None:
        """Packs the prefills not yet in a bin, the earliest latest start first, up
        to the horizon."""
        lanes = self._lanes
        while pending := self._pending():
            if self._far_enough():
                for rank in pending:
                    self._first_fit(rank)
                return
            first = min(
                pending,
                key=lambda i: (
                    lanes[i].work[0].dispatch,
                    self._priority(lanes[i].work[0].prefill),
                ),
            )
            self._first_fit(first)
            lane = lanes[first]
            if not lane.work or lane.blocked is not None or not self._open(first):
                continue
            for rank in pending:
                if rank != first:
                    self._first_fit(rank)

    def _first_fit(self, rank: int) -> None:
        """Packs a rank's prefills, in order, into the open bins from its last
        chunk's on."""
        lane = self._lanes[rank]
        j = max(0, lane.frontier - self._launched + (0 if lane.open else 1))
        while j < len(self._bins) and lane.work and lane.blocked is None:
            self._fill(rank, j)
            j += 1

    def _open(self, rank: int) -> bool:
        """Opens a bin for a rank's next prefill, its chunk alone at the full
        budget within the TBT cap setting the capacity. False: the rank is blocked."""
        lane = self._lanes[rank]
        if not self._next_fits(lane):
            lane.blocked = lane.key
            return False
        item, budget = lane.work[0], self.token_budget - len(lane.decode_kv)
        chunk = self._capped_chunk(item.prefix, min(item.left, budget), lane.decode_kv)
        # The capacity also holds the least chunk _fill tries first: the latency is
        # not monotone in the tokens, and a bin refusing its own opener would open
        # empty, forever.
        least = min(self.min_chunk, item.left, budget)
        latency = self.costs.pre_barrier_latency
        capacity = max(
            latency([(chunk, item.prefix)], lane.decode_kv),
            latency([(least, item.prefix)], lane.decode_kv) if least != chunk else 0.0,
            max(l.decode_cost for l in self._lanes),
        )
        self._bins.append(
            _Bin(
                capacity, [[] for _ in self._lanes], [l.decode_kv for l in self._lanes]
            )
        )
        self._fill(rank, len(self._bins) - 1)
        return True

    def _tbt_cap(self) -> float:
        caps = []
        if self.tbt_slo is not None:
            caps.append(self.tbt_slo)
        if self.tbt_ratio is not None and self._decode_latencies:
            mean = sum(self._decode_latencies) / len(self._decode_latencies)
            caps.append(self.tbt_ratio * mean)
        return min(caps, default=inf)

    def _capped_chunk(self, prefix: int, limit: int, decode_kv: list[int]) -> int:
        """The most tokens, up to ``limit``, of a chunk alone beside ``decode_kv``
        within the TBT cap; at least min_chunk (or ``limit``), else a rank whose
        decodes alone exceed the cap would never prefill."""
        largest = self._largest_chunk([], prefix, limit, decode_kv, self._cap)
        return max(largest, min(self.min_chunk, limit))

    def _largest_chunk(
        self,
        chunks: list[ChunkShape],
        prefix: int,
        limit: int,
        decode_kv: list[int],
        level: float,
    ) -> int:
        """The most tokens, up to ``limit``, that a chunk may add to ``chunks``
        within a latency before the barrier of ``level`` (0: none)."""
        if level == inf:
            return limit

        def latency(c: int) -> float:
            return self.costs.pre_barrier_latency(chunks + [(c, prefix)], decode_kv)

        if latency(limit) <= level:
            return limit
        return bisect_right(range(1, limit), level, key=latency)

    def _fill(self, rank: int, j: int) -> None:
        """Adds a rank's next prefills to bin ``j``, each chunk the largest within
        its capacity and the token budget, up to the first one cut or refused."""
        lane, b = self._lanes[rank], self._bins[j]
        slot = b.slots[rank]
        if not slot:
            b.decode_kv[rank] = lane.decode_kv
        decode_kv, chunks = b.decode_kv[rank], [c.shape for c in slot]
        budget = self.token_budget - len(decode_kv) - sum(c for c, _ in chunks)
        while lane.work and budget > 0:
            item = lane.work[0]
            if not item.admitted and not self._admits(lane, item.prefill):
                lane.blocked = lane.key
                break
            least = min(self.min_chunk, item.left, budget)
            inputs = (item.left, item.prefix, len(slot))
            refused = b.refused.get(rank)
            if refused is not None and refused[0] == inputs and refused[1] is decode_kv:
                break
            if (
                self.costs.pre_barrier_latency(
                    chunks + [(least, item.prefix)], decode_kv
                )
                > b.capacity
            ):
                b.refused[rank] = (inputs, decode_kv)
                break
            # At least `least`, which fits: the bisection starts from 1 token and
            # the latency is not monotone.
            limit = min(item.left, budget)
            c = max(
                self._largest_chunk(chunks, item.prefix, limit, decode_kv, b.capacity),
                least,
            )
            if not item.admitted:
                self._admit(lane, item.prefill)
                item.admitted = True
            completes = c == item.left
            slot.append(Chunk(item.prefill, c, item.prefix, completes))
            chunks.append((c, item.prefix))
            budget, item.left, item.prefix = budget - c, item.left - c, item.prefix + c
            lane.frontier, lane.open, b.latency = self._launched + j, completes, None
            if not completes:
                break
            lane.work.pop(0)
            lane.decode_kv = lane.decode_kv + [item.prefill.context]
            lane.decode_cost = self.costs.pre_barrier_latency([], lane.decode_kv)

    def _next_fits(self, lane: _Lane) -> bool:
        """Whether a rank's next prefill can run after its bins: there is token
        budget beside the decodes, and KV room if it must be admitted."""
        item = lane.work[0]
        return len(lane.decode_kv) < self.token_budget and (
            item.admitted or self._admits(lane, item.prefill)
        )

    def _admits(self, lane: _Lane, p: Prefill) -> bool:
        """Whether the rank would admit a waiting prefill, its planned admissions
        made. An empty rank admits any."""
        fits = p.need < lane.room or not lane.n_resident
        return fits and lane.n_resident < self.max_resident

    def _admit(self, lane: _Lane, p: Prefill) -> None:
        lane.room -= p.need
        lane.n_resident += 1

    # ---------------------------------------------------------------- the wait

    def _derive(self) -> None:
        """Each open bin's latency and cost (if its chunks changed), and the
        prefills waiting for it: those with a chunk in the open bins, or in one to
        come beyond the horizon. One refused for KV room waits for decodes to end,
        not for a bin, so it pays for none."""
        for b in self._bins:
            if b.latency is None:
                self._measure(b)
        waiting = {c.prefill.key for b in self._bins for slot in b.slots for c in slot}
        for rank in self._pending():
            waiting.update(self._beyond(self._lanes[rank]))
        self._payers = [len(waiting)]
        for b in self._bins:
            self._payers.append(self._payers[-1] - b.completes)
        self._start = None

    def _beyond(self, lane: _Lane) -> Iterator[int]:
        """The prefills a rank will put in bins beyond the horizon: those yet to
        plan, up to the first one it would refuse."""
        lane = replace(lane)  # takes their admissions, which are not planned yet
        free = self.token_budget - len(lane.decode_kv)
        for item in islice(lane.work, max(0, free)):
            if not item.admitted:
                if not self._admits(lane, item.prefill):
                    return
                self._admit(lane, item.prefill)
            yield item.prefill.key

    def _measure_next(self, ranks: Sequence[RankState]) -> None:
        """Measures the next bin beside the decodes running now."""
        b = self._bins[0]
        b.decode_kv = [s.decode_kv for s in ranks]
        self._measure(b)

    def _measure(self, b: _Bin) -> None:
        """Bin ``b``'s latency, its cost (the flow time it adds to the decodes
        beyond the same work spread evenly over the ranks), the prefills it ends
        and their deadlines."""
        n = len(b.slots)
        latency = self.costs.pre_barrier_latency
        costs = [
            latency([c.shape for c in s], kv) for s, kv in zip(b.slots, b.decode_kv)
        ]
        decode_costs = [latency([], kv) for kv in b.decode_kv]
        tokens = [
            sum(c.tokens for c in slot) + len(kv)
            for slot, kv in zip(b.slots, b.decode_kv)
        ]
        b.latency = self.costs.iteration_latency(max(costs), tokens, True)
        balanced = self.costs.iteration_latency(
            max(decode_costs) + (sum(costs) - sum(decode_costs)) / n,
            [ceil(sum(tokens) / n)] * n,
            True,
        )
        b.cost = max(0.0, b.latency - balanced) * sum(map(len, b.decode_kv))
        done = [c.prefill for slot in b.slots for c in slot if c.completes]
        b.completes = len(done)
        b.ttfts = [t for p in done if (t := self._ttft_deadline(p)) < inf]

    def _latest_starts(self, now: float) -> list[float]:
        """Per open bin, the latest start letting the prefills it ends, and the
        bins after it, be on time. A prefill late by more than late_tolerance x
        ttft_slo even with the bins back to back from now on sets none."""
        late = self.late_tolerance * self.ttft_slo if self.ttft_slo else 0.0
        ends = accumulate((b.latency for b in self._bins), initial=now)
        next(ends)
        deadline, deadlines = inf, []
        for b, end in reversed(list(zip(self._bins, ends))):
            on_time = (t for t in b.ttfts if end <= t + late)
            deadline = min([deadline, *on_time]) - b.latency
            deadlines.append(deadline)
        return deadlines[::-1]

    def _first_wait(self, deadline: float) -> tuple[float, float]:
        """(the wait before the next bin, the wait it would have without its
        deadline, ``deadline`` from now): until the prefills have paid its cost."""
        ski_wait = max(0.0, self._bins[0].cost - self._paid) / self._payers[0]
        return min(ski_wait, deadline), ski_wait

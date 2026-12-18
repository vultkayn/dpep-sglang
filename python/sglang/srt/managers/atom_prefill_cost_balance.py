# Adapted from AMD ATOM's atom/model_engine/scheduler.py
# (https://github.com/ROCm/ATOM, commit d4330b2) under its MIT License:
#
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
DP prefill cost balancing of the ATOM prefill delayer port, in SGLang.

Under data-parallel attention every rank's forward meets the others at the MoE
dispatch, so a prefill step lasts as long as its costliest rank's chunk. With
the same token budget, a rank whose chunk attends a long cached context is that
straggler. ATOM's scheduler (``scheduler.py`` at ``d4330b2``: ``_chunk_cost``,
``_prefill_room``, ``_estimate_prefill_chunk_cost``, ``_balance_prefill_step``)
therefore balances the cost of the chunks, not their tokens:

* every rank with prefill work estimates the cost of the chunk it would
  prefill with its whole prefill budget, ``k * (w + start + k / 2)`` per
  request: a per-token term ``w`` plus the context each new token attends;
* the costs ride the delayer's all_reduce, one slot per DP rank
  (``ATOMPrefillDelayer(exchange_prefill_costs=True)``, ``rank_prefill_costs``),
  where the delayer's cost gate reads them too;
* on a FIRE, every rank takes the same target, ``min(costliest, mean x (1 +
  slack))`` over the ranks that reported a cost;
* admission then sizes each chunk to the largest ``k`` whose cost fits what is
  left of the target, never below a floor of ``min_tokens`` new tokens in the
  step, and stops once the step's cost reaches the target. A cheaper rank keeps
  its chunk; it does not grow.

The functions below are ATOM's. What the port changes:

* **Per pass, on the adder.** ATOM resets ``_tick_cost_limit`` and
  ``_tick_cost`` every tick; here an ``ATOMCostBalance`` is built per scheduler
  pass and attached to that pass's ``PrefillAdder``, which
  ``ATOMCostBalanceMixin`` extends.
* **The target before the first chunk is sized.** ATOM decides before it
  admits; SGLang's ``PrefillAdder`` asks the delayer once a candidate has passed
  its memory fit, after the candidate's chunk was sized. The mixin therefore
  runs the pass's first ``add_one_req`` once dry (``_DelayerSiteProbe``), learns
  whether it reaches the delayer's call site, negotiates, and only then admits
  under the target. A continuing chunk needs nothing: the scheduler negotiates
  before ``add_chunked_req``.
* **Where a waiting request starts** is looked up in the radix tree, as ATOM
  probes its block manager (``can_allocate_memoized``): the scheduler's
  estimator (``Scheduler._atom_estimate_prefill_cost``) does not take ``start =
  0`` for a request whose prefix this pass has not matched, which would make a
  long-context rank look cheap.
* **The floor** defaults to a quarter of the chunk budget
  (``--atom-prefill-delayer-balance-min-tokens``), ATOM's 4096 of its default
  16384 batched tokens: a fixed 4096 would never cut a chunk of SGLang's
  smaller budgets.
"""

from __future__ import annotations

import functools
import logging
import math
from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

from sglang.srt.managers.schedule_policy import AddReqResult

logger = logging.getLogger(__name__)

# ATOM logs its balance stats every 50 balanced steps.
_BALANCE_LOG_EVERY = 50


def chunk_cost(token_weight: int, start: int, chunk: int) -> float:
    """Estimated prefill cost of ``chunk`` new tokens after ``start`` cached
    ones: a per-token term plus the context each new token attends (ATOM's
    ``_chunk_cost``)."""
    return chunk * (token_weight + start + chunk / 2)


def prefill_room(
    token_weight: int, start: int, left: float, batched: int, min_tokens: int
) -> int:
    """New tokens a request whose chunk starts at ``start`` may still add to
    the step: the largest ``k`` with ``chunk_cost(start, k) <= left``, but never
    fewer than the floor's ``min_tokens - batched`` (ATOM's ``_prefill_room``;
    the caller caps it at the token budget)."""
    room = 0
    if left > 0:
        a = token_weight + start
        room = int(math.sqrt(a * a + 2.0 * left) - a)
    return max(room, min_tokens - batched, 0)


def balance_target(rank_costs: Sequence[float], slack: float) -> float:
    """The step's cost target from every DP rank's chunk cost: the costliest,
    lowered to ``1 + slack`` times the mean over the ranks that prefill
    (ATOM's ``_balance_prefill_step``). No rank reporting a cost means no rank
    has prefill work, and no limit."""
    costs = [c for c in rank_costs if c > 0]
    if not costs:
        return math.inf
    return min(max(costs), sum(costs) / len(costs) * (1 + slack))


class ATOMCostBalance:
    """One scheduler pass's balancing: ATOM's ``_tick_cost_limit``
    (``target``) and ``_tick_cost`` (``spent``), and the prefill tokens the
    pass admitted (``batched``, the floor's offset)."""

    __slots__ = (
        "token_weight",
        "slack",
        "min_tokens",
        "own_cost",
        "target",
        "spent",
        "batched",
    )

    def __init__(self, token_weight: int, slack: float, min_tokens: int):
        self.token_weight = token_weight
        self.slack = slack
        self.min_tokens = min_tokens
        # this rank's estimate, as it rode the reduce (0: no prefill work)
        self.own_cost = 0.0
        self.target = math.inf
        self.spent = 0.0
        self.batched = 0

    @property
    def active(self) -> bool:
        """Whether a FIRE set this pass a cost target."""
        return self.target < math.inf

    @property
    def exhausted(self) -> bool:
        """Whether the step's cost reached its target: admission stops."""
        return self.spent >= self.target

    def set_target(self, rank_costs: Sequence[float], own_cost: float) -> None:
        """After a FIRE: the target from every rank's cost (the same on every
        rank, so their batches stay in lockstep)."""
        self.own_cost = own_cost
        self.target = balance_target(rank_costs, self.slack)

    def room(self, start: int) -> Optional[int]:
        """New tokens a chunk starting at ``start`` may take; None without a
        target."""
        if not self.active:
            return None
        return prefill_room(
            self.token_weight,
            start,
            self.target - self.spent,
            self.batched,
            self.min_tokens,
        )

    def charge(self, start: int, chunk: int) -> None:
        """Spend the cost of a chunk admission scheduled."""
        self.spent += chunk_cost(self.token_weight, start, chunk)
        self.batched += chunk


class ATOMCostBalancer:
    """One scheduler's DP prefill cost balancing: its knobs, a fresh
    ``ATOMCostBalance`` per pass, and the stats ATOM logs every 50 balanced
    steps (``_balance_stats``, ``_log_prefill_balance``)."""

    def __init__(
        self,
        *,
        token_weight: int,
        slack: float,
        min_tokens: int,
        cap_tokens: int,
        log_every: int = _BALANCE_LOG_EVERY,
    ):
        self.token_weight = token_weight
        self.slack = slack
        self.min_tokens = min_tokens
        # the chunk budget, logged as ATOM logs its batch budget
        self.cap_tokens = cap_tokens
        self.log_every = log_every
        self.steps = 0
        self.tokens = 0
        self.own_cost = 0.0
        self.target = 0.0
        self.shrunk = 0

    def begin_pass(self) -> ATOMCostBalance:
        return ATOMCostBalance(self.token_weight, self.slack, self.min_tokens)

    def end_pass(self, balance: ATOMCostBalance) -> None:
        """Count a balanced step: its prefill tokens, this rank's cost against
        the target, and whether this rank was above it (it shrank)."""
        if not balance.active:
            return
        self.steps += 1
        self.tokens += balance.batched
        self.own_cost += balance.own_cost
        self.target += balance.target
        self.shrunk += balance.own_cost > balance.target
        if self.log_every > 0 and self.steps % self.log_every == 0:
            logger.info(
                "[ATOMPrefillDelayer balance] steps=%d mean_tokens=%.0f "
                "own/target cost=%.3f shrunk=%d mean_target=%.6g (cap %d tokens)",
                self.steps,
                self.tokens / self.steps,
                self.own_cost / self.target if self.target else 0.0,
                self.shrunk,
                self.target / self.steps,
                self.cap_tokens,
            )


class _DelayerSiteProbe:
    """Stands in for the pass's gate during a dry run of ``add_one_req``: it
    records that the delayer's call site was reached and answers HOLD, on which
    the site returns before committing anything."""

    __slots__ = ("reached",)

    def __init__(self):
        self.reached = False

    def negotiate_should_allow_prefill(self, local_prefillable, **_executor_kwargs):
        self.reached = True
        return False


class ATOMCostBalanceMixin:
    """``PrefillAdder`` with DP prefill cost balancing; composed with the
    scheduler's adder class by ``cost_balanced_adder_class``. The scheduler
    attaches the pass's ``atom_balance`` right after building the adder; its
    gate (``prefill_delayer_single_pass``) is then an ``ATOMPrefillGatePass``
    that sets the balance's target on a FIRE.

    Each chunk is sized under ``rem_chunk_tokens`` narrowed to the cost room
    (``_atom_narrowed``) and charged by ``_update_prefill_budget``;
    ``budget_state`` stops admission once the step's cost reaches the target,
    ATOM's ``_tick_cost < _tick_cost_limit`` loop condition."""

    atom_balance: Optional[ATOMCostBalance] = None

    def add_chunked_req(self, req):
        balance = self.atom_balance
        if balance is None:
            return super().add_chunked_req(req)
        gate = self.prefill_delayer_single_pass
        if gate is not None and gate.decision is None:
            # As the scheduler does first: a mid-chunk rank is prefillable, and
            # the target must be known before its chunk is sized.
            gate.negotiate_should_allow_prefill(local_prefillable=True)
        room = balance.room(req.prefix_len)
        with self._atom_narrowed(room):
            return super().add_chunked_req(req)

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        balance = self.atom_balance
        if balance is None:
            return super().add_one_req(req, has_chunked_req, truncation_align_size)
        if self.new_chunked_req is not None:
            # A cut under the cost room leaves chunk budget, which without a
            # balance it spends: the next prompt may join whole, not cut. The
            # scheduler tracks one unfinished prompt, and the one a second cut
            # replaced would decode with part of its prompt never prefilled.
            if req.sampling_params.ignore_eos and self.tree_cache.disable:
                return AddReqResult.OTHER  # its path takes no has_chunked_req
            has_chunked_req = True
        gate = self.prefill_delayer_single_pass
        if gate is not None and gate.decision is None:
            # The first candidate to reach the delayer: run it dry to learn
            # whether it reaches the call site (its memory fit passed), then
            # negotiate, so its chunk is sized under this pass's target.
            probe = _DelayerSiteProbe()
            # The ignore-EOS path ranks the running requests before its site.
            req_states = None if self.req_states is None else list(self.req_states)
            self.prefill_delayer_single_pass = probe
            try:
                result = super().add_one_req(
                    req, has_chunked_req, truncation_align_size
                )
            finally:
                self.prefill_delayer_single_pass = gate
                self.req_states = req_states
            if not probe.reached:
                # Refused before the site, so the dry run was the call itself.
                return result
            gate.negotiate_should_allow_prefill(local_prefillable=True)
        if balance.exhausted:
            return AddReqResult.OTHER
        room = balance.room(req.prefix_len + req.host_hit_length)
        if room is not None and room <= 0:
            return AddReqResult.OTHER
        admitted = len(self.can_run_list)
        with self._atom_narrowed(room):
            result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        if len(self.can_run_list) > admitted:
            # The verdict for the next candidate, on the restored budget.
            return self.budget_state()
        return result

    def budget_state(self):
        state = super().budget_state()
        balance = self.atom_balance
        if state == AddReqResult.CONTINUE and balance is not None and balance.exhausted:
            return AddReqResult.OTHER
        return state

    def _update_prefill_budget(self, prefix_len, extend_input_len, *args, **kwargs):
        super()._update_prefill_budget(prefix_len, extend_input_len, *args, **kwargs)
        balance = self.atom_balance
        if balance is not None:
            # A continuing chunk passes where it starts as cached_tokens.
            cached_tokens = kwargs.get("cached_tokens")
            balance.charge(
                prefix_len if cached_tokens is None else cached_tokens,
                extend_input_len,
            )

    @contextmanager
    def _atom_narrowed(self, room: Optional[int]) -> Iterator[None]:
        """Size what runs inside under ``rem_chunk_tokens`` cut to ``room``,
        then restore it less what was spent: ``_update_prefill_budget``
        charged the narrowed value."""
        limit = self.rem_chunk_tokens
        if room is None or limit is None or room >= limit:
            yield
            return
        self.rem_chunk_tokens = room
        try:
            yield
        finally:
            self.rem_chunk_tokens = limit - (room - self.rem_chunk_tokens)


@functools.lru_cache(maxsize=None)
def cost_balanced_adder_class(base: type) -> type:
    """``base`` (``PrefillAdder`` or a subclass) with DP prefill cost
    balancing, one class per base."""
    return type(
        f"ATOMCostBalanced{base.__name__}",
        (ATOMCostBalanceMixin, base),
        {"__module__": __name__},
    )

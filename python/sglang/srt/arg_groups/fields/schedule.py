"""Config fields of the ``schedule`` namespace."""

from __future__ import annotations

from typing import (
    List,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
)
from sglang.srt.arg_groups.argparse_actions import DeprecatedAction
from sglang.srt.utils.common import human_readable_int


class Schedule(msgspec.Struct):
    """Namespace ``schedule``."""

    _NS_PATH = "schedule"

    # -------------------------------------------------------------------------
    # Memory and scheduling
    # -------------------------------------------------------------------------
    mem_fraction_static: A[
        Optional[float],
        "The fraction of the memory used for static allocation (model weights and KV cache memory pool). Use a smaller value if you see out-of-memory errors.",
    ] = None
    max_running_requests: A[
        Optional[int],
        "The maximum number of running requests.",
    ] = None
    # Recorded by the cache hook from the raw input: a value resolved for the model
    # (DeepSeek-V4's default) leaves it False.
    _max_running_requests_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    max_queued_requests: A[
        Optional[int],
        "The maximum number of queued requests. This option is ignored when using disaggregation-mode.",
    ] = None
    max_total_tokens: A[
        Optional[int],
        Arg(
            help=(
                "The maximum number of tokens in the memory pool. If not "
                "specified, it will be automatically calculated based on the "
                "memory usage fraction. This option is typically used for "
                "development and debugging purposes."
                + f"\n\n{human_readable_int.__doc__}"
            ),
            type_parser=human_readable_int,
        ),
    ] = None
    chunked_prefill_size: A[
        Optional[int],
        "The maximum number of tokens in a chunk for the chunked prefill. Setting this to -1 means disabling chunked prefill.",
    ] = None
    prefill_decode_interval: A[
        Optional[int],
        Arg(
            help="The number of decode rounds to run after a prefill batch before scheduling the next prefill. By default, this is disabled except for profiled Qwen3-VL serving configurations on Hopper. Without data-parallel attention, the interval is skipped while no request is decoding. In data-parallel attention mode, the interval is synchronized across all DP ranks. Set to 0 to disable.",
            resolvable=True,
        ),
    ] = None
    prefill_decode_interval_min_bs: A[
        int,
        "Apply --prefill-decode-interval only while the running batch holds at least this many requests. Below it, prefill is admitted every round so the batch fills quickly. In data-parallel attention mode, each rank compares its own running batch. Set to 0 to apply the interval at any batch size.",
    ] = 0
    enable_dynamic_chunking: A[
        bool,
        "Enable dynamic chunk size adjustment for pipeline parallelism. When enabled, chunk sizes are dynamically calculated based on fitted function to maintain consistent execution time across chunks.",
    ] = False
    max_prefill_tokens: A[
        int,
        Arg(
            help=(
                "The maximum number of tokens in a prefill batch. Automatically "
                "raised to at least the resolved chunked prefill size."
                + f"\n\n{human_readable_int.__doc__}"
            ),
            type_parser=human_readable_int,
            resolvable=True,
        ),
    ] = 16384
    prefill_max_requests: A[
        Optional[int],
        "The maximum number of requests in a prefill batch. If not specified, there is no limit.",
    ] = None
    schedule_policy: A[
        str,
        Arg(
            help="The scheduling policy of the requests.",
            choices=[
                "lpm",
                "random",
                "fcfs",
                "dfs-weight",
                "lof",
                "priority",
                "routing-key",
                "hrrn",
                "shortest-prefill-first",
                "uniboost",
            ],
        ),
    ] = "fcfs"
    shortest_prefill_aging_factor: A[
        float,
        "With --schedule-policy shortest-prefill-first, each prefill token processed while a request waits lowers its rank by this many tokens, bounding its wait to about its uncached length divided by the factor, in processed tokens. 0 disables aging.",
    ] = 0.0
    uniboost_gamma: A[
        float,
        "Boost decay rate gamma (1/s) for --schedule-policy uniboost. Larger values behave more like fcfs, smaller values more like shortest-job-first. With --enable-uniboost-gamma-ada this is the starting value. Must be > 0.",
    ] = 10.0
    enable_uniboost_gamma_ada: A[
        bool,
        "Adapt --uniboost-gamma online to the observed latency tail (gamma-Ada): a heavy tail lowers gamma, a flat tail raises it.",
    ] = False
    shortest_prefill_boundary_halving_chunks: A[
        float,
        "With --schedule-policy shortest-prefill-first, scale the order and the prefill batches with the backlog B: the uncached waiting tokens plus the continuing chunk's remainder. Requests with at least boundary = chunk * 2 ** (-max(0, B - decay_start) / (halving_chunks * chunk)) uncached tokens go in arrival order after the shorter ones and never join a continuing chunk, so they are not passed indefinitely; the --shortest-prefill-budget-* token budget caps each prefill batch. In units of the chunked prefill size per DP attention rank, so the policy keeps its shape when the chunk size changes. Requires chunked prefill. 0 disables.",
    ] = 0.0
    shortest_prefill_boundary_decay_start_chunks: A[
        Optional[float],
        "With --shortest-prefill-boundary-halving-chunks, the backlog, in chunks, up to which the class boundary stays at the chunked prefill size; beyond it the boundary halves every halving_chunks. 0 halves from an empty queue. Unset: 2 * halving_chunks.",
    ] = None
    shortest_prefill_budget_min_ratio: A[
        Optional[float],
        "With --shortest-prefill-boundary-halving-chunks, cap each prefill batch at budget = min_ratio * chunk * 2 ** (B / (doubling_chunks * chunk)) prefill tokens, rounded down to the page and the chunk alignment; no cap once the budget reaches the chunked prefill size. Small batches on a short queue lower time to first token. A fraction of the chunked prefill size per DP attention rank, at most 1. 0 disables the budget. Unset: 1/8.",
    ] = None
    shortest_prefill_budget_doubling_chunks: A[
        Optional[float],
        "With the --shortest-prefill-budget-min-ratio budget, the backlog, in chunks, over which the budget doubles. Unset: halving_chunks.",
    ] = None
    enable_priority_scheduling: A[
        bool,
        "Enable priority scheduling. Requests with higher priority integer values will be scheduled first by default.",
    ] = False
    disable_priority_preemption: A[
        bool,
        "Disable priority scheduling preemption.",
    ] = False
    default_priority_value: A[
        Optional[int], "Default priority for requests without explicit priority."
    ] = None
    abort_on_priority_when_disabled: A[
        bool,
        "If set, abort requests that specify a priority when priority scheduling is disabled.",
    ] = False
    schedule_low_priority_values_first: A[
        bool,
        "If specified with --enable-priority-scheduling, the scheduler will schedule requests with lower priority integer values first.",
    ] = False
    priority_scheduling_preemption_threshold: A[
        int,
        "Minimum difference in priorities for an incoming request to have to preempt running request(s).",
    ] = 10
    retraction_policy: A[
        str,
        Arg(
            help=(
                "The decode retraction policy to use when the KV cache is full. "
                "'length' preserves the existing behavior and retracts short-output, "
                "long-input requests first. 'priority' retracts lower-priority "
                "requests first, using the same priority direction as priority "
                "scheduling."
            ),
            choices=["length", "priority"],
        ),
    ] = "length"
    schedule_conservativeness: A[
        float,
        "How conservative the schedule policy is. A larger value means more conservative scheduling. Use a larger value if you see requests being retracted frequently.",
    ] = 1.0
    page_size: A[
        Optional[int], Arg(help="The number of tokens in a page.", resolvable=True)
    ] = None
    c128_page_size: A[
        int,
        "The physical page size of the NPU DSV4 C128 KV cache. Must be a positive multiple of 16.",
    ] = 16
    swa_full_tokens_ratio: A[
        Optional[float],
        Arg(
            help=(
                "The ratio of SWA layer KV tokens / full layer KV tokens, regardless "
                "of the number of swa:full layers. It should be between 0 and 1. "
                "E.g. 0.5 means if each swa layer has 50 tokens, then each full "
                "layer has 100 tokens."
            ),
            resolvable=True,
            fallback=0.8,
        ),
    ] = None
    # Recorded by the cache hook; the effective field answers the fallback when unset.
    _swa_full_tokens_ratio_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    swa_prefix_tails: A[
        Optional[int],
        Arg(
            help=(
                "When the SWA KV pool is sized from the request cap (DeepSeek-V4 "
                "family), how many radix-cached prefix tails it keeps room for. "
                "Each tail is one sliding window plus one page. Default: 4 x "
                "max_running_requests per attention-DP rank, multiplied by "
                "num_layers // draft_layers under encoder SWA bounded replay with "
                "DSpark (only draft layers are paged there); 0 when the radix "
                "cache is disabled."
            ),
        ),
    ] = None
    disable_hybrid_swa_memory: A[
        bool, Arg(help="Disable the hybrid SWA memory pool.", resolvable=True)
    ] = False
    prefill_only_disable_kv_cache: A[
        bool,
        "Skip the physical KV cache allocation for embedding-mode prefill-only workloads. Currently only valid with --is-embedding, --chunked-prefill-size=-1, --disable-radix-cache, an FA prefill backend, and non-FP4 KV cache so the fa_skip_kv_cache path is active (no layer reads or writes the cache). Other prefill-only workloads such as scoring/MIS may benefit from this later once their attention paths stop using paged KV. Scheduler admission accounting is unchanged; per-layer K/V tensors are sized to (page_size, head_num, head_dim) placeholders so GPU memory is not wasted.",
    ] = False
    disable_chunked_prefix_cache: A[
        bool,
        "Disable chunked prefix cache feature for deepseek, which should save overhead for short sequences.",
    ] = False
    disable_overlap_schedule: A[
        bool,
        Arg(
            help="Disable the overlap scheduler, which overlaps the CPU scheduler with GPU model worker.",
            resolvable=True,
        ),
    ] = False
    num_continuous_decode_steps: A[
        Optional[int],
        Arg(
            help="Deprecated. Has no effect.",
            action=DeprecatedAction,
            action_kwargs={"nargs": None, "type": int},
            resolvable=True,
        ),
    ] = None
    scheduler_recv_interval: A[
        int,
        "The interval to poll requests in scheduler. Can be set to >1 to reduce the overhead of this.",
    ] = 1
    enable_mixed_chunk: A[
        bool,
        "Enabling mixing prefill and decode in a batch when using chunked prefill.",
    ] = False

    # -------------------------------------------------------------------------
    # Mamba cache and linear attn
    # -------------------------------------------------------------------------
    max_mamba_cache_size: A[
        Optional[int],
        "The maximum size of the mamba cache.",
    ] = None
    mamba_full_memory_ratio: A[
        Optional[float],
        Arg(
            help="The ratio of mamba state memory to full kv cache memory.",
            resolvable=True,
            fallback=0.9,
        ),
    ] = None

    # -------------------------------------------------------------------------
    # Prefill delayer
    # -------------------------------------------------------------------------
    enable_prefill_delayer: A[
        bool, "Enable prefill delayer for DP attention to reduce idle time."
    ] = False
    prefill_delayer_max_delay_passes: A[
        int,
        "Maximum forward passes to delay prefill.",
    ] = 30
    prefill_delayer_token_usage_low_watermark: A[
        Optional[float], "Token usage low watermark for prefill delayer."
    ] = None
    prefill_delayer_forward_passes_buckets: A[
        Optional[List[float]],
        "Custom buckets for prefill delayer forward passes histogram. 0 and max_delay_passes-1 will be auto-added.",
    ] = None
    prefill_delayer_wait_seconds_buckets: A[
        Optional[List[float]],
        "Custom buckets for prefill delayer wait seconds histogram. 0 will be auto-added.",
    ] = None
    prefill_delayer_queue_min_ratio: A[
        Optional[float],
        (
            "Opt-in to the adaptive queue-based delay trigger (independent of the "
            "slot-based one). Delays prefill until the waiting queue reaches "
            "min(running_req * ratio, prefill_max_requests), falling back to the "
            "observed max_prefill_bs when no request limit is set. Unset (default) "
            "keeps the original slot-only behavior. Typical: 0.1 ~ 0.5."
        ),
    ] = None
    prefill_delayer_max_delay_ms: A[
        Optional[float],
        (
            "Wall-clock cap (ms) on a single queue-trigger delay; once exceeded, "
            "prefill is force-released to bound worst-case TTFT. Only consulted "
            "when --prefill-delayer-queue-min-ratio is set. Typical: 1000 ~ "
            "5000; defaults to 5000 if unset."
        ),
    ] = None

    # -------------------------------------------------------------------------
    # ATOM prefill delayer (a port of AMD ATOM's prefill coalescer)
    # -------------------------------------------------------------------------
    enable_atom_prefill_delayer: A[
        bool,
        (
            "Enable the port of AMD ATOM's prefill delayer, an alternative to "
            "--enable-prefill-delayer. It holds prefill admission until the "
            "accumulated prefill fills a worthwhile forward, aligns prefill "
            "across data-parallel attention ranks, and optionally protects decode "
            "passes after a prefill. It runs with data-parallel attention, or "
            "without it when --atom-prefill-delayer-decode-interval is positive; "
            "otherwise the flag has no effect. Not supported with pipeline "
            "parallelism, diffusion LLMs or --enable-prefill-delayer."
        ),
    ] = False
    atom_prefill_delayer_target_fill: A[
        float,
        (
            "ATOM prefill delayer: release prefill once the pending prefill "
            "tokens reach this fraction of what the prefillable ranks can admit "
            "in one step. In (0, 1]."
        ),
    ] = 0.9
    atom_prefill_delayer_ttft_max_ticks: A[
        int,
        "ATOM prefill delayer: release a held prefill after this many scheduler passes.",
    ] = 200
    atom_prefill_delayer_partial_max_ticks: A[
        int,
        (
            "ATOM prefill delayer: release a held chunked prefill, which holds "
            "KV, after this many scheduler passes."
        ),
    ] = 100
    atom_prefill_delayer_stall_ticks: A[
        int,
        (
            "ATOM prefill delayer: release an underfilled or unaligned prefill "
            "after this many passes in which no rank's prefill work changed."
        ),
    ] = 10
    atom_prefill_delayer_kv_high_watermark: A[
        float,
        "ATOM prefill delayer: release when a prefillable rank's KV usage reaches this fraction.",
    ] = 0.9
    atom_prefill_delayer_token_usage_low_watermark: A[
        Optional[float],
        "ATOM prefill delayer: release when a prefillable rank's KV usage is below this fraction. Unset disables it.",
    ] = None
    atom_prefill_delayer_max_queue_ms: A[
        Optional[float],
        (
            "ATOM prefill delayer: release once the oldest waiting request "
            "arrived this many ms ago. Unset disables it. Not a hard TTFT limit."
        ),
    ] = None
    atom_prefill_delayer_decode_interval: A[
        int,
        (
            "ATOM prefill delayer: decode passes to protect after a prefill-only "
            "forward, synchronized across data-parallel attention ranks. Replaces "
            "--prefill-decode-interval, which is set to 0 while the ATOM prefill "
            "delayer runs. 0 disables it."
        ),
    ] = 0
    atom_prefill_delayer_disable_cost_balance: A[
        bool,
        (
            "ATOM prefill delayer: disable DP prefill cost balancing. With "
            "data-parallel attention over more than one rank and chunked prefill, "
            "the ranks exchange the estimated cost of their next prefill chunk, "
            "and a rank above the common target cuts its chunk, since the step "
            "lasts as long as its costliest rank."
        ),
    ] = False
    atom_prefill_delayer_balance_token_weight: A[
        int,
        (
            "ATOM prefill delayer, DP prefill cost balancing and cost gate: the "
            "per-token weight w of a chunk's cost, k * (w + start + k / 2) for k new "
            "tokens after start cached ones; the context a new token attends costs 1 "
            "per token. "
            "The default is ATOM's; measure it for the model and hardware (the "
            "ratio of a chunk's per-token cost to its per-token-per-context cost)."
        ),
    ] = 360000
    atom_prefill_delayer_balance_slack: A[
        float,
        (
            "ATOM prefill delayer, DP prefill cost balancing: the step's cost "
            "target is the costliest rank's chunk, lowered to (1 + slack) times "
            "the mean over the ranks that prefill."
        ),
    ] = 0.1
    atom_prefill_delayer_balance_min_tokens: A[
        Optional[int],
        (
            "ATOM prefill delayer, DP prefill cost balancing: never cut a step's "
            "prefill below this many new tokens. Unset: a quarter of the chunk "
            "budget, ATOM's ratio (4096 of its default 16384)."
        ),
    ] = None
    atom_prefill_delayer_cost_gate: A[
        str,
        Arg(
            help=(
                "ATOM prefill delayer: the cost gate. While a rank without prefill "
                "work cannot get any within the hold's limit, it releases a prefill "
                "held for alignment once waiting longer costs the waiting requests "
                "more than the decode stall an aligned prefill would save, from "
                "measured step times. 'auto' is ATOM's rule: on with DP prefill cost "
                "balancing. 'on' also runs it without balancing: the ranks then "
                "exchange their chunk costs for the gate alone and cut no chunk. "
                "'off' disables it. It needs data-parallel attention over more than "
                "one rank and chunked prefill."
            ),
            choices=["auto", "on", "off"],
        ),
    ] = "auto"

    # -------------------------------------------------------------------------
    # sarathi-tcp-slo (managers/tcp_slo_planner.py)
    # -------------------------------------------------------------------------
    tcp_slo_cost_model: A[
        Optional[str],
        (
            "Plan prefill chunks with the sarathi-tcp-slo policy, from the pass "
            "cost constants in this JSON file (exported by thunderagent-replay). "
            "Decodes run in every pass. The data-parallel attention ranks pack "
            "their prefill chunks together into passes of equal cost, and delay "
            "such a pass until the total wait of its requests equals the total "
            "stall it adds to the decodes, or until the TTFT objective requires "
            "it. Needs --enable-mixed-chunk."
        ),
    ] = None
    tcp_slo_ttft_ms: A[
        Optional[float],
        (
            "sarathi-tcp-slo: the TTFT objective in ms, from a request's arrival "
            "at the scheduler. Unset: prefills have no deadline."
        ),
    ] = None
    tcp_slo_tbt_ms: A[
        Optional[float],
        (
            "sarathi-tcp-slo: cut a prefill chunk that would take its rank longer "
            "than this, in ms, decodes included and MoE excluded. Unset: no such "
            "cap."
        ),
    ] = None
    tcp_slo_tbt_ratio: A[
        float,
        (
            "sarathi-tcp-slo: the same cap, as a multiple of the mean duration of "
            "the last 50 passes without prefill. At least 2, or 0 for no such cap."
        ),
    ] = 10.0
    tcp_slo_late_tolerance: A[
        float,
        (
            "sarathi-tcp-slo: a prefill predicted to miss the TTFT objective by "
            "more than this fraction of it has no deadline any more: it would end "
            "every delay and starve the decodes."
        ),
    ] = 0.2
    tcp_slo_min_chunk: A[
        int,
        "sarathi-tcp-slo: the fewest tokens of a chunk that does not end its prefill.",
    ] = 128
    tcp_slo_max_planned: A[
        int,
        (
            "sarathi-tcp-slo: the most prefills planned per rank, the first in its "
            "queue."
        ),
    ] = 16

    # -------------------------------------------------------------------------
    # Min free slots delay (prefill refill batching)
    # -------------------------------------------------------------------------
    min_free_slots_delay: A[
        Optional[int],
        (
            "Hold new prefills until at least N running-request slots have freed "
            "up, so they are admitted in one batch instead of one at a time. "
            "Useful when each admission is disproportionately expensive, e.g. "
            "speculative decoding with a separate draft prefill pass. An "
            "explicit value always wins, capped by max-running-requests "
            "(1 disables). When unset, DFlash workloads auto-enable the "
            "formula; other workloads stay disabled. Not supported with "
            "pipeline parallelism."
        ),
    ] = None

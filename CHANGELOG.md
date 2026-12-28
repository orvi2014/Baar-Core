# Changelog

All notable changes to baar-core are documented here.

## [0.15.1] — 2026-12-28

### Documentation
- README: replaced the cost example whose numbers did not add up with a worked one, reported the
  full benchmark range (38.6%–87.1% simulated, 91–94% in a 10-task live run) instead of 84–94%,
  led with the budget cap and described routing as optional, and explained that noburn is a
  separate hosted service. No code changes.

## [0.15.0] — 2026-11-29

### Added
- **`BudgetLimit`**: tenant, team or user caps that many runs share, on top of each run's
  budget: `BAARRouter(budget=0.50, limits=[BudgetLimit("user:alice", 10.0, window=BudgetWindow.DAILY)])`.
  A call must fit the run and every limit, and its cost is charged to all of them. Limits live in
  the router's store under their own name (any backend; in memory they are shared across the
  routers of a process) or in their own `store=`. Each limit can have its own window.
- `BudgetExhausted.scope` and `BudgetExceeded.scope` name the limit that ran out (`None` for the
  run's own budget), and the message says so.
- `BAARRouter.reserved` and `BAARRouter.budget_summary()` (spend, held money, remaining, and one
  entry per limit). `BudgetTracker.binding_scope` and `limits_summary()`.
- `for_namespace(name)` on the memory, JSON-file and SQLite stores.

### Changed
- With limits, `remaining` is the least left across the run and its limits, and `utilization` the
  highest share used, so budget pressure, downgrades, wind-down and alerts follow the tightest.
- `MemoryBudgetStore` reservations are leases too (`reserved` reports them).
- A fallback model that costs more now holds its extra cost as a separate lease.

### Fixed
- The 0.14.0 README pointed to `router.summary()["reserved"]`, which does not exist; use
  `router.reserved` or `router.budget_summary()`.

## [0.14.0] — 2026-11-13

### Added
- **`RedisBudgetStore` and `PostgresBudgetStore`**: one budget shared by workers on many
  machines (`pip install "baar-core[redis]"` / `"baar-core[postgres]"`). Check-and-reserve is
  atomic on the server (a Lua script in Redis; a `SELECT ... FOR UPDATE` row lock in PostgreSQL).
  Both work with `window=BudgetWindow.*`.
- **Reservations are leases.** A call's reservation now expires `lease_ttl` seconds after it was
  taken or last renewed (default `3 × call_timeout + 60`, or 15 minutes), so a worker that dies
  mid-call no longer holds the budget forever. Expiry uses the server's clock. Streaming calls
  renew the lease while chunks arrive; a fallback model that costs more extends it.
  `SQLiteBudgetStore` uses leases too. New `BAARRouter(lease_ttl=...)`.
- `BudgetTracker.check_and_reserve()` returns a `Reservation`; new `extend_reservation`,
  `renew_reservation`, `settle_reservation` and the `reserved` property. `summary()` has a
  `reserved` field.
- `BudgetStore` has lease methods (`reserve_lease`, `extend_lease`, `renew_lease`,
  `release_lease`, `get_reserved`) with defaults built on the old methods, so custom stores keep
  working unchanged (their reservations simply do not expire). A store with a
  `for_namespace(name)` method works with budget windows.

### Changed
- `set_spent()` and `reset()` on the SQLite, Redis and PostgreSQL stores also drop the
  namespace's leases.
- The LangChain callback handler keeps its preflight reservation as spend through
  `settle_reservation` when the provider reports no usage (before, the amount simply stayed
  added to the spend).

## [0.13.0] — 2026-11-13

### Added
- **Run logs** (`baar.runlog`). `BAARRouter(run_log_path="runs.jsonl")` writes one line per call
  (pre-call prompt estimate, billed tokens and cost, per-token prices, worst-case output,
  `record_event` counters) and `router.finish_run(finished=..., resolved=...)` or
  `with router.recording_run() as run:` writes the run's outcome. Runs ended by the budget or by
  an early-stop policy are marked and left out of calibration. `load_runs(path)` reads them back.
- **`baar-calibrate`** command and `baar.certify`: `certify_calibrated(runs, budget, eps)` and
  `certify_early_stop(runs, budget, eps, harm=...)` split the logged runs, replay them exactly and
  return a `Certificate` (`save`/`load`, `router_kwargs()` for `BAARRouter`). Too few runs raise
  `NotEnoughRuns` with the number still needed. The certificate reports when the worst-case
  fallback itself overspent on calibration runs (prompt estimates below the billed prompt).
- **`GuaranteeMonitor`** (`baar.monitor`): an anytime-valid sequential test of "at most ε of runs
  overspend" on live runs; `BAARRouter(guarantee_monitor=...)` updates it in `finish_run`, and it
  warns (`GuaranteeAlarm`) or calls `on_alarm` when the guarantee no longer holds.

### Notes
- The certification replay counts a run as overspending whenever its admitted calls cost more
  than the budget, including runs where a later call was then refused. The research scripts
  behind the preprint (`research/sim/real_v2.py`, `sim_thm1.py`) counted only runs that were
  never refused, which slightly undercounts overspending.

## [0.12.1] — 2026-11-06

### Changed
- `calibrate_early_stop` tests thresholds down to 0.1 (was 0.5). At loose budgets
  the certified threshold often reached 0.5, so the grid, not the guarantee, limited
  how much could be saved.

### Fixed
- Docs: the early-stopping guarantee bounds the share of *all* runs that are stopped
  although they would have finished (or solved); README and docstrings said "of the
  runs that would have finished", which overstates it.

## [0.12.0] — 2026-11-06

### Added
- **Certified early stopping** (`baar.early_stop`). An `EarlyStopPolicy` scores, at fixed
  checkpoints of a run (0, 5, 10, … calls), how likely the run is to cost more than its
  budget, and stops it before the next call once the score reaches a threshold. The
  threshold is certified with fixed-sequence Learn-then-Test on logged runs, so that
  P(stopping a run that would have finished, or resolved its task, within budget) ≤ ε
  with confidence 1 − δ. `fit_early_stop(runs, budget, counter_keys=...)` fits one
  logistic model per checkpoint (pure Python); `calibrate_early_stop(policy, runs, eps,
  delta, harm="finish"|"resolve")` certifies the threshold (never-stop when nothing can
  be certified). `BAARRouter(early_stop=policy)` checks the policy before every call and
  raises `RunStopped` (a `BudgetExhausted`) with zero network calls;
  `router.record_event(name)` feeds behaviour counts such as tool errors to the policy.
  Off by default.

## [0.11.0] — 2026-11-06

### Added
- **`"calibrated"` output mode** — reserves the empirical (1 − β) quantile of logged
  output lengths instead of the mean or the worst case: `"preflight"` with a run-level
  calibrated reservation. Never cuts responses off. Configure with `output_quantiles=QuantileTable(...)` and
  `calibration_beta=` (a float or a `CalibrationResult`); without a usable quantile, or
  when calibration certified nothing (`beta=None`), it behaves exactly like `"preflight"`.
- `baar.calibration` — `QuantileTable` (build from logged calls, JSON save/load),
  `ltt_select(betas, run_fn, n, eps, delta)` (fixed-sequence Learn-then-Test: picks β so
  that P(run failure rate ≤ ε) ≥ 1 − δ from i.i.d. runs), `calibrate_from_failures`, and
  `CalibrationResult`. Exact binomial p-values, no new dependencies.
- `BAARRouter.chat` / `achat` accept `tools=` and `tool_choice=`, and new
  `complete()` / `acomplete()` return the provider's full response (tool calls,
  finish reason) under the same budget guardrails. Streaming methods do not take tools yet.

### Fixed
- **Pre-flight prompt counts ignored tool schemas.** Providers bill tool/function
  definitions as prompt tokens, but `token_counter` had no way to include them, and the
  LangChain `BaarCallbackHandler` flattened messages to plain text and never saw tools
  bound with `bind_tools()`. Measured on 5,487 real OpenAI calls with one small tool,
  the estimate was short in 94% of calls (37 tokens on the first step). `token_counter`
  now takes `tools=`, and the callback counts the full message list (per-message
  overhead, assistant tool calls, tool-call ids) plus bound tool schemas from
  `invocation_params`. With tools included the estimate matched OpenAI's billed prompt
  tokens to within one token. The heuristic fallback no longer crashes on messages with
  `content=None`.
- **Tool calling did not work through the OpenAI-compatible proxy** (Vercel and
  Hermes integrations). The proxy dropped `tools`/`tool_choice` from requests, rejected
  assistant messages with `content: null` (every tool-call turn) and multi-part content
  with a 422, and could only return plain text. It now forwards tools (legacy
  `functions`/`function_call` are mapped onto them), keeps `tool_calls`,
  `tool_call_id` and unknown message fields, counts tool schemas in the pre-flight
  estimate, and returns `tool_calls` with the real `finish_reason`. Streaming requests
  with tools run the call under the same guardrails and replay it as standard OpenAI
  chunks. Verified live against OpenAI: tool call, tool result, final answer.

## [0.10.0] — 2026-10-31

### Added
- **Loop-detection parity check** — `tests/fixtures/loop_parity.json` holds shared scenarios
  (which steps warn, whether the next call is refused and as which pattern) that baar-core
  and noburn's SDK must agree on. `scripts/check_loop_parity.py --other <loop.py>` compares
  the two (noburn SDK 0.6.1: all 15 match; 0.5.0: 11 mismatches); `tests/test_loop_parity.py`
  checks baar-core's half in CI.
- A warning, once per model, when `preflight`, `truncate` or `continue` runs on a model with no
  LiteLLM pricing: its calls are reserved at a placeholder cost, so the budget can't be
  enforced for it.
- **Prompt-cache accounting** — `StepResult.cached_prompt_tokens` (read from OpenAI's
  `prompt_tokens_details.cached_tokens` or Anthropic's `cache_read_input_tokens`);
  `RoutingLog.summary()` adds `cached_prompt_tokens` and `cache_hit_rate_pct`, shown in
  `print_report()`. `BudgetTracker.record_manual(..., cached_tokens=)` prices cached prompt
  tokens at the cache-read rate. Reservations still use the uncached price.
- **Cache benchmark** (`benchmarks/cache_eval.py`) — multi-turn, long-context conversations
  with real gpt-5 / gpt-5-mini pricing and OpenAI-style prefix caching: routing costs 31%
  less than always using gpt-5 even after cache losses. A "sticky" routing rule (stay on the
  cached big model when that turn is cheaper) was evaluated and not shipped: it cost more
  overall.
- **Budget awareness** — `router.budget_status()` returns a `BudgetStatus` (spent,
  remaining, utilization, calls made, average call cost, calls left at the current rate,
  winding down). `budget_awareness=True` (or a formatter) adds a status line to the end of
  each call's last user message, leaving a cached prompt prefix intact. `BaarChatModel`,
  `BaarCrewLLM` and `BaarMiddleware` expose `.budget_status`.
- **`WindDown(at=0.9, reserve=0.05)`** — once the budget is nearly used, the next call is the
  final one and carries a wrap-up instruction; later calls raise `BudgetExhausted` locally
  with its answer in the new `BudgetExhausted.partial_result`, until the budget is reset or
  a new window starts.
- **Policy action `then="wrap_up"`** — make a call the final one from a rule.
- `RoutingLog.call_count` — model calls made, including steps evicted by `max_steps`.
- **`on_output_overrun="continue"`** — the answer is generated in segments of
  `segment_tokens` (default 2000). Each segment reserves only its own cost (unlike
  `"truncate"`, which can reserve the whole remaining budget), and a segment that stops at
  its limit is continued with the text so far. The answer ends when the model finishes,
  `max_output_tokens` (the total) is reached, `max_segments` (default 8) is hit, or the
  budget can't pay for another useful segment — then the text so far is returned and the
  last step is flagged `truncated_by_budget`. A value-gate rejection or policy block on a
  later segment also returns the text so far. Works on all four entry points; each segment
  is its own step in the log.
- **OverThink benchmark** (`benchmarks/overthink_eval.py`) — a deterministic agent run under
  inflated hidden reasoning (OverThink, arXiv 2502.02542) against a simulated reasoning
  model, comparing post-hoc alerts and each output mode on overshoot, cut-off answers,
  tasks done and budget used. Seeds 1–30: alerts and `estimate` overshoot; `preflight`,
  `preflight` + `thinking_budget` and `truncate` never do; `preflight` never cuts an answer.
- **`overrun_risk`** (default 0) — in `"preflight"`, reserve the split-conformal
  (1 − risk) quantile of the output lengths each model actually produced, instead of its
  full max output. `max_tokens` is unchanged, so responses are never cut off; at most about
  `overrun_risk` of calls can run past the reservation. Until a model has 20 completed
  calls (`OutputLengths(min_samples=20)`), the worst case is reserved. Lengths are learned
  per model from completed calls (streams stopped early don't count) in a 500-call window;
  `BAARRouter(output_lengths=OutputLengths())` shares them between routers, and
  `router.output_lengths` exposes them.
- **`thinking_budget`** (router and per call, default off, minimum 1024) — caps a reasoning
  model's hidden thinking without cutting the visible answer. On token-budget providers
  (Claude, Gemini, DeepSeek) Baar sends `thinking={"type": "enabled", "budget_tokens": N}`
  and `max_tokens` = answer limit + N, so `max_output_tokens` is the answer's own limit and
  `preflight` reserves answer + thinking instead of the model's full max output. On
  effort-level providers (OpenAI o-series, GPT-5) it maps to `reasoning_effort`
  (advisory; the reservation is unchanged). Other models ignore it.

### Fixed
- **Losing the budget to a concurrent call raised a raw `BudgetExceeded`.** When another call
  reserved the remaining budget between a call's checks and its reservation, that call now
  raises `BudgetExhausted` like every other kill-switch refusal (no network call is made; the
  original `BudgetExceeded` is chained as the cause).
- **Streams ignored the prompt-cache discount.** `stream_chat` / `astream_chat` recorded
  every prompt token at the full input price; cached tokens are now recorded at the
  cache-read rate (non-streamed calls already were, via LiteLLM's `completion_cost`).

## [0.9.0] — 2026-10-31

### Added
- **Output-overrun modes** (`on_output_overrun`) — control how the *output* side of a
  call is bounded. Settable on the router and per call (`chat`, `achat`, `stream_chat`,
  `astream_chat`):
  - `"estimate"` (default) — previous behaviour. Reserves the expected output; never
    cuts responses off.
  - `"preflight"` — reserves the worst-case output (`max_output_tokens`, else the model's
    real max output, capped by the room left in the context window). Responses are
    never cut off and the budget is never overshot; calls that can't cover the worst
    case downgrade to the small model or are blocked locally.
  - `"truncate"` — opt-in. Derives `max_tokens` from the remaining budget. The big model
    is used only if its full response fits; otherwise Baar downgrades first and only the
    small model's response can be cut off.
- `max_output_tokens` (router and per call) — your own output limit, forwarded to the
  provider as `max_tokens`. `min_useful_tokens` (default 64) — `"truncate"` blocks
  locally when fewer tokens are affordable.
- `OutputLimitUnavailable` (subclass of `ValueError`) — raised before any network call
  when `"preflight"` has no known output limit for the small model, or the prompt fills
  the context window. The big model downgrades instead of raising.
- `StepResult.truncated_by_budget` — `True` only when Baar's budget-derived limit cut a
  response off (never for your own `max_output_tokens`). Counted in
  `RoutingLog.summary()["truncated_by_budget_steps"]`.
- `max_call_share` (default 1.0) — in `"truncate"` mode, the largest share of the
  remaining budget one call may reserve, so concurrent calls near the cap aren't all
  blocked by the first one.
- Vercel proxy, LangChain `BaarChatModel` and CrewAI `BaarCrewLLM` forward the request's
  or LLM's own `max_tokens` as `max_output_tokens`. The Vercel proxy also accepts
  `max_completion_tokens` (used by newer OpenAI SDKs; it wins over `max_tokens`) and
  returns `400 invalid_request_error` for a non-positive limit instead of a 500.
- `prompt_margin` (default 0.2) — `"preflight"` and `"truncate"` price the prompt at the
  estimate plus 20%, since Baar's token count is approximate for Claude, Gemini, images
  and tool schemas. The guarantee is "never overshoots, apart from a prompt undercount
  larger than the margin". `prompt_margin=0` turns it off. The context-window room
  still uses the raw estimate.
- `StepResult.finish_reason` — the provider's finish reason (`"stop"`, `"length"`, …).
  The Vercel proxy now returns it, so clients see `"length"` when a reply was cut off
  instead of always `"stop"`, and maps `OutputLimitUnavailable` to `400
  invalid_request_error` (an error chunk when streaming).
- `loop_nudge(event)` — the note text, for frameworks that add it to the prompt themselves.
- `LoopDetector.peek(tool, args)` — the stop `before()` would raise, without raising or
  reporting it.
- Tool-call arguments given as a JSON string compare equal to the same arguments as a dict.

### Fixed
- **Streaming under-recorded spend.** `stream_chat` / `astream_chat` counted only the
  visible text, so hidden reasoning tokens (o-series, GPT-5, Claude and Gemini thinking)
  were never recorded. Streams now request provider usage via
  `stream_options={"include_usage": True}` where LiteLLM supports it, and also read the
  totals LiteLLM attaches to the final chunk (Anthropic). If a stream reports no usage —
  including LiteLLM's placeholder `(0, 0)` when the provider sent none — Baar falls back
  to counting visible text and warns once per model.
- **Stopping a stream early.** When the caller stops reading, Baar now closes the
  provider stream so the request ends, and in `"preflight"` / `"truncate"` records the
  reserved output (the provider may have generated more than was read) instead of only
  the visible text.
- **`max_output_tokens` above the model's real max** was sent as-is and rejected by the
  provider. It is now capped at the model's max output when LiteLLM knows it.
- **`"truncate"` ignored tiered pricing.** The output price was read at prompt length 0,
  so models whose rates rise with prompt length (e.g. Gemini 2.5 Pro above 200k tokens)
  were planned at the cheaper rate and the call was then rejected. The price now uses
  the real prompt length.
- **The value gate's downshift check ignored the output mode.** Value is still compared
  with the *expected* cost (a worst-case reservation shouldn't make a cheap task look
  unprofitable), but the affordability check after a downshift now uses the mode's
  planned output.
- **Failover could overshoot the budget.** The reservation covered only the primary
  model; a pricier fallback ran unreserved. Each fallback is now covered at its own
  price — the reservation is topped up, or the fallback is skipped if that can't be
  afforded.
- **`baar_guard` negative `cost_per_call` bug** — `_deduct` used a Python truthiness
  check (`if cost_per_call:`) that evaluates to `True` for negative values. A negative
  `cost_per_call` called `add_spent` with a negative amount, driving the store's `spent`
  counter down and letting `remaining` exceed `total_budget`, silently breaking budget
  integrity. Fixed by requiring `cost_per_call is not None and cost_per_call > 0`.
  First released as 0.7.2 but never merged to `main`; this brings it to the 0.8.x line.
  Two regression tests added.

### Changed
- A pricier fallback that the budget can't cover is now skipped instead of called.
- Fallback models without LiteLLM pricing now emit the same "no pricing data" warning as
  primary models, since their cost is now estimated.
- **Loop detection stops earlier and tells the model first** (ported from noburn SDK 0.6.1
  so the two match again):
  - `LoopDetector(max_repeats=...)` default **4 → 2**: the 3rd identical call (same
    arguments, same result) is refused. Error and ping-pong defaults are unchanged.
  - The `on_loop` warning now fires on the step after which the next identical one is
    refused — the first repeat by default — instead of one occurrence before that.
  - `baar_guard` appends a note to a **string** tool result when the detector warns, so the
    model sees it in its next turn and can change course. `loop_nudge=False` turns this off;
    non-string results are never changed. In noburn's live benchmark, models changed course
    in 19 of 20 warned runs; stopping without the note did worse than no detection.
- **Waiting on a job is not a loop.** `LoopDetector(in_progress=...)`: short results
  (≤ 200 characters) saying running, pending, queued, in progress, processing, booting,
  starting, initializing, waiting or not ready never count. Pass a compiled pattern to
  change the words, or `False` to count them. On `benchmarks/loop_eval.py` the default
  detector's false stops drop from 14.3% to 0% without `exempt_tools`, and the median wasted
  calls from 3 to 2, on every seed from 1 to 50.

## [0.8.0] — 2026-10-30

### Added
- **Loop detection** (`baar.core.loop`) — `LoopDetector` watches an agent run and
  refuses the call that would continue a loop *before it runs*, raising
  `LoopDetected` (with `pattern`, `tool_name`, `count`). Each step is reduced to
  (tool, normalized arguments) → hash of the result or error, so repetition that
  makes progress is never counted. Patterns: `repeat` (same call, same result,
  `max_repeats=4`), `error` (same call, same error in a row, `max_error_repeats=3`;
  a success resets it), `ping_pong` (two steps alternating, `max_ping_pong=3`
  cycles). `on_loop` gets a `LoopEvent` warning one step before a stop.
  Options: `exempt_tools`, `ignore_args`, `normalize_result`, `warn`; `tighten()`
  after history summarization; `reset()` per run. Thread-safe.
- `baar_guard(loop_detector=...)` — feeds each tool call's arguments and result
  (or error) to the detector; a refused call is not made and does not count
  against `max_calls`.
- `benchmarks/loop_eval.py` — 180 labeled deterministic traces (75 loops, 105
  healthy look-alikes, including a flaky API failing on and off) comparing the
  detector with call-hash counting, `max_calls` and a run budget. Detector +
  `exempt_tools` + budget: 100% of loops stopped, 0% of healthy runs stopped,
  median 3 wasted calls, for every seed from 1 to 50.
- New exports on `baar`: `LoopDetector`, `LoopDetected`, `LoopEvent`.

## [0.7.1] — 2026-05-19

### Security
- **CVE-2026-33634** — exclude `litellm==1.82.7` and `litellm==1.82.8` from install-time
  dependency resolution (`!=1.82.7,!=1.82.8`). Both versions contain a supply chain
  compromise. The existing runtime block in `BAARRouter` is preserved as defence-in-depth,
  but the install constraint ensures the compromised package is never downloaded.

## [0.7.0] — 2026-05-19

### Added
- **Policy engine** (`baar.core.policy`) — declarative governance rules evaluated before
  every LLM call. Rules match on any context key or system fact (model, utilization,
  domain, complexity) and produce `block`, `force_small`, `force_big`, or `allow` actions.
  First-match wins; raises `PolicyViolation` (with a `facts` dict) on block.
- **Time-windowed budgets** (`BudgetWindow`) — scope spend caps to `HOURLY`, `DAILY`, or
  `MONTHLY` windows via `BAARRouter(window=BudgetWindow.DAILY)`. Backed by
  `WindowedBudgetStore`, which auto-resets spend each period while preserving historical
  data. Works with all three store backends (Memory, File, SQLite).
- **Alert hooks** (`Alert`) — fire a callback when utilization crosses a threshold.
  `once=True` (default) fires only the first time per window; `once=False` fires on every
  check while above threshold. Alerts re-arm automatically on window rollover and on
  `BudgetTracker.reset()`.
- `BudgetTracker.reset()` — resets spend to zero and re-arms all `once=True` alerts.
- New exports on `baar`: `BudgetWindow`, `Alert`, `WindowedBudgetStore`, `Policy`,
  `PolicyAction`, `Rule`, `PolicyViolation`.

### Changed
- `BAARRouter` accepts three new keyword args: `policy`, `window`, `alerts`.
- Policy-forced model changes set `forced_by_budget=False` and prefix the decision reason
  with `[POLICY FORCE_SMALL]` / `[POLICY FORCE_BIG]` for clear audit trails.
- When a `force_big` policy rule is overridden by budget constraint, a `UserWarning` is
  emitted rather than silently downgrading.
- `PolicyViolation` is treated like `TaskRejected` in `run()`/`arun()` — the task is
  skipped without incrementing the consecutive-error counter.
- `record_manual()` emits a `UserWarning` instead of silently recording $0 when pricing
  data is unavailable for the model.

## [0.6.0] — 2026-05-19

### Added
- **Hermes Agent integration** (`baar.integrations.hermes`) — budget-aware wrapper for
  NousResearch Hermes-style tool-calling agents.
- **CrewAI integration** (`baar.integrations.crewai`) — `BaarCrewCallback` enforces spend
  caps across CrewAI task runs; raises `BudgetExhausted` before runaway crews overshoot.

## [0.5.1] — 2026-05-12

### Added
- **MCP server example** (`examples/mcp_server.py`) — exposes `get_budget_status`, `web_search`, and `run_python` as budget-guarded MCP tools for Claude Code and Cursor. Register via `~/.claude/claude.json`; all three tools are budget-capped and call-limited via `@baar_guard`.
- Test suite for MCP server (`tests/test_mcp_server.py`, 18 tests) — mocks `mcp` and `firecrawl` at import time; no real network calls needed.
- README: new "MCP server" section with setup snippet and `claude.json` registration example.

## [0.5.0] — 2026-05-12

### Added
- **BaarMiddleware** — wraps any compiled LangGraph graph with hard execution limits (`max_steps`, `max_budget`, `recursion_limit`). Raises `StepLimitExceeded` or `BudgetExhausted` before runaway loops can accumulate cost.
- **@baar_guard** — decorator for any sync/async callable. Enforces `max_calls`, `min_budget`, and `cost_per_call` per tool invocation.
- **Vercel integration** (`baar.integrations.vercel`) — drop-in FastAPI proxy that enforces budget before forwarding to OpenAI/Anthropic; ready for one-click Vercel deployment.
- **LangChain guardrail** (`baar.integrations.langchain`) — `BaarCallbackHandler` and `BaarGuardrailChain` for budget-aware LangChain chains.
- New examples: `tool_guard.py`, `langgraph_middleware.py`, `langchain_guardrail.py`, `openai_tool_guard.py`, `claude_tool_guard.py`, `vercel_server.py`.
- CI matrix now includes Python 3.11; coverage reported via Codecov.

### Changed
- `Development Status` classifier: `3 - Alpha` → `5 - Production/Stable`.
- Project homepage updated to `https://baar.robatdasorvi.com`.
- `pyproject.toml` keywords expanded: added `langgraph`, `agent budget`.

## [0.4.1] — 2025-04-18

### Fixed
- Unknown model pricing now falls back to `$0/token` instead of raising `KeyError`.

## [0.4.0] — 2025-04-15

### Added
- LangChain integration (`baar.integrations.langchain`) initial release.
- Async router support (`aroute`).
- Pluggable budget stores with atomic reservation semantics.

## [0.3.0] — 2025-03-20

### Added
- Pluggable budget stores (Redis, SQLite, in-memory).
- Atomic budget reservations to prevent over-spend under concurrency.

## [0.2.5] — 2025-03-05

### Changed
- Improved routing calibration; benchmark docs refreshed.

## [0.2.4] — 2025-02-28

### Fixed
- Remove false-rejection affordability re-check on fallback models.

## [0.2.2] — 2025-02-20

### Added
- Configurable `min_cost` threshold with dynamic guard.

### Fixed
- Pre-flight budget kill-switch messaging edge cases.
- Suppress litellm debug output and provider hints in logs.

## [0.2.0] — 2025-02-10

### Added
- Initial public release.
- `BAARRouter` with heuristic and LLM-based routing.
- Hard budget cap with `BudgetExhausted` exception.
- LLM routing fallback on API error.

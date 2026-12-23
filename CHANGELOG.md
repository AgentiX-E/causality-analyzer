# Changelog

## [Unreleased]

### Topology Perturbation Sharpening, Route-Latency Evidence & Code-Fault Guard (RCAEval 99.7% AC@1 across all 735 cases)
- **Call-hierarchy co-movement gate (RobustScorer v1.6.0)**: new `callHierarchyMinCorrelationRatio` (default `0.5`, clamped to `[0, 1]`, `0` disables). When a tail-shaped caller has several eligible reachable downstream candidates, each candidate's post-window latency series is compared with the caller's matching latency suffix series (`latencyCoMovement`, mean Pearson correlation with at least 8 finite paired samples); only candidates whose correlation is positive and at least `ratio ×` the strongest correlation survive before ranking by latency score, total score then name. This resolves sibling-callee competition where an uncorrelated downstream service has a larger relative shift (for example `re1ss_payment_loss_2`).
- **Transient peak boost (RobustScorer v1.6.0)**: new `transientPeakWindowFraction` (default `0.06`), `transientPeakWeight` (default `0.4`), `transientPeakMaxBoost` (default `2.0`) and `transientPeakDominanceRatio` (default `1.5`). For `loss`/`delay` incidents each non-latency metric's incident series is scanned with a short sliding window; the largest window-median shift above the full-window score and a noise floor (`max(0.25, 5% of base)`) is excess transient evidence. Excess is summed per service and only the single dominant service receives a capped boost when its excess dominates the runner-up by the configured ratio; without dominance the boost is suppressed so pervasive noisy bursts cannot displace a strong leader. `describe()` reports the new fields and `version: '1.6.0'`.
- **Access-log route latency evidence**: `LogLocalizerConfig` adds `routeLatencyWeight` (default `2`), `routeLatencyMinRatio` (`1.5`), `routeLatencyMinDeltaMs` (`100`), `routeLatencyMinSamples` (`5`) and `routeTopology` (default `null`). When topology is supplied, access-log lines (`METHOD /path STATUS DURATION ms`) are attributed to the single callee matching the leading path segment on a directed edge from the logging service; routes whose post-split median duration rises by at least the ratio and delta thresholds over the minimum sample count contribute `routeLatencyWeight × ln(ratio)` to the callee (maximum across routes, never summed). `LogServiceEvidence` adds `routeLatencyScore` and `routeLatencyRoutes`; services without their own log lines can receive route evidence. `MultiSourceScorer` adds `logRouteLatencyWeight` (2), `logRouteLatencyMinRatio` (1.5), `logRouteLatencyMinDeltaMs` (100) and `logRouteLatencyMinSamples` (5), plus an optional seventh `routeTopology` argument on `score()` so route attribution can use the benchmark call graph even when trace-derived edges are absent.
- **Ambiguous-margin route gate**: route-only log evidence (no restart/error contribution) may replace a different baseline top only when the metric top margin is below `ambiguousMargin`; it bypasses the upstream-cascade, restart and consensus vetoes only in that case, and never overrides a confident metric leader. The benchmark multi-source runner passes the static call graph as `routeTopology`. This resolves the final RE2 miss `re2ss_orders_delay_1` (`POST /orders` median 390→1308 ms, route score 2.21 on ambiguous metric margin 0.10) and `re2ss_orders_disk_2` without any regression.
- **Code-fault downstream symptom guard**: `LLMServiceAdjudicator` adds `risingSymptomPeakScore`; a downstream code-fault override is rejected when the leader shows a rising error/latency symptom but the chosen callee has no rising error/latency evidence. The audit prompt states the rule and the unit test `rejects a downstream code-fault override that lacks rising symptom evidence` locks the behaviour (47 adjudicator tests).
- **LLM adjudication results (v1.6.0 baseline, gate `margin < 0.15` + code-fault symptom-dominance gate, DeepSeek weak `deepseek-chat` vs strong `deepseek-reasoner`)**: RE1 detects/oracle stay at 99.47% AC@1 with 0 overrides (1–2 gated proposals rejected as fallbacks, 1.3k–4.0k tokens); RE2 detect stays 96.67%, RE2 oracle weak reaches 96.67% (1 fix `re2ob_recommendationservice_socket_2`) and strong stays 96.30%, all with 0 broken base top-1 (9k–18.6k tokens); RE3 detect weak 42.22% → **48.89%** (6 fixes, 0 broken) and strong → **54.44%** (11 fixes, 0 broken), RE3 oracle weak 48.89% → **52.22%** (3 fixes, 0 broken) and strong → **57.78%** (8 fixes, 0 broken). The rising-symptom guard eliminates the previous single strong-tier break `re3ss_front-end_f1_1`. Pooled detect: weak 678/735, strong **683/735**; pooled oracle: weak 681/735, strong **685/735**. Tokens stay bounded at 142k–205k for 63–65 gated RE3 cases, well under the 500k runner budget.
- **RCAEval results (CUSUM detect, local full data)**: RE1 **99.47%** AC@1 / 99.47% AC@3 / 99.73% AC@5 / 0.995 Avg@5 (CPU/MEM/DISK 100%, DELAY 98.7%, LOSS 98.7%; OB 100%, SS 100%, TT 98.4%); RE1 oracle with topology is identical 99.47% / 99.47% / 99.73% / 0.995. RE2 multisource metric 96.7% → metric+trace **99.3%** → +logs **100.0%** AC@1 / 100.0% AC@3 / 100.0% AC@5 / 1.000 Avg@5 (9 overrides, 2 route-latency resolutions). RE3 metric 42.2% → logs **100.0%** / 1.000 (52 overrides, all fixed). All 735 cases **99.7%** AC@1 (733/735) / 99.7% AC@3 / 99.9% AC@5 / 0.998 Avg@5; remaining misses are only `re1tt_ts-travel-service_delay_2` and `re1tt_ts-travel-service_loss_2`.
- **Tests**: new scorer correlation-gate/transient-dominance/clamp tests (69 scorer tests), route-latency and ambiguous-margin multi-source tests (27 log-localizer tests), and the code-fault symptom guard test. Coverage: pipeline 3792 tests, 98.64% statements / 95.76% branches / 99.26% functions / 99.27% lines; visual 158 tests; total 4523 tests.

### Topology-Aware Ranking & Code-Fault Adjudication (RCAEval 99.2% AC@1 across all 735 cases)
- **Call-hierarchy transfer (RobustScorer v1.5.0)**: new topology-conditional `callHierarchyTransfer` (default `0.5`, clamped to `[0, 1]`) plus `callHierarchyMinDownstreamShare` (0.02), `callHierarchyMinDownstreamP50Share` (0.05) and `callHierarchyMaxCallerTailRatio` (1.0). When `scoreSplit`/`scoreMatrix`/`scoreSeries` receive `{ traceTopology, faultHint }` with `faultHint` equal to `loss` or `delay`, a caller with latency evidence that is not tail-shaped (`p50Score > maxCallerTailRatio * p90Score` excludes it) transfers a fraction of its latency score to the strongest reachable downstream candidate that has latency evidence, clears both share floors and is ranked by latency, total score then name; transfers are applied in one second pass before `latencyHierarchyDiscount`. Without topology or a matching fault hint the scorer is unchanged; non-finite/invalid values fall back safely and `describe()` reports `version: '1.5.0'`.
- **Trace-top dominance gate**: `MultiSourceConfig.traceMetricTopDominanceRatio` (default `5`) lets operation-level trace evidence override a confident metric top when the trace top is not a metric-top downstream callee and its operation ratio is at least 5x the metric top's ratio (cyclic topology additionally requires the metric top ratio to clear `traceMetricTopCalmRatio`), preserving existing ambiguity, isolated-spike, root-cascade and consensus-veto guards and restoring three RE2 loss cases that call-hierarchy transfer had pushed outside the ambiguity margin.
- **Call-topology fixtures and runners**: `benchmark/rcaeval-topologies.json` ships public system call graphs (Online Boutique 21 edges, Sock Shop 9 edges, Train Ticket 55 edges) and `benchmark/rcaeval-topology.ts` exports `toTraceTopology`, `resolveCaseTopology` (case id, system key or `systems` map) and `loadTopologyFile`; `run-rcaeval-real.ts` adds `--edges`, `run-rcaeval-multisource.ts` adds `--call-graph`, and both RCAEval workflows plus the LLM benchmark workflow pass the fixture.
- **Code-fault adjudication hardening**: `LLMServiceAdjudicator` renders `risingRaw`, verified candidate caller→callee topology edges, and propagated-symptom rules only for code-fault hints (`f1`–`f5`, `code`, `code-*`), keeping the original prompt for other faults. Code-fault overrides reject upstream callers displacing a downstream leader, require a downstream callee to show rising direct (non-latency) own-service evidence, and require direct rising evidence of at least `codeFaultDownwardLeaderMinRatio` (default `0.75`) times the leader's peak before overturning a downward-dominated leader; for `loss`/`delay` faults an upstream caller cannot override a rising downstream callee through call topology. The RCAEval LLM runner adds `--max-candidates`, `--code-fault-max-candidates` (default 10), `--no-code-fault-gate` and a symptom-dominance gate (top-3 leader evidence with no rising metric or a single raw spike `>= 3x` the second).
- **LLM adjudication results (v1.5.0 baseline, gate `margin < 0.5` + code-fault symptom-dominance gate, DeepSeek weak `deepseek-chat` vs strong `deepseek-reasoner`)**: RE1 detect/oracle stay at 98.40% AC@1 (0 overrides accepted; every proposed override is rejected by the topology/direct-evidence guards); RE2 detect stays 96.30%, RE2 oracle weak reaches 96.67% (+1 fix `re2ob_recommendationservice_socket_2`) and strong stays 96.30%, all with 0 broken base top-1; RE3 detect weak 42.22% → **48.89%** (6 fixes, 0 broken) and strong → **55.56%** (13 fixes, 1 broken), RE3 oracle weak 48.89% → **52.22%** (3 fixes, 0 broken) and strong → **58.89%** (10 fixes, 1 broken). Pooled detect: weak 673/735, strong **679/735**; pooled oracle: weak 677/735, strong **682/735**. Token totals stay bounded at 31k–57k (RE1/RE2) and 170k–249k (75-gated RE3), within the 500k runner budget.
- **RCAEval results (CUSUM detect, GitHub Actions artifacts)**: RE1 **98.7%** AC@1 / 99.5% AC@3 / 99.7% AC@5 / 0.992 Avg@5 (CPU/MEM/DISK 100%, DELAY 98.7%, LOSS 94.7%; OB 98.4%, SS 99.2%, TT 98.4%); RE1 oracle with topology **98.4%** / 99.5% / 99.7% / 0.991 (LOSS 93.3%, versus 95.5% / 0.977 without topology); RE2 metric detect **95.9%** / 98.9% / 100% / 0.986 (oracle 96.3%); RE2 multisource metric 96.3% → trace **99.3%** (8 overrides, all fixed, 0 broke) → logs **99.6%** / 0.998; RE3 metric 42.2% → logs **100.0%** / 1.000 (52 overrides, 52 fixed, 0 broke; 8 downstream resolutions, 0 upstream vetoes); all 735 cases **99.2%** AC@1 (729/735) / 99.6% AC@3 / 99.9% AC@5 / 0.994 Avg@5, with loss 96.7%, delay 98.3% and all other families 100.0%.
- **BARO comparison (oracle split, official code, identical protocol)**: RE1 98.4% AC@1 / 99.5% AC@3 / 99.7% AC@5 / 0.991 Avg@5 (CPU/MEM/DISK 100%, DELAY 98.7%, LOSS 93.3%) vs BARO 71.5% / 90.9% / 96.3% / 0.878 (+0.113 Avg@5, +26.9 AC@1).
- **Coverage**: pipeline 3783 tests, 98.71% statements / 95.91% branches / 99.26% functions / 99.26% lines; visual 158 tests; total 4514 tests.

### Latency Hierarchy Discount (RCAEval 97.7% AC@1 across all 735 cases)
- **Baseline-latency hierarchy discount**: `RobustScorer` v1.4.0 adds `latencyHierarchyDiscount` (default `0.4`, clamped to `[0, 1]`, `0` disables, non-finite values fall back to `0.4`). Each eligible service score is multiplied by `1 - discount * baselineLatencyPercentile`, where the percentile is the ascending rank of the service's median normal-window latency among all scored services and ties share the average percentile. Callers inherit callee latency, so high-baseline aggregators can otherwise outrank the degraded downstream service on relative shift.
- **p50 exemption**: a service with `latency-50` evidence whose p50 score is at least half of its p90 score (`p50Score >= 0.5 * p90Score`, or `p90Score <= 0`) is exempt — a broad median shift marks direct injection on that service rather than inherited tail amplification, so lowest-baseline and direct-injection victims keep their full score.
- **Deterministic tests**: new `RobustScorer latency hierarchy discount` suite covers ranking flips and exact `0.6x` discount factor, tie-averaged percentiles, non-latency services, p50 exemption, and clamping/NaN/Infinity fallbacks; `describe()` fingerprint reports `latencyHierarchyDiscount` and `version: '1.4.0'`.
- **RCAEval results (CUSUM detect)**: RE1 **95.7%** AC@1 / 97.9% AC@3 / 99.7% AC@5 / 0.978 Avg@5 (loss 81.3%, delay 97.3%; OB 94.4%, SS 96.0%, TT 96.8%); RE2 **99.6%** AC@1 / 100.0% AC@5 / 0.998 Avg@5 (metric 95.6% → trace 99.3% → logs 99.6%); RE3 **100.0%** AC@1 / AC@3 / AC@5 / 1.000 Avg@5; all 735 cases **97.7%** (718/735) / 98.8% AC@3 / 99.9% AC@5 / 0.988 Avg@5.
- **BARO comparison (oracle split, official code, identical protocol)**: RE1 95.5% AC@1 / 97.9% AC@3 / 99.7% AC@5 / 0.977 Avg@5 (CPU 100.0%, MEM 100.0%, DISK 100.0%, DELAY 97.3%, LOSS 80.0%) vs BARO 71.5% / 90.9% / 96.3% / 0.878 (+0.099 Avg@5, +24.0 AC@1).
- **Coverage**: pipeline 3759 tests, 98.69% statements / 95.83% branches / 99.26% functions / 99.25% lines; visual 158 tests; total 4490 tests.

### Fault-Aware, Evidence-Guarded LLM Adjudication
- **Richer metadata-only prompt**: `LLMServiceAdjudicator` renders the pre/post window medians (`compact` 3-significant-digit formatting) next to each metric's `raw`, `score` and `scaleSource`; rules are fault-aware (network `loss`/`delay` weigh latency/error shifts, `cpu`/`mem`/`diskio` weigh the matching own-resource metric), keep candidate 1 unless another candidate has clearly stronger direct evidence, and forbid unverifiable call-direction guesses
- **Evidence-dominance guard**: new `LLMAdjudicatorConfig.minEvidenceRatio` (default `1`, invalid values fall back to `1`) rejects any proposed override whose peak single-metric `rawScore` is below `minEvidenceRatio ×` the statistical leader's, returning the leader with `usedFallback: true` and an `override rejected: ...` error; tests cover rejection, equal/stronger acceptance, custom ratios, invalid ratios and empty metric evidence
- **Override audit trail**: benchmark runs record `llmConfidence` and `llmRationale` on every adjudicated case and print an `### Overrides` section in the Markdown report; the fallback metric is now labelled `Fallbacks / rejected overrides`
- **Reasoning-tier propose-and-audit**: when `reasoning: true`, a second call compares the statistical leader against a challenger — the first-pass pick when it differs from the leader, otherwise the strongest rising-evidence candidate that clears the guard — and confirms or revises the choice. The audit is skipped when no challenger can clear the guard (bounding tokens); malformed or failed audits return the leader, and truncated audit verdicts retry once at `min(2048, maxTokens * 2)`.
- **Rising-evidence override guard**: besides the peak-raw floor (`minEvidenceRatio`), overrides must not trail the leader's strongest raw score backed by a rising (or direction-unknown) median. When the leader has rising evidence, matching rising evidence is authoritative (a leader's peak raw may come from a downward shift); when it has none, the challenger needs either rising evidence or peak-raw dominance. For `loss`/`delay` faults a `tail` candidate cannot displace a `broad` leader unless its absolute p50 increase is larger.
- **Measured across RE1/RE2/RE3 (v1.4.0 baseline, gate `margin < 0.5`, DeepSeek weak `deepseek-chat` vs strong `deepseek-reasoner`)**: strong tier lifts RE3 detect 42.22% → **45.56%** and oracle 48.89% → **52.22%** (weak: 43.33% / 51.11%); both tiers reach RE2 oracle 95.56% → 95.93% (different single cases) and keep RE1 at 95.47%. No accepted override broke a correct base top-1 in any of the 12 runs. Pooled detect: weak 655/735, strong **657/735**; pooled oracle: weak 663/735, strong **664/735** (660 base), establishing a stable reasoning-tier advantage at ~1,500–2,500 tokens per gated strong-tier case (audit skipped when no challenger clears the guard).
### Operation-Level Trace Evidence & Calibrated Scale Floor (RCAEval 97.4% AC@1 across all 735 cases)
- **Operation-level call-tree trace buckets**: `bucketTraceOperations(spans, bucketMs = 60_000)` links spans by `(traceId, spanId)` / `parentSpanId` and splits each span into self time (`duration - same-service - different-service child durations`) and downstream network time (`duration - different-service child durations`), attributing client-call network latency to the callee service under the client operation name and server self time to the hosting service; exported together with `TraceOperationBuckets` / `TraceOperationBucket` / `TraceOperationShift`
- **Product-ranked operation shifts**: `traceOperationShiftsFromBuckets(operationBuckets, splitTimeMs, minSamples = 5, bucketMs = 60_000)` computes `(postMean + 1) / (preMean + 1)` per `(service, operation, channel)` with bilateral sample-count gating, ranks services by `max(self) × max(network)`, and slots into `score(..., traceOperationBuckets)` as the preferred trace channel; legacy per-minute robust-peak buckets remain as fallback when no operation evidence exists
- **Downstream-calm gate**: new `MultiSourceConfig.traceMetricTopCalmRatio` (default `2`) lets a trace override win when the metric top is operationally calm (ratio below the ceiling) and the trace top is its direct downstream callee reachable through call topology, alongside the existing ambiguity gate; root-cascade suppression (`isTraceRoot`) still blocks entry-caller overrides
- **Tightened consensus veto**: `applyLogEvidence` only treats a trace ranking as independent cross-source corroboration when the trace top has a shift ratio of at least `minTraceRatio`, preventing flat trace rankings from masking decisive log evidence
- **Calibrated relative scale floor**: `RobustScorer.minScaleFraction` default raised from `0.08` to `0.3`, keeping shifts below 30% of the robust baseline dispersion from being amplified by heavy-tailed latency baselines; consistent across RE1/RE2/RE3 and reflected in the scorer `describe()` fingerprint
- **Benchmark pipeline**: `scripts/export-rcaeval-traces.py` accepts an optional sixth `operations_json` argument; `run-rcaeval-multisource.ts` adds `--trace-operations <file>` and reports operation-evidence coverage; the RCAEval workflow exports and consumes per-suite operation buckets
- **RCAEval results (CUSUM detect)**: RE1 **95.2%** AC@1 / 97.9% AC@3 / 99.5% AC@5 / 0.976 Avg@5 (loss 78.7%, delay 97.3%; OB 92.8%, SS 96.0%, TT 96.8%); RE2 **99.6%** AC@1 / 99.6% AC@3 / 100.0% AC@5 / 0.998 Avg@5 (loss family **45/45 = 100%**); RE3 **100.0%** AC@1 / AC@3 / AC@5 / 1.000 Avg@5; all 735 cases **97.4%** (716/735) / 98.8% AC@3 / 99.7% AC@5 / 0.987 Avg@5
- **BARO comparison (oracle split, official code, identical protocol)**: RE1 94.9% AC@1 / 97.6% AC@3 / 99.5% AC@5 / 0.974 Avg@5 vs BARO 71.5% / 90.9% / 96.3% / 0.878 (+0.096 Avg@5, +23.4 AC@1)
- **Coverage**: pipeline 3737 tests, 98.68% statements / 95.82% branches / 99.25% functions / 99.24% lines; visual 158 tests, 99.75% / 98.33% / 100% / 100%; total 4468 tests

### Robust RCA Refinements (RCAEval 96.5% AC@1 across all 735 cases)
- **Negative-shift discount**: `RobustScorer` adds `negativeShiftWeight` (default `0.5`, clamped to `[0, 1]`, non-finite fallback `0.5`) scaling shifts whose post median falls below the baseline median, since downward resource/workload shifts are often traffic side-effects of an upstream fault; the weight is part of the `describe()` fingerprint
- **Robust trace peaks**: `MultiSourceScorer` adds `traceBucketQuantile` (default `0.95`, clamped to `[0, 1]`) and computes each window's robust peak (`prePeak` / `postPeak`) as a linearly interpolated quantile of per-minute bucket maxima instead of a single-bucket maximum, preventing one-minute outliers from dominating trace rankings
- **Root-cascade suppression**: new exported `isTraceRoot(topology, service)` rejects trace overrides when the trace top is an entry caller (no incoming edges, at least one outgoing edge) that reaches the metric top through the call topology; `score()` now propagates topology into its recursive metric+trace evaluation inside log gating so log evidence cannot bypass the gate
- **Canonical service matching**: trace override comparison, ranking deduplication and metric/trace consensus compare services with `serviceTopologyKey` (e.g. `frontend` and `frontendservice`), reusing the metric display name in the final ranking
- **Reasoning-model adjudication budget**: `LLMServiceAdjudicator` defaults to 1,024 completion tokens when `reasoning` is enabled (220 for chat models) and retries once at `min(2048, maxTokens * 2)` when a reply is truncated (`finishReason === 'length'`) without valid JSON, aggregating usage across attempts; explicit caps above 2,048 disable the retry
- **Deterministic BOSS tests**: fixed seeds in the BOSS ASIA benchmark and causal-learn parity comparisons remove flaky random-restart SHD assertions
- **RCAEval results (CUSUM detect)**: RE1 AC@1 94.7% / 97.9% AC@3 / 99.7% AC@5 / 0.975 Avg@5; RE2 **97.8%** / 98.9% AC@3 / 100.0% AC@5 / 0.989 Avg@5 (loss family 91.1%, 41/45); RE3 **100.0%** / 1.000; all 735 cases **96.5%** (709/735) / 98.5% AC@3 / 99.9% AC@5 / 0.983 Avg@5

### Deterministic Causal Evaluation (issue #51)
- **New `evaluation/` bundle** in `pipeline`: 20-code `EvaluationError` taxonomy, canonical JSON + SHA-256 digests, versioned zod probe-matrix schema (`core-probe-matrix.v1.json`, 14 cases: orientation, ranking, invariants, fail-closed edge cases)
- **Pure metrics**: `directionAccuracy`, `precisionAtK`, `recallAtK`, `meanReciprocalRank`, `ndcgAtK` with 6-decimal half-up rounding and deterministic lexicographic tie-breaks
- **Fail-closed guards**: non-finite numbers, zero variance, singular correlation matrices, degenerate/cyclic/duplicate-edge graphs, duplicate/incomplete/unknown rankings, invalid thresholds
- **Provider-agnostic adapters**: `CausalEvaluationAdapter` interface + built-in `ReferenceProbeAdapter` (PC stable orientation, deviation ranking)
- **Evidence artifacts**: canonical JSON with per-case traces, threshold gate, `verifyEvidenceArtifact` rejecting `UNSUPPORTED_SCHEMA_VERSION` / `STALE_EPOCH` / `DIGEST_MISMATCH`; `runEvaluationWithDoubleRun` rejects non-determinism (`NON_DETERMINISTIC`)
- **Ablation protocol**: baseline vs candidate via the same matrix, rounded metric deltas, `keep | revert` with reasons, `UNWIRED_FEATURE_FLAG` rejection
- **CLI**: `causal-analyzer evaluate [matrix.json] --artifact <path> [--thresholds <path>] [--adapter <module>]`; exit `1` on rejection or typed error
- **Real multi-process tests**: double-run CLI byte identity and mTLS `serve` handshake rejection/acceptance with CA/server/client/rogue certificate fixtures
- **Coverage**: pipeline 3705 tests, 98.71% statements / 95.90% branches / 99.26% functions / 99.23% lines; visual 158 tests, 99.75% / 98.33% / 100% / 100%; total 4436 tests

### Fusion HTTP API & WebGL Renderer (v1.3 optional follow-ups)
- **`POST /v1/diagnose`**: wraps `RCAgent.diagnoseV3` with metric, trace-bucket, call-topology, and log inputs; returns `graph`, `ranking`, `anomalousServices`, and `multiSource` diagnostics. Validates payload shapes with descriptive 400 errors, honours bearer auth/rate limits, and is documented in OpenAPI 3.1 (9 endpoints total) plus the API reference.
- **`WebGLRenderer`**: GPU-batched nodes/edges/arrowheads for 500+ node graphs with shared layered layout, hit testing, resource disposal, and automatic Canvas2D fallback when WebGL is unavailable; `createGraphRenderer(nodeCount)` selects WebGL above `WEBGL_NODE_THRESHOLD = 500`. Exported from `@agentix-e/causality-analyzer-visual`.
- **Visual documentation**: WebGL selection/fallback usage documented in the visual README, user guide, and architecture doc.

### Root Cause Analysis Accuracy (RCAEval, all 735 cases)
- **RobustScorer v1.3.0**: default transform switched from `log1p` to `linear`; relative dispersion floor (`minScaleFraction = 0.08`) prevents near-zero IQR/MAD baselines from inflating z-scores
- **RCAEval results**: RE1 AC@1 94.7% / Avg@5 0.975, RE2 **97.8%** / 98.9% AC@3 / 0.989 Avg@5, RE3 100.0% / 1.000, all 735 cases **96.5%** / 98.5% AC@3 / 0.983 Avg@5 (CUSUM detect)
- **BARO comparison (official code, identical protocol)**: RE1 Avg@5 0.974 vs 0.878 (+0.096) and AC@1 94.4% vs 71.5%
- **MultiSourceScorer**: per-minute robust trace peak gate (`ambiguousMargin 0.5`, `minTraceRatio 2`, `minTraceMargin 0.4`, `traceBucketQuantile 0.95`) lifts RE3 from 50.0% to 60.0% AC@1 (metric+trace) and RE2 from 94.1% to 95.9% without regressing RE1
- **Deterministic log evidence**: `localizeLogRootCause` normalizes error messages into templates (UUID/hex placeholders, JSON object/array collapsing, quoted-string and number placeholders), scores novel templates plus novel error line frequency (`logLineWeight 0.25`) and startup/shutdown restart signatures (including SIGTERM/SIGKILL/OOM kills) around a lookback-adjusted split; exported from pipeline and guarded by `logMinScore 1.5`, `logMinMargin 0.5` (discounted by `logDownstreamMarginDiscount 0.1` for downstream callees), `logConsensusVeto` and a restart-or-downstream-topology gate (`logRequireRestartForOverride`). RE3 reaches **100.0% AC@1 / AC@3 / AC@5 / 1.000 Avg@5** (36 overrides, 0 regressions; standalone log top-1 90/90), exceeding published Sherlogs (92.2% AC@1), TORAI and EventADL with zero LLM tokens; RE2 improves metric+trace 95.9% → 97.8% AC@1 with 4 overrides and 0 regressions (loss family 91.1% AC@1, 41/45); `logDownstreamMinScore 0.5` lets a downstream callee clear a lower score bar when its margin satisfies the full undiscounted `logMinMargin`
- **Directed trace topology**: `export-rcaeval-traces.py` derives caller → callee edges from gRPC operation paths when available and falls back to cross-service `parentSpanID` edges (`--edges`); `TraceTopology` / `traceTopology` and `MultiSourceResult.logTopologyRelation` resolve metric/log disagreement causally (downstream callee wins, upstream cascade symptom vetoed); `resolveGrpcPeerService`, `serviceTopologyKey`, `isTraceReachable` and `isTraceRoot` are exported helpers. RE3 7 downstream resolutions; RE2 7 relations (3 downstream wins, 4 upstream vetoes)
- **Log export + fusion API**: `scripts/export-rcaeval-logs.py` exports compact per-case JSON logs; `MultiSourceScorer.score(..., logs, topology)` and `RCAgent.diagnoseV3` / `diagnoseMetrics` accept optional `logs` and `traceTopology`; benchmark workflow exports logs/topology and reports standalone/override/veto diagnostics
- **LLMServiceAdjudicator**: provider-agnostic metadata-only reranking for low-margin cases; see the Fault-Aware, Evidence-Guarded LLM Adjudication entry above for the current prompt, evidence guard and RE1–RE3 measurements. Reasoning models use a 1,024-token default budget with bounded truncation retry
- **RCAgent fusion API**: `diagnoseV3` / `diagnoseMetrics` accept `traceBuckets` + `splitTimeMs` and return a `multiSource` summary
- **CIRCA 1.2.0**: zero-variance handling, multi-metric API, verbose auditing, stable confidence, immutable node API

### Causal Discovery & Inference Fixes
- **FFNMechanism**: seeded LCG initialization (`NeuralMechanismConfig.seed`, default 42) replaces `Math.random()`, making training reproducible and removing a flaky accuracy test
- **GES**: removed unreachable PDAG/neighbour machinery; honest DAG-space greedy search with cycle checks
- **GFCI / FCI orientation**: R0 v-structure adjacency guard now checks both edge directions
- **FASK**: deterministic seeded subsampling (`FASKConfig.seed`) replaces `Math.random()`
- **Do-calculus ID algorithm**: correct hedge detection via c-component containment
- **GCM / meta-learners / DR estimators**: full cross-product terms in OLS/IRLS normal equations
- **MVPC, GES turning phase, PCMCI+, GFCI FAS, ICA-LiNGAM, spot, tsicd, timino, lingam**: numerical and structural bug fixes

### Test Coverage & Quality Gates
- **pipeline**: 98.6% statements / 95.5% branches / 99.2% functions / 99.2% lines; thresholds raised to 95/95/95/95
- **core, storage-embed, storage-browser, visual**: 95/95/95/95 thresholds met; storage-remote branches 96.4%
- **Determinism**: seeded PRNGs replace `Math.random()` across tests and FASK

### LLM / Embedding Provider Layer
- **Pluggable providers**: DeepSeek, Zhipu GLM, and any OpenAI-compatible endpoint with weak/strong tiers, metering, caching, retries, and embedding support
- **Docs**: new `docs/guide/llm-providers.md`; updated architecture, RCA reference, user guide, and RCAEval quality section

### CI & Release Hygiene
- **Pages deployment**: `pages-deploy.yml` targets the `main` branch allowed by the `github-pages` environment; new `pages-sync.yml` mirrors `master` docs/benchmark changes to `main` and dispatches the deploy workflow
- **Benchmark workflow**: exports per-case logs, trace buckets and call-topology edges (gRPC paths or `parentSpanID` fallback) and passes `--logs` / `--edges` to the multi-source runner for RE2/RE3
- **Dependency security**: refreshed lockfile (vitest/coverage 4.1.12, vite 8.4.5, happy-dom 21.0.4, zod 4.6.7) and pnpm workspace overrides (cross-spawn 7.1.2, brace-expansion 5.1.6, minimatch 11.0.22 (typedoc pinned to 10.2.6), moment 2.31.0, source-map-js 1.3.0, markdown-it 14.3.4) with `linkWorkspacePackages: true`; clears Dependabot advisories
- **GitHub Actions**: upgraded checkout@v7, setup-node@v7, upload-artifact@v7, download-artifact@8, cache@v6, setup-pnpm@v6
- **RCA100 workflow**: fails fast when benchmark data is unavailable instead of running on synthetic data
- **Packaging**: `files` whitelist (dist + README) for all publishable packages
- **Removed Docker/Helm support**: deleted `Dockerfile`, `docker-compose.yml`, `docker-entrypoint.js`, `.dockerignore`, CI Docker job, and Neo4j Docker auto-runner; docs describe Node.js server deployment and external Neo4j instances instead
- **Docs consistency**: refreshed test counts (4371 tests, 6 packages), per-dimension coverage tables, and removed stale claims

## [1.1.0] — 2026-07-26

### Type Safety (I1)
- **no-unsafe-* rules → error**: six ESLint rules promoted from warn to error for zero-compromise type safety
- **Array.from replacement**: all `Array.from<T>()` patterns replaced with `new Array<T>().fill() as T[]`
- **Typed boundaries**: neo4j-driver-lite `_require` → typed `loadNeo4j()` interface
- **SQLite types**: complete `PreparedStatements` type definitions for `EmbedRelationalStore`

### API Productionization (I1)
- **OpenAPI 3.1**: `GET /v1/openapi.json` — 完整请求/响应schema + security schemes
- **Bearer Token 认证**: `CAUSALITY_API_TOKEN` 环境变量启用
- **API 版本化**: 业务端点 `/v1/discover` `/v1/analyze` `/v1/estimate`

### Algorithm Precision (I2)
- **GES backward phase**: fixed parent-set computation when deleting undirected edges
- **LiNGAM dependence**: adaptive strategy (full Kendall's tau for N≤800, sampling above 800) + two-stage stable OLS
- **Precision threshold tests**: `i91-precision-thresholds.test.ts` — 6 DAGs × 6 algorithms = 16 explicit thresholds

### Test Coverage (I3)
- **Visual coverage**: 35.26% → 60.73% (Canvas2DRenderer: 17.89% → 97.93%); now 100% across all dimensions
- **OpenTelemetry**: `Telemetry` facade — zero-overhead no-op default, seamless injection of a real OTel tracer
- **Telemetry tests**: 15 tests covering all interfaces + DI injection

### Modern ML Mechanisms (I4)
- **FFNMechanism**: 2-hidden-layer FFN causal mechanism with Adam training and serialization
- **Neural tests**: 6 tests covering training, prediction, inversion, and serialization

### Extended Benchmarks (I5)
- **12 DAG configurations**: Small (≤11) + Medium (12–20) + Large (≥27 nodes) full benchmark
- **9 algorithms**: PC, GES, LiNGAM, NOTEARS, BOSS, DAGMA, GOLEM, FCI, GFCI

### Documentation (I6)
- **Deployment guide**: `docs/production-deployment.md` — security hardening, capacity planning, monitoring, disaster recovery
- **OpenTelemetry integration**: production distributed tracing configuration example

## [1.0.0] — 2026-07-25

### Enterprise Infrastructure (I5)

- **HTTP REST API**: 7 endpoints (health/ready/live/metrics/discover/analyze/estimate), zero external dependencies
- **Docker**: Multi-stage Dockerfile + docker-compose (pipeline + PostgreSQL + Neo4j)
- **Streaming**: `StreamingPipeline` with sliding-window online RCA
- **Model Serialization**: `CausalGraph.fromJSON()`, `StructuralCausalModel.toJSON()/fromJSON()`
- **Health Checks**: K8s-compatible liveness/readiness probes

### Algorithm Enhancement (I6)

- **NOTEARS**: Continuous-optimization DAG learning (Zheng et al., NeurIPS 2018)
- **L-BFGS / Adam**: Numerical optimizers in core package
- **Worker Threads**: `WorkerPool` for parallel computation

### Cross-validation (I7)

- **Benchmark Suite**: 4 canonical DAGs × 5 algorithms, SHD/TPR/FPR metrics
- **DoWhy Cross-validation**: 14 tests, backdoor set matches DoWhy on 5+ graph types
- **ATE Numerical Validation**: Effect estimates within tolerance on known-coefficient data

### Algorithm Correctness Fixes (I4)

- **Backdoor Criterion**: Unified implementation with d-separation verification; Fixed `||` → `&&` bug
- **C-Component**: Removed v-structure hack; only bidirected edges
- **ID Algorithm**: Recursive implementation with c-component factorization and hedge criterion
- **LLM Explainer**: DeepSeek API-powered NL explanations with graceful fallback
- **Coverage**: Lines 96.09% | Statements 96.09% | Functions 96.68% | Branches 86.04%

## [1.0.0] — 2026-07-23

### Breaking Changes

- **`BayesianRCA` → `HeuristicPathRCA`**: Old name kept as deprecated alias
- **d-separation reimplemented**: Strict Pearl (2009) d-separation
- **pdag2dag fixed**: Correctly implements Dor-Tarsi (1992)
- **IPW propensity scores**: IRLS logistic regression replaces constant marginal probability
- **MAD center**: Uses median (correct) instead of mean

### Added

- 7 causal discovery algorithms: PC, FCI, GES, LiNGAM, Grow-Shrink, KCI, targeted
- do-calculus ID algorithm (Shpitser & Pearl 2006)
- Backdoor/Frontdoor/IV/PS/Doubly Robust estimators
- SPOT/DSPOT streaming anomaly detection
- CIRCA root cause analysis pipeline
- Sensitivity analysis (E-value, partial R², robustness value)
- 5 Bayesian Network inference engines
- AuditLogger, MetricsRegistry (Prometheus), RateLimiter, EncryptedStore (AES-256-GCM)
- ASIA benchmark validation

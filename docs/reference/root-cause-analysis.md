# Root Cause Analysis

## HeuristicPathRCA

**Family:** Heuristic graph search  
**Method:** Path-based likelihood scoring (heuristic, not Bayesian inference)

This is a lightweight heuristic for root cause ranking. It estimates conditional probability tables from data and scores root nodes using: `score = P(root) × 0.8^connected × 0.5^disconnected`, where "connected" means a causal path exists from the root to the anomalous node. **This is NOT proper Bayesian inference** — for rigorous probabilistic reasoning, consider using the StructuralCausalModel or a dedicated Bayesian network library.

### When to Use

- Known causal graph topology
- Need quick, approximate root cause ranking
- Acceptable to trade accuracy for speed

### When NOT to Use

- Require proper probabilistic confidence (use SCM anomaly attribution instead)
- Need exact Bayesian posteriors (use a dedicated BN engine)
- Complex graph with many cycles or confounders

### Scenario: Memory → CPU → Latency chain

```typescript
import { CausalGraph, HeuristicPathRCA } from '@agentix-e/causality-analyzer-pipeline';

const graph = new CausalGraph(['Memory', 'CPU', 'Latency']);
graph.addEdge('Memory', 'CPU');
graph.addEdge('CPU', 'Latency');

const rca = new HeuristicPathRCA();
rca.train(graph, new Set(['CPU', 'Latency']), data); // CPTs from data
const result = rca.findRootCauses(['CPU', 'Latency']);

// result.rootCauses[0].name === 'Memory' (only root node)
// result.rootCauses[0].score — heuristic score (not a true posterior)
```

### Key Characteristics

- **Strengths:** Fast, simple, works with small graphs
- **Limitations:** Heuristic scoring is not calibrated; does not handle confounders; score is not a valid probability
- **Note:** This algorithm was previously named `BayesianRCA` (legacy name, now removed)

---

## HTRCA (Hypothesis Testing RCA)

**Family:** Regression-based  
**Method:** OLS residual analysis

Fits linear regression models X_i = β₀ + Σβⱼ × PAⱼ on normal data. During failure, computes residual z-scores — nodes whose observed values deviate significantly from their parent-based predictions are flagged.

### When to Use

- Known causal graph
- Need to detect which specific node behavior changed
- Want statistical significance for each flag

### Scenario: Detecting regression residual spikes

```typescript
import { HTRCA } from '@agentix-e/causality-analyzer-pipeline';

const rca = new HTRCA();
rca.train(graph, normalData); // fit regressions on normal period

// During failure
const result = rca.findRootCauses(['CPU', 'Latency'], failureData);
// Each node gets a z-score: how many σ from predicted value
```

### Key Characteristics

- **Strengths:** Interpretable z-scores, per-node evidence
- **Limitations:** Linear relationships, sensitive to outliers in training

---

## RandomWalkRCA

**Family:** Graph traversal  
**Method:** Weighted random walk with restart

Simulates random walks starting from anomalous nodes, walking upstream (toward parents). Root nodes (no incoming edges) visited most frequently are identified as root causes. Now supports seeded reproducibility.

### When to Use

- Known causal graph
- Quick screening (no training data needed)
- Need deterministic results (set seed)

### Scenario: Reproducible random walk

```typescript
import { RandomWalkRCA } from '@agentix-e/causality-analyzer-pipeline';

const rca = new RandomWalkRCA(42); // seed for reproducibility
rca.train(graph); // sets edge weights
const result = rca.findRootCauses(['CPU', 'Latency'], 10/*steps*/, 1000/*repeats*/);
// Same result every time with same seed
```

### Key Characteristics

- **Strengths:** No training needed, fast, reproducible
- **Limitations:** Edge weights uniform unless specified; heuristic confidence

---

## FPGrowthRCA

**Family:** Pattern mining  
**Method:** FP-Growth frequent itemset mining

Analyzes trace data (service invocation patterns) to find frequently co-occurring anomaly patterns. The FP-Tree structure enables efficient mining of multi-item frequent patterns.

### When to Use

- Trace data available (service invocation logs)
- Need pattern-based RCA (not metric-based)
- Suspicious patterns involving multiple services

### Scenario: Mining anomalous trace patterns

```typescript
import { FPGrowthRCA } from '@agentix-e/causality-analyzer-pipeline';

const transactions = traceData.map(trace =>
  new Set(trace.services.filter(s => s.anomalous))
);
const rca = new FPGrowthRCA(0.1); // minSupport = 10%
const result = rca.analyze(graph, transactions, abnormalTraces);
// Finds multi-service anomaly patterns
```

---

## CIRCA Pipeline

**Family:** Causal inference + scoring  
**Reference:** Li et al. (KDD 2022). *Causal Inference-Based Root Cause Analysis*

Two-stage pipeline:
1. **RHTScorer** (Regression-based Hypothesis Testing): Fits regression on normal data, scores nodes by residual deviation during failure.
2. **DAScorer** (Descendant Adjustment): Corrects scores for anomaly propagation — nodes whose anomalous parents explain their deviation get penalty.

### When to Use

- Unknown or uncertain causal graph
- Need topological correction for anomaly propagation
- Production systems with SLI-based analysis

### Scenario: KDD 2022-style analysis

```typescript
import { CausalGraph, CIRCAPipeline } from '@agentix-e/causality-analyzer-pipeline';

// graph.nodes[i] labels column i of every matrix passed to train/analyze.
const graph = new CausalGraph(['Cache', 'DB', 'Latency']);
graph.addEdge('Cache', 'DB');
graph.addEdge('DB', 'Latency');

const circa = new CIRCAPipeline(
  { aggregator: 'max', residualScale: 'mad' },
  { enabled: true, parentPenalty: 0.3, childBonus: 0.1 },
);

circa.train(graph, normalMatrix);                  // rows = timesteps, cols = graph.nodes
const result = circa.analyze(incidentMatrix, ['Latency']);
// result.rootCauses[0].name, .score (bounded, finite), .confidence (calibrated share)
// result.toJSON() slices to top 5 root causes (stable contract)
```

### Multi-metric incidents

Telemetry usually has several metrics per service. Pass one matrix per metric
family (same node layout) and let CIRCA fuse families with monotone log1p
compression and normalized weights:

```typescript
circa.trainMulti(graph, [normalLatency, normalErrorRate, normalCpu]);
const fused = circa.analyzeMulti([incLatency, incErrorRate, incCpu], ['Latency'], {
  weights: [2, 1, 1], // optional per-family weights
});
const { result, diagnostics } = circa.analyzeMultiVerbose(
  [incLatency, incErrorRate, incCpu], ['Latency']);
```

### Auditing a ranking

`analyzeVerbose` / `analyzeMultiVerbose` return per-node diagnostics (RHT raw
score, descendant-adjustment factor, residuals, final adjusted score) so hosts
can explain why a node was ranked first. All numeric outputs are finite even
under zero-variance baselines (constant series produce zero evidence).

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `rht.aggregator` | `max` | Z-score aggregation: `max`/`mean`/`sum`/`median`/`p95` |
| `rht.residualScale` | `std` | Residual dispersion estimator: `std` or `mad` |
| `rht.minResidualScale` | `1e-6` | Lower bound keeping scores finite |
| `rht.tauMax` | `5` | Maximum parent lag (retained for API compatibility) |
| `da.enabled` | `true` | Enable descendant adjustment |
| `da.threshold` | `3.0` | Z threshold for considering a node anomalous |
| `da.parentPenalty` | `0.5` | Weight applied to anomalous parent z-scores |
| `da.childBonus` | `0.3` | Weight applied to max anomalous child z-score |
| `da.scoreScale` | `10` | Scale constant of the bounded score transform |

`CIRCAPipeline.describe()` reports the engine version (`CIRCA_VERSION`),
capability flags (`supportsMultiMetric`, `supportsDiagnostics`), and confidence
semantics (`calibrated-share`).

---

## Choosing an RCA Method

| Criteria | Recommended |
|----------|------------|
| Known graph + need path-based scoring | HeuristicPathRCA |
| Known graph + need per-node z-scores | HTRCA |
| Known graph + quick screening | RandomWalkRCA |
| Trace data with anomaly patterns | FPGrowthRCA |
| Uncertain graph + topological correction | CIRCA |
| Multiple methods disagree → consensus | `FusionAnalyzer` |

[← Back to User Guide](../user-guide.md)

---

## FusionAnalyzer

**Family:** Ensemble / Multi-modal fusion

Combines RCA results from multiple modalities (metric, trace, log) into a single consolidated analysis. Three strategies available for different use cases.

### Strategies

| Strategy | Behavior | Best For |
|----------|----------|----------|
| `weighted` | Weighted average by modality confidence | Balanced integration with domain weights |
| `nested` | Metric RCA defines scope → Trace RCA refines within scope | Hierarchical analysis (coarse → fine) |
| `voting` | Majority vote across modalities | Conservative — requires cross-modal agreement |

### Scenario: Combine Metric + Trace RCA

```typescript
import { FusionAnalyzer } from '@agentix-e/causality-analyzer-pipeline';

const fusion = new FusionAnalyzer({
  strategy: 'weighted',
  weights: { metric: 0.5, trace: 0.35, log: 0.15 },
});

const consolidated = fusion.fuse(metricRCA, traceRCA, logRCA);
console.log(consolidated.rootCauses); // Top-5 across all modalities
```

### When to Use Each Strategy

| Situation | Strategy |
|-----------|----------|
| All modalities equally reliable | `weighted` with equal weights |
| Metric RCA is more trustworthy | `weighted` with high metric weight |
| Want fine-grained trace analysis within metric scope | `nested` |
| Require consensus across modalities | `voting` |

[← Back to User Guide](../user-guide.md)

---

## RobustScorer

**Family:** Statistical time-series scoring (metric-only)

Scores every service from the pre/post anomaly split of each metric column:
median shift normalized by the interquartile range (MAD/std fallback), plus
a relative dispersion floor (`minScaleFraction = 0.3`) to avoid amplifying
flat counters: shifts smaller than 30% of the baseline median map to
rawScore < 1, which keeps heavy-tailed latency columns from drowning out
multi-metric resource evidence. The default aggregation sums the per-column
normalized shifts and the default transform is `linear` (v1.3.0) — `sqrt`
and `log1p` remain optionally available for extremely spiky signals.
Downward shifts (post
median below the baseline median) are scaled by `negativeShiftWeight`
(default `0.5`, clamped to `[0, 1]`): falling resource/workload usage is
often a traffic side-effect of an upstream fault, while rising resource and
latency shifts are direct stress signatures, so
`score(s) = Σ_{c ∈ metrics(s)} raw(c) · weight(c)`.

A caller's end-to-end latency includes its callees' latency, so a
high-baseline aggregator can outrank the downstream service that actually
degraded on relative shift. `latencyHierarchyDiscount` (default `0.4`,
clamped to `[0, 1]`, `0` disables, v1.4.0) multiplies each eligible service
score by `1 - discount * baselineLatencyPercentile`, where the percentile is
the ascending rank of the service's median normal-window latency among all
scored services (ties share the average percentile). A service is exempt when
it has `latency-50` evidence and its p50 score is at least half of its p90
score (`p50Score >= 0.5 * p90Score`, or `p90Score <= 0`): a broad median
shift marks direct latency injection rather than inherited tail
amplification, so the lowest-baseline services and direct-injection victims
keep their full score.

`callHierarchyTransfer` (default `0.5`, clamped to `[0, 1]`, v1.5.0) addresses
loss/delay cases where a retrying caller's tail latency masks the root
service's own signature. When `scoreSplit`/`scoreMatrix`/`scoreSeries` receive
`{ traceTopology, faultHint }` with `faultHint` equal to `loss` or `delay` and a
non-empty directed topology, a caller with latency evidence that is not
tail-shaped (`p90Score > 0` and `p50Score > maxCallerTailRatio × p90Score`
excludes it) transfers `callHierarchyTransfer × latencyScore` to the strongest
reachable downstream candidate that has latency evidence, carries at least
`callHierarchyMinDownstreamShare` of the caller's total score and at least
`callHierarchyMinDownstreamP50Share` of its p50 score (ties break by total
score then service name). Transfers are summed in a second pass and applied
before the latency hierarchy discount, so the discount still sees the final
scores. Without topology or a matching fault hint the scorer performs the base robust
scoring unchanged. Non-finite/clamped config values fall back safely.

When several reachable downstream candidates are eligible, v1.6.0 adds a
co-movement gate (`callHierarchyMinCorrelationRatio`, default `0.5`, clamped
to `[0, 1]`, `0` disables): the caller's post-window latency series is
correlated (Pearson, at least 8 finite paired samples per matching suffix)
with each eligible candidate's matching latency series (`latencyCoMovement`);
candidates with non-positive correlation or correlation below the fraction of
the strongest candidate are dropped before ranking by latency score, total
score then name.

`loss`/`delay` incidents can also contain a brief resource pulse that ends
before the full incident median moves. `transientPeakWindowFraction` (default
`0.06`), `transientPeakWeight` (default `0.4`), `transientPeakMaxBoost`
(default `2.0`) and `transientPeakDominanceRatio` (default `1.5`) scan each
non-latency metric with a short sliding window, take the largest
window-median shift above the full-window contribution score (and above a
noise floor of `max(0.25, 5% of the base score)`), sum excess per service,
and boost only the **single dominant** service when its excess is at least
`transientPeakDominanceRatio ×` the runner-up's; the boost is
`min(transientPeakMaxBoost, transientPeakWeight × excess)`. Suppressing
non-dominant bursts keeps shared load/measurement noise from lifting an
entire cohort, and the boost applies only to `loss`/`delay` fault hints.

```typescript
import { RobustScorer } from '@agentix-e/causality-analyzer-pipeline';

const scorer = new RobustScorer({
  transform: 'linear',
  aggregation: 'sum',
  minScaleFraction: 0.3,
  negativeShiftWeight: 0.5,
  latencyHierarchyDiscount: 0.4,
  callHierarchyTransfer: 0.5,
  callHierarchyMinCorrelationRatio: 0.5,
  transientPeakWeight: 0.4,
  transientPeakMaxBoost: 2.0,
  transientPeakDominanceRatio: 1.5,
});
const result = scorer.scoreMatrix(data, columnNames, {
  splitIndex,
  traceTopology: [{ caller: 'frontend', callee: 'checkout' }],
  faultHint: 'loss',
});
console.log(scorer.describe());       // version + config fingerprint (1.6.0)
console.log(result.ranking.slice(0, 3));
```

---

## MultiSourceScorer

**Family:** Metric + trace + deterministic log fusion with conservative gating

Upgrades a metric ranking with trace latency evidence only when the metric
decision is ambiguous (or, for operation evidence, a calm metric top is an
upstream caller of a strictly downstream trace spike) **and** the trace
evidence shows an isolated spike:

| Condition | Default | Meaning |
|-----------|---------|---------|
| `ambiguousMargin` | `0.5` | metric top-1/top-2 relative margin must be below this unless the calm-caller rule applies |
| `minTraceRatio` | `2` | post/pre trace ratio must be at least this |
| `minTraceMargin` | `0.4` | relative margin between the top two trace ratios |
| `minSamplesPerWindow` | `5` | samples required in both pre and post windows |
| `bucketMs` | `60000` | bucket width used when compressing raw spans |
| `traceBucketQuantile` | `0.95` | quantile of per-minute worst-case bucket maxima used as each window's legacy robust peak |
| `traceMetricTopCalmRatio` | `2` | maximum operation ratio of the metric top for the downstream-callee relaxation |
| `traceMetricTopDominanceRatio` | `5` | minimum ratio between a non-downstream trace top and the metric top's own operation ratio for a confident-metric override |

Raw spans are compressed per minute before scoring, so peak memory stays
bounded and callers can stream spans into `bucketTraceSpans` or
`bucketTraceOperations`. Operation-level buckets split each span over the call
tree into server self time (`duration − summed child durations`, attributed to
the span's own service) and client network time (`duration − summed
different-service child durations`, attributed to the longest
different-service child's service and keyed by the client operation); spans
are linked by `(traceId, spanId, parentSpanId)`. `traceOperationShiftsFromBuckets`
computes per-operation `(postMean + 1) / (preMean + 1)` ratios in each
channel, ranks each service by `max(self ratio) × max(network ratio)`, and
requires at least `minSamplesPerWindow` spans in both windows per channel.
Operation evidence takes precedence over legacy buckets when it yields at
least one shift; legacy bucket windows use the `traceBucketQuantile` robust
peak of per-minute maximum durations. Confident metric rankings are never
overridden unless operation evidence shows either (a) the metric top's own
operation ratio below `traceMetricTopCalmRatio` and the trace top is its
strictly downstream callee in directed topology, or (b) the metric top ratio is
positive and a trace top that is not a downstream callee has an operation ratio
at least `traceMetricTopDominanceRatio` times larger (cyclic topology
additionally requires the metric top ratio to meet the calm ceiling). A trace
top that is an entry root caller (`isTraceRoot`: no incoming edges, at least
one outgoing edge) and can reach the metric top through the call topology is
rejected as an end-to-end cascade symptom, and service names are compared
canonically via `serviceTopologyKey` across metric, trace and log rankings.

Optional raw log entries are fused through the deterministic
`localizeLogRootCause` localizer (no LLM tokens):

| Condition | Default | Meaning |
|-----------|---------|---------|
| `logLookbackMs` | `300000` | how far before the split the anomaly window may start |
| `logMinBaselineMs` | `300000` | minimum baseline duration from the first log entry |
| `logTemplateWeight` | `0.5` | weight of `ln(1 + newErrorTemplates)` in the log score |
| `logLineWeight` | `0.25` | weight of `ln(1 + newErrorLines)` (frequency of novel templates) |
| `logRestartWeight` | `3` | weight of the restart signature factor |
| `logMinRestartLines` | `2` | restart lines needed for the full restart factor |
| `logMinScore` | `1.5` | minimum log top-1 score required for an override |
| `logMinMargin` | `0.5` | minimum log top-1/top-2 margin required for an override |
| `logDownstreamMarginDiscount` | `0.1` | margin discount when the log top is a downstream callee of the baseline top |
| `logDownstreamMinScore` | `0.5` | lower score threshold for a downstream callee whose margin meets the undiscounted `logMinMargin` |
| `logConsensusVeto` | `true` | veto log overrides when trace evidence corroborates the metric top-1 with ratio >= `minTraceRatio` |
| `logRequireRestartForOverride` | `true` | require restart evidence (or a downstream topology relation) before replacing a different baseline top-1 |
| `logRouteLatencyWeight` | `2` | weight of access-log route latency attributed to a callee through topology |
| `logRouteLatencyMinRatio` | `1.5` | minimum post/baseline median route duration ratio |
| `logRouteLatencyMinDeltaMs` | `100` | minimum absolute median route duration increase (ms) |
| `logRouteLatencyMinSamples` | `5` | minimum baseline and anomaly samples per route |

Log entries are split at
`max(splitTimeMs - logLookbackMs, firstTimestamp + logMinBaselineMs)`.
Error messages are normalized into templates (UUID/hex placeholders, two
passes of JSON object/array collapsing to `<JSON>`/`<ARR>`, double-quoted
strings to `<S>`, then numbers to `<N>`), and services are scored by
`logTemplateWeight * ln(1 + newErrorTemplates) +
logLineWeight * ln(1 + newErrorLines) + logRestartWeight * restartFactor +
routeLatencyScore`, where `routeLatencyScore` is the maximum over routes of
`logRouteLatencyWeight × ln(postMedian / preMedian)` for access-log lines
(`METHOD /path STATUS DURATION ms`) whose leading path segment names the sole
callee reachable by a directed edge from the logging service in
`routeTopology` (config fields `routeLatencyWeight`, `routeLatencyMinRatio`,
`routeLatencyMinDeltaMs`, `routeLatencyMinSamples`), and where
`restartFactor` is `1` for at least `logMinRestartLines`
startup/shutdown banner lines (including SIGTERM/SIGKILL/OOM kills), `0.5`
for one, else `0`. A log ranking replaces the metric+trace ranking only when
it clears both log thresholds: score ≥ `logMinScore` with margin ≥
`logMinMargin - logDownstreamMarginDiscount` (discounted when the log top is
a downstream callee of the baseline top, clamped at 0), or — for a downstream
callee — score ≥ `logDownstreamMinScore` with margin ≥ the undiscounted
`logMinMargin`. The baseline must also not be protected by cross-source
consensus (canonical metric top-1 equal to canonical trace top-1 with a
corroborating trace ratio >= `minTraceRatio`), and — when
the log top differs from the baseline top — the log top shows restart
evidence or is a downstream callee of the baseline top in the supplied call
topology. The recursive metric+trace evaluation inside log gating receives
the same topology, so log evidence cannot bypass the root-cascade gate.
Route-only evidence (no restart or novel-error contribution) is admitted as a
resolution for ambiguous metric rankings (`metricMargin < ambiguousMargin`):
in that case it may replace a different baseline top even when the log top is
upstream of the baseline top, and it bypasses the restart/consensus vetoes;
it never overrides a confident metric leader. Pass the optional seventh
`routeTopology` argument to `score()` to supply a static call graph for route
attribution when trace-derived topology is absent.

Optional directed call topology (`TraceTopology`, an array of
`{ caller, callee }` edges) resolves disagreement causally. When the baseline
top calls the log top, the log top is the downstream callee and wins (either
with a `logDownstreamMarginDiscount` reduction on the required log margin or
through the lower `logDownstreamMinScore` score bar at the undiscounted
margin); when
the log top calls the baseline top, the log top is an upstream cascade
symptom and the baseline is kept. Bidirectional reachability or no path falls
back to consensus. `resolveGrpcPeerService` extracts a peer service from gRPC
operation names (`hipstershop.CartService/GetCart` → `cartservice`),
`serviceTopologyKey` normalizes names, `isTraceRoot` identifies entry caller
roots and `isTraceReachable` runs a deterministic BFS over the edges.
`scripts/export-rcaeval-traces.py` prefers gRPC operation-path edges when
present, otherwise derives cross-service caller→callee edges from the
`parentSpanID` hierarchy, and optionally exports the operation-level call-tree
bucket JSON (`{caseId: {service: {operation: [[ts, selfSum, selfCount,
netSum, netCount], ...]}}}`) consumed as the sixth argument of `score()` /
`--trace-operations` in the benchmark runner. Ties break by service name
(code-point order), keeping results deterministic.

```typescript
import {
  MultiSourceScorer,
  bucketTraceSpans,
  bucketTraceOperations,
  traceShiftsFromBuckets,
  traceOperationShiftsFromBuckets,
  localizeLogRootCause,
  normalizeLogTemplate,
  isTraceRoot,
} from '@agentix-e/causality-analyzer-pipeline';

const buckets = bucketTraceSpans(spans, 60_000);        // TraceBuckets
const opBuckets = bucketTraceOperations(spans, 60_000); // TraceOperationBuckets
const shifts = traceShiftsFromBuckets(buckets, splitTimeMs, 5, 60_000, 0.95);
const opShifts = traceOperationShiftsFromBuckets(opBuckets, splitTimeMs, 5, 60_000);
const logEvidence = localizeLogRootCause(logs, splitTimeMs);

const scorer = new MultiSourceScorer({ ambiguousMargin: 0.5, minTraceRatio: 2 });
const topology = [{ caller: 'frontend', callee: 'cartservice' }];
const fused = scorer.score(result.ranking, buckets, splitTimeMs, logs, topology, opBuckets, topology);
console.log(
  fused.ranking, fused.source, fused.overridden,
  fused.logTop, fused.logTopologyRelation, fused.reason,
);
```

`score()` returns the final `ranking`, whether it was `overridden`,
`source` (`metric` / `trace` / `log` / `none`), the margins used by the gate,
all `traceShifts`, optional `traceOperationShifts` (present when operation
buckets yielded shifts), optional `logTop` / `logMargin` / `logEvidence` /
`logTopologyRelation` (`downstream` / `upstream` / `null`), and a
human-readable `reason` for audits. Without `logs` the call is identical to
the metric + trace fusion contract; without operation buckets the legacy
bucket contract is unchanged.

The same fusion is available through the high-level agent API by passing
`traceBuckets` and/or `logs` together with `splitTimeMs`:

```typescript
const diagnosis = agent.diagnoseMetrics(data, columnNames, {
  splitIndex,
  skipGraph: true,
  traceBuckets: buckets,
  splitTimeMs,
  logs,                       // optional LogEntry[] for deterministic log evidence
  traceTopology: topology,    // optional directed caller -> callee edges
  multiSourceConfig: { ambiguousMargin: 0.5 },
});
console.log(diagnosis.ranking[0], diagnosis.multiSource);
```

`diagnosis.multiSource` (`overridden`, `source`, `metricTop`, `traceTop`,
optional `logTop` / `logMargin` / `logTopologyRelation`, `reason`) is present whenever fusion ran, so
callers can audit which modality produced the top-1.

---

## LLM Service Adjudication

**Family:** Optional LLM reranking (provider-agnostic)

`LLMServiceAdjudicator` asks a configured `LLMProvider` to choose among the
top statistical candidates when the metric margin is small. The prompt only
contains candidate metadata (service name, score, share, top metric
contributions, and the pre/post window medians of those metrics when the
caller supplies them) — never raw series or ground-truth labels. Any provider
failure, non-JSON response or out-of-list choice falls back to the
statistical top-1 with `usedFallback: true`, so the component can only be as
harmful as the model output it is allowed to accept.

Overrides must also clear the shared evidence guard described below (rising
evidence, peak-raw dominance when no rising evidence exists, and the
`loss`/`delay` broad-vs-tail median check); otherwise the proposal is
rejected and the leader is kept (`usedFallback: true`). The prompt itself is
fault-aware: candidate 1 is kept unless another candidate
shows clearly stronger direct metric evidence, overrides cannot be justified
by a guessed call direction, network faults (`loss`, `delay`) weight
latency/error evidence over resource counters, and resource faults (`cpu`,
`mem`, `diskio`) weight the matching own-resource metric.

Latency candidates can carry a `CandidateLatencyEvidence` summary (median
normal-window baseline, baseline percentile, p50/p90 medians with absolute
deltas, and a `broad`-vs-`tail` pattern) so the model sees that a caller
inherits callee latency: a larger relative raw score on a high-baseline caller
is not by itself direct-injection evidence, and the prompt explicitly warns
against that inference. An override must clear the shared guard: when the
leader has rising (or direction-unknown) evidence, the chosen candidate's
strongest rising single-metric `rawScore` must at least match it
(`minEvidenceRatio`, default `1`) — the peak-raw floor is then not required
because the leader's peak raw may come from a downward shift; when the leader
has no rising evidence, the chosen candidate needs either rising evidence or
peak-raw dominance (`minEvidenceRatio`). For `loss`/`delay` faults a `tail`
candidate cannot displace a `broad` leader unless its absolute p50 increase is
larger, and an upstream caller cannot displace a rising downstream callee
through call topology. Code-fault hints (`f1`–`f5`, `code`, `code-*`) add
`risingRaw`, verified candidate topology edges and propagated-symptom rules to
the prompt and a stricter guard: upstream callers cannot displace a
downstream leader, downstream-callee overrides need rising direct
(non-latency) self-evidence, and overriding a downward-dominated leader needs
direct rising evidence of at least `codeFaultDownwardLeaderMinRatio`
(default `0.75`) times the leader peak. Other faults keep the original prompt
and omit `risingRaw`/topology lines. When `reasoning: true` (the strong tier),
the adjudicator runs a
propose-and-audit protocol: after the first-pass selection, a second call
compares the statistical leader directly against a challenger — the
first-pass pick when it differs from the leader, otherwise the candidate with
the strongest rising raw evidence that clears the guard — and confirms or
revises the choice. The audit is skipped when no challenger could change the
guarded decision; malformed or failed audits restore the leader with
`usedFallback: true`, and a truncated audit verdict retries once at
`min(2048, maxTokens * 2)`. This keeps reasoning-tier overrides bounded in
both risk and token cost.

Completion budgets adapt to model capability: 220 tokens for chat models and
1,024 tokens when `reasoning` is enabled, because reasoning tokens consume
the same completion budget. If a reply is truncated (`finishReason ===
'length'`) and does not contain valid JSON, the adjudicator retries once at
`min(2048, maxTokens * 2)` and sums usage across both calls. An explicit
`maxTokens` above 2,048 disables the retry so cost caps stay strict.

```typescript
import { LLMServiceAdjudicator, createLLMProvider } from '@agentix-e/causality-analyzer-pipeline';

const provider = createLLMProvider({ provider: 'deepseek', tier: 'strong' });
const adjudicator = new LLMServiceAdjudicator({
  provider,
  maxCandidates: 5,
  maxMetricsPerCandidate: 3,
  codeFaultDownwardLeaderMinRatio: 0.75,
  reasoning: true,         // defaults to a 1,024-token completion budget
});

if (adjudicator.isConfigured) {
  const decision = await adjudicator.adjudicate({
    candidates,              // top statistical candidates, best first
    system: 'TrainTicket',
    faultHint: 'code',
  });
  console.log(decision.service, decision.confidence, decision.usedFallback, decision.usage);
}
```

`buildAdjudicationMessages(input, maxCandidates, maxMetricsPerCandidate)` is
exported for prompt inspection and token-budget tests without a network call.
The benchmark runner (`benchmark/run-rcaeval-llm.ts`) records each decision's
`llmConfidence` and `llmRationale` in its JSON report so overrides can be
audited alongside the statistical ranking. Providers are pluggable
(`deepseek`, `zhipu`, `openai-compatible`) and API keys are read from
environment variables only.

[← Back to User Guide](../user-guide.md)

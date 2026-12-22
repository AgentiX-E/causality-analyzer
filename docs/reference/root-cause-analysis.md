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

# Model Evaluation & Validation

## Mechanism Fit (R²)

Evaluates how well each causal mechanism explains its target variable. Uses OLS-based R² (coefficient of determination):

R² = 1 − SS_res / SS_tot

where SS_res is the residual sum of squares from the fitted SCM, and SS_tot is the total sum of squares from the mean.

### Scenario: "Which causal relationships are well-modeled?"

```typescript
import { evaluateMechanismR2 } from '@agentix-e/causality-analyzer-pipeline';

const r2s = evaluateMechanismR2(scm, data, nodeMap);
for (const [node, r2] of r2s) {
  console.log(`${node}: R²=${r2.toFixed(3)}`);
  if (r2 < 0.3) console.log('  → Consider nonlinear mechanism');
  if (r2 < 0) console.log('  → Model worse than mean — check graph structure');
}
```

---

## Mechanism Fit (MSE)

Mean Squared Error per mechanism — lower is better.

```typescript
import { evaluateMSE } from '@agentix-e/causality-analyzer-pipeline';

const mses = evaluateMSE(scm, data, nodeMap);
```

---

## Auto Mechanism Assignment

Automatically assigns the best mechanism type to each node based on linear R².

```typescript
import { autoAssignMechanisms } from '@agentix-e/causality-analyzer-pipeline';

const assignments = autoAssignMechanisms(graph, data, nodeNames);

// For PNL-assigned nodes, use fitLogisticPNL
import { fitLogisticPNL } from '@agentix-e/causality-analyzer-pipeline';
for (const [node, info] of assignments) {
  if (info.type === 'postnonlinear') {
    const pnl = fitLogisticPNL(data, nodeIdx, parentIdx);
  }
}
```

### Assignment Rules

| R² Range | Mechanism Type | Why |
|----------|---------------|-----|
| > 0.7 | Linear (AdditiveNoise) | Linear model fits well |
| 0.3 – 0.7 | PostNonlinear (sigmoid) | Some nonlinearity — logistic transform helps |
| < 0.3 | Empirical | Linear model fails — use non-parametric |

---

## Graph Falsification

Tests whether a causal graph is consistent with the data using conditional independence tests with Bonferroni correction.

### Scenario: "Is my manually specified graph correct?"

```typescript
import { falsifyGraph, lmcFalsification } from '@agentix-e/causality-analyzer-pipeline';

// Global falsification
const result = falsifyGraph(graph, data, nodeNames);
if (result.falsified) {
  console.log('Missing edges:', result.missingEdges);
  console.log('Spurious edges:', result.spuriousEdges);
}

// Per-node Markov condition check
const lmc = lmcFalsification(graph, data, nodeNames);
for (const [node, r] of lmc) {
  if (r.violated) console.log(`${node}: LMC violated — graph may be incorrect`);
}
```

---

## Bootstrap Confidence Intervals

Provides uncertainty quantification for any ATE estimator.

### Scenario: "How precise is my effect estimate?"

```typescript
import { bootstrapATE, bootstrapATEParallel } from '@agentix-e/causality-analyzer-pipeline';

// Sequential
const ci = bootstrapATE(data, d => adjustBackdoor(g, 'T', 'Y', d, idx).ate, 200, 0.05, 42);
console.log(`ATE: ${ci.ate.toFixed(3)} [${ci.ciLow.toFixed(3)}, ${ci.ciHigh.toFixed(3)}]`);

// Parallel (multi-threaded)
const ciPar = await bootstrapATEParallel(data, estimator, 400, 4, 0.05, 42);
```

### For RCA Scores

```typescript
import { bootstrapRCA } from '@agentix-e/causality-analyzer-pipeline';

const rcaCI = bootstrapRCA(scm, observations, 200, 0.05, 42);
for (const [node, ci] of rcaCI) {
  console.log(`${node}: ${ci.mean.toFixed(3)} [${ci.ciLow.toFixed(3)}, ${ci.ciHigh.toFixed(3)}]`);
}
```

---

## Feature Importance

### Parent Relevance

Shapley-based quantification of each parent's contribution to predictions.

```typescript
import { parentRelevance } from '@agentix-e/causality-analyzer-pipeline';

const relevance = parentRelevance(graph, data, nodeNames, 'Latency', 42);
// { 'CPU': 0.65, 'DiskIO': 0.25, 'Memory': 0.10 }
// → CPU is the dominant predictor of Latency
```

### Arrow Strength

Regression-based edge strength: |β_edge| / Σ|β_incoming|

```typescript
import { arrowStrength } from '@agentix-e/causality-analyzer-pipeline';

const strengths = arrowStrength(graph, data, nodeNames);
// { 'Memory→CPU': 0.8, 'CPU→Latency': 0.65, 'Memory→Latency': 0.35 }
```

---

## Distribution Change Attribution

When the distribution of observations shifts, attributes the shift to specific mechanisms.

```typescript
import { distributionChangeRobust, changeAttributionCI } from '@agentix-e/causality-analyzer-pipeline';

const attrib = distributionChangeRobust(scm, before, after);
for (const [node, a] of attrib) {
  console.log(`${node}: ${(a.contribution * 100).toFixed(1)}% of total shift`);
}

// With confidence intervals
const ci = changeAttributionCI(scm, before, after, 200, 42);
```

---

## Deterministic Causal Evaluation (`evaluate`)

The deterministic evaluation bundle scores any causal adapter against a
labelled **probe matrix** and writes a verifiable **evidence artifact**. It is
fail-closed, provider-agnostic and reproducible byte-for-byte: the same matrix
and adapter always produce the same artifact, digest and trace.

The engine knows only three things: graphs and datasets, labelled expectations,
and an adapter interface. Causal discovery and scoring live behind the
`CausalEvaluationAdapter` contract, so DeepSeek, Zhipu or any in-house
implementation can be evaluated without engine changes. Adding a new probe
requires editing a probe-matrix JSON file — no core code changes.

### CLI Usage

```bash
# Run the built-in probe matrix (14 cases) with the reference adapter
npx --package @agentix-e/causality-analyzer-pipeline causal-analyzer evaluate \
  --artifact evaluation-evidence.json

# Run a custom probe matrix
causal-analyzer evaluate my-matrix.json --artifact out/evidence.json

# Override metric thresholds
causal-analyzer evaluate --thresholds thresholds.json --artifact out/evidence.json

# Plug in a custom adapter (ES module exporting default or `adapter`)
causal-analyzer evaluate --adapter ./my-adapter.mjs --artifact out/evidence.json
```

| Flag | Default | Meaning |
|---|---|---|
| `[matrix.json]` | built-in `core-probe-matrix.v1.json` | Probe matrix to evaluate |
| `--artifact <path>` | `evaluation-evidence.json` | Output evidence artifact (parent directories created) |
| `--thresholds <path>` | matrix `thresholds` | Threshold map overriding the matrix gates |
| `--adapter <module>` | reference PC + deviation adapter | ES module exporting `default` or `adapter` implementing `CausalEvaluationAdapter` |

Exit code is `0` when the bundle is accepted (`passed === total` and all metric
thresholds pass) and `1` otherwise. The artifact is still written on rejection
so failures are inspectable. Validation and determinism failures print
`EvaluationError[<CODE>]: <message>` to stderr and exit `1`.

```json
// thresholds.json — at least one bound per metric dimension
{
  "directionAccuracy": { "min": 0.99 },
  "precisionAtK": { "min": 0.99, "max": 1 },
  "recallAtK": { "min": 0.6 },
  "mrr": { "min": 0.99 },
  "ndcgAtK": { "min": 0.99 }
}
```

### Metrics

All metrics are pure functions over ranked predictions, rounded to 6 decimal
places with half-up rounding (`roundMetric`). Ties are broken by candidate name
in ascending lexicographic order (`rankByDescendingScore`).

| Dimension | Definition |
|---|---|
| `directionAccuracy` | Fraction of `expected.orientations` predicted with the exact `source -> target` direction |
| `precisionAtK` | `|top-k ∩ expected.ranking| / k` (k = `min(rankingK, ranking length)`) |
| `recallAtK` | `|top-k ∩ expected.ranking| / |expected.ranking|` |
| `mrr` | Reciprocal rank of the first expected candidate in the predicted ranking |
| `ndcgAtK` | Discounted cumulative gain with binary relevance and `log2(rank + 1)` discount, normalized by ideal DCG |

The built-in matrix requires `directionAccuracy >= 0.99`, `precisionAtK >= 0.99`,
`recallAtK >= 0.6`, `mrr >= 0.99`, `ndcgAtK >= 0.99` and passes `14/14` probe
cases (2 orientation, 1 ranking, 3 structural invariants, 8 fail-closed edge
cases), including the labelled error codes.

### Adapter Contract

```typescript
import type { CausalEvaluationAdapter } from '@agentix-e/causality-analyzer-pipeline';

const adapter: CausalEvaluationAdapter = {
  id: 'my-adapter',
  version: '1.0.0',
  predict(input) {
    // Return orientation labels (`src->tgt`) and/or a full candidate ranking.
    return { orientations: ['X->Z'], ranking: ['svc-c', 'svc-a', 'svc-b'] };
  },
};
export default adapter;
```

Predictions are validated before scoring: duplicated pairs, unknown graph
nodes, self-loops, non-candidate pairs, duplicated/unranked/unknown candidates
and missing expected outputs fail closed with typed error codes. The built-in
`ReferenceProbeAdapter` runs PC (`alpha = 0.05`, stable mode) for orientation
probes and ranks candidates by maximum relative deviation from the first
dataset row for ranking probes.

### Probe Matrix Schema

Matrices are validated with zod (`.strict()`), reject duplicate case IDs and
require expectations to reference only nodes, pairs and error codes that exist
in the case input.

```json
{
  "schemaVersion": "1.0.0",
  "matrixId": "core-probe-matrix",
  "epoch": 1,
  "rankingK": 2,
  "thresholds": { "directionAccuracy": { "min": 0.99 } },
  "cases": [
    {
      "id": "my-new-probe",
      "group": "orientation",
      "description": "Optional human-readable rationale",
      "input": {
        "graph": { "nodes": ["X", "Y"], "edges": [] },
        "dataset": { "columns": ["X", "Y"], "rows": [[0, 1], [1, 3]] },
        "pairs": [{ "left": "X", "right": "Y" }]
      },
      "expected": { "orientations": [{ "source": "Y", "target": "X" }] }
    }
  ]
}
```

Supported expectations: `orientations`, `ranking` (candidates + order),
`invariant` (`single_node`, `no_edges`, `component_count`), and `errorCode`
(asserts fail-closed rejection of an invalid case). Cases are executed in
ascending `id` order and each case carries a step-by-step trace of
`{ stage, allow, orientation?, code }`.

### Evidence Artifact & Double-Run Gate

The artifact contains `schemaVersion`, `matrixId`, `epoch`, `matrixDigest`,
`adapter { id, version }`, `accepted`, `summary { total, passed, failed,
expectedErrors, unexpectedAllows }`, grouped counts, per-case pass/fail with
traces, `thresholds` results, `metrics` and a content `digest`. Serialization
is canonical JSON (sorted keys, two-space indent, trailing newline).

`runEvaluationWithDoubleRun(matrix, adapter)` evaluates the matrix twice and
compares the serialized bytes and digests; any difference throws
`EvaluationError('NON_DETERMINISTIC')`. `verifyEvidenceArtifact(raw, matrix)`
rejects tampered or stale artifacts:

- `schemaVersion` mismatch → `UNSUPPORTED_SCHEMA_VERSION`
- matrix `epoch` mismatch → `STALE_EPOCH`
- `matrixId` or `matrixDigest` mismatch → `DIGEST_MISMATCH`
- recomputed content digest mismatch (after removing `digest`) → `DIGEST_MISMATCH`

### Ablation Protocol

`runAblationProtocol` compares a baseline and a candidate arm through the same
probe matrix and returns a deterministic `keep | revert` decision with reasons
(`candidate_not_accepted`, `regression:<dimension>`,
`insufficient_improvement`). Deltas are rounded with `roundMetric`
(`candidate - baseline`). Any feature flag declared `wired: false`, missing
from an arm, or not boolean throws `EvaluationError('UNWIRED_FEATURE_FLAG')`
so an unimplemented flag can never be reported as a measured contribution.

### Error Taxonomy

All validation, numeric and determinism failures throw `EvaluationError` with
one of 20 stable codes (usable by callers without parsing messages):

| Code | Raised when |
|---|---|
| `INVALID_SCHEMA` | Matrix/threshold/schema shape invalid, duplicate IDs, bad dataset shape |
| `INVALID_THRESHOLD` | Threshold outside `[0, 1]`, `min > max`, or empty threshold entry |
| `INVALID_PARAMETER` | Invalid API parameter (e.g. mismatched metric availability between arms) |
| `NON_FINITE_NUMBER` | `NaN` / `±Infinity` in numeric inputs or canonical JSON |
| `ZERO_VARIANCE` | All values in a dataset column are identical |
| `ZERO_DENOMINATOR` | Metric denominator is zero |
| `SINGULAR_INPUT` | Dataset has fewer rows than columns or a singular correlation matrix |
| `DEGENERATE_GRAPH` | Graph has no nodes or otherwise cannot be evaluated |
| `UNKNOWN_NODE` | Edge, pair or expectation references an undeclared node |
| `DUPLICATE_EDGE` | Graph contains the same directed edge twice |
| `CYCLIC_GRAPH` | Graph is not a DAG |
| `DUPLICATE_RANKING` | Adapter ranking repeats a candidate |
| `INCOMPLETE_RANKING` | Adapter ranking omits declared candidates |
| `UNKNOWN_CANDIDATE` | Adapter ranking contains an undeclared candidate |
| `ADAPTER_ERROR` | Adapter output invalid or adapter module has no export |
| `NON_DETERMINISTIC` | Two evaluation runs differ in bytes or digest |
| `UNSUPPORTED_SCHEMA_VERSION` | Matrix evidence uses an unsupported schema version |
| `STALE_EPOCH` | Evidence artifact was produced for a different matrix epoch |
| `DIGEST_MISMATCH` | Matrix ID/digest or evidence content digest mismatch |
| `UNWIRED_FEATURE_FLAG` | Ablation references a flag that is not actually wired |

### Schema Versioning

`PROBE_MATRIX_SCHEMA_VERSION`, `EVIDENCE_SCHEMA_VERSION` and
`ABLATION_REPORT_SCHEMA_VERSION` are all `1.0.0`. Validation is strict equality:
unknown versions fail with `UNSUPPORTED_SCHEMA_VERSION` instead of being
silently coerced. Any incompatible shape change requires a major bump and a
new versioned JSON file (`core-probe-matrix.v2.json`); additive, optional
fields remain backward-compatible within `1.x`.

### Verification in Process Tests

The bundle is verified by real multi-process tests: the CLI runs twice as
separate child processes and the two artifacts must be byte-identical; a second
suite starts `causal-analyzer serve` with real mTLS fixtures (CA, server and
client certificates) and connects over a real TLS socket, confirming valid
clients succeed and missing or rogue certificates are rejected at handshake.

---

[← Back to User Guide](../user-guide.md)

/**
 * CIRCA Algorithm: RHTScorer + DAScorer.
 *
 * Based on "Causal Inference-Based Root Cause Analysis for Online Service
 * Systems with Intervention Recognition" (Li et al., KDD 2022).
 *
 * RHTScorer: Regression-based Hypothesis Testing — fits regression
 * models X = f(parents(X)) on normal data, then scores nodes by
 * residual deviation during the incident window.
 *
 * DAScorer: Descendant Adjustment — corrects scores for anomaly
 * propagation effects. Nodes whose anomalous parents explain their
 * anomaly get their scores reduced. Nodes with anomalous children
 * whose scores exceed threshold get bonus points.
 *
 * Robustness contract (issue #35):
 * - Every numeric field returned by the public API is finite for any
 *   finite input matrix. Constant (zero-variance) baselines yield zero
 *   evidence instead of NaN/Infinity.
 * - `score` is a bounded, monotone [0, 1) summary of adjusted evidence.
 * - `confidence` is a calibrated probability-like share: the node's
 *   score divided by the sum of all node scores (uniform when all
 *   evidence is zero). It is comparable across candidates and across
 *   runs. The raw RHT tail probability is exposed in diagnostics as
 *   `rhtConfidence` and in `evidence[0].metadata` for auditability.
 * - Ranking tie-break order is deterministic: score descending, then
 *   topological layer (roots first), then node name ascending.
 *
 * @packageDocumentation
 */

import { CONSTANTS } from '../constants.js';
import { CausalGraph } from '../graph/causal-graph.js';
import type { RootCause, RootCausePath, RCAResult, Evidence } from '@agentix-e/causality-analyzer-core';
import { solveLinearSafe, normalTail } from '@agentix-e/causality-analyzer-core';

// ── Version / handshake ───────────────────────────────────────────────

/** CIRCA implementation version, reported by `CIRCAPipeline.describe()`. */
export const CIRCA_VERSION = '1.2.0';

// ── Types ─────────────────────────────────────────────────────────────

export type RHTAggregator = 'max' | 'mean' | 'sum' | 'median' | 'p95';

export interface RHTConfig {
  /** Maximum time lag for parent inclusion (τ_max). Retained for API compatibility. */
  tauMax: number;
  /** Aggregation method for residual z-scores. */
  aggregator: RHTAggregator;
  /** Residual dispersion estimator from the normal window (default: `std`). */
  residualScale: 'std' | 'mad';
  /** Lower bound applied to residual scale to keep scores finite (default: 1e-6). */
  minResidualScale: number;
}

export interface DAConfig {
  /** Threshold for considering a node as "potentially anomalous". */
  threshold: number;
  /** Whether to apply descendant adjustment. */
  enabled: boolean;
  /** Weight applied to anomalous parent z-scores (default: 0.5). */
  parentPenalty: number;
  /** Weight applied to the max anomalous child z-score (default: 0.3). */
  childBonus: number;
  /** Scale constant of the bounded score transform (default: 10). */
  scoreScale: number;
}

/** Per-node intermediate values for auditing a CIRCA ranking. */
export interface CIRCADiagnostic {
  name: string;
  /** Aggregated RHT residual z-score (finite, >= 0). */
  rhtZScore: number;
  /** Raw RHT tail probability 1 − 2·Φ(−|z|) in [0, 1] (may saturate at 1). */
  rhtConfidence: number;
  /** Penalty subtracted for anomalous parents. */
  parentPenalty: number;
  /** Bonus added for anomalous children. */
  childBonus: number;
  /** Adjusted evidence before the bounded score transform (>= 0). */
  adjustedScore: number;
  /** Bounded monotone score in [0, 1). */
  score: number;
  /** Calibrated probability-like share across all candidates (sums to 1). */
  confidence: number;
  /** Topological layer (0 = root layer). */
  topologicalLayer: number;
  /** Final 1-based rank. */
  rank: number;
  /** Residual scale used by the node model (0 when the baseline was constant). */
  residualScale: number;
  /** Whether the residual baseline had zero variance (zero-evidence fallback). */
  zeroVariance: boolean;
}

/** Full diagnostic payload from `analyzeVerbose()` / `lastDiagnostics`. */
export interface CIRCADiagnostics {
  nodes: CIRCADiagnostic[];
  /** Whether every returned numeric value is finite. */
  finite: boolean;
  /** Whether descendant adjustment was applied. */
  descendantAdjustment: boolean;
  /** Weights used for multi-metric fusion; empty for single-family analysis. */
  metricWeights: number[];
}

export interface CIRCAVerboseResult {
  result: RCAResult;
  diagnostics: CIRCADiagnostics;
}

/** Multi-metric input: one matrix [time][node] per metric family. */
export type MetricFamily = number[][];

export interface MultiMetricOptions {
  /** Per-family weights; normalized internally. Defaults to uniform. */
  weights?: number[];
  /** Optional family names surfaced in diagnostics metadata. */
  names?: string[];
}

export interface CIRCADescribe {
  algorithm: 'circa';
  version: string;
  supportsMultiMetric: boolean;
  aggregator: RHTAggregator;
  descendantAdjustment: boolean;
  scoreScale: number;
  confidenceSemantics: 'calibrated-share';
}

interface NodeModel {
  coef: number[];
  intercept: number;
  residualStd: number;
  parentIndices: number[];
  zeroVariance: boolean;
  scaleSource: 'std' | 'mad' | 'none';
}

// ── Numeric helpers ───────────────────────────────────────────────────

function medianValue(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function quantileValue(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0]!;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

function finiteOrZero(value: number): number {
  return Number.isFinite(value) ? value : 0;
}

// ── RHTScorer ───────────────────────────────────────────────────────

export class RHTScorer {
  private graph: CausalGraph | null = null;
  private models = new Map<string, NodeModel>();
  readonly config: RHTConfig;

  constructor(config: Partial<RHTConfig> = {}) {
    this.config = {
      tauMax: config.tauMax ?? 5,
      aggregator: config.aggregator ?? 'max',
      residualScale: config.residualScale ?? 'std',
      minResidualScale: config.minResidualScale ?? 1e-6,
    };
  }

  /** Whether the scorer has been trained on a graph + baseline. */
  get isTrained(): boolean {
    return this.graph !== null;
  }

  /** Train regression models for each node given its parents. */
  train(graph: CausalGraph, normalData: number[][]): void {
    this.graph = graph;
    this.models.clear();
    const nodes = [...graph.nodes];
    const nodeMap = new Map(nodes.map((n, i) => [n, i]));
    const n = normalData.length;

    for (const node of nodes) {
      const parents = graph.parents(node);
      const nodeIdx = nodeMap.get(node)!;
      const pIdx = parents.map(p => nodeMap.get(p)!);

      if (parents.length === 0) {
        const vals: number[] = [];
        for (let r = 0; r < n; r++) {
          const v = normalData[r]?.[nodeIdx];
          if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
        }
        const mean = vals.length > 0 ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
        const residualStd = this.computeScale(vals, mean);
        this.models.set(node, {
          coef: [],
          intercept: finiteOrZero(mean),
          residualStd: residualStd.scale,
          parentIndices: [],
          zeroVariance: residualStd.zeroVariance,
          scaleSource: residualStd.source,
        });
        continue;
      }

      // OLS regression X = β₀ + Σ βᵢ·parentᵢ + ε. A row is used only if the
      // target and every parent are finite, keeping XtX and Xty consistent.
      const k = parents.length;
      const XtX: number[][] = [];
      for (let i = 0; i < k; i++) XtX.push(new Array<number>(k).fill(0));
      const Xty: number[] = new Array<number>(k).fill(0);
      let ySum = 0;
      let validN = 0;
      const xSums: number[] = new Array<number>(k).fill(0);

      for (let r = 0; r < n; r++) {
        const row = normalData[r];
        if (!row) continue;
        const y = row[nodeIdx];
        if (typeof y !== 'number' || !Number.isFinite(y)) continue;
        let rowValid = true;
        const xRow: number[] = new Array<number>(k).fill(0);
        for (let i = 0; i < k; i++) {
          const x = row[pIdx[i]!];
          if (typeof x !== 'number' || !Number.isFinite(x)) {
            rowValid = false;
            break;
          }
          xRow[i] = x;
        }
        if (!rowValid) continue;

        ySum += y;
        validN++;
        for (let i = 0; i < k; i++) {
          const xi = xRow[i]!;
          xSums[i] = xSums[i]! + xi;
          Xty[i] = Xty[i]! + xi * y;
          for (let j = 0; j < k; j++) XtX[i]![j] = XtX[i]![j]! + xi * xRow[j]!;
        }
      }

      const yMean = validN > 0 ? ySum / validN : 0;
      const xMeans = xSums.map(s => (validN > 0 ? s / validN : 0));

      // Solve with a tiny ridge fallback when the design matrix is singular.
      let coef = solveLinearSafe(XtX, Xty).solution;
      if (!coef) {
        const ridged = XtX.map((row, i) => row.map((v, j) => (i === j ? v + 1e-8 : v)));
        coef = solveLinearSafe(ridged, Xty).solution;
      }
      const safeCoef = (coef ?? new Array<number>(k).fill(0)).map(finiteOrZero);
      const intercept = finiteOrZero(yMean - safeCoef.reduce((s, c, i) => s + c * xMeans[i]!, 0));

      const residuals: number[] = [];
      for (let r = 0; r < n; r++) {
        const row = normalData[r];
        if (!row) continue;
        const y = row[nodeIdx];
        if (typeof y !== 'number' || !Number.isFinite(y)) continue;
        let allParentsFinite = true;
        let pred = intercept;
        for (let i = 0; i < k; i++) {
          const x = row[pIdx[i]!];
          if (typeof x !== 'number' || !Number.isFinite(x)) {
            allParentsFinite = false;
            break;
          }
          pred += safeCoef[i]! * x;
        }
        if (!allParentsFinite) continue;
        residuals.push(y - pred);
      }

      const resMean = residuals.length > 0 ? residuals.reduce((s, v) => s + v, 0) / residuals.length : 0;
      const scale = this.computeScale(residuals, resMean, k + 1);

      this.models.set(node, {
        coef: safeCoef,
        intercept,
        residualStd: scale.scale,
        parentIndices: pIdx,
        zeroVariance: scale.zeroVariance,
        scaleSource: scale.source,
      });
    }
  }

  /** Score nodes by finite residual z-scores in the incident window. */
  score(anomalyData: number[][]): Map<string, { zScore: number; confidence: number }> {
    const scores = new Map<string, { zScore: number; confidence: number }>();
    if (!this.graph) return scores;

    const nodes = [...this.graph.nodes];
    const nodeMap = new Map(nodes.map((n, i) => [n, i]));
    const n = anomalyData.length;

    for (const node of nodes) {
      const model = this.models.get(node);
      if (!model) continue;
      const nodeIdx = nodeMap.get(node)!;

      const zScores: number[] = [];
      for (let r = 0; r < n; r++) {
        const row = anomalyData[r];
        if (!row) continue;
        const actual = row[nodeIdx];
        if (typeof actual !== 'number' || !Number.isFinite(actual)) continue;
        let pred = model.intercept;
        let valid = true;
        for (let i = 0; i < model.parentIndices.length; i++) {
          const parentVal = row[model.parentIndices[i]!];
          if (typeof parentVal !== 'number' || !Number.isFinite(parentVal)) {
            valid = false;
            break;
          }
          pred += model.coef[i]! * parentVal;
        }
        if (!valid) continue;
        const residual = actual - pred;
        if (!Number.isFinite(residual)) continue;
        if (model.zeroVariance) {
          // Constant baseline: any deviation is undefined in σ units.
          // Emit zero evidence (finite contract) rather than Infinity/NaN.
          zScores.push(0);
          continue;
        }
        const z = Math.abs(residual) / model.residualStd;
        if (Number.isFinite(z)) zScores.push(z);
      }

      const z = finiteOrZero(this.aggregate(zScores));
      // Zero evidence must yield exactly zero tail probability; avoid
      // floating-point residual near Φ(0) = 0.5.
      const conf = z === 0 ? 0 : 1 - 2 * normalTail(Math.abs(z));
      scores.set(node, {
        zScore: z,
        confidence: Math.max(0, Math.min(1, finiteOrZero(conf))),
      });
    }

    return scores;
  }

  /**
   * Numerical diagnostics for a trained node model.
   * Exposed for `CIRCAPipeline.analyzeVerbose()` and host audit tools.
   */
  getNodeModelDiagnostics(node: string): {
    residualScale: number;
    zeroVariance: boolean;
    scaleSource: NodeModel['scaleSource'];
    parentCount: number;
  } | null {
    const model = this.models.get(node);
    if (!model) return null;
    return {
      residualScale: model.residualStd,
      zeroVariance: model.zeroVariance,
      scaleSource: model.scaleSource,
      parentCount: model.parentIndices.length,
    };
  }

  private computeScale(
    values: number[],
    center: number,
    degreesOfFreedom = 1,
  ): { scale: number; zeroVariance: boolean; source: 'std' | 'mad' | 'none' } {
    if (values.length === 0) return { scale: 1, zeroVariance: true, source: 'none' };

    if (this.config.residualScale === 'mad') {
      const mad = medianValue(values.map(v => Math.abs(v - center))) * CONSTANTS.MAD_CONSISTENCY;
      if (Number.isFinite(mad) && mad > this.config.minResidualScale) {
        return { scale: mad, zeroVariance: false, source: 'mad' };
      }
    }

    const dof = Math.max(1, values.length - degreesOfFreedom);
    const ss = values.reduce((s, v) => s + (v - center) ** 2, 0);
    const std = Math.sqrt(ss / dof);
    if (Number.isFinite(std) && std > this.config.minResidualScale) {
      return { scale: std, zeroVariance: false, source: 'std' };
    }

    // Fall back to MAD for the std path if it is informative.
    if (this.config.residualScale !== 'mad') {
      const mad = medianValue(values.map(v => Math.abs(v - center))) * CONSTANTS.MAD_CONSISTENCY;
      if (Number.isFinite(mad) && mad > this.config.minResidualScale) {
        return { scale: mad, zeroVariance: false, source: 'mad' };
      }
    }

    return { scale: 0, zeroVariance: true, source: 'none' };
  }

  private aggregate(values: number[]): number {
    if (values.length === 0) return 0;
    const clean = values.filter(v => Number.isFinite(v) && v >= 0);
    if (clean.length === 0) return 0;
    switch (this.config.aggregator) {
      case 'max':
        return Math.max(...clean);
      case 'mean':
        return clean.reduce((a, b) => a + b, 0) / clean.length;
      case 'sum':
        return clean.reduce((a, b) => a + b, 0);
      case 'median':
        return medianValue(clean);
      case 'p95': {
        const sorted = [...clean].sort((a, b) => a - b);
        return quantileValue(sorted, 0.95);
      }
    }
  }
}

// ── DAScorer ────────────────────────────────────────────────────────

export class DAScorer {
  readonly config: DAConfig;

  constructor(config: Partial<DAConfig> = {}) {
    this.config = {
      threshold: config.threshold ?? 3.0,
      enabled: config.enabled ?? true,
      parentPenalty: config.parentPenalty ?? CONSTANTS.DA_PARENT_PENALTY,
      childBonus: config.childBonus ?? CONSTANTS.DA_CHILD_BONUS,
      scoreScale: config.scoreScale ?? CONSTANTS.DA_SCORE_SCALE,
    };
  }

  /**
   * Apply descendant adjustment to RHT scores.
   *
   * Returns root-cause entries sorted deterministically (score desc,
   * topological layer asc, name asc). Diagnostic detail is available via
   * `adjustWithDiagnostics()`.
   */
  adjust(
    graph: CausalGraph,
    rhtScores: Map<string, { zScore: number; confidence: number }>,
    nodeDiagnostics?: Map<string, { residualScale: number; zeroVariance: boolean }>,
  ): RootCause[] {
    const { rootCauses } = this.adjustWithDiagnostics(graph, rhtScores, nodeDiagnostics);
    return rootCauses;
  }

  /** Descendant adjustment returning both `RootCause[]` and per-node diagnostics. */
  adjustWithDiagnostics(
    graph: CausalGraph,
    rhtScores: Map<string, { zScore: number; confidence: number }>,
    nodeDiagnostics?: Map<string, { residualScale: number; zeroVariance: boolean }>,
  ): { rootCauses: RootCause[]; diagnostics: CIRCADiagnostic[] } {
    const nodes = [...graph.nodes];
    const layers = this.topologicalLayers(graph);
    const nodeLayer = new Map<string, number>();
    layers.forEach((layer, level) => layer.forEach(n => nodeLayer.set(n, level)));

    // Build child score map (bottom-up)
    const childScores = new Map<string, number>();
    for (let l = layers.length - 1; l >= 0; l--) {
      for (const node of layers[l]!) {
        let childScore = 0;
        for (const child of graph.children(node)) {
          const childRht = rhtScores.get(child);
          if (childRht && Number.isFinite(childRht.zScore) && childRht.zScore >= this.config.threshold) {
            childScore = Math.max(childScore, childRht.zScore);
          }
        }
        childScores.set(node, childScore);
      }
    }

    const computed: CIRCADiagnostic[] = [];
    for (const node of nodes) {
      const rht = rhtScores.get(node);
      const zScore = finiteOrZero(Math.max(0, rht?.zScore ?? 0));
      const rhtConfidence = Math.max(0, Math.min(1, finiteOrZero(rht?.confidence ?? 0)));
      let adjustedScore = zScore;
      let parentPenalty = 0;
      let childBonus = 0;

      if (this.config.enabled) {
        for (const parent of graph.parents(node)) {
          const parentRht = rhtScores.get(parent);
          if (parentRht && Number.isFinite(parentRht.zScore) && parentRht.zScore >= this.config.threshold) {
            parentPenalty += parentRht.zScore * this.config.parentPenalty;
          }
        }
        const childScore = childScores.get(node)!;
        if (childScore > 0) childBonus = childScore * this.config.childBonus;
        adjustedScore = Math.max(0, zScore - parentPenalty + childBonus);
      }
      adjustedScore = finiteOrZero(adjustedScore);

      const scale = this.config.scoreScale > 0 ? this.config.scoreScale : CONSTANTS.DA_SCORE_SCALE;
      const score = finiteOrZero(adjustedScore / (adjustedScore + scale));
      const diagInfo = nodeDiagnostics?.get(node);

      computed.push({
        name: node,
        rhtZScore: zScore,
        rhtConfidence,
        parentPenalty: finiteOrZero(parentPenalty),
        childBonus: finiteOrZero(childBonus),
        adjustedScore,
        score: Math.max(0, Math.min(1, score)),
        confidence: 0, // filled after ranking
        topologicalLayer: nodeLayer.get(node)!,
        rank: 0,
        residualScale: finiteOrZero(diagInfo?.residualScale ?? 0),
        zeroVariance: diagInfo?.zeroVariance ?? false,
      });
    }

    computed.sort((a, b) => {
      if (Math.abs(b.score - a.score) > 1e-12) return b.score - a.score;
      if (a.topologicalLayer !== b.topologicalLayer) return a.topologicalLayer - b.topologicalLayer;
      return a.name.localeCompare(b.name);
    });

    const totalScore = computed.reduce((s, d) => s + Math.max(0, d.score), 0);
    computed.forEach((d, index) => {
      d.rank = index + 1;
      if (totalScore > 0) d.confidence = d.score / totalScore;
      else d.confidence = 1 / computed.length;
      d.confidence = finiteOrZero(d.confidence);
    });

    const rootCauses: RootCause[] = computed.map(d => {
      const evidence: Evidence[] = [
        {
          type: 'regression_residual',
          description: `RHT z-score: ${d.rhtZScore.toFixed(3)}, DA adjusted: ${d.adjustedScore.toFixed(3)}, parent penalty: ${d.parentPenalty.toFixed(3)}, child bonus: ${d.childBonus.toFixed(3)}`,
          value: d.adjustedScore,
          metadata: {
            rhtZScore: d.rhtZScore,
            rhtConfidence: d.rhtConfidence,
            parentPenalty: d.parentPenalty,
            childBonus: d.childBonus,
            adjustedScore: d.adjustedScore,
            score: d.score,
            confidence: d.confidence,
            topologicalLayer: d.topologicalLayer,
            residualScale: d.residualScale,
            zeroVariance: d.zeroVariance,
          },
        },
      ];
      return {
        name: d.name,
        score: d.score,
        confidence: d.confidence,
        rank: d.rank,
        evidence,
      };
    });

    return { rootCauses, diagnostics: computed };
  }

  topologicalLayers(graph: CausalGraph): string[][] {
    const nodes = [...graph.nodes];
    const inDegree = new Map<string, number>(nodes.map(n => [n, graph.parents(n).length]));
    const layers: string[][] = [];
    let queue = nodes.filter(n => inDegree.get(n) === 0);

    if (queue.length === 0 && nodes.length > 0) {
      // Cyclic graph: place all nodes in a single deterministic layer.
      return [[...nodes].sort()];
    }

    while (queue.length > 0) {
      layers.push([...queue]);
      const next: string[] = [];
      for (const u of queue) {
        for (const v of graph.children(u)) {
          const deg = inDegree.get(v)! - 1;
          inDegree.set(v, deg);
          if (deg === 0) next.push(v);
        }
      }
      queue = next;
    }

    // Append any nodes left out by cycles so every node receives a layer.
    const placed = new Set(layers.flat());
    const leftover = nodes.filter(n => !placed.has(n));
    if (leftover.length > 0) layers.push(leftover.sort());
    return layers;
  }
}

// ── CIRCA Pipeline ──────────────────────────────────────────────────

export class CIRCAPipeline {
  private rht: RHTScorer;
  private da: DAScorer;
  private graph: CausalGraph | null = null;
  private familyRhts: RHTScorer[] = [];
  private _lastDiagnostics: CIRCADiagnostics | null = null;

  constructor(rhtConfig?: Partial<RHTConfig>, daConfig?: Partial<DAConfig>) {
    this.rht = new RHTScorer(rhtConfig);
    this.da = new DAScorer(daConfig);
  }

  /** Diagnostics of the most recent `analyze`/`analyzeMulti` call, if verbose. */
  get lastDiagnostics(): CIRCADiagnostics | null {
    return this._lastDiagnostics;
  }

  /** Whether the pipeline has been trained. */
  get isTrained(): boolean {
    return this.graph !== null;
  }

  /** Handshake / capability description for host integrations. */
  describe(): CIRCADescribe {
    return {
      algorithm: 'circa',
      version: CIRCA_VERSION,
      supportsMultiMetric: true,
      aggregator: this.rht.config.aggregator,
      descendantAdjustment: this.da.config.enabled,
      scoreScale: this.da.config.scoreScale,
      confidenceSemantics: 'calibrated-share',
    };
  }

  /**
   * Train single-family models.
   *
   * @param graph — causal DAG; `graph.nodes[i]` labels column `i`.
   * @param normalData — rows are timesteps, columns follow `graph.nodes` order.
   */
  train(graph: CausalGraph, normalData: number[][]): void {
    this.graph = graph;
    this.familyRhts = [];
    this.rht.train(graph, normalData);
  }

  /**
   * Train a multi-metric model from one normal matrix per metric family.
   *
   * Each family matrix uses the same layout as `train()`:
   * rows = timesteps, columns = `graph.nodes`. A common host layout is
   * `families[k] = graph.nodes.map(svc => series[svc][k])` transposed so
   * rows are timesteps.
   */
  trainMulti(graph: CausalGraph, normalFamilies: MetricFamily[]): void {
    if (normalFamilies.length === 0) {
      throw new Error('CIRCAPipeline.trainMulti requires at least one metric family');
    }
    this.graph = graph;
    this.familyRhts = normalFamilies.map(family => {
      const scorer = new RHTScorer({ ...this.rht.config });
      scorer.train(graph, family);
      return scorer;
    });
    // Keep single-family scorer aligned with the first family for compatibility.
    this.rht = this.familyRhts[0]!;
  }

  /** Single-family CIRCA analysis (top five root causes, deterministic). */
  analyze(anomalyData: number[][], anomalousNodes: string[]): RCAResult {
    const t0 = Date.now();
    if (!this.graph) return this.emptyResult(t0);

    const rhtScores = this.rht.score(anomalyData);
    const nodeDiagnostics = this.collectModelDiagnostics(this.rht, this.graph);
    const { rootCauses, diagnostics } = this.da.adjustWithDiagnostics(this.graph, rhtScores, nodeDiagnostics);
    this._lastDiagnostics = {
      nodes: diagnostics,
      finite: diagnostics.every(d => this.diagnosticIsFinite(d)),
      descendantAdjustment: this.da.config.enabled,
      metricWeights: [],
    };

    const topFive = rootCauses.slice(0, 5);
    const paths = this.buildPaths(topFive, anomalousNodes);
    return this.makeResult(topFive, paths, t0, {
      familyCount: 1,
      finite: this._lastDiagnostics.finite,
    });
  }

  /** Single-family analysis returning both `RCAResult` and diagnostics. */
  analyzeVerbose(anomalyData: number[][], anomalousNodes: string[]): CIRCAVerboseResult {
    const t0 = Date.now();
    if (!this.graph) {
      const result = this.emptyResult(t0);
      return {
        result,
        diagnostics: { nodes: [], finite: true, descendantAdjustment: this.da.config.enabled, metricWeights: [] },
      };
    }

    const rhtScores = this.rht.score(anomalyData);
    const nodeDiagnostics = this.collectModelDiagnostics(this.rht, this.graph);
    const { rootCauses, diagnostics } = this.da.adjustWithDiagnostics(this.graph, rhtScores, nodeDiagnostics);
    const diag: CIRCADiagnostics = {
      nodes: diagnostics,
      finite: diagnostics.every(d => this.diagnosticIsFinite(d)),
      descendantAdjustment: this.da.config.enabled,
      metricWeights: [],
    };
    this._lastDiagnostics = diag;

    const topFive = rootCauses.slice(0, 5);
    const paths = this.buildPaths(topFive, anomalousNodes);
    return {
      result: this.makeResult(topFive, paths, t0, { familyCount: 1, finite: diag.finite }),
      diagnostics: diag,
    };
  }

  /**
   * Multi-metric CIRCA: run one model per metric family and fuse rankings.
   *
   * Fusion rule (documented, deterministic):
   *   1. Per family f and node n, compute the DA-adjusted evidence z_f(n).
   *   2. Compress within the family: ẑ_f(n) = log1p(max(0, z_f(n))).
   *      (Monotone compression prevents a single high-variance family from
   *      dominating the fused score.)
   *   3. Fuse: S(n) = Σ_f w_f · ẑ_f(n), with uniform normalized weights
   *      by default.
   *   4. Convert to bounded score 1 − exp(−S/scale), then calibrated share.
   *
   * This mirrors the multi-metric aggregation validated on RCAEval RE1.
   */
  analyzeMulti(
    anomalyFamilies: MetricFamily[],
    anomalousNodes: string[],
    options: MultiMetricOptions = {},
  ): RCAResult {
    return this.analyzeMultiInternal(anomalyFamilies, anomalousNodes, options).result;
  }

  /** Multi-metric analysis returning fused result plus per-node diagnostics. */
  analyzeMultiVerbose(
    anomalyFamilies: MetricFamily[],
    anomalousNodes: string[],
    options: MultiMetricOptions = {},
  ): CIRCAVerboseResult {
    return this.analyzeMultiInternal(anomalyFamilies, anomalousNodes, options);
  }

  private analyzeMultiInternal(
    anomalyFamilies: MetricFamily[],
    anomalousNodes: string[],
    options: MultiMetricOptions,
  ): CIRCAVerboseResult {
    const t0 = Date.now();
    if (!this.graph || this.familyRhts.length === 0 || anomalyFamilies.length === 0) {
      const result = this.emptyResult(t0);
      const diag: CIRCADiagnostics = {
        nodes: [],
        finite: true,
        descendantAdjustment: this.da.config.enabled,
        metricWeights: [],
      };
      return { result, diagnostics: diag };
    }

    const familyCount = Math.min(this.familyRhts.length, anomalyFamilies.length);
    const rawWeights: number[] = [];
    for (let f = 0; f < familyCount; f++) {
      const w = options.weights?.[f];
      rawWeights.push(typeof w === 'number' && Number.isFinite(w) && w > 0 ? w : 1);
    }
    const weightSum = rawWeights.reduce((s, v) => s + v, 0);
    const weights = rawWeights.map(w => w / weightSum);

    const nodes = [...this.graph.nodes];
    const layers = this.da.topologicalLayers(this.graph);
    const nodeLayer = new Map<string, number>();
    layers.forEach((layer, level) => layer.forEach(n => nodeLayer.set(n, level)));

    const perFamilyZ: number[][] = [];
    const perFamilyConfidence: number[][] = [];

    for (let f = 0; f < familyCount; f++) {
      const scorer = this.familyRhts[f]!;
      const rhtScores = scorer.score(anomalyFamilies[f]!);
      const nodeDiagnostics = this.collectModelDiagnostics(scorer, this.graph);
      const { diagnostics } = this.da.adjustWithDiagnostics(this.graph, rhtScores, nodeDiagnostics);
      const byName = new Map(diagnostics.map(d => [d.name, d]));
      perFamilyZ.push(nodes.map(n => byName.get(n)!.adjustedScore));
      perFamilyConfidence.push(nodes.map(n => byName.get(n)!.rhtConfidence));
    }

    const fusedRaw = new Map<string, number>();
    for (let i = 0; i < nodes.length; i++) {
      let fused = 0;
      for (let f = 0; f < familyCount; f++) {
        const z = Math.max(0, finiteOrZero(perFamilyZ[f]![i]!));
        fused += weights[f]! * Math.log1p(z);
      }
      fusedRaw.set(nodes[i]!, finiteOrZero(fused));
    }

    const scale = this.da.config.scoreScale > 0 ? this.da.config.scoreScale : CONSTANTS.DA_SCORE_SCALE;
    const diagnostics: CIRCADiagnostic[] = nodes.map((node, idx) => {
      const fused = fusedRaw.get(node)!;
      const score = Math.max(0, Math.min(1, 1 - Math.exp(-fused / scale)));
      let rawConf = 0;
      let residualScale = 0;
      let zeroVariance = familyCount > 0;
      for (let f = 0; f < familyCount; f++) {
        rawConf = Math.max(rawConf, perFamilyConfidence[f]![idx]!);
        const modelDiag = this.familyRhts[f]!.getNodeModelDiagnostics(node);
        if (modelDiag) {
          residualScale = Math.max(residualScale, modelDiag.residualScale);
          zeroVariance = zeroVariance && modelDiag.zeroVariance;
        }
      }
      return {
        name: node,
        rhtZScore: fused,
        rhtConfidence: Math.max(0, Math.min(1, finiteOrZero(rawConf))),
        parentPenalty: 0,
        childBonus: 0,
        adjustedScore: fused,
        score,
        confidence: 0,
        topologicalLayer: nodeLayer.get(node)!,
        rank: 0,
        residualScale,
        zeroVariance,
      };
    });

    diagnostics.sort((a, b) => {
      if (Math.abs(b.score - a.score) > 1e-12) return b.score - a.score;
      if (a.topologicalLayer !== b.topologicalLayer) return a.topologicalLayer - b.topologicalLayer;
      return a.name.localeCompare(b.name);
    });
    const totalScore = diagnostics.reduce((s, d) => s + Math.max(0, d.score), 0);
    diagnostics.forEach((d, index) => {
      d.rank = index + 1;
      d.confidence = totalScore > 0 ? d.score / totalScore : 1 / Math.max(1, diagnostics.length);
      d.confidence = finiteOrZero(d.confidence);
    });

    const rootCauses: RootCause[] = diagnostics.map(d => ({
      name: d.name,
      score: d.score,
      confidence: d.confidence,
      rank: d.rank,
      evidence: [
        {
          type: 'regression_residual',
          description: `Multi-metric fused evidence: ${d.adjustedScore.toFixed(3)} across ${familyCount} families`,
          value: d.adjustedScore,
          metadata: {
            fusedScore: d.adjustedScore,
            score: d.score,
            confidence: d.confidence,
            rhtConfidence: d.rhtConfidence,
            topologicalLayer: d.topologicalLayer,
            metricWeights: weights,
            familyNames: options.names ?? [],
          },
        },
      ],
    }));

    const diag: CIRCADiagnostics = {
      nodes: diagnostics,
      finite: diagnostics.every(d => this.diagnosticIsFinite(d)),
      descendantAdjustment: this.da.config.enabled,
      metricWeights: weights,
    };
    this._lastDiagnostics = diag;

    const topFive = rootCauses.slice(0, 5);
    const paths = this.buildPaths(topFive, anomalousNodes);
    const result = this.makeResult(topFive, paths, t0, {
      familyCount,
      finite: diag.finite,
      metricNames: options.names,
    });
    return { result, diagnostics: diag };
  }

  // ── Internals ───────────────────────────────────────────────────

  private collectModelDiagnostics(
    scorer: RHTScorer,
    graph: CausalGraph,
  ): Map<string, { residualScale: number; zeroVariance: boolean }> {
    const map = new Map<string, { residualScale: number; zeroVariance: boolean }>();
    for (const node of graph.nodes) {
      const d = scorer.getNodeModelDiagnostics(node);
      if (d) map.set(node, { residualScale: d.residualScale, zeroVariance: d.zeroVariance });
    }
    return map;
  }

  private diagnosticIsFinite(d: CIRCADiagnostic): boolean {
    return (
      Number.isFinite(d.rhtZScore) &&
      Number.isFinite(d.rhtConfidence) &&
      Number.isFinite(d.parentPenalty) &&
      Number.isFinite(d.childBonus) &&
      Number.isFinite(d.adjustedScore) &&
      Number.isFinite(d.score) &&
      Number.isFinite(d.confidence) &&
      Number.isFinite(d.residualScale)
    );
  }

  private makeResult(
    rootCauses: RootCause[],
    paths: RootCausePath[],
    t0: number,
    extra: Record<string, unknown>,
  ): RCAResult {
    const metadata = {
      method: 'circa',
      analyzedAt: Date.now(),
      durationMs: Date.now() - t0,
      extra: { version: CIRCA_VERSION, ...extra },
    };
    return {
      rootCauses,
      paths,
      metadata,
      toJSON() {
        return { rootCauses, paths, metadata };
      },
    };
  }

  private emptyResult(t0: number): RCAResult {
    const metadata = {
      method: 'circa',
      analyzedAt: Date.now(),
      durationMs: Date.now() - t0,
      extra: { version: CIRCA_VERSION, familyCount: 0, finite: true },
    };
    return {
      rootCauses: [],
      paths: [],
      metadata,
      toJSON() {
        return { rootCauses: [], paths: [], metadata };
      },
    };
  }

  private buildPaths(rootCauses: RootCause[], anomalousNodes: string[]): RootCausePath[] {
    const paths: RootCausePath[] = [];
    for (const rc of rootCauses) {
      for (const anom of anomalousNodes) {
        const path = this.shortestPath(rc.name, anom);
        if (path.length > 0) paths.push({ nodes: path, score: rc.score, direction: 'forward' });
      }
    }
    return paths;
  }

  private shortestPath(from: string, to: string): string[] {
    if (from === to || !this.graph || !this.graph.hasNode(from) || !this.graph.hasNode(to)) return [];
    const dist = new Map<string, number>();
    const prev = new Map<string, string | null>();
    for (const n of this.graph.nodes) {
      dist.set(n, Infinity);
      prev.set(n, null);
    }
    dist.set(from, 0);
    const queue = [from];
    while (queue.length > 0) {
      const u = queue.shift()!;
      if (u === to) break;
      for (const v of this.graph.children(u)) {
        const nextDist = dist.get(u)! + 1;
        if ((dist.get(v) ?? Infinity) > nextDist) {
          dist.set(v, nextDist);
          prev.set(v, u);
          queue.push(v);
        }
      }
    }
    if (!prev.get(to) && from !== to) return [];
    const path = [to];
    let cur: string | null = to;
    while ((cur = prev.get(cur) ?? null)) path.unshift(cur);
    return path;
  }
}

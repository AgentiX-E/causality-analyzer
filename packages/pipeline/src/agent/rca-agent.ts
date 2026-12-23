/**
 * Generic RCA Agent — Causal Discovery + RCA + LLM Reasoning.
 *
 * The core agent pipeline is benchmark-agnostic:
 *   1. Causal discovery (PC algorithm, adaptive alpha) → service dependency graph
 *   2. Anomaly detection (MAD-based z-score, configurable detector)
 *   3. RCA ranking (HeuristicPath, configurable method)
 *   4. LLM reasoning (DeepSeek with graph + ranking context)
 *
 * Multi-fault support via iterative residual analysis:
 *   diagnoseMulti() identifies top cause, removes its effect, and re-ranks.
 *
 * Benchmark-specific concerns (data format, prediction format) are
 * handled by adapter functions passed to runners.
 *
 * @packageDocumentation
 */

import { Matrix } from 'ml-matrix';
import { pcAlgorithm } from '../graph/pc.js';
import { HeuristicPathRCA } from '../analyze/rca.js';
import { RobustScorer, defaultServiceExtractor } from '../analyze/robust-scorer.js';
import type { RobustScoreOptions, RobustScoreResult, RobustScorerConfig } from '../analyze/robust-scorer.js';
import { MultiSourceScorer } from '../analyze/multi-source.js';
import type { MultiSourceConfig, MultiSourceResult, TraceBuckets, TraceTopology } from '../analyze/multi-source.js';
import type { LogEntry } from '../analyze/log-localizer.js';
import { createLLMProvider, toProviderConfig } from '../llm/provider.js';
import type { LLMProvider, ModelTier } from '../llm/provider.js';
import type { CausalGraph } from '../graph/causal-graph.js';

// ── Types ────────────────────────────────────────────────────────────

/** Anomaly detection method */
export type AnomalyDetector = 'mad' | 'zscore';

/** RCA ranking method */
export type RCAMethod = 'heuristic-path';

export interface DiagnoseV3Options {
  /** Metric column names matching `fullMetrics` columns (enables multi-metric scoring). */
  metricNames?: readonly string[];
  /** Explicit normal/incident split index; overrides changepoint detection. */
  splitIndex?: number;
  /** Detect the split with robust CUSUM when `splitIndex` is omitted (default: true). */
  detectSplit?: boolean;
  /** Multiplier applied to root services of the discovered graph (default: 1.0, disabled). */
  graphBoost?: number;
  /** Services scoring at or above this value are reported as anomalous (default: 1.0). */
  anomalyScoreThreshold?: number;
  /** Skip PC discovery and return an empty graph. */
  skipGraph?: boolean;
  /** Overrides forwarded to the internal RobustScorer. */
  scorerConfig?: Partial<RobustScorerConfig>;
  /** Optional trace worst-case latency buckets for metric + trace fusion. */
  traceBuckets?: TraceBuckets | null;
  /**
   * Optional directed service call topology (caller -> callee). Resolves
   * log-vs-baseline disagreement toward the downstream callee and enables
   * call-hierarchy transfer on `loss`/`delay` metric scoring.
   */
  traceTopology?: TraceTopology | null;
  /**
   * Optional incident fault category. `loss` and `delay` enable
   * call-hierarchy transfer when `traceTopology` is also provided.
   */
  faultHint?: string;
  /**
   * Optional raw log entries for deterministic log-evidence fusion.
   * Combined with `splitTimeMs`; trace buckets are optional when logs are given.
   */
  logs?: readonly LogEntry[];
  /**
   * Split timestamp in epoch milliseconds used by {@link MultiSourceScorer}.
   * Fusion is applied only when both `traceBuckets` and `splitTimeMs` are set.
   */
  splitTimeMs?: number;
  /** Overrides forwarded to the internal {@link MultiSourceScorer}. */
  multiSourceConfig?: Partial<MultiSourceConfig>;
}

export interface RCAgentConfig {
  /** Injected LLM provider; takes precedence over apiKey/model/baseUrl. */
  provider?: LLMProvider;
  /** Model capability tier used when no provider/model is given (default: weak). */
  tier?: ModelTier;
  /** Request a reasoning model when tier is not explicitly strong. */
  reasoning?: boolean;
  /** LLM API key (read from env, never in code) */
  apiKey?: string;
  /** LLM model name (default: deepseek-chat) */
  model?: string;
  /** LLM base URL (default: https://api.deepseek.com) */
  baseUrl?: string;
  /** Anomaly detection method (default: mad) */
  anomalyDetector?: AnomalyDetector;
  /** Fraction of data tail used for anomaly detection (default: 0.2) */
  anomalyTailFraction?: number;
  /** MAD-based modified z-score threshold (default: 3.5). For zscore detector, use 0.3. */
  anomalyThreshold?: number;
  /** PC algorithm alpha — auto-computed if omitted (adaptive based on sample size) */
  pcAlpha?: number;
  /** Enable multi-fault iterative removal (default: false) */
  multiFault?: boolean;
}

export interface GraphNode {
  name: string;
}

export interface GraphEdge {
  source: string;
  target: string;
  weight: number;
}

export interface CausalGraphResult {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface RCARankEntry {
  component: string;
  score: number;
  isRoot: boolean;
}

/** Compact trace-fusion outcome attached to a diagnosis when traces are used. */
export interface MultiSourceSummary {
  overridden: boolean;
  source: 'metric' | 'trace' | 'log' | 'none';
  metricTop: string;
  traceTop: string | null;
  /** Log localizer top-1 when log evidence was supplied, if any. */
  logTop?: string | null;
  /** Top-1/top-2 log score margin when log evidence was supplied, if any. */
  logMargin?: number | null;
  /** Directed topology relation between log top and baseline top, if any. */
  logTopologyRelation?: 'downstream' | 'upstream' | null;
  reason: string;
}

export interface RCADiagnosis {
  graph: CausalGraphResult;
  ranking: RCARankEntry[];
  anomalousServices: string[];
  /** Present only when metric + trace fusion was applied. */
  multiSource?: MultiSourceSummary;
}

export interface RCAPrediction {
  component: string;
  datetime?: string;
  reason: string;
  rawLLMResponse: string;
}

// ── Adaptive PC Alpha ─────────────────────────────────────────────────

/**
 * Compute adaptive PC alpha based on sample size.
 *
 * On small datasets (≤200 points), CI tests are underpowered with α=0.05,
 * producing too few edges. On large datasets (≥500 points), α=0.05 is
 * appropriately strict. We linearly interpolate in between.
 */
function adaptiveAlpha(nSamples: number): number {
  if (nSamples >= 500) return 0.05;
  if (nSamples <= 200) return 0.10;
  // Linear interpolation: 0.10 at 200 → 0.05 at 500
  return 0.10 - 0.05 * (nSamples - 200) / 300;
}

// ── Anomaly Detection: MAD-based ──────────────────────────────────────

/**
 * Median Absolute Deviation (MAD).
 *
 * More robust than standard deviation for anomaly detection
 * because the median is unaffected by the anomalies themselves.
 *
 * Modified z-score formula (Iglewicz & Hoaglin 1993):
 *   M_i = 0.6745 * (x_i - median(X)) / MAD
 *
 * Threshold: |M_i| > 3.5 → anomalous (standard for MAD-based detection).
 */
function computeMAD(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  const median = n % 2 === 1
    ? sorted[Math.floor(n / 2)]!
    : (sorted[n / 2 - 1]! + sorted[n / 2]!) / 2;
  const deviations = values.map(v => Math.abs(v - median));
  deviations.sort((a, b) => a - b);
  const m = deviations.length;
  const mad = m % 2 === 1
    ? deviations[Math.floor(m / 2)]!
    : (deviations[m / 2 - 1]! + deviations[m / 2]!) / 2;
  return mad === 0 ? 1e-10 : mad;
}

function madAnomalyDetection(
  data: Matrix,
  serviceNames: string[],
  tailFraction: number,
  threshold: number,
): string[] {
  const n = data.rows;
  if (n < 10) return serviceNames.slice(0, Math.min(3, serviceNames.length));

  const tail = Math.max(5, Math.floor(n * tailFraction));
  const anomalous: string[] = [];

  for (let j = 0; j < serviceNames.length; j++) {
    const col: number[] = [];
    for (let i = 0; i < n; i++) col.push(data.get(i, j));

    const median = [...col].sort((a, b) => a - b)[Math.floor(col.length / 2)]!;
    const mad = computeMAD(col);

    // Compute mean shift in the tail window
    const recentMean = col.slice(-tail).reduce((s, v) => s + v, 0) / tail;
    const modifiedZ = 0.6745 * (recentMean - median) / mad;

    if (Math.abs(modifiedZ) > threshold) {
      anomalous.push(serviceNames[j]!);
    }
  }

  return anomalous.length > 0 ? anomalous : serviceNames.slice(0, Math.min(3, serviceNames.length));
}

// ── Agent ─────────────────────────────────────────────────────────────

export class RCAgent {
  readonly config: Required<Omit<RCAgentConfig, 'pcAlpha' | 'provider'>> & { pcAlpha: number | null };
  private readonly _provider: LLMProvider;
  private _lastDiscoveredGraph: CausalGraph | null = null;

  constructor(config: RCAgentConfig = {}) {
    this.config = {
      tier: config.tier ?? (config.reasoning ? 'strong' : 'weak'),
      reasoning: config.reasoning ?? false,
      apiKey: config.apiKey ?? (typeof process !== 'undefined' ? process.env['DEEPSEEK_API_KEY'] ?? '' : ''),
      model: config.model ?? 'deepseek-chat',
      baseUrl: config.baseUrl ?? 'https://api.deepseek.com',
      anomalyDetector: config.anomalyDetector ?? 'mad',
      anomalyTailFraction: config.anomalyTailFraction !== undefined ? config.anomalyTailFraction : 0.2,
      anomalyThreshold: config.anomalyThreshold !== undefined ? config.anomalyThreshold : 3.5,
      pcAlpha: config.pcAlpha ?? null,
      multiFault: config.multiFault ?? false,
    };
    const providerConfig = toProviderConfig({
      apiKey: config.apiKey,
      model: config.model,
      baseUrl: config.baseUrl,
    });
    providerConfig.tier = this.config.tier;
    this._provider = config.provider ?? createLLMProvider(providerConfig);
  }

  /** The LLM provider used for reasoning (injected or auto-configured). */
  get llmProvider(): LLMProvider {
    return this._provider;
  }

  /**
   * Return the graph from the most recent discover() call.
   * Falls back to a fresh discovery if none has been run.
   */
  get lastGraph(): CausalGraph | null {
    return this._lastDiscoveredGraph;
  }

  // ── Step 1: Causal Discovery ─────────────────────────────────────

  /**
   * Run PC causal discovery on service metric data.
   *
   * Uses adaptive alpha: larger on small datasets (underpowered CI tests),
   * stricter on large datasets.
   *
   * @param data — Matrix where columns are services, rows are time points
   * @param serviceNames — Column labels
   * @returns Causal graph with edges representing dependency relationships
   */
  discover(data: Matrix, serviceNames: string[]): CausalGraph {
    const alpha = this.config.pcAlpha ?? adaptiveAlpha(data.rows);
    const result = pcAlgorithm(data, serviceNames, {
      alpha,
      stable: true,
    });
    this._lastDiscoveredGraph = result.graph;
    return result.graph;
  }

  // ── Step 2: Anomaly Detection ────────────────────────────────────

  /**
   * Detect anomalous services using the configured detector.
   *
   * Available detectors:
   *   - 'mad':  Median Absolute Deviation (robust, default, threshold=3.5)
   *   - 'zscore': Simple z-score on tail window (threshold=0.3)
   */
  detectAnomalies(data: Matrix, serviceNames: string[]): string[] {
    switch (this.config.anomalyDetector) {
      case 'mad':
        return madAnomalyDetection(data, serviceNames, this.config.anomalyTailFraction, this.config.anomalyThreshold);
      case 'zscore':
        return zscoreAnomalyDetection(data, serviceNames, this.config.anomalyTailFraction, this.config.anomalyThreshold);
    }
  }

  // ── Step 3: RCA Ranking ──────────────────────────────────────────

  /**
   * Rank root cause candidates via HeuristicPath propagation scoring.
   * Root nodes (no parents) with high downstream anomaly get top scores.
   */
  rank(graph: CausalGraph, anomalousServices: string[], data: Matrix): RCARankEntry[] {
    const rca = new HeuristicPathRCA();
    rca.train(graph, new Set(anomalousServices), data);
    const result = rca.findRootCauses(anomalousServices);

    return result.rootCauses.map(rc => ({
      component: rc.name,
      score: rc.score,
      isRoot: graph.parents(rc.name).length === 0,
    }));
  }

  // ── Step 4: Full Diagnosis ───────────────────────────────────────

  /**
   * Run full causal diagnosis: discover → detect anomalies → rank.
   */
  diagnose(data: Matrix, serviceNames: string[], givenAnomalous?: string[]): RCADiagnosis {
    const graph = this.discover(data, serviceNames);
    const anomalousServices = givenAnomalous ?? this.detectAnomalies(data, serviceNames);
    const ranking = this.rank(graph, anomalousServices, data);

    return {
      graph: {
        nodes: [...graph.nodes].map(n => ({ name: n })),
        edges: graph.edges.map(e => ({
          source: e.source,
          target: e.target,
          weight: e.weight ?? 1.0,
        })),
      },
      ranking,
      anomalousServices,
    };
  }

  /**
   * Multi-fault diagnosis with iterative residual analysis.
   *
   * Identifies the top cause, removes its downstream effect from the
   * anomaly set, and re-ranks. Repeated up to `maxFaults` times or
   * until no significant residual anomalies remain.
   */
  diagnoseMulti(
    data: Matrix,
    serviceNames: string[],
    givenAnomalous?: string[],
    maxFaults: number = 3,
  ): RCADiagnosis[] {
    const results: RCADiagnosis[] = [];
    const graph = this.discover(data, serviceNames);
    const remainingAnomalies = new Set(givenAnomalous ?? this.detectAnomalies(data, serviceNames));

    for (let iteration = 0; iteration < maxFaults && remainingAnomalies.size > 0; iteration++) {
      const ranking = this.rank(graph, [...remainingAnomalies], data);

      results.push({
        graph: {
          nodes: [...graph.nodes].map(n => ({ name: n })),
          edges: graph.edges.map(e => ({
            source: e.source,
            target: e.target,
            weight: e.weight ?? 1.0,
          })),
        },
        ranking,
        anomalousServices: [...remainingAnomalies],
      });

      // Remove the top-ranked component and its descendants from remaining anomalies
      if (ranking.length > 0 && iteration < maxFaults - 1) {
        const top = ranking[0]!;
        remainingAnomalies.delete(top.component);

        // Also remove immediate downstream effects
        const children = graph.children(top.component);
        for (const child of children) {
          remainingAnomalies.delete(child);
        }

        // Stop if residual is too small
        if (remainingAnomalies.size === 0) break;
      }
    }

    return results;
  }

  // ── Step 5: LLM Reasoning ────────────────────────────────────────

  async reason(diagnosis: RCADiagnosis, contextDescription: string): Promise<RCAPrediction> {
    const prompt = this.buildPrompt(diagnosis, contextDescription);
    const rawResponse = await this.callLLM(prompt);
    return this.parseResponse(rawResponse);
  }

  private buildPrompt(diagnosis: RCADiagnosis, description: string): string {
    const graphDesc = diagnosis.graph.edges.length > 0
      ? diagnosis.graph.edges.slice(0, 15).map(e => `  ${e.source} → ${e.target} (weight=${e.weight.toFixed(2)})`).join('\n')
      : '  No dependencies discovered';

    const rankingDesc = diagnosis.ranking.length > 0
      ? diagnosis.ranking.slice(0, 5).map((r, i) => `  ${i + 1}. ${r.component} (score=${r.score.toFixed(3)}, root=${r.isRoot})`).join('\n')
      : '  No ranking available';

    const anomalyDesc = diagnosis.anomalousServices.length > 0
      ? diagnosis.anomalousServices.join(', ')
      : 'None detected';

    return `You are a root cause analysis expert for software systems.

# Incident Description
${description}

# Causal Dependency Graph (PC algorithm — directed edges represent service calls)
${graphDesc}

# Root Cause Ranking (HeuristicPath — propagation-based scoring, root services score higher)
${rankingDesc}

# Anomalous Services
${anomalyDesc}

# Task
Based on the causal graph and RCA ranking above, identify the most likely root cause.
The service with the highest RCA score and no anomalous ancestors is typically the root.

Output strictly as JSON (no markdown, no extra text):
{"root_cause_component": "SERVICE_NAME", "root_cause_reason": "brief explanation"}`;
  }

  private async callLLM(prompt: string): Promise<string> {
    if (!this._provider.isConfigured) {
      return JSON.stringify({
        root_cause_component: 'LLM_UNAVAILABLE',
        root_cause_reason: 'No API key configured',
      });
    }

    try {
      const response = await this._provider.chat({
        messages: [
          { role: 'system', content: 'You output only valid JSON. No markdown, no explanation.' },
          { role: 'user', content: prompt },
        ],
        temperature: 0.0,
        maxTokens: 300,
        reasoning: this.config.reasoning,
        json: true,
      });
      return response.content;
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'unknown';
      return JSON.stringify({
        root_cause_component: 'API_ERROR',
        root_cause_reason: msg,
      });
    }
  }

  private parseResponse(raw: string): RCAPrediction {
    try {
      const jsonMatch = raw.match(/\{[\s\S]*\}/);
      const parsed = jsonMatch ? JSON.parse(jsonMatch[0]) : JSON.parse(raw);
      return {
        component: parsed.root_cause_component ?? 'UNKNOWN',
        datetime: parsed.root_cause_occurrence_datetime,
        reason: parsed.root_cause_reason ?? 'No reason provided',
        rawLLMResponse: raw,
      };
    } catch {
      return {
        component: 'UNKNOWN',
        reason: `Failed to parse LLM response: ${raw.slice(0, 100)}`,
        rawLLMResponse: raw,
      };
    }
  }

  // ── Step 6: Robust Multi-Metric Diagnosis (v3) ──────────────────

  /**
   * Robust multi-metric diagnosis (v3).
   *
   * Scores every metric column with {@link RobustScorer} — robust median
   * shift divided by the normal-window IQR (MAD/std fallback), summed
   * and summed per service — then ranks services. This replaces
   * the earlier max-deviation scorer whose isolated-spike sensitivity and
   * hardcoded `Math.min` changepoint merge degraded ranking accuracy.
   *
   * The split between normal and incident windows is, in order of precedence:
   *   1. `options.splitIndex` when provided (e.g. benchmark `inject_time`),
   *   2. a robust column-wise CUSUM onset when `options.detectSplit !== false`,
   *   3. the matrix midpoint.
   *
   * @param data — per-service Matrix (rows = time, columns = services)
   * @param serviceNames — service column labels
   * @param fullMetrics — optional all-metric Matrix (rows = time)
   * @param options — metric names, split control, graph boost, scorer config
   */
  diagnoseV3(
    data: Matrix,
    serviceNames: string[],
    fullMetrics?: Matrix,
    options: DiagnoseV3Options = {},
  ): RCADiagnosis {
    const n = data.rows;
    const d = serviceNames.length;
    if (n < 2 || d === 0) {
      return { graph: { nodes: [], edges: [] }, ranking: [], anomalousServices: [] };
    }

    const customConfig = options.scorerConfig ?? {};
    let result: RobustScoreResult;
    if (fullMetrics && options.metricNames && options.metricNames.length > 0) {
      const scorer = new RobustScorer({
        ...customConfig,
        serviceExtractor: customConfig.serviceExtractor
          ?? ((column: string) => defaultServiceExtractor(column)),
      });
      result = scorer.scoreMatrix(fullMetrics, options.metricNames, this.scoreOptions(options));
    } else {
      // Per-service matrix: column labels already are service names.
      const scorer = new RobustScorer({
        ...customConfig,
        serviceExtractor: customConfig.serviceExtractor
          ?? ((column: string) => (column.length > 0 ? column : null)),
      });
      result = scorer.scoreMatrix(data, serviceNames, this.scoreOptions(options));
    }

    const fused = this.fuseTraces(result, options);
    const graph = options.skipGraph ? null : this.discover(data, serviceNames);
    return this.buildDiagnosis(result, serviceNames, graph, options, fused);
  }

  /**
   * Diagnose directly from a raw multi-metric matrix and its column names.
   *
   * Unlike {@link diagnoseV3}, no per-service matrix is required: service
   * names are derived from metric columns (see `defaultServiceExtractor`),
   * and every metric family contributes to its service's score.
   *
   * @param fullMetrics — rows = time, columns = metric series
   * @param metricNames — metric column names
   * @param options — split control, scorer overrides, graph boost
   */
  diagnoseMetrics(
    fullMetrics: Matrix,
    metricNames: readonly string[],
    options: DiagnoseV3Options = {},
  ): RCADiagnosis {
    if (fullMetrics.rows < 2 || metricNames.length === 0) {
      return { graph: { nodes: [], edges: [] }, ranking: [], anomalousServices: [] };
    }

    const customConfig = options.scorerConfig ?? {};
    const scorer = new RobustScorer({
      ...customConfig,
      serviceExtractor: customConfig.serviceExtractor
        ?? ((column: string) => defaultServiceExtractor(column)),
    });
    const result = scorer.scoreMatrix(fullMetrics, metricNames, this.scoreOptions(options));
    const services = result.ranking.map(r => r.service);
    const fused = this.fuseTraces(result, options);
    const graph = options.skipGraph
      ? null
      : this.discover(this.serviceMatrix(fullMetrics, metricNames), services);
    return this.buildDiagnosis(result, services, graph, options, fused);
  }

  /** Apply optional metric + trace + log fusion when evidence and a split time are given. */
  private fuseTraces(result: RobustScoreResult, options: DiagnoseV3Options): MultiSourceResult | undefined {
    const hasTraces = options.traceBuckets !== null && options.traceBuckets !== undefined;
    const hasLogs = options.logs !== undefined && options.logs.length > 0;
    if ((!hasTraces && !hasLogs) || options.splitTimeMs === undefined) return undefined;
    const multi = new MultiSourceScorer(options.multiSourceConfig);
    return multi.score(
      result.ranking.map(r => ({ service: r.service, score: r.score })),
      options.traceBuckets ?? null,
      options.splitTimeMs,
      options.logs,
      options.traceTopology ?? null,
    );
  }

  /** Assemble the public diagnosis shape from scorer output. */
  private buildDiagnosis(
    result: RobustScoreResult,
    serviceNames: string[],
    graph: CausalGraph | null,
    options: DiagnoseV3Options,
    fused?: MultiSourceResult,
  ): RCADiagnosis {
    const graphBoost = options.graphBoost ?? 1.0;
    const anomalyThreshold = options.anomalyScoreThreshold ?? 1.0;
    const ranking: RCARankEntry[] = result.ranking.map(entry => {
      const isRoot = graph ? graph.parents(entry.service).length === 0 : false;
      const score = isRoot && graphBoost !== 1 ? entry.score * graphBoost : entry.score;
      return { component: entry.service, score, isRoot };
    });
    ranking.sort((a, b) => b.score - a.score || a.component.localeCompare(b.component));
    if (fused) {
      const order = new Map(fused.ranking.map((service, index) => [service, index]));
      ranking.sort((a, b) => order.get(a.component)! - order.get(b.component)!);
    }

    const diagnosis: RCADiagnosis = {
      graph: {
        nodes: serviceNames.map(name => ({ name })),
        edges: graph
          ? graph.edges.map(e => ({
              source: e.source,
              target: e.target,
              weight: e.weight ?? 1.0,
            }))
          : [],
      },
      ranking,
      anomalousServices: ranking.filter(r => r.score >= anomalyThreshold).map(r => r.component),
    };
    if (fused) {
      diagnosis.multiSource = {
        overridden: fused.overridden,
        source: fused.source,
        metricTop: fused.metricTop,
        traceTop: fused.traceTop,
        reason: fused.reason,
        ...(fused.logTop !== undefined ? { logTop: fused.logTop, logMargin: fused.logMargin ?? null } : {}),
        ...(fused.logTopologyRelation !== undefined
          ? { logTopologyRelation: fused.logTopologyRelation ?? null }
          : {}),
      };
    }
    return diagnosis;
  }

  /** Build RobustScorer options from diagnose options. */
  private scoreOptions(options: DiagnoseV3Options): Partial<RobustScoreOptions> {
    const scoreOptions: Partial<RobustScoreOptions> = { detectSplit: options.detectSplit !== false };
    if (options.splitIndex !== undefined) scoreOptions.splitIndex = options.splitIndex;
    if (options.traceTopology) scoreOptions.traceTopology = options.traceTopology;
    if (options.faultHint !== undefined) scoreOptions.faultHint = options.faultHint;
    return scoreOptions;
  }

  /** Aggregate metric columns into per-service mean series for graph discovery. */
  private serviceMatrix(fullMetrics: Matrix, metricNames: readonly string[]): Matrix {
    const cols = Math.min(metricNames.length, fullMetrics.columns);
    const groups = new Map<string, number[]>();
    for (let j = 0; j < cols; j++) {
      const service = defaultServiceExtractor(metricNames[j]!);
      if (!service) continue;
      const list = groups.get(service);
      if (list) list.push(j);
      else groups.set(service, [j]);
    }
    const services = [...groups.keys()].sort();
    const values: number[][] = [];
    for (let i = 0; i < fullMetrics.rows; i++) {
      const row: number[] = [];
      for (const service of services) {
        const indexes = groups.get(service)!;
        let sum = 0;
        for (const j of indexes) sum += fullMetrics.get(i, j);
        row.push(sum / indexes.length);
      }
      values.push(row);
    }
    return new Matrix(values.length > 0 ? values : [[0]]);
  }
}

// ── Fallback: Simple Z-score Detector ──────────────────────────────────

function zscoreAnomalyDetection(
  data: Matrix,
  serviceNames: string[],
  tailFraction: number,
  threshold: number,
): string[] {
  const n = data.rows;
  const tail = Math.max(1, Math.floor(n * tailFraction));

  const anomalous: string[] = [];
  for (let j = 0; j < serviceNames.length; j++) {
    const fullCol: number[] = [];
    for (let i = 0; i < n; i++) fullCol.push(data.get(i, j));
    const recentCol = fullCol.slice(-tail);

    const fullMean = fullCol.reduce((s, v) => s + v, 0) / fullCol.length;
    const fullStd = Math.sqrt(fullCol.reduce((s, v) => s + (v - fullMean) ** 2, 0) / fullCol.length) || 1;
    const recentMean = recentCol.reduce((s, v) => s + v, 0) / recentCol.length;
    const zScore = (recentMean - fullMean) / fullStd;

    if (Math.abs(zScore) > threshold) {
      anomalous.push(serviceNames[j]!);
    }
  }
  return anomalous.length > 0 ? anomalous : serviceNames.slice(0, Math.min(3, serviceNames.length));
}

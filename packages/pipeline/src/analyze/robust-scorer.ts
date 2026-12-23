/**
 * RobustScorer — multi-metric distribution-shift root cause scoring.
 *
 * Scores every metric column by the robust shift between a normal window
 * and an incident window:
 *
 *   raw(c) = |median(x_post) − median(x_pre)| / scale(x_pre)
 *
 * where `scale` is the interquartile range (IQR) of the normal window,
 * falling back to MAD · 1.4826 and then to the standard deviation when the
 * IQR degenerates. Columns whose normal window is constant receive zero
 * evidence (never NaN/Infinity) so every returned score is finite for any
 * finite input.
 *
 * Per-metric shifts are summed per service (default transform `linear`):
 *
 *   score(s) = Σ_{c ∈ metrics(s)} raw(c) · weight(c)
 *
 * where `weight(c)` is `negativeShiftWeight` (default 0.5) when the post
 * median is lower than the pre median and `1` otherwise. Downward shifts
 * usually reflect traffic or workload side-effects of an upstream fault;
 * discounting them keeps upward resource and latency stress dominant while
 * still preserving partial evidence from decreases.
 *
 * Services do not propagate latency equally: a caller's end-to-end latency
 * includes its callees' latency, so a long-baseline-latency aggregator can
 * show a larger relative spike than the downstream service that actually
 * degraded. The optional `latencyHierarchyDiscount` (default 0.4) multiplies
 * each eligible service score by `1 - discount * baselineLatencyPercentile`,
 * where the percentile is the ascending rank of the service's median
 * normal-window latency among all scored services. The lowest-baseline
 * service is unchanged and the highest-baseline service is discounted by at
 * most `discount`; ties share the average percentile. A service is eligible
 * only when its p50 latency shift stays below half of its p90 latency shift
 * (or it has no p50 evidence): a broad median shift marks direct latency
 * injection on that service rather than inherited tail amplification, so
 * those services keep their full score. Setting the discount to 0 restores
 * pure magnitude ranking.
 *
 * The optional `callHierarchyTransfer` (default 0.5) handles tail-amplified
 * callers on `loss`/`delay` incidents when a directed call topology and a
 * `loss`/`delay` fault hint are supplied. A caller whose latency score is
 * tail-shaped (p50 latency score at most `callHierarchyMaxCallerTailRatio`
 * times its p90 score, or no p90 evidence) transfers `fx` of its latency
 * score to the reachable downstream callee with the largest latency score
 * that still carries non-trivial evidence (`score >= share * caller.score`
 * and p50 score `>= p50Share * caller.p50Score`). The transfer runs before
 * the latency hierarchy discount, never changes rankings without both a
 * topology and a `loss`/`delay` hint, and is bounded to finite values.
 *
 * A `log1p` or `sqrt` transform is available when extreme spikes must be
 * compressed; on RCAEval full-suite evaluation the linear transform scores
 * higher overall because the relative dispersion floor already bounds
 * individual metric shifts. The default floor is 0.3 of the normal median:
 * shifts smaller than the floor map to rawScore < 1, which keeps
 * heavy-tailed latency columns from drowning out multi-metric resource
 * evidence.
 *
 * Multi-metric evidence matters: on the RCAEval RE1 benchmark (CUSUM detect),
 * scoring all metric families (CPU, memory, disk I/O, latency, errors,
 * workload), summing per service and applying the latency hierarchy discount
 * reaches AC@1 = 0.944 (Online Boutique), 0.960 (Sock Shop), 0.968
 * (Train Ticket) — see
 * `docs/product-introduction.md`. Using a single metric per service
 * (e.g. latency only) drops accuracy sharply because resource faults
 * (CPU / memory / disk) may barely move request latency.
 *
 * The design follows the robust-scoring idea of BARO (Pham et al., FSE
 * 2024) but replaces max-deviation-over-post with a median-shift statistic
 * and linear cross-metric summation, which are substantially less
 * sensitive to isolated spikes.
 *
 * @packageDocumentation
 */

import type { Matrix } from 'ml-matrix';
import { serviceTopologyKey } from './multi-source.js';
import type { TraceTopology } from './multi-source.js';

// ── Types ─────────────────────────────────────────────────────────────

export type RobustAggregation = 'sum' | 'max' | 'mean' | 'topk';
export type RobustTransform = 'log1p' | 'sqrt' | 'linear';
export type RobustScaleFallback = 'iqr' | 'mad' | 'std';

export interface RobustScorerConfig {
  /** How per-metric scores are combined within a service (default: `sum`). */
  aggregation: RobustAggregation;
  /** Number of metrics kept when `aggregation` is `topk` (default: 3). */
  topK: number;
  /** Monotone compression applied to each metric shift (default: `linear`). */
  transform: RobustTransform;
  /** Dispersion estimate for the normal window (default: `iqr`). */
  scale: RobustScaleFallback;
  /** Minimum finite observations required in each window (default: 3). */
  minSamples: number;
  /**
   * Relative dispersion floor as a fraction of |preMedian| (default: 0.3).
   * Prevents near-zero IQR/MAD scales on slowly moving or quantized series
   * from turning tiny absolute changes into unbounded z-scores, and keeps
   * heavy-tailed latency columns from drowning out multi-metric resource
   * evidence: a shift smaller than the floor maps to rawScore < 1.
   */
  minScaleFraction: number;
  /**
   * Weight applied to shifts whose incident median is below the normal median
   * (default: 0.5, clamped to [0, 1]). Downward resource/workload shifts are
   * often traffic side-effects of an upstream fault, while rising resource and
   * latency shifts are direct stress signatures, so decreases receive
   * conservative weight.
   */
  negativeShiftWeight: number;
  /**
   * Maximum multiplicative discount for services with the highest baseline
   * latency (default: 0.4, clamped to [0, 1], 0 disables). Callers inherit
   * callee latency, so high-baseline aggregators can outrank the degraded
   * downstream service on a relative shift; this bounded prior discounts
   * them by `1 - latencyHierarchyDiscount * baselineLatencyPercentile`.
   * Services whose p50 latency shift is at least half of their p90 shift
   * are exempt: a broad median shift indicates direct latency injection on
   * that service rather than inherited tail amplification.
   */
  latencyHierarchyDiscount: number;
  /**
   * Fraction of a tail-shaped caller's latency score transferred to the
   * best-evidenced reachable downstream callee on `loss`/`delay` incidents
   * (default: 0.5, clamped to [0, 1], 0 disables). Requires `traceTopology`
   * and a `loss`/`delay` `faultHint` in {@link RobustScoreOptions}.
   */
  callHierarchyTransfer: number;
  /**
   * Minimum downstream total score relative to the caller score for a
   * downstream callee to receive transfer (default: 0.02, clamped to [0, 1]).
   */
  callHierarchyMinDownstreamShare: number;
  /**
   * Minimum downstream p50 latency score relative to the caller p50 score
   * for a downstream callee to receive transfer (default: 0.05, clamped to [0, 1]).
   */
  callHierarchyMinDownstreamP50Share: number;
  /**
   * Maximum caller p50/p90 latency-score ratio for tail-shaped caller
   * evidence (default: 1.0, clamped to >= 0). Callers with broader median
   * shifts keep their score instead of transferring.
   */
  callHierarchyMaxCallerTailRatio: number;
  /**
   * Co-movement gate used when several reachable downstream candidates are
   * eligible for transfer (default: 0.5, clamped to [0, 1], 0 disables).
   * The caller's post-window latency series is correlated with each eligible
   * callee's latency series; candidates whose mean Pearson correlation is
   * below this fraction of the strongest candidate's correlation (or
   * non-positive) are dropped before ranking by latency score, total score
   * then name. A propagating caller's latency follows the degraded callee,
   * so an uncorrelated sibling should not win attribution just by having a
   * larger relative score.
   */
  callHierarchyMinCorrelationRatio: number;
  /**
   * Sliding-window size as a fraction of the incident window used to measure
   * transient resource peaks for `loss`/`delay` incidents (default: 0.06,
   * clamped to >= 0, 0 disables). A brief fault can end before the incident
   * window median moves, so the full-window median under-scores it; a capped
   * transient boost recovers that evidence without rewarding late spikes.
   */
  transientPeakWindowFraction: number;
  /**
   * Weight applied to the summed transient excess above the full-window
   * metric score (default: 0.4, clamped to >= 0). A single-service boost is
   * capped by `transientPeakMaxBoost`.
   */
  transientPeakWeight: number;
  /**
   * Maximum additive score from transient peaks per service (default: 2.0,
   * clamped to >= 0). Bounding the boost prevents a noisy high-variance
   * counter spike on one service from displacing a strong, broad leader.
   */
  transientPeakMaxBoost: number;
  /**
   * Minimum ratio between the strongest and runner-up service transient
   * excess required before any transient boost is applied (default: 1.5,
   * clamped to >= 1; 1 disables the gate). Pervasive bursts across many
   * services indicate shared load or measurement noise, whereas a single
   * dominant transient isolates a brief fault; requiring dominance keeps the
   * boost from lifting an entire noisy cohort.
   */
  transientPeakDominanceRatio: number;
  /** Optional cap applied to raw shift before transform; `null` = no cap. */
  clipScore: number | null;
  /** Metric-column prefixes excluded from scoring (infrastructure series). */
  excludePrefixes: readonly string[];
  /** Metric-column substrings excluded from scoring (queue/session noise). */
  excludeSubstrings: readonly string[];
  /** Custom metric-name → service mapping; return `null` to skip a column. */
  serviceExtractor?: (column: string) => string | null;
  /** CUSUM baseline fraction used when detecting a changepoint. */
  cusumBaselineFraction: number;
  /** CUSUM drift parameter (in robust σ units). */
  cusumDrift: number;
  /** CUSUM decision threshold. */
  cusumThreshold: number;
}

export interface MetricContribution {
  /** Metric column name. */
  column: string;
  /** Extracted service name. */
  service: string;
  /** Number of finite normal-window samples used. */
  preSamples: number;
  /** Median of the normal window. */
  preMedian: number;
  /** Robust dispersion estimate of the normal window. */
  preScale: number;
  /** Median of the incident window. */
  postMedian: number;
  /** Uncompressed robust shift |postMedian − preMedian| / preScale. */
  rawScore: number;
  /** Compressed score (after `transform` and optional `clipScore`). */
  score: number;
  /** Which dispersion estimate was used (`floor` when the relative floor dominated), or `none` for zero-variance data. */
  scaleSource: 'iqr' | 'mad' | 'std' | 'floor' | 'none';
}

export interface ServiceScore {
  /** Service name (unique). */
  service: string;
  /** Aggregated finite score. */
  score: number;
  /** Score normalized by the sum of all service scores (calibrated share). */
  confidence: number;
  /** Number of metric columns contributing to this service. */
  metricCount: number;
  /** Metric with the largest compressed score. */
  topMetric: string;
  /** Sorted per-metric contributions (descending by score). */
  contributions: MetricContribution[];
}

export interface RobustScoreResult {
  /** Services ranked by descending score (deterministic tie-break by name). */
  ranking: ServiceScore[];
  /** Per-metric statistics for every scored column. */
  columns: MetricContribution[];
  /** Index separating normal (pre) and incident (post) windows. */
  splitIndex: number;
  /** Number of columns evaluated. */
  columnCount: number;
}

export interface RobustScoreOptions {
  /** Explicit split index; overrides changepoint detection when provided. */
  splitIndex?: number;
  /** If true, detect the split with CUSUM when `splitIndex` is omitted. */
  detectSplit: boolean;
  /**
   * Optional directed service call topology (caller -> callee) used by
   * `callHierarchyTransfer`. No ranking changes when omitted or empty.
   */
  traceTopology?: TraceTopology | null;
  /**
   * Optional incident fault category. Only `loss` and `delay` (case
   * insensitive) enable `callHierarchyTransfer`; other values leave the
   * metric ranking unchanged.
   */
  faultHint?: string;
}

// ── Defaults ──────────────────────────────────────────────────────────

const DEFAULT_EXCLUDE_PREFIXES = [
  'main_',
  'frontend-external',
  'redis_',
  'PassthroughCluster',
  'istio-proxy',
  'queue',
  'session',
] as const;

const DEFAULT_EXCLUDE_SUBSTRINGS = ['rabbitmq'] as const;

const DEFAULT_CONFIG: Omit<RobustScorerConfig, 'serviceExtractor'> = {
  aggregation: 'sum',
  topK: 3,
  minScaleFraction: 0.3,
  negativeShiftWeight: 0.5,
  latencyHierarchyDiscount: 0.4,
  callHierarchyTransfer: 0.5,
  callHierarchyMinDownstreamShare: 0.02,
  callHierarchyMinDownstreamP50Share: 0.05,
  callHierarchyMaxCallerTailRatio: 1.0,
  callHierarchyMinCorrelationRatio: 0.5,
  transientPeakWindowFraction: 0.06,
  transientPeakWeight: 0.4,
  transientPeakMaxBoost: 2.0,
  transientPeakDominanceRatio: 1.5,
  transform: 'linear',
  scale: 'iqr',
  minSamples: 3,
  clipScore: null,
  excludePrefixes: DEFAULT_EXCLUDE_PREFIXES,
  excludeSubstrings: DEFAULT_EXCLUDE_SUBSTRINGS,
  cusumBaselineFraction: 0.4,
  cusumDrift: 1.0,
  cusumThreshold: 8.0,
};

// ── Numeric helpers ───────────────────────────────────────────────────

/** Linear-interpolation quantile of a sorted numeric array (matches NumPy). */
function quantileSorted(sorted: number[], q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0]!;
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * frac;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function finiteValues(series: readonly number[]): number[] {
  const out: number[] = [];
  for (const v of series) {
    if (typeof v === 'number' && Number.isFinite(v)) out.push(v);
  }
  return out;
}

/** Round a value to keep diagnostics readable without affecting ranking. */
function finiteOrZero(v: number): number {
  return Number.isFinite(v) ? v : 0;
}

// ── Default service extraction ────────────────────────────────────────

/**
 * Extract the service name from a `<service>_<metric>` column name.
 *
 * Mirrors RCAEval's scoring convention: the service is the prefix before
 * the first underscore, with a database container suffix (`-db`) folded
 * into its owning service. Returns `null` for infrastructure columns
 * excluded by `excludePrefixes` / `excludeSubstrings`.
 */
export function defaultServiceExtractor(
  column: string,
  excludes: { prefixes: readonly string[]; substrings: readonly string[] } = {
    prefixes: DEFAULT_EXCLUDE_PREFIXES,
    substrings: DEFAULT_EXCLUDE_SUBSTRINGS,
  },
): string | null {
  if (!column || column === 'time' || column === 'timestamp' || column === 'index') return null;
  if (excludes.prefixes.some(p => column.startsWith(p))) return null;
  if (excludes.substrings.some(s => column.includes(s))) return null;
  const service = column.split('_')[0];
  if (!service) return null;
  return service.replace(/-db$/, '');
}

// ── RobustScorer ──────────────────────────────────────────────────────

const MIN_CORRELATION_SAMPLES = 8;
const LATENCY_SERIES_SEPARATOR = '\u0000';

/** Column suffix after the service prefix (e.g. `latency-90`). */
function columnMetricSuffix(column: string, service: string): string {
  const prefix = `${service}_`;
  if (column.toLowerCase().startsWith(prefix.toLowerCase())) {
    return column.slice(prefix.length);
  }
  const index = column.lastIndexOf('_');
  return index >= 0 ? column.slice(index + 1) : column;
}

/** Pearson correlation over finite paired samples (0 when ill-defined). */
function pearsonCorrelation(a: readonly number[], b: readonly number[]): number {
  const length = Math.min(a.length, b.length);
  const xs: number[] = [];
  const ys: number[] = [];
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < length; i++) {
    const x = a[i]!;
    const y = b[i]!;
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    xs.push(x);
    ys.push(y);
    sumX += x;
    sumY += y;
  }
  if (xs.length < MIN_CORRELATION_SAMPLES) return 0;
  const meanX = sumX / xs.length;
  const meanY = sumY / ys.length;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < xs.length; i++) {
    const dx = xs[i]! - meanX;
    const dy = ys[i]! - meanY;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if (!(sxx > 0) || !(syy > 0)) return 0;
  const r = sxy / Math.sqrt(sxx * syy);
  if (!Number.isFinite(r)) return 0;
  return Math.max(-1, Math.min(1, r));
}

/**
 * Mean post-window correlation across matching latency columns of a caller
 * and a candidate callee. Missing pairs contribute nothing; returns 0 when
 * no matching latency series exist.
 */
function latencyCoMovement(
  seriesByKey: ReadonlyMap<string, readonly number[]>,
  caller: string,
  candidate: string,
): number {
  if (seriesByKey.size === 0) return 0;
  const prefix = `${caller}${LATENCY_SERIES_SEPARATOR}`;
  const candidatePrefix = `${candidate}${LATENCY_SERIES_SEPARATOR}`;
  let total = 0;
  let count = 0;
  for (const [key, callerSeries] of seriesByKey) {
    if (!key.startsWith(prefix)) continue;
    const suffix = key.slice(prefix.length);
    const candidateSeries = seriesByKey.get(`${candidatePrefix}${suffix}`);
    if (!candidateSeries) continue;
    total += pearsonCorrelation(callerSeries, candidateSeries);
    count += 1;
  }
  return count > 0 ? total / count : 0;
}

interface ScoreEntry {
  service: string;
  score: number;
  contributions: MetricContribution[];
}

interface LatencyStats {
  latencyScore: number;
  p50Score: number;
  p90Score: number;
}

export class RobustScorer {
  readonly config: RobustScorerConfig;

  constructor(config: Partial<RobustScorerConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    const weight = this.config.negativeShiftWeight;
    this.config.negativeShiftWeight = Number.isFinite(weight)
      ? Math.min(1, Math.max(0, weight))
      : DEFAULT_CONFIG.negativeShiftWeight;
    const discount = this.config.latencyHierarchyDiscount;
    this.config.latencyHierarchyDiscount = Number.isFinite(discount)
      ? Math.min(1, Math.max(0, discount))
      : DEFAULT_CONFIG.latencyHierarchyDiscount;
    const transfer = this.config.callHierarchyTransfer;
    this.config.callHierarchyTransfer = Number.isFinite(transfer)
      ? Math.min(1, Math.max(0, transfer))
      : DEFAULT_CONFIG.callHierarchyTransfer;
    const downstreamShare = this.config.callHierarchyMinDownstreamShare;
    this.config.callHierarchyMinDownstreamShare = Number.isFinite(downstreamShare)
      ? Math.min(1, Math.max(0, downstreamShare))
      : DEFAULT_CONFIG.callHierarchyMinDownstreamShare;
    const downstreamP50Share = this.config.callHierarchyMinDownstreamP50Share;
    this.config.callHierarchyMinDownstreamP50Share = Number.isFinite(downstreamP50Share)
      ? Math.min(1, Math.max(0, downstreamP50Share))
      : DEFAULT_CONFIG.callHierarchyMinDownstreamP50Share;
    const tailRatio = this.config.callHierarchyMaxCallerTailRatio;
    this.config.callHierarchyMaxCallerTailRatio = Number.isFinite(tailRatio)
      ? Math.max(0, tailRatio)
      : DEFAULT_CONFIG.callHierarchyMaxCallerTailRatio;
    const corrRatio = this.config.callHierarchyMinCorrelationRatio;
    this.config.callHierarchyMinCorrelationRatio = Number.isFinite(corrRatio)
      ? Math.min(1, Math.max(0, corrRatio))
      : DEFAULT_CONFIG.callHierarchyMinCorrelationRatio;
    const peakFraction = this.config.transientPeakWindowFraction;
    this.config.transientPeakWindowFraction = Number.isFinite(peakFraction)
      ? Math.max(0, peakFraction)
      : DEFAULT_CONFIG.transientPeakWindowFraction;
    const peakWeight = this.config.transientPeakWeight;
    this.config.transientPeakWeight = Number.isFinite(peakWeight)
      ? Math.max(0, peakWeight)
      : DEFAULT_CONFIG.transientPeakWeight;
    const peakBoost = this.config.transientPeakMaxBoost;
    this.config.transientPeakMaxBoost = Number.isFinite(peakBoost)
      ? Math.max(0, peakBoost)
      : DEFAULT_CONFIG.transientPeakMaxBoost;
    const peakDominance = this.config.transientPeakDominanceRatio;
    this.config.transientPeakDominanceRatio = Number.isFinite(peakDominance)
      ? Math.max(1, peakDominance)
      : DEFAULT_CONFIG.transientPeakDominanceRatio;
    if (config.excludePrefixes) this.config.excludePrefixes = config.excludePrefixes;
    if (config.excludeSubstrings) this.config.excludeSubstrings = config.excludeSubstrings;
    if (config.serviceExtractor) this.config.serviceExtractor = config.serviceExtractor;
  }

  /** Human-readable description used by integrity / handshake helpers. */
  describe(): {
    algorithm: string;
    aggregation: RobustAggregation;
    transform: RobustTransform;
    scale: RobustScaleFallback;
    minScaleFraction: number;
    negativeShiftWeight: number;
    latencyHierarchyDiscount: number;
    callHierarchyTransfer: number;
    callHierarchyMinDownstreamShare: number;
    callHierarchyMinDownstreamP50Share: number;
    callHierarchyMaxCallerTailRatio: number;
    callHierarchyMinCorrelationRatio: number;
    transientPeakWindowFraction: number;
    transientPeakWeight: number;
    transientPeakMaxBoost: number;
    transientPeakDominanceRatio: number;
    version: string;
  } {
    return {
      algorithm: 'robust-scorer',
      aggregation: this.config.aggregation,
      transform: this.config.transform,
      scale: this.config.scale,
      minScaleFraction: this.config.minScaleFraction,
      negativeShiftWeight: this.config.negativeShiftWeight,
      latencyHierarchyDiscount: this.config.latencyHierarchyDiscount,
      callHierarchyTransfer: this.config.callHierarchyTransfer,
      callHierarchyMinDownstreamShare: this.config.callHierarchyMinDownstreamShare,
      callHierarchyMinDownstreamP50Share: this.config.callHierarchyMinDownstreamP50Share,
      callHierarchyMaxCallerTailRatio: this.config.callHierarchyMaxCallerTailRatio,
      callHierarchyMinCorrelationRatio: this.config.callHierarchyMinCorrelationRatio,
      transientPeakWindowFraction: this.config.transientPeakWindowFraction,
      transientPeakWeight: this.config.transientPeakWeight,
      transientPeakMaxBoost: this.config.transientPeakMaxBoost,
      transientPeakDominanceRatio: this.config.transientPeakDominanceRatio,
      version: '1.6.0',
    };
  }

  /**
   * Score columns from pre-split normal and incident matrices.
   *
   * @param pre — normal-window rows [time][column]
   * @param post — incident-window rows [time][column]
   * @param columnNames — one label per column
   */
  scoreSplit(
    pre: readonly (readonly number[])[],
    post: readonly (readonly number[])[],
    columnNames: readonly string[],
    options: Partial<RobustScoreOptions> = {},
  ): RobustScoreResult {
    const columns: MetricContribution[] = [];
    const latencySeries = new Map<string, number[]>();
    const fault = options.faultHint?.trim().toLowerCase();
    const collectPost = fault === 'loss' || fault === 'delay';
    const postSeriesByColumn = new Map<string, number[]>();

    for (let j = 0; j < columnNames.length; j++) {
      const column = columnNames[j]!;
      const service = this.resolveService(column);
      if (!service) continue;

      const preSeries: number[] = [];
      for (const row of pre) preSeries.push(row[j] ?? Number.NaN);
      const postSeries: number[] = [];
      for (const row of post) postSeries.push(row[j] ?? Number.NaN);

      const contribution = this.scoreMetric(column, service, preSeries, postSeries);
      if (contribution) {
        columns.push(contribution);
        if (collectPost) postSeriesByColumn.set(column, postSeries);
        if (/latency/i.test(column)) {
          const suffix = columnMetricSuffix(column, service);
          latencySeries.set(`${service}${LATENCY_SERIES_SEPARATOR}${suffix}`, postSeries);
        }
      }
    }

    const ranking = this.aggregate(columns, options, latencySeries, postSeriesByColumn);
    return {
      ranking,
      columns,
      splitIndex: pre.length,
      columnCount: columns.length,
    };
  }

  /**
   * Score a full matrix, splitting into normal and incident windows at
   * `splitIndex` (or by CUSUM when omitted and `detectSplit` is true).
   */
  scoreMatrix(
    data: Matrix,
    columnNames: readonly string[],
    options: Partial<RobustScoreOptions> = {},
  ): RobustScoreResult {
    const rows = data.rows;
    const cols = Math.min(columnNames.length, data.columns);
    const matrixColumns = columnNames.slice(0, cols);

    let splitIndex = options.splitIndex;
    if (splitIndex === undefined) {
      splitIndex = options.detectSplit === false ? Math.floor(rows / 2) : this.detectSplitMatrix(data, matrixColumns);
    }
    splitIndex = Math.max(1, Math.min(rows - 1, Math.floor(splitIndex)));

    const pre: number[][] = [];
    const post: number[][] = [];
    for (let i = 0; i < rows; i++) {
      const row: number[] = [];
      for (let j = 0; j < cols; j++) row.push(data.get(i, j));
      if (i < splitIndex) pre.push(row);
      else post.push(row);
    }

    return this.scoreSplit(pre, post, matrixColumns, options);
  }

  /**
   * Score a map of `column -> full time series`, splitting by index or by
   * CUSUM changepoint detection.
   */
  scoreSeries(
    columns: Record<string, readonly number[]>,
    options: Partial<RobustScoreOptions> = {},
  ): RobustScoreResult {
    const names = Object.keys(columns);
    if (names.length === 0) {
      return { ranking: [], columns: [], splitIndex: 0, columnCount: 0 };
    }

    const length = Math.max(...names.map(n => columns[n]!.length));
    const matrixLike: number[][] = [];
    for (let i = 0; i < length; i++) {
      const row: number[] = [];
      for (const n of names) row.push(columns[n]![i] ?? Number.NaN);
      matrixLike.push(row);
    }

    let splitIndex = options.splitIndex;
    if (splitIndex === undefined) {
      splitIndex = options.detectSplit === false
        ? Math.floor(length / 2)
        : this.detectSplitColumns(columns);
    }
    splitIndex = Math.max(1, Math.min(length - 1, Math.floor(splitIndex)));

    const pre = matrixLike.slice(0, splitIndex);
    const post = matrixLike.slice(splitIndex);
    return this.scoreSplit(pre, post, names, options);
  }

  /**
   * Estimate the fault onset index with a column-wise robust CUSUM and
   * return the mean of detected changepoints (median/midpoint fallback).
   *
   * Exposed so callers can use the same split for several scorers.
   */
  detectChangepoint(series: readonly number[], config: Partial<RobustScorerConfig> = {}): number {
    const n = series.length;
    const minSamples = config.minSamples ?? this.config.minSamples;
    if (n < Math.max(2 * minSamples, 10)) return Math.floor(n / 2);

    const baselineFraction = config.cusumBaselineFraction ?? this.config.cusumBaselineFraction;
    const k = config.cusumDrift ?? this.config.cusumDrift;
    const h = config.cusumThreshold ?? this.config.cusumThreshold;

    const baselineEnd = Math.max(minSamples, Math.floor(n * baselineFraction));
    const baseline = finiteValues(series.slice(0, baselineEnd));
    if (baseline.length < minSamples) return Math.floor(n / 2);

    const med = medianOf(baseline);
    const absDev = baseline.map(v => Math.abs(v - med));
    const mad = medianOf(absDev) * 1.4826;
    const std = Math.sqrt(baseline.reduce((s, v) => s + (v - med) ** 2, 0) / baseline.length);
    const scale = mad > 1e-12 ? mad : std > 1e-12 ? std : 0;

    if (scale === 0) return Math.floor(n / 2);

    let s = 0;
    let maxS = 0;
    let maxIndex = 0;
    let lastZero = 0;

    for (let i = 0; i < n; i++) {
      const v = series[i]!;
      const z = Number.isFinite(v) ? (v - med) / scale : 0;
      s = Math.max(0, s + z - k);
      if (s === 0) lastZero = i;
      if (s > maxS) {
        maxS = s;
        maxIndex = i;
      }
    }

    if (maxS <= h) return Math.floor(n / 2);
    return lastZero > 0 && lastZero < maxIndex ? lastZero : Math.max(0, maxIndex - 1);
  }

  /** Detect split index across named metric columns (mean of CUSUM onsets). */
  detectSplitColumns(columns: Record<string, readonly number[]>, config: Partial<RobustScorerConfig> = {}): number {
    const names = Object.keys(columns);
    if (names.length === 0) return 0;
    const length = Math.max(...names.map(n => columns[n]!.length));
    if (length < 2) return 0;

    const onsetIndexes: number[] = [];
    for (const name of names) {
      const col = columns[name]!;
      const finiteCount = finiteValues(col).length;
      if (finiteCount < Math.max(2 * this.config.minSamples, 10)) continue;
      const cp = this.detectChangepoint(col, config);
      onsetIndexes.push(cp);
    }
    if (onsetIndexes.length === 0) return Math.floor(length / 2);
    const mean = onsetIndexes.reduce((s, v) => s + v, 0) / onsetIndexes.length;
    return Math.max(1, Math.min(length - 1, Math.round(mean)));
  }

  /** Detect split index across matrix columns (excluded columns are skipped). */
  detectSplitMatrix(
    data: Matrix,
    columnNames: readonly string[],
    config: Partial<RobustScorerConfig> = {},
  ): number {
    const cols = Math.min(columnNames.length, data.columns);
    const map: Record<string, number[]> = {};
    for (let j = 0; j < cols; j++) {
      const name = columnNames[j]!;
      if (!this.resolveService(name)) continue;
      const series: number[] = [];
      for (let i = 0; i < data.rows; i++) series.push(data.get(i, j));
      map[name] = series;
    }
    return this.detectSplitColumns(map, config);
  }

  // ── Internals ───────────────────────────────────────────────────────

  private resolveService(column: string): string | null {
    if (this.config.serviceExtractor) {
      const custom = this.config.serviceExtractor(column);
      return custom ? custom : null;
    }
    return defaultServiceExtractor(column, {
      prefixes: this.config.excludePrefixes,
      substrings: this.config.excludeSubstrings,
    });
  }

  private scoreMetric(
    column: string,
    service: string,
    preSeries: readonly number[],
    postSeries: readonly number[],
  ): MetricContribution | null {
    const pre = finiteValues(preSeries);
    const post = finiteValues(postSeries);
    if (pre.length < this.config.minSamples || post.length === 0) return null;

    const preMedian = medianOf(pre);
    const postMedian = medianOf(post);
    if (!Number.isFinite(preMedian) || !Number.isFinite(postMedian)) return null;

    const sorted = [...pre].sort((a, b) => a - b);
    const q25 = quantileSorted(sorted, 0.25);
    const q75 = quantileSorted(sorted, 0.75);
    const iqr = q75 - q25;
    const mad = medianOf(sorted.map(v => Math.abs(v - preMedian))) * 1.4826;
    const mean = pre.reduce((s, v) => s + v, 0) / pre.length;
    const std = Math.sqrt(pre.reduce((s, v) => s + (v - mean) ** 2, 0) / pre.length);

    let scale = 0;
    let scaleSource: MetricContribution['scaleSource'] = 'none';
    const candidates: Array<[MetricContribution['scaleSource'], number]> = this.config.scale === 'std'
      ? [['std', std], ['iqr', iqr], ['mad', mad]]
      : this.config.scale === 'mad'
        ? [['mad', mad], ['iqr', iqr], ['std', std]]
        : [['iqr', iqr], ['mad', mad], ['std', std]];
    for (const [source, value] of candidates) {
      if (Number.isFinite(value) && value > 1e-12) {
        scale = value;
        scaleSource = source;
        break;
      }
    }
    if (scale > 0) {
      const frac = Number.isFinite(this.config.minScaleFraction)
        ? Math.max(0, this.config.minScaleFraction)
        : 0;
      const floor = Math.abs(preMedian) * frac;
      if (floor > scale) {
        scale = floor;
        scaleSource = 'floor';
      }
    }

    let rawScore = 0;
    if (scale > 0) {
      rawScore = Math.abs(postMedian - preMedian) / scale;
      if (this.config.clipScore !== null && Number.isFinite(this.config.clipScore)) {
        rawScore = Math.min(rawScore, Math.max(0, this.config.clipScore));
      }
    }
    rawScore = finiteOrZero(rawScore);

    let score = rawScore;
    if (this.config.transform === 'log1p') score = Math.log1p(Math.max(0, rawScore));
    else if (this.config.transform === 'sqrt') score = Math.sqrt(Math.max(0, rawScore));
    if (postMedian < preMedian) score *= this.config.negativeShiftWeight;
    score = finiteOrZero(score);

    return {
      column,
      service,
      preSamples: pre.length,
      preMedian: finiteOrZero(preMedian),
      preScale: finiteOrZero(scale),
      postMedian: finiteOrZero(postMedian),
      rawScore,
      score,
      scaleSource,
    };
  }

  private latencyStats(entry: ScoreEntry): LatencyStats {
    let latencyScore = 0;
    let p50Score = 0;
    let p90Score = 0;
    for (const c of entry.contributions) {
      const score = Math.max(0, c.score);
      if (/latency/i.test(c.column)) latencyScore += score;
      if (/latency-50/i.test(c.column)) p50Score += score;
      else if (/latency-90/i.test(c.column)) p90Score += score;
    }
    return { latencyScore: finiteOrZero(latencyScore), p50Score: finiteOrZero(p50Score), p90Score: finiteOrZero(p90Score) };
  }

  /** Directed reachability closure keyed by `serviceTopologyKey`, excluding self. */
  private buildReachability(topology: TraceTopology): Map<string, Set<string>> {
    const adjacency = new Map<string, Set<string>>();
    for (const edge of topology) {
      if (
        !edge ||
        typeof edge.caller !== 'string' ||
        typeof edge.callee !== 'string' ||
        edge.caller.length === 0 ||
        edge.callee.length === 0
      ) {
        continue;
      }
      const caller = serviceTopologyKey(edge.caller);
      const callee = serviceTopologyKey(edge.callee);
      if (caller.length === 0 || callee.length === 0 || caller === callee) continue;
      let next = adjacency.get(caller);
      if (!next) {
        next = new Set<string>();
        adjacency.set(caller, next);
      }
      next.add(callee);
    }
    const reach = new Map<string, Set<string>>();
    for (const start of adjacency.keys()) {
      const seen = new Set<string>([start]);
      const queue = [start];
      for (let head = 0; head < queue.length; head++) {
        const current = queue[head]!;
        for (const next of adjacency.get(current) ?? []) {
          if (seen.has(next)) continue;
          seen.add(next);
          queue.push(next);
        }
      }
      seen.delete(start);
      reach.set(start, seen);
    }
    return reach;
  }

  /**
   * Transfer part of a tail-shaped caller's latency score to the strongest
   * reachable downstream callee with independent evidence.
   */
  private applyCallHierarchyTransfer(
    entries: ScoreEntry[],
    options: Partial<RobustScoreOptions>,
    latencySeries: ReadonlyMap<string, readonly number[]>,
  ): void {
    const fraction = this.config.callHierarchyTransfer;
    if (!(fraction > 0) || entries.length < 2) return;
    const fault = options.faultHint?.trim().toLowerCase();
    if (fault !== 'loss' && fault !== 'delay') return;
    const topology = options.traceTopology;
    if (!Array.isArray(topology) || topology.length === 0) return;

    const reach = this.buildReachability(topology);
    if (reach.size === 0) return;

    const byKey = new Map<string, ScoreEntry[]>();
    const origin = new Map<string, number>();
    const stats = new Map<string, LatencyStats>();
    for (const entry of entries) {
      origin.set(entry.service, entry.score);
      stats.set(entry.service, this.latencyStats(entry));
      const key = serviceTopologyKey(entry.service);
      if (key.length === 0) continue;
      const list = byKey.get(key);
      if (list) list.push(entry);
      else byKey.set(key, [entry]);
    }

    const adds = new Map<string, number>();
    for (const caller of entries) {
      const callerStats = stats.get(caller.service)!;
      const callerLatency = callerStats.latencyScore;
      if (!(callerLatency > 0)) continue;
      if (
        callerStats.p90Score > 0 &&
        callerStats.p50Score > this.config.callHierarchyMaxCallerTailRatio * callerStats.p90Score
      ) {
        continue;
      }
      const reachableKeys = reach.get(serviceTopologyKey(caller.service));
      if (!reachableKeys) continue;

      const eligible: Array<{
        candidate: ScoreEntry;
        latency: number;
        total: number;
        correlation: number;
      }> = [];
      for (const key of reachableKeys) {
        for (const candidate of byKey.get(key) ?? []) {
          const candidateStats = stats.get(candidate.service)!;
          if (!(candidateStats.latencyScore > 0)) continue;
          const candidateTotal = origin.get(candidate.service)!;
          if (candidateTotal < this.config.callHierarchyMinDownstreamShare * caller.score) continue;
          if (candidateStats.p50Score < this.config.callHierarchyMinDownstreamP50Share * callerStats.p50Score) continue;
          eligible.push({
            candidate,
            latency: candidateStats.latencyScore,
            total: candidateTotal,
            correlation: 0,
          });
        }
      }
      if (eligible.length === 0) continue;
      let pool = eligible;
      const corrRatio = this.config.callHierarchyMinCorrelationRatio;
      if (eligible.length > 1 && corrRatio > 0 && latencySeries.size > 0) {
        let maxCorrelation = 0;
        for (const item of eligible) {
          item.correlation = latencyCoMovement(latencySeries, caller.service, item.candidate.service);
          if (item.correlation > maxCorrelation) maxCorrelation = item.correlation;
        }
        if (maxCorrelation > 0) {
          const floor = corrRatio * maxCorrelation;
          pool = eligible.filter(item => item.correlation > 0 && item.correlation >= floor);
        }
      }
      let best = pool[0]!;
      for (let i = 1; i < pool.length; i++) {
        const item = pool[i]!;
        if (
          item.latency > best.latency ||
          (item.latency === best.latency &&
            (item.total > best.total ||
              (item.total === best.total &&
                item.candidate.service.localeCompare(best.candidate.service) < 0)))
        ) {
          best = item;
        }
      }
      const moved = fraction * callerLatency;
      caller.score = finiteOrZero(caller.score - moved);
      adds.set(best.candidate.service, (adds.get(best.candidate.service) ?? 0) + moved);
    }
    for (const entry of entries) {
      const add = adds.get(entry.service);
      if (add !== undefined) entry.score = finiteOrZero(entry.score + add);
    }
  }

  /**
   * Discount each service by its baseline-latency percentile.
   *
   * Baseline latency is the median normal-window median across the
   * service's `*latency*` columns. Ties share the average ascending
   * percentile so ordering is deterministic and symmetric. The factor is
   * `1 - latencyHierarchyDiscount * percentile`; when the discount is 0 or
   * fewer than two services expose latency evidence the scores are
   * untouched.
   */
  private applyLatencyHierarchyDiscount(entries: ScoreEntry[]): void {
    const discount = this.config.latencyHierarchyDiscount;
    if (!(discount > 0) || entries.length < 2) return;
    const baselines: Array<{ service: string; value: number }> = [];
    for (const entry of entries) {
      const latencyValues = entry.contributions
        .filter(c => /latency/i.test(c.column) && Number.isFinite(c.preMedian))
        .map(c => c.preMedian);
      if (latencyValues.length === 0) continue;
      baselines.push({ service: entry.service, value: medianOf(latencyValues) });
    }
    if (baselines.length < 2) return;
    baselines.sort((a, b) => a.value - b.value || a.service.localeCompare(b.service));
    const maxRank = baselines.length - 1;
    const percentiles = new Map<string, number>();
    for (let i = 0; i < baselines.length; ) {
      let j = i;
      while (j + 1 < baselines.length && Math.abs(baselines[j + 1]!.value - baselines[i]!.value) <= 1e-12) j++;
      const percentile = ((i + j) / 2) / maxRank;
      for (let k = i; k <= j; k++) percentiles.set(baselines[k]!.service, percentile);
      i = j + 1;
    }
    for (const entry of entries) {
      const percentile = percentiles.get(entry.service);
      if (percentile === undefined) continue;
      let p50Score = 0;
      let p90Score = 0;
      for (const c of entry.contributions) {
        if (/latency-50/i.test(c.column)) p50Score += Math.max(0, c.score);
        else if (/latency-90/i.test(c.column)) p90Score += Math.max(0, c.score);
      }
      if (p50Score > 0 && (p90Score <= 0 || p50Score >= 0.5 * p90Score)) continue;
      entry.score = finiteOrZero(entry.score * (1 - discount * percentile));
    }
  }

  /**
   * Add a capped transient-peak boost for brief `loss`/`delay` incidents.
   *
   * For each non-latency metric, the incident series is scanned with a short
   * sliding window; the largest window-median shift above the full-window
   * contribution score is excess transient evidence. Excess is summed per
   * service and only the single dominant service receives a boost when its
   * excess dominates the runner-up by `transientPeakDominanceRatio`; the
   * boost is scaled by `transientPeakWeight` and clamped to
   * `transientPeakMaxBoost` so a single brief spike cannot dominate a strong
   * broad leader or lift a pervasive noisy cohort. No effect for other fault
   * hints or non-positive settings.
   */
  private applyTransientPeakBoost(
    entries: ScoreEntry[],
    columns: readonly MetricContribution[],
    options: Partial<RobustScoreOptions>,
    postSeriesByColumn: ReadonlyMap<string, readonly number[]>,
  ): void {
    const weight = this.config.transientPeakWeight;
    const maxBoost = this.config.transientPeakMaxBoost;
    const fraction = this.config.transientPeakWindowFraction;
    if (!(weight > 0) || !(maxBoost > 0) || !(fraction > 0) || postSeriesByColumn.size === 0) return;
    const fault = options.faultHint?.trim().toLowerCase();
    if (fault !== 'loss' && fault !== 'delay') return;

    const excessByService = new Map<string, number>();
    for (const column of columns) {
      if (/latency/i.test(column.column)) continue;
      if (!(column.preScale > 1e-12) || !Number.isFinite(column.preMedian)) continue;
      const post = postSeriesByColumn.get(column.column);
      if (!post || post.length < 3) continue;
      const win = Math.max(3, Math.floor(post.length * fraction));
      const step = Math.max(1, Math.floor(win / 2));
      let peak = 0;
      for (let start = 0; start + win <= post.length; start += step) {
        const vals: number[] = [];
        for (let i = start; i < start + win; i++) {
          const value = post[i]!;
          if (Number.isFinite(value)) vals.push(value);
        }
        if (vals.length < 3) continue;
        const windowMedian = medianOf(vals);
        let windowScore = Math.abs(windowMedian - column.preMedian) / column.preScale;
        if (windowMedian < column.preMedian) windowScore *= this.config.negativeShiftWeight;
        if (windowScore > peak) peak = windowScore;
      }
      const baseScore = Math.max(0, column.score);
      const excess = peak - baseScore;
      if (excess <= Math.max(0.25, 0.05 * baseScore)) continue;
      excessByService.set(column.service, (excessByService.get(column.service) ?? 0) + excess);
    }
    if (excessByService.size === 0) return;
    let dominant: string | null = null;
    let topExcess = 0;
    let secondExcess = 0;
    for (const [service, excess] of excessByService) {
      if (excess > topExcess) {
        secondExcess = topExcess;
        topExcess = excess;
        dominant = service;
      } else if (excess > secondExcess) {
        secondExcess = excess;
      }
    }
    if (dominant === null) return;
    if (topExcess < this.config.transientPeakDominanceRatio * secondExcess) return;
    for (const entry of entries) {
      if (entry.service !== dominant) continue;
      entry.score = finiteOrZero(entry.score + Math.min(maxBoost, weight * topExcess));
    }
  }

  private aggregate(
    columns: MetricContribution[],
    options: Partial<RobustScoreOptions>,
    latencySeries: ReadonlyMap<string, readonly number[]> = new Map(),
    postSeriesByColumn: ReadonlyMap<string, readonly number[]> = new Map(),
  ): ServiceScore[] {
    const byService = new Map<string, MetricContribution[]>();
    for (const column of columns) {
      const list = byService.get(column.service);
      if (list) list.push(column);
      else byService.set(column.service, [column]);
    }

    const raw: ScoreEntry[] = [];
    for (const [service, contributions] of byService) {
      contributions.sort((a, b) => b.score - a.score || a.column.localeCompare(b.column));
      const values = contributions.map(c => c.score);
      let score = 0;
      switch (this.config.aggregation) {
        case 'max':
          score = Math.max(...values);
          break;
        case 'mean':
          score = values.reduce((s, v) => s + v, 0) / Math.max(1, values.length);
          break;
        case 'topk':
          score = values.slice(0, Math.max(1, this.config.topK)).reduce((s, v) => s + v, 0);
          break;
        case 'sum':
        default:
          score = values.reduce((s, v) => s + v, 0);
          break;
      }
      raw.push({ service, score: finiteOrZero(score), contributions });
    }

    this.applyCallHierarchyTransfer(raw, options, latencySeries);
    this.applyLatencyHierarchyDiscount(raw);
    this.applyTransientPeakBoost(raw, columns, options, postSeriesByColumn);
    raw.sort((a, b) => b.score - a.score || a.service.localeCompare(b.service));
    const total = raw.reduce((s, e) => s + Math.max(0, e.score), 0);

    return raw.map(entry => ({
      service: entry.service,
      score: entry.score,
      confidence: total > 0 ? Math.max(0, entry.score) / total : raw.length > 0 ? 1 / raw.length : 0,
      metricCount: entry.contributions.length,
      topMetric: entry.contributions[0]?.column ?? '',
      contributions: entry.contributions,
    }));
  }
}

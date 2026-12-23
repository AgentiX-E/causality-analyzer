/**
 * Multi-source root cause scoring: metric + trace worst-case latency fusion.
 *
 * {@link RobustScorer} ranks services from metric columns alone. Code-level
 * faults (e.g. RCAEval RE3 `f1`–`f4`) can leave a weak metric signature while
 * one service's worst-case request latency explodes far beyond its peers.
 * This module distils trace spans into compact per-minute worst-case
 * buckets, computes each service's post/pre ratio of a robust peak (the
 * `traceBucketQuantile` quantile of per-minute worst-case durations, default
 * 0.95 so a single bucket outlier cannot dominate), and upgrades the metric
 * ranking only when:
 *
 *   1. the metric ranking is ambiguous — its top-1/top-2 relative margin is
 *      below `ambiguousMargin` (default 0.5);
 *   2. one service shows a decisive trace spike — ratio at least
 *      `minTraceRatio` (default 2x) and relative isolation margin at least
 *      `minTraceMargin` (default 0.4) over the runner-up;
 *   3. that service differs from the metric top-1;
 *   4. the trace top is not an entry root whose end-to-end latency can simply
 *      cascade from the metric top (an entry caller with no incoming call
 *      edge that reaches the metric top cannot override the metric top).
 *
 * The gate is deliberately conservative: confident metric rankings are never
 * overridden, and ambiguous traces without an isolated spike are ignored.
 * Raw spans are never retained — callers may stream them through
 * {@link bucketTraceSpans} to keep memory bounded.
 *
 * Optional raw-log evidence ({@link localizeLogRootCause}) is fused on
 * top of the metric+trace decision behind a high-confidence gate: a log
 * ranking replaces the baseline only when its score and top-1/top-2 margin
 * clear `logMinScore`/`logMinMargin`. Optional directed call topology
 * ({@link TraceTopology}) resolves disagreement causally: when the baseline
 * top calls the log top, the log top is the downstream callee and wins;
 * when the log top calls the baseline top, the log top is an upstream
 * cascade symptom and the baseline wins. Without a directed relation,
 * cross-source consensus marks a confident baseline and vetoes a diverging
 * log top (`logConsensusVeto`). Otherwise the metric+trace result is kept
 * unchanged.
 *
 * @packageDocumentation
 */

import { localizeLogRootCause } from './log-localizer.js';
import type { LogEntry, LogLocalizationResult } from './log-localizer.js';

// ── Types ──────────────────────────────────────────────────────────────

/** One trace span reduced to the fields needed for worst-case latency. */
export interface TraceSpan {
  /** Service that owns the span. */
  service: string;
  /** Span duration in milliseconds (negative/non-finite values are ignored). */
  durationMs: number;
  /** Span start time in epoch milliseconds. */
  timestampMs: number;
  /**
   * Optional operation name. When it is a gRPC path such as
   * `hipstershop.CartService/GetCart`, the span is attributed to the callee
   * service (`cartservice`) because client span duration measures the peer.
   */
  operationName?: string;
}

/** One directed service call edge inferred from trace topology. */
export interface TraceCallEdge {
  /** Upstream caller service. */
  caller: string;
  /** Downstream callee service. */
  callee: string;
}

/** Directed call topology for one case (caller -> callee edges). */
export type TraceTopology = ReadonlyArray<TraceCallEdge>;

/** `[bucketTimestampMs, maxDurationMs, spanCount]` for one bucket. */
export type TraceBucket = [timestampMs: number, maxDurationMs: number, spanCount: number];

/** Per-service time buckets, keyed by service name. */
export type TraceBuckets = Record<string, TraceBucket[]>;

/** Robust latency peak shift for one service. */
export interface TraceShift {
  service: string;
  /** Pre-window robust peak: `traceBucketQuantile` quantile of per-minute maxima. */
  prePeak: number;
  /** Post-window robust peak: `traceBucketQuantile` quantile of per-minute maxima. */
  postPeak: number;
  /** `(postPeak + 1) / (prePeak + 1)` */
  ratio: number;
  preSamples: number;
  postSamples: number;
}

/** Configuration for {@link MultiSourceScorer}. */
export interface MultiSourceConfig {
  /** Metric top-1/top-2 relative margin below which the ranking is ambiguous (default: 0.5). */
  ambiguousMargin: number;
  /** Minimum post/pre worst-case duration ratio for an override (default: 2). */
  minTraceRatio: number;
  /** Minimum relative margin between the top two trace ratios (default: 0.4). */
  minTraceMargin: number;
  /** Minimum spans per service in each window (default: 5). */
  minSamplesPerWindow: number;
  /** Bucket width in milliseconds for {@link bucketTraceSpans} (default: 60000). */
  bucketMs: number;
  /**
   * Quantile of per-minute worst-case bucket durations used as each window's
   * robust peak (default: 0.95, clamped to [0, 1]). Averaging out the top
   * tail suppresses one-minute outliers while sustained spikes remain.
   */
  traceBucketQuantile: number;
  /** Lookback window before the split for log evidence (default: 300000 ms). */
  logLookbackMs: number;
  /** Minimum baseline duration for log evidence (default: 300000 ms). */
  logMinBaselineMs: number;
  /** Weight of new error templates in the log score (default: 0.5). */
  logTemplateWeight: number;
  /** Weight of new error lines in the log score (default: 0.25). */
  logLineWeight: number;
  /** Weight of restart signatures in the log score (default: 3). */
  logRestartWeight: number;
  /** Restart lines needed for the full restart factor (default: 2). */
  logMinRestartLines: number;
  /** Minimum log score required to accept log evidence (default: 1.5). */
  logMinScore: number;
  /** Minimum top-1/top-2 log score margin required to accept log evidence (default: 0.5). */
  logMinMargin: number;
  /**
   * Margin discount applied when the log top is a downstream callee of the
   * baseline top in trace topology (default: 0.1). A causal downstream
   * relation lowers the required margin by this amount (clamped at 0).
   */
  logDownstreamMarginDiscount: number;
  /**
   * Lower log score threshold accepted when the log top is a downstream callee
   * of the baseline top and its margin clears the undiscounted
   * `logMinMargin` (default: 0.5). A directed call edge from the baseline top
   * to the log top is stronger causal evidence than an isolated log spike.
   */
  logDownstreamMinScore: number;
  /** Veto log overrides when metric and trace agree on the same top-1 (default: true). */
  logConsensusVeto: boolean;
  /**
   * Require restart evidence on the log top (or a downstream trace-topology
   * relation) before it may replace a different baseline top (default: true).
   */
  logRequireRestartForOverride: boolean;
}

/** A single ranked metric candidate. */
export interface MetricCandidate {
  service: string;
  score: number;
}

/** Result of a multi-source decision. */
export interface MultiSourceResult {
  /** Ordered service ranking (best first). */
  ranking: string[];
  /** True when a later modality (trace or log) replaced the metric top-1. */
  overridden: boolean;
  /** Which modality produced the top-1 (`none` only when all inputs are empty). */
  source: 'metric' | 'trace' | 'log' | 'none';
  /** Metric top-1 (empty when no metric candidates were supplied). */
  metricTop: string;
  /** Relative metric margin used by the gate. */
  metricMargin: number;
  /** Trace top-1 with sufficient samples, if any. */
  traceTop: string | null;
  /** Relative margin of the trace ranking. */
  traceMargin: number | null;
  /** All trace shifts sorted by decreasing ratio. */
  traceShifts: TraceShift[];
  /** Human-readable reason for the decision (useful for diagnostics). */
  reason: string;
  /** Log top-1 when log evidence was supplied. */
  logTop?: string | null;
  /** Absolute top-1/top-2 log score margin when log evidence was supplied. */
  logMargin?: number;
  /** Full deterministic log localization evidence when logs were supplied. */
  logEvidence?: LogLocalizationResult;
  /**
   * Directed relation between the log top-1 and the baseline top-1 when
   * trace topology was supplied: `downstream` means the log top is a callee
   * of the baseline top, `upstream` means it is a caller, and `null` means
   * no unambiguous directed path exists.
   */
  logTopologyRelation?: 'downstream' | 'upstream' | null;
}

const DEFAULT_CONFIG: MultiSourceConfig = {
  ambiguousMargin: 0.5,
  minTraceRatio: 2,
  minTraceMargin: 0.4,
  minSamplesPerWindow: 5,
  bucketMs: 60_000,
  traceBucketQuantile: 0.95,
  logLookbackMs: 300_000,
  logMinBaselineMs: 300_000,
  logTemplateWeight: 0.5,
  logLineWeight: 0.25,
  logRestartWeight: 3,
  logMinRestartLines: 2,
  logMinScore: 1.5,
  logMinMargin: 0.5,
  logDownstreamMarginDiscount: 0.1,
  logDownstreamMinScore: 0.5,
  logConsensusVeto: true,
  logRequireRestartForOverride: true,
};

// ── Trace topology helpers ─────────────────────────────────────────────

const GRPC_PEER_PATTERN = /(?:^|[./])([A-Z][A-Za-z0-9]*)Service\/[A-Za-z0-9_]+/;

/**
 * Resolve the gRPC callee implied by an operation path, or `null` when the
 * operation is not a gRPC service method (or is an OpenTelemetry exporter
 * span). `hipstershop.CartService/GetCart` resolves to `cartservice`.
 */
export function resolveGrpcPeerService(operationName: string): string | null {
  if (typeof operationName !== 'string' || operationName.length === 0) return null;
  if (operationName.startsWith('opentelemetry.')) return null;
  const match = GRPC_PEER_PATTERN.exec(operationName);
  return match ? `${match[1]!.toLowerCase()}service` : null;
}

function resolveSpanService(span: TraceSpan): string {
  if (typeof span.operationName !== 'string') return span.service;
  return resolveGrpcPeerService(span.operationName) ?? span.service;
}

/**
 * Canonical key used to compare service names across metric, trace and log
 * sources (`frontend`, `front-end` and `frontendservice` share a key).
 */
export function serviceTopologyKey(service: string): string {
  const compact = service.toLowerCase().replace(/[^a-z0-9]/g, '');
  return compact.length > 7 && compact.endsWith('service') ? compact.slice(0, -7) : compact;
}

/**
 * True when `target` is reachable from `source` along directed topology
 * edges (any path length). Invalid edges and cycles are ignored safely.
 */
export function isTraceReachable(
  topology: TraceTopology | null | undefined,
  source: string,
  target: string,
): boolean {
  if (!Array.isArray(topology) || topology.length === 0) return false;
  const from = serviceTopologyKey(source);
  const to = serviceTopologyKey(target);
  if (from.length === 0 || to.length === 0) return false;
  if (from === to) return true;
  const adjacency = new Map<string, string[]>();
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
    const next = adjacency.get(caller);
    if (next) {
      if (!next.includes(callee)) next.push(callee);
    } else {
      adjacency.set(caller, [callee]);
    }
  }
  const seen = new Set<string>([from]);
  const queue = [from];
  for (let head = 0; head < queue.length; head += 1) {
    const current = queue[head]!;
    for (const next of adjacency.get(current) ?? []) {
      if (next === to) return true;
      if (!seen.has(next)) {
        seen.add(next);
        queue.push(next);
      }
    }
  }
  return false;
}

/**
 * True when `service` is an entry root of the directed topology: it has at
 * least one outgoing call edge and no incoming call edge.
 */
export function isTraceRoot(topology: TraceTopology | null | undefined, service: string): boolean {
  if (!Array.isArray(topology) || topology.length === 0) return false;
  const target = serviceTopologyKey(service);
  if (target.length === 0) return false;
  let hasOutgoing = false;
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
    if (callee === target) return false;
    if (caller === target) hasOutgoing = true;
  }
  return hasOutgoing;
}

function normalizeQuantile(value: number): number {
  if (!Number.isFinite(value)) return 0.95;
  return Math.min(1, Math.max(0, value));
}

function quantileOfSorted(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0]!;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

// ── Bucketing ──────────────────────────────────────────────────────────

/**
 * Aggregate raw spans into per-service worst-case buckets.
 *
 * Spans with a non-finite timestamp/duration, a negative duration or an
 * empty service name are ignored. Buckets are returned sorted by time and
 * keep the maximum duration plus the number of spans in each bucket.
 */
export function bucketTraceSpans(spans: ReadonlyArray<TraceSpan>, bucketMs = 60_000): TraceBuckets {
  const width = Number.isFinite(bucketMs) && bucketMs > 0 ? bucketMs : 60_000;
  const acc = new Map<string, Map<number, [number, number]>>();
  for (const span of spans) {
    if (
      typeof span.service !== 'string' ||
      span.service.length === 0 ||
      !Number.isFinite(span.timestampMs) ||
      !Number.isFinite(span.durationMs) ||
      span.durationMs < 0
    ) {
      continue;
    }
    const service = resolveSpanService(span);
    const bucket = Math.floor(span.timestampMs / width) * width;
    let serviceMap = acc.get(service);
    if (!serviceMap) {
      serviceMap = new Map();
      acc.set(service, serviceMap);
    }
    const cur = serviceMap.get(bucket);
    if (cur) {
      cur[0] = Math.max(cur[0], span.durationMs);
      cur[1] += 1;
    } else {
      serviceMap.set(bucket, [span.durationMs, 1]);
    }
  }
  const out: TraceBuckets = {};
  for (const [service, serviceMap] of acc) {
    const buckets: TraceBucket[] = [...serviceMap.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([ts, [max, count]]) => [ts, max, count]);
    out[service] = buckets;
  }
  return out;
}

/**
 * Collapse per-service buckets into robust pre/post latency peak ratios.
 *
 * A bucket counts as pre when its timestamp is strictly before the bucket
 * containing `splitTimeMs` and as post otherwise. Each window's peak is the
 * `quantile` quantile (default 0.95) of its per-minute worst-case durations,
 * so a lone bucket outlier does not dominate a sustained profile. Services
 * with fewer than `minSamples` spans in either window are omitted. Results
 * are sorted by decreasing ratio with a deterministic service-name tie-break.
 */
export function traceShiftsFromBuckets(
  buckets: TraceBuckets,
  splitTimeMs: number,
  minSamples = 5,
  bucketMs = 60_000,
  quantile = 0.95,
): TraceShift[] {
  if (!Number.isFinite(splitTimeMs)) return [];
  const width = Number.isFinite(bucketMs) && bucketMs > 0 ? bucketMs : 60_000;
  const cut = Math.floor(splitTimeMs / width) * width;
  const floorSamples = Number.isFinite(minSamples) && minSamples > 0 ? Math.floor(minSamples) : 0;
  const q = normalizeQuantile(quantile);
  const shifts: TraceShift[] = [];
  for (const [service, series] of Object.entries(buckets)) {
    const preMaxima: number[] = [];
    const postMaxima: number[] = [];
    let preSamples = 0;
    let postSamples = 0;
    for (const [ts, max, count] of series) {
      if (!Number.isFinite(ts) || !Number.isFinite(max) || !Number.isFinite(count) || count <= 0) continue;
      if (ts < cut) {
        preMaxima.push(max);
        preSamples += count;
      } else {
        postMaxima.push(max);
        postSamples += count;
      }
    }
    if (preSamples < floorSamples || postSamples < floorSamples) continue;
    const prePeak = quantileOfSorted(preMaxima.sort((a, b) => a - b), q);
    const postPeak = quantileOfSorted(postMaxima.sort((a, b) => a - b), q);
    const ratio = (postPeak + 1) / (prePeak + 1);
    shifts.push({ service, prePeak, postPeak, ratio, preSamples, postSamples });
  }
  shifts.sort((a, b) => b.ratio - a.ratio || a.service.localeCompare(b.service));
  return shifts;
}

// ── Scorer ─────────────────────────────────────────────────────────────

function finiteMargin(top: number, second: number): number {
  if (!Number.isFinite(top) || top <= 0) return 0;
  return Math.max(0, (top - second) / top);
}

/** Fuses a metric ranking with trace worst-case latency evidence. */
export class MultiSourceScorer {
  readonly config: Readonly<MultiSourceConfig>;

  constructor(config: Partial<MultiSourceConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
  }

  /** Fingerprint of the active configuration for reports and audits. */
  describe(): Record<string, number | boolean> {
    return { ...this.config };
  }

  /**
   * Fuse metric candidates with trace evidence.
   *
   * `metricRanking` should be ordered best-first (e.g. `RobustScoreResult.ranking`).
   * `traceBuckets` may be `null`/omitted when traces are unavailable.
   */
  score(
    metricRanking: ReadonlyArray<MetricCandidate>,
    traceBuckets: TraceBuckets | null | undefined,
    splitTimeMs: number,
    logs?: ReadonlyArray<LogEntry>,
    topology?: TraceTopology | null,
  ): MultiSourceResult {
    if (logs !== undefined) {
      const base = this.score(metricRanking, traceBuckets, splitTimeMs, undefined, topology);
      return this.applyLogEvidence(base, logs, splitTimeMs, topology);
    }
    const candidates = metricRanking
      .filter(c => Number.isFinite(c.score))
      .slice()
      .sort((a, b) => b.score - a.score || a.service.localeCompare(b.service));
    const metricTop = candidates[0]?.service ?? '';
    const metricMargin = candidates.length > 1
      ? finiteMargin(candidates[0]!.score, candidates[1]!.score)
      : candidates.length === 1 ? 1 : 0;

    const traceShifts = traceBuckets
      ? traceShiftsFromBuckets(
        traceBuckets,
        splitTimeMs,
        this.config.minSamplesPerWindow,
        this.config.bucketMs,
        this.config.traceBucketQuantile,
      )
      : [];
    const traceBest = traceShifts[0];
    if (!traceBest) {
      return {
        ranking: candidates.map(c => c.service),
        overridden: false,
        source: candidates.length > 0 ? 'metric' : 'none',
        metricTop,
        metricMargin,
        traceTop: null,
        traceMargin: null,
        traceShifts,
        reason: candidates.length > 0 ? 'no trace evidence; metric ranking kept' : 'no evidence available',
      };
    }
    const traceMargin = traceShifts.length > 1
      ? finiteMargin(traceBest.ratio, traceShifts[1]!.ratio)
      : 1;

    // No metric candidates: fall back to the trace ranking alone.
    if (candidates.length === 0) {
      return {
        ranking: traceShifts.map(s => s.service),
        overridden: false,
        source: 'trace',
        metricTop,
        metricMargin,
        traceTop: traceBest.service,
        traceMargin,
        traceShifts,
        reason: 'no metric candidates; trace ranking used',
      };
    }

    const ambiguous = metricMargin < this.config.ambiguousMargin;
    const strongRatio = traceBest.ratio >= this.config.minTraceRatio;
    const isolated = traceMargin >= this.config.minTraceMargin;
    const traceBestKey = serviceTopologyKey(traceBest.service);
    const metricTopKey = serviceTopologyKey(metricTop);
    const different = traceBestKey !== metricTopKey;
    const rootCascade = different && topology !== null && topology !== undefined
      && isTraceRoot(topology, traceBest.service)
      && isTraceReachable(topology, traceBest.service, metricTop);

    if (ambiguous && strongRatio && isolated && different && !rootCascade) {
      const metricLabel = candidates.find(c => serviceTopologyKey(c.service) === traceBestKey)?.service;
      const label = metricLabel ?? traceBest.service;
      return {
        ranking: [
          label,
          ...candidates
            .filter(c => serviceTopologyKey(c.service) !== traceBestKey)
            .map(c => c.service),
        ],
        overridden: true,
        source: 'trace',
        metricTop,
        metricMargin,
        traceTop: traceBest.service,
        traceMargin,
        traceShifts,
        reason:
          `trace override: metric margin ${metricMargin.toFixed(2)} < ${this.config.ambiguousMargin}, ` +
          `ratio ${traceBest.ratio.toFixed(1)}x >= ${this.config.minTraceRatio}, ` +
          `isolation ${traceMargin.toFixed(2)} >= ${this.config.minTraceMargin}`,
      };
    }

    const blocking = rootCascade
      ? `trace top ${traceBest.service} is an entry caller upstream of metric top ${metricTop}`
      : !ambiguous ? 'metric ranking is confident'
        : !strongRatio ? `trace ratio ${traceBest.ratio.toFixed(1)}x below ${this.config.minTraceRatio}`
          : !isolated ? `trace isolation ${traceMargin.toFixed(2)} below ${this.config.minTraceMargin}`
            : 'trace top equals metric top';
    return {
      ranking: candidates.map(c => c.service),
      overridden: false,
      source: 'metric',
      metricTop,
      metricMargin,
      traceTop: traceBest.service,
      traceMargin,
      traceShifts,
      reason: `metric ranking kept (${blocking})`,
    };
  }

  private applyLogEvidence(
    base: MultiSourceResult,
    logs: ReadonlyArray<LogEntry>,
    splitTimeMs: number,
    topology?: TraceTopology | null,
  ): MultiSourceResult {
    const localization = localizeLogRootCause(logs, splitTimeMs, {
      lookbackMs: this.config.logLookbackMs,
      minBaselineMs: this.config.logMinBaselineMs,
      templateWeight: this.config.logTemplateWeight,
      lineWeight: this.config.logLineWeight,
      restartWeight: this.config.logRestartWeight,
      minRestartLines: this.config.logMinRestartLines,
    });
    const top = localization.top;
    if (top === null) {
      return { ...base, logTop: null, logMargin: 0, logEvidence: localization, logTopologyRelation: null };
    }
    const topScore = localization.scores[top] ?? 0;
    const second = localization.ranking[1];
    const margin = second === undefined
      ? topScore
      : topScore - (localization.scores[second] ?? 0);
    const previousTop = base.ranking[0] ?? '';
    let topologyRelation: 'downstream' | 'upstream' | null = null;
    if (previousTop.length > 0 && top.length > 0 && previousTop !== top) {
      const baseToLog = isTraceReachable(topology, previousTop, top);
      const logToBase = isTraceReachable(topology, top, previousTop);
      if (baseToLog && !logToBase) topologyRelation = 'downstream';
      else if (logToBase && !baseToLog) topologyRelation = 'upstream';
    }
    const requiredMargin = this.requiredLogMargin(topologyRelation);
    const standardAccepted = topScore >= this.config.logMinScore && margin >= requiredMargin;
    const downstreamScore = Number.isFinite(this.config.logDownstreamMinScore)
      ? Math.max(0, this.config.logDownstreamMinScore)
      : this.config.logMinScore;
    const downstreamAccepted = topologyRelation === 'downstream'
      && topScore >= downstreamScore
      && margin >= this.config.logMinMargin;
    const accepted = standardAccepted || downstreamAccepted;
    if (!accepted) {
      return {
        ...base,
        logTop: top,
        logMargin: margin,
        logEvidence: localization,
        logTopologyRelation: null,
        reason:
          `${base.reason}; log evidence below gate (score ${topScore.toFixed(2)}, ` +
          `margin ${margin.toFixed(2)}, required margin ${requiredMargin.toFixed(2)})`,
      };
    }
    if (topologyRelation === 'upstream') {
      return {
        ...base,
        logTop: top,
        logMargin: margin,
        logEvidence: localization,
        logTopologyRelation: 'upstream',
        reason:
          `${base.reason}; log evidence vetoed: log top ${top} calls baseline top ${previousTop} ` +
          `(trace topology reports an upstream cascade symptom; log score ${topScore.toFixed(2)}, margin ${margin.toFixed(2)})`,
      };
    }
    if (previousTop !== top && this.config.logRequireRestartForOverride && topologyRelation !== 'downstream') {
      const topEvidence = localization.evidence.find(item => item.service === top);
      if ((topEvidence?.restartLines ?? 0) === 0) {
        return {
          ...base,
          logTop: top,
          logMargin: margin,
          logEvidence: localization,
          logTopologyRelation: topologyRelation,
          reason:
            `${base.reason}; log override rejected: restart signature or downstream trace topology required ` +
            `(score ${topScore.toFixed(2)}, margin ${margin.toFixed(2)})`,
        };
      }
    }
    const consensus = base.traceTop !== null
      && serviceTopologyKey(base.metricTop) === serviceTopologyKey(base.traceTop);
    if (this.config.logConsensusVeto && consensus && previousTop !== top && topologyRelation !== 'downstream') {
      return {
        ...base,
        logTop: top,
        logMargin: margin,
        logEvidence: localization,
        logTopologyRelation: topologyRelation,
        reason:
          `${base.reason}; log evidence vetoed: cross-source consensus on ${previousTop} ` +
          `(log top ${top} score ${topScore.toFixed(2)}, margin ${margin.toFixed(2)})`,
      };
    }
    const topologyNote = topologyRelation === 'downstream'
      ? `, log top ${top} is downstream of ${previousTop} (trace topology)`
      : '';
    const ranking = [...localization.ranking];
    return {
      ...base,
      ranking,
      overridden: previousTop !== top,
      source: 'log',
      logTop: top,
      logMargin: margin,
      logEvidence: localization,
      logTopologyRelation: topologyRelation,
      reason:
        `log ranking accepted: score ${topScore.toFixed(2)} >= ${this.config.logMinScore}, ` +
        `margin ${margin.toFixed(2)} >= ${requiredMargin.toFixed(2)}` +
        (previousTop !== top ? `, replaced ${previousTop || 'empty top-1'}` : `, top-1 ${top} confirmed`) +
        topologyNote,
    };
  }

  /**
   * Margin required for log acceptance. A downstream log top (a callee of the
   * baseline top in trace topology) gets a bounded discount because the causal
   * direction is independently confirmed.
   */
  private requiredLogMargin(relation: 'downstream' | 'upstream' | null): number {
    const configured = this.config.logMinMargin;
    if (relation !== 'downstream') return configured;
    const discount = this.config.logDownstreamMarginDiscount;
    return Math.max(0, configured - (Number.isFinite(discount) ? Math.max(0, discount) : 0));
  }
}

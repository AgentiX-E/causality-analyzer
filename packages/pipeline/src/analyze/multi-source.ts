/**
 * Multi-source root cause scoring: metric + trace worst-case latency fusion.
 *
 * {@link RobustScorer} ranks services from metric columns alone. Code-level
 * faults (e.g. RCAEval RE3 `f1`–`f4`) can leave a weak metric signature while
 * one service's worst-case request latency explodes far beyond its peers.
 * This module distils trace spans into compact per-minute worst-case
 * buckets, computes each service's post/pre worst-case duration ratio, and
 * upgrades the metric ranking only when:
 *
 *   1. the metric ranking is ambiguous — its top-1/top-2 relative margin is
 *      below `ambiguousMargin` (default 0.5);
 *   2. one service shows a decisive trace spike — ratio at least
 *      `minTraceRatio` (default 2x) and relative isolation margin at least
 *      `minTraceMargin` (default 0.4) over the runner-up;
 *   3. that service differs from the metric top-1.
 *
 * The gate is deliberately conservative: confident metric rankings are never
 * overridden, and ambiguous traces without an isolated spike are ignored.
 * Raw spans are never retained — callers may stream them through
 * {@link bucketTraceSpans} to keep memory bounded.
 *
 * Optional raw-log evidence ({@link localizeLogRootCause}) is fused on
 * top of the metric+trace decision behind a high-confidence gate: a log
 * ranking replaces the baseline only when its score and top-1/top-2 margin
 * clear `logMinScore`/`logMinMargin` and metric and trace do not already
 * agree on the same top-1 (`logConsensusVeto`). Cross-source consensus marks
 * a confident baseline; a diverging log top in that situation is usually a
 * cascading victim rather than the root cause, so the baseline is kept.
 * Otherwise the metric+trace result is kept unchanged.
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
}

/** `[bucketTimestampMs, maxDurationMs, spanCount]` for one bucket. */
export type TraceBucket = [timestampMs: number, maxDurationMs: number, spanCount: number];

/** Per-service time buckets, keyed by service name. */
export type TraceBuckets = Record<string, TraceBucket[]>;

/** Worst-case latency shift for one service. */
export interface TraceShift {
  service: string;
  preMax: number;
  postMax: number;
  /** `(postMax + 1) / (preMax + 1)` */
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
  /** Lookback window before the split for log evidence (default: 300000 ms). */
  logLookbackMs: number;
  /** Minimum baseline duration for log evidence (default: 300000 ms). */
  logMinBaselineMs: number;
  /** Weight of new error templates in the log score (default: 0.5). */
  logTemplateWeight: number;
  /** Weight of restart signatures in the log score (default: 3). */
  logRestartWeight: number;
  /** Restart lines needed for the full restart factor (default: 2). */
  logMinRestartLines: number;
  /** Minimum log score required to accept log evidence (default: 1.5). */
  logMinScore: number;
  /** Minimum top-1/top-2 log score margin required to accept log evidence (default: 0.5). */
  logMinMargin: number;
  /** Veto log overrides when metric and trace agree on the same top-1 (default: true). */
  logConsensusVeto: boolean;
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
}

const DEFAULT_CONFIG: MultiSourceConfig = {
  ambiguousMargin: 0.5,
  minTraceRatio: 2,
  minTraceMargin: 0.4,
  minSamplesPerWindow: 5,
  bucketMs: 60_000,
  logLookbackMs: 300_000,
  logMinBaselineMs: 300_000,
  logTemplateWeight: 0.5,
  logRestartWeight: 3,
  logMinRestartLines: 2,
  logMinScore: 1.5,
  logMinMargin: 0.5,
  logConsensusVeto: true,
};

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
    const bucket = Math.floor(span.timestampMs / width) * width;
    let serviceMap = acc.get(span.service);
    if (!serviceMap) {
      serviceMap = new Map();
      acc.set(span.service, serviceMap);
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
 * Collapse per-service buckets into pre/post worst-case latency ratios.
 *
 * A bucket counts as pre when its timestamp is strictly before the bucket
 * containing `splitTimeMs` and as post otherwise. Services with fewer than
 * `minSamples` spans in either window are omitted. Results are sorted by
 * decreasing ratio with a deterministic service-name tie-break.
 */
export function traceShiftsFromBuckets(
  buckets: TraceBuckets,
  splitTimeMs: number,
  minSamples = 5,
  bucketMs = 60_000,
): TraceShift[] {
  if (!Number.isFinite(splitTimeMs)) return [];
  const width = Number.isFinite(bucketMs) && bucketMs > 0 ? bucketMs : 60_000;
  const cut = Math.floor(splitTimeMs / width) * width;
  const floorSamples = Number.isFinite(minSamples) && minSamples > 0 ? Math.floor(minSamples) : 0;
  const shifts: TraceShift[] = [];
  for (const [service, series] of Object.entries(buckets)) {
    let preMax = 0;
    let postMax = 0;
    let preSamples = 0;
    let postSamples = 0;
    for (const [ts, max, count] of series) {
      if (!Number.isFinite(ts) || !Number.isFinite(max) || !Number.isFinite(count) || count <= 0) continue;
      if (ts < cut) {
        if (max > preMax) preMax = max;
        preSamples += count;
      } else {
        if (max > postMax) postMax = max;
        postSamples += count;
      }
    }
    if (preSamples < floorSamples || postSamples < floorSamples) continue;
    const ratio = (postMax + 1) / (preMax + 1);
    shifts.push({ service, preMax, postMax, ratio, preSamples, postSamples });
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
  ): MultiSourceResult {
    if (logs !== undefined) {
      const base = this.score(metricRanking, traceBuckets, splitTimeMs);
      return this.applyLogEvidence(base, logs, splitTimeMs);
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
    const different = traceBest.service !== metricTop;

    if (ambiguous && strongRatio && isolated && different) {
      return {
        ranking: [
          traceBest.service,
          ...candidates.filter(c => c.service !== traceBest.service).map(c => c.service),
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

    const blocking = !ambiguous ? 'metric ranking is confident'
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
  ): MultiSourceResult {
    const localization = localizeLogRootCause(logs, splitTimeMs, {
      lookbackMs: this.config.logLookbackMs,
      minBaselineMs: this.config.logMinBaselineMs,
      templateWeight: this.config.logTemplateWeight,
      restartWeight: this.config.logRestartWeight,
      minRestartLines: this.config.logMinRestartLines,
    });
    const top = localization.top;
    if (top === null) {
      return { ...base, logTop: null, logMargin: 0, logEvidence: localization };
    }
    const topScore = localization.scores[top] ?? 0;
    const second = localization.ranking[1];
    const margin = second === undefined
      ? topScore
      : topScore - (localization.scores[second] ?? 0);
    const accepted = topScore >= this.config.logMinScore && margin >= this.config.logMinMargin;
    if (!accepted) {
      return {
        ...base,
        logTop: top,
        logMargin: margin,
        logEvidence: localization,
        reason: `${base.reason}; log evidence below gate (score ${topScore.toFixed(2)}, margin ${margin.toFixed(2)})`,
      };
    }
    const previousTop = base.ranking[0] ?? '';
    const consensus = base.traceTop !== null && base.metricTop === base.traceTop;
    if (accepted && this.config.logConsensusVeto && consensus && previousTop !== top) {
      return {
        ...base,
        logTop: top,
        logMargin: margin,
        logEvidence: localization,
        reason:
          `${base.reason}; log evidence vetoed: cross-source consensus on ${previousTop} ` +
          `(log top ${top} score ${topScore.toFixed(2)}, margin ${margin.toFixed(2)})`,
      };
    }
    const ranking = [...localization.ranking];
    return {
      ...base,
      ranking,
      overridden: previousTop !== top,
      source: 'log',
      logTop: top,
      logMargin: margin,
      logEvidence: localization,
      reason:
        `log ranking accepted: score ${topScore.toFixed(2)} >= ${this.config.logMinScore}, ` +
        `margin ${margin.toFixed(2)} >= ${this.config.logMinMargin}` +
        (previousTop !== top ? `, replaced ${previousTop || 'empty top-1'}` : `, top-1 ${top} confirmed`),
    };
  }
}

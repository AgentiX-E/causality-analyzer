/**
 * Deterministic log-based root-cause localization.
 *
 * Code-level faults often leave a weak metric signature but produce a sharp
 * log fingerprint: the faulty service either restarts (startup/shutdown
 * signatures) or starts emitting previously unseen error templates after the
 * incident split. This module aggregates raw log entries into per-service
 * evidence without leaking provider-specific assumptions:
 *
 *   1. Split logs at `cutTimeMs = max(splitTimeMs - lookbackMs,
 *      firstTimestamp + minBaselineMs)` so late anomaly detectors still see
 *      the injection window while a minimum baseline is always preserved.
 *   2. Count post-split restart signatures (startup/shutdown banners).
 *   3. Normalize post-split error messages into templates (collapsing UUIDs,
 *      hex ids, numbers, JSON payloads and quoted strings) and count templates
 *      plus error lines that never appeared in the pre-split baseline.
 *   4. When a route topology is supplied, parse access-log lines of the form
 *      `METHOD /path STATUS DURATION ms`; a route whose post-split median
 *      duration rises by at least `routeLatencyMinRatio` and
 *      `routeLatencyMinDeltaMs` over at least `routeLatencyMinSamples` samples
 *      per window contributes `routeLatencyWeight * ln(ratio)` to the callee
 *      named by the route path on a directed call edge from the logging
 *      service (maximum across routes, never summed across arguments).
 *   5. Rank services by `templateWeight * ln(1 + newTemplates) +
 *      lineWeight * ln(1 + newErrorLines) +
 *      restartWeight * restartFactor + routeLatencyScore`, where
 *      restartFactor is `1` for at least `minRestartLines` restart lines,
 *      `0.5` for a single line and `0` otherwise. Ties break by service name
 *      (code-point order).
 *
 * The function is pure and deterministic: the same entries, split time and
 * config always return the same ranking, scores and evidence.
 *
 * @packageDocumentation
 */

// ── Types ──────────────────────────────────────────────────────────────

/** One raw log entry. Non-finite timestamps and blank services are ignored. */
export interface LogEntry {
  readonly service: string;
  readonly timestampMs: number;
  readonly message: string;
}

/** Configuration for {@link localizeLogRootCause}. */
export interface LogLocalizerConfig {
  /** How far before the detected split the anomaly window may begin (default: 300000 ms). */
  lookbackMs: number;
  /** Minimum baseline duration from the first log entry (default: 300000 ms). */
  minBaselineMs: number;
  /** Weight of `ln(1 + newErrorTemplates)` in the service score (default: 0.5). */
  templateWeight: number;
  /** Weight of `ln(1 + newErrorLines)` in the service score (default: 0.25). */
  lineWeight: number;
  /** Weight of the restart factor in the service score (default: 3). */
  restartWeight: number;
  /** Restart lines required for the full restart factor (default: 2). */
  minRestartLines: number;
  /** Maximum normalized template length (default: 160). */
  templateMaxLength: number;
  /** Weight of the route-latency anomaly component (default: 2). */
  routeLatencyWeight: number;
  /** Minimum post/baseline median duration ratio for a route anomaly (default: 1.5). */
  routeLatencyMinRatio: number;
  /** Minimum absolute median duration increase in milliseconds (default: 100). */
  routeLatencyMinDeltaMs: number;
  /** Minimum baseline and anomaly samples per route (default: 5). */
  routeLatencyMinSamples: number;
  /**
   * Optional directed call topology used to attribute access-log route
   * latency spikes to the callee named by the route path (default: null).
   * When omitted, route latency emits no evidence.
   */
  routeTopology: ReadonlyArray<{ caller: string; callee: string }> | null;
}

/** Aggregated evidence for one service. */
export interface LogServiceEvidence {
  readonly service: string;
  readonly baselineLines: number;
  readonly anomalyLines: number;
  readonly anomalyErrorLines: number;
  readonly newErrorTemplates: number;
  /** Post-split error lines matching templates unseen in the baseline. */
  readonly newErrorLines: number;
  readonly restartLines: number;
  /** Score contributed by anomalous access-log route latency (0 when absent). */
  readonly routeLatencyScore: number;
  /** Number of distinct routes attributed to this service (0 when absent). */
  readonly routeLatencyRoutes: number;
  readonly score: number;
}

/** Result of deterministic log localization. */
export interface LogLocalizationResult {
  readonly ranking: readonly string[];
  readonly top: string | null;
  readonly scores: Readonly<Record<string, number>>;
  readonly evidence: readonly LogServiceEvidence[];
  readonly cutTimeMs: number;
  readonly baselineStartMs: number;
}

/** Default configuration for {@link localizeLogRootCause}. */
export const DEFAULT_LOG_LOCALIZER_CONFIG: LogLocalizerConfig = {
  lookbackMs: 300_000,
  minBaselineMs: 300_000,
  templateWeight: 0.5,
  lineWeight: 0.25,
  restartWeight: 3,
  minRestartLines: 2,
  templateMaxLength: 160,
  routeLatencyWeight: 2,
  routeLatencyMinRatio: 1.5,
  routeLatencyMinDeltaMs: 100,
  routeLatencyMinSamples: 5,
  routeTopology: null,
};

// ── Pattern matching ───────────────────────────────────────────────────

const ERROR_PATTERN = /(?:\b(?:error|errors|exception|fail|failed|failure|panic|fatal|timeout|timed out|refused|unavailable|deadline|traceback|crash|crashed|denied|invalid|unhealthy|warning|warn|severe|critical)\b|connection reset|broken pipe)/i;

const RESTART_PATTERN = /(?:starting the|started, listening|listening on port|shutting down|jvm is shutting down|profiler disabled|application startup|server started|booting|Refreshing org\.springframework|Starting service Tomcat|Tomcat initialized|Started [\w.]+ in |Starting ApplicationContext|\bsigterm\b|\bsigkill\b|signal sig(?:term|kill)|oomkilled|oom-killed)/i;

const UUID_PATTERN = /[0-9a-f]{8}-[0-9a-f-]{20,}/gi;
const HEX_PATTERN = /\b[0-9a-f]{12,}\b/gi;
const JSON_OBJECT_PATTERN = /\{[^{}]*\}/g;
const JSON_ARRAY_PATTERN = /\[[^\[\]]*\]/g;
const QUOTED_PATTERN = /"[^"\n]{1,200}"/g;
const NUMBER_PATTERN = /\d+(?:\.\d+)?/g;
const WHITESPACE_PATTERN = /\s+/g;

/** True when a log message carries an error/warning signal. */
export function isErrorLogMessage(message: string): boolean {
  return ERROR_PATTERN.test(message);
}

/** True when a log message looks like a service startup/shutdown banner. */
export function isRestartLogMessage(message: string): boolean {
  return RESTART_PATTERN.test(message);
}

/**
 * Normalize variable parts of a log message into a stable template.
 *
 * UUIDs, long hex identifiers, JSON objects/arrays (up to two nesting
 * passes), quoted strings and numbers collapse to placeholders, and
 * whitespace is collapsed to a single space before truncation.
 */
export function normalizeLogTemplate(message: string, maxLength = 160): string {
  const limit = Number.isFinite(maxLength) && maxLength > 0 ? Math.floor(maxLength) : 160;
  let normalized = message
    .replace(UUID_PATTERN, '<UUID>')
    .replace(HEX_PATTERN, '<HEX>');
  for (let pass = 0; pass < 2; pass += 1) {
    normalized = normalized
      .replace(JSON_OBJECT_PATTERN, '<JSON>')
      .replace(JSON_ARRAY_PATTERN, '<ARR>');
  }
  normalized = normalized
    .replace(QUOTED_PATTERN, '<S>')
    .replace(NUMBER_PATTERN, '<N>')
    .replace(WHITESPACE_PATTERN, ' ')
    .trim();
  return normalized.slice(0, limit);
}

// ── Localizer ──────────────────────────────────────────────────────────

function compareStrings(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function resolveConfig(overrides: Partial<LogLocalizerConfig>): LogLocalizerConfig {
  const merged = { ...DEFAULT_LOG_LOCALIZER_CONFIG, ...overrides };
  const positive = (value: number, fallback: number): number =>
    Number.isFinite(value) && value > 0 ? value : fallback;
  return {
    lookbackMs: Number.isFinite(merged.lookbackMs) && merged.lookbackMs >= 0
      ? merged.lookbackMs
      : DEFAULT_LOG_LOCALIZER_CONFIG.lookbackMs,
    minBaselineMs: Number.isFinite(merged.minBaselineMs) && merged.minBaselineMs >= 0
      ? merged.minBaselineMs
      : DEFAULT_LOG_LOCALIZER_CONFIG.minBaselineMs,
    templateWeight: Number.isFinite(merged.templateWeight) && merged.templateWeight >= 0
      ? merged.templateWeight
      : DEFAULT_LOG_LOCALIZER_CONFIG.templateWeight,
    lineWeight: Number.isFinite(merged.lineWeight) && merged.lineWeight >= 0
      ? merged.lineWeight
      : DEFAULT_LOG_LOCALIZER_CONFIG.lineWeight,
    restartWeight: Number.isFinite(merged.restartWeight) && merged.restartWeight >= 0
      ? merged.restartWeight
      : DEFAULT_LOG_LOCALIZER_CONFIG.restartWeight,
    minRestartLines: positive(merged.minRestartLines, DEFAULT_LOG_LOCALIZER_CONFIG.minRestartLines),
    templateMaxLength: positive(merged.templateMaxLength, DEFAULT_LOG_LOCALIZER_CONFIG.templateMaxLength),
    routeLatencyWeight: Number.isFinite(merged.routeLatencyWeight) && merged.routeLatencyWeight >= 0
      ? merged.routeLatencyWeight
      : DEFAULT_LOG_LOCALIZER_CONFIG.routeLatencyWeight,
    routeLatencyMinRatio: positive(merged.routeLatencyMinRatio, DEFAULT_LOG_LOCALIZER_CONFIG.routeLatencyMinRatio),
    routeLatencyMinDeltaMs: Number.isFinite(merged.routeLatencyMinDeltaMs) && merged.routeLatencyMinDeltaMs >= 0
      ? merged.routeLatencyMinDeltaMs
      : DEFAULT_LOG_LOCALIZER_CONFIG.routeLatencyMinDeltaMs,
    routeLatencyMinSamples: positive(merged.routeLatencyMinSamples, DEFAULT_LOG_LOCALIZER_CONFIG.routeLatencyMinSamples),
    routeTopology: Array.isArray(merged.routeTopology) ? merged.routeTopology : null,
  };
}

const ACCESS_LOG_PATTERN = /^([A-Z]+)\s+(\S+)\s+\d{3}\s+(\d+(?:\.\d+)?)\s+ms\b/;

/** Normalize a service or route token like the trace topology keys. */
function routeKey(value: string): string {
  const compact = value.toLowerCase().replace(/[^a-z0-9]/g, '');
  return compact.length > 7 && compact.endsWith('service') ? compact.slice(0, -7) : compact;
}

function singularRouteKey(key: string): string {
  return key.length > 3 && key.endsWith('s') ? key.slice(0, -1) : key;
}

/** Extract the leading path segment of a request path, lowercased. */
function pathSegment(path: string): string {
  const withoutQuery = path.split(/[?#]/, 1)[0] ?? '';
  const segments = withoutQuery.split('/').filter(part => part.length > 0);
  return segments.length > 0 ? segments[0]!.toLowerCase() : '';
}

/**
 * Resolve the callee service a logged route targets. Returns `null` unless a
 * topology edge from the logging caller names exactly one matching callee.
 */
function resolveRouteCallee(
  loggerKey: string,
  path: string,
  topology: ReadonlyArray<{ caller: string; callee: string }>,
): string | null {
  const segment = pathSegment(path);
  if (segment.length === 0) return null;
  const segmentKey = routeKey(segment);
  if (segmentKey.length === 0) return null;
  const matches = new Set<string>();
  for (const edge of topology) {
    if (!edge || typeof edge.caller !== 'string' || typeof edge.callee !== 'string') continue;
    if (routeKey(edge.caller) !== loggerKey) continue;
    const calleeKey = routeKey(edge.callee);
    if (
      calleeKey === segmentKey ||
      singularRouteKey(calleeKey) === singularRouteKey(segmentKey)
    ) {
      matches.add(edge.callee);
    }
  }
  return matches.size === 1 ? [...matches][0]! : null;
}

function medianOf(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1
    ? sorted[mid]!
    : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

interface ServiceAccumulator {
  baselineLines: number;
  anomalyLines: number;
  anomalyErrorLines: number;
  restartLines: number;
  baselineTemplates: Set<string>;
  anomalyTemplates: Map<string, number>;
}

function emptyResult(cutTimeMs: number, baselineStartMs: number): LogLocalizationResult {
  return {
    ranking: [],
    top: null,
    scores: {},
    evidence: [],
    cutTimeMs,
    baselineStartMs,
  };
}

/**
 * Localize the root-cause service from raw log entries.
 *
 * Entries with a non-finite timestamp, an empty service name or a non-string
 * message are ignored. Returns an empty ranking when no valid entries exist.
 */
export function localizeLogRootCause(
  entries: ReadonlyArray<LogEntry>,
  splitTimeMs: number,
  config: Partial<LogLocalizerConfig> = {},
): LogLocalizationResult {
  const resolved = resolveConfig(config);
  if (!Number.isFinite(splitTimeMs)) {
    return emptyResult(splitTimeMs, splitTimeMs);
  }

  let firstTimestamp = Number.POSITIVE_INFINITY;
  for (const entry of entries) {
    if (
      typeof entry.service === 'string' &&
      entry.service.length > 0 &&
      typeof entry.message === 'string' &&
      Number.isFinite(entry.timestampMs) &&
      entry.timestampMs < firstTimestamp
    ) {
      firstTimestamp = entry.timestampMs;
    }
  }
  if (!Number.isFinite(firstTimestamp)) {
    return emptyResult(splitTimeMs, splitTimeMs);
  }

  const cutTimeMs = Math.max(splitTimeMs - resolved.lookbackMs, firstTimestamp + resolved.minBaselineMs);
  const perService = new Map<string, ServiceAccumulator>();
  const routeTopology = resolved.routeTopology;
  const routeSamples = new Map<string, { baseline: number[]; anomaly: number[] }>();

  for (const entry of entries) {
    if (
      typeof entry.service !== 'string' ||
      entry.service.length === 0 ||
      typeof entry.message !== 'string' ||
      !Number.isFinite(entry.timestampMs)
    ) {
      continue;
    }
    let acc = perService.get(entry.service);
    if (!acc) {
      acc = {
        baselineLines: 0,
        anomalyLines: 0,
        anomalyErrorLines: 0,
        restartLines: 0,
        baselineTemplates: new Set<string>(),
        anomalyTemplates: new Map<string, number>(),
      };
      perService.set(entry.service, acc);
    }
    const isAnomaly = entry.timestampMs >= cutTimeMs;
    if (routeTopology !== null && resolved.routeLatencyWeight > 0) {
      const match = ACCESS_LOG_PATTERN.exec(entry.message);
      if (match) {
        const callee = resolveRouteCallee(routeKey(entry.service), match[2]!, routeTopology);
        const duration = Number(match[3]);
        if (callee !== null && Number.isFinite(duration) && duration > 0) {
          const routeId = `${callee}\u0000${entry.service}\u0000${match[1]}\u0000${match[2]}`;
          let bucket = routeSamples.get(routeId);
          if (!bucket) {
            bucket = { baseline: [], anomaly: [] };
            routeSamples.set(routeId, bucket);
          }
          const target = bucket;
          (isAnomaly ? target.anomaly : target.baseline).push(duration);
        }
      }
    }
    if (isAnomaly) {
      acc.anomalyLines += 1;
      if (isRestartLogMessage(entry.message)) acc.restartLines += 1;
      if (isErrorLogMessage(entry.message)) {
        acc.anomalyErrorLines += 1;
        const template = normalizeLogTemplate(entry.message, resolved.templateMaxLength);
        acc.anomalyTemplates.set(template, (acc.anomalyTemplates.get(template) ?? 0) + 1);
      }
    } else {
      acc.baselineLines += 1;
      if (isErrorLogMessage(entry.message)) {
        acc.baselineTemplates.add(normalizeLogTemplate(entry.message, resolved.templateMaxLength));
      }
    }
  }

  const routeScores = new Map<string, number>();
  const routeCounts = new Map<string, number>();
  if (routeTopology !== null && resolved.routeLatencyWeight > 0) {
    for (const [routeId, samples] of routeSamples) {
      if (samples.baseline.length < resolved.routeLatencyMinSamples) continue;
      if (samples.anomaly.length < resolved.routeLatencyMinSamples) continue;
      const preMedian = medianOf(samples.baseline);
      const postMedian = medianOf(samples.anomaly);
      if (!(preMedian > 0) || !Number.isFinite(preMedian) || !Number.isFinite(postMedian)) continue;
      const ratio = postMedian / preMedian;
      const delta = postMedian - preMedian;
      if (ratio < resolved.routeLatencyMinRatio || delta < resolved.routeLatencyMinDeltaMs) continue;
      const [callee, logger, , path] = routeId.split('\u0000');
      if (!callee || !logger || !path) continue;
      if (resolveRouteCallee(routeKey(logger), path, routeTopology) === null) continue;
      const score = resolved.routeLatencyWeight * Math.log(ratio);
      const previous = routeScores.get(callee) ?? 0;
      if (score > previous) routeScores.set(callee, score);
      routeCounts.set(callee, (routeCounts.get(callee) ?? 0) + 1);
    }
  }

  const evidence: LogServiceEvidence[] = [];
  const scores: Record<string, number> = {};
  const seenServices = new Set<string>();
  for (const [service, acc] of perService) {
    seenServices.add(service);
    let newErrorTemplates = 0;
    let newErrorLines = 0;
    for (const [template, count] of acc.anomalyTemplates) {
      if (!acc.baselineTemplates.has(template)) {
        newErrorTemplates += 1;
        newErrorLines += count;
      }
    }
    const restartFactor = acc.restartLines >= resolved.minRestartLines
      ? 1
      : acc.restartLines === 1 ? 0.5 : 0;
    const routeLatencyScore = routeScores.get(service) ?? 0;
    const score = resolved.templateWeight * Math.log1p(newErrorTemplates)
      + resolved.lineWeight * Math.log1p(newErrorLines)
      + resolved.restartWeight * restartFactor
      + routeLatencyScore;
    scores[service] = score;
    evidence.push({
      service,
      baselineLines: acc.baselineLines,
      anomalyLines: acc.anomalyLines,
      anomalyErrorLines: acc.anomalyErrorLines,
      newErrorTemplates,
      newErrorLines,
      restartLines: acc.restartLines,
      routeLatencyScore,
      routeLatencyRoutes: routeCounts.get(service) ?? 0,
      score,
    });
  }
  for (const [service, routeLatencyScore] of routeScores) {
    if (seenServices.has(service)) continue;
    scores[service] = routeLatencyScore;
    evidence.push({
      service,
      baselineLines: 0,
      anomalyLines: 0,
      anomalyErrorLines: 0,
      newErrorTemplates: 0,
      newErrorLines: 0,
      restartLines: 0,
      routeLatencyScore,
      routeLatencyRoutes: routeCounts.get(service) ?? 0,
      score: routeLatencyScore,
    });
  }

  evidence.sort((a, b) => b.score - a.score || compareStrings(a.service, b.service));
  const ranking = evidence.map(item => item.service);
  return {
    ranking,
    top: ranking[0] ?? null,
    scores,
    evidence,
    cutTimeMs,
    baselineStartMs: firstTimestamp,
  };
}

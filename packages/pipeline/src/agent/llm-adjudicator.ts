/**
 * Optional LLM adjudication stage for root cause ranking.
 *
 * {@link RobustScorer} produces a deterministic statistical ranking whose
 * top candidates occasionally sit within a narrow score margin (e.g. network
 * loss faults where the victim's propagated latency dominates the root
 * service's own resource shift). This module asks a pluggable LLM to break
 * such ties using compact, metadata-only evidence (no raw time series) and
 * returns a validated service decision.
 *
 * Latency candidates may carry {@link CandidateLatencyEvidence} (baseline,
 * p50/p90 medians with absolute deltas and a broad-vs-tail pattern) so the
 * model can see that callers inherit callee latency and that a large relative
 * raw score on a tiny baseline is not direct evidence. Overrides must still
 * clear the peak-raw guard (`minEvidenceRatio`). When the adjudicator runs a
 * reasoning model (`reasoning: true`) it uses a propose-and-audit protocol:
 * after the first-pass selection, a second call compares the statistical
 * leader against the strongest rising-evidence challenger (the first-pass pick
 * when it is not the leader, otherwise the highest rising-score candidate
 * that clears the peak-raw guard) and confirms or revises the choice. A
 * malformed audit verdict or provider error falls back to the leader, bounding
 * the risk and token cost of reasoning-tier overrides.
 *
 * Design constraints:
 *   - Provider-agnostic: any {@link LLMProvider} (DeepSeek, Zhipu GLM,
 *     OpenAI-compatible or a user-supplied implementation) can be injected.
 *   - Token-bounded: the prompt only carries the top `maxCandidates`
 *     services and their top three metric contributions with rounded values.
 *   - Fail-safe: malformed output, out-of-list services or provider errors
 *     fall back to the statistically ranked top candidate and report
 *     `usedFallback: true`, so callers never lose a ranking.
 *
 * @packageDocumentation
 */

import type { LLMProvider, LLMResponse, TokenUsage } from '../llm/provider.js';
import { isTraceReachable, serviceTopologyKey } from '../analyze/multi-source.js';
import type { TraceTopology } from '../analyze/multi-source.js';

/** Compact per-candidate evidence handed to the LLM. */
export interface AdjudicationCandidate {
  /** Service name (must be unique within the candidate list). */
  service: string;
  /** Aggregated robust score. */
  score: number;
  /** Normalized share of the total score (0..1). */
  confidence: number;
  /** Strongest metric contributions for this service (already sorted). */
  topMetrics: ReadonlyArray<{
    column: string;
    score: number;
    rawScore: number;
    scaleSource: string;
    /** Median of the normal (pre-incident) window, when available. */
    preMedian?: number;
    /** Median of the incident (post-onset) window, when available. */
    postMedian?: number;
    /** Dispersion estimate used as the denominator (`0` when unavailable). */
    preScale?: number;
  }>;
  /**
   * Optional aggregated latency evidence (baseline, p50/p90 medians and the
   * broad-vs-tail pattern). Callers that compute it from the full contribution
   * list let the model distinguish direct median shifts from inherited tail
   * amplification; when omitted the prompt simply skips the summary.
   */
  latency?: CandidateLatencyEvidence;
}

/**
 * Aggregated latency-hierarchy evidence for one candidate.
 *
 * A caller's end-to-end latency inherits its callees' latency, so a service
 * with a tiny baseline can show a huge relative tail (p90) shift from a small
 * absolute delay. A direct delay injection moves the median (p50) broadly
 * together with the tail and produces a larger absolute increase, which is
 * what [`pattern`] and the absolute deltas let the model compare.
 */
export interface CandidateLatencyEvidence {
  /** Median normal-window latency baseline across the service's latency columns. */
  baseline: number;
  /** Ascending rank (`0..1`) of `baseline` among candidates with latency evidence. */
  baselinePercentile?: number;
  /** Normal-window median of the p50 latency column, when present. */
  p50Pre?: number;
  /** Incident-window median of the p50 latency column, when present. */
  p50Post?: number;
  /** Normal-window median of the p90 latency column, when present. */
  p90Pre?: number;
  /** Incident-window median of the p90 latency column, when present. */
  p90Post?: number;
  /** Summed p50 latency raw score (`0` when absent or non-finite). */
  p50RawScore: number;
  /** Summed p90 latency raw score (`0` when absent or non-finite). */
  p90RawScore: number;
  /** `broad` when the median moves with the tail; `tail` when only the tail moves. */
  pattern: 'broad' | 'tail';
}

/** Input for one adjudication decision. */
export interface AdjudicationInput {
  /** Statistically ranked candidates (descending score). */
  candidates: ReadonlyArray<AdjudicationCandidate>;
  /** Optional system name (e.g. `Online Boutique`) for domain context. */
  system?: string;
  /** Optional fault hint (e.g. `loss`, `code`); never the ground-truth label. */
  faultHint?: string;
  /**
   * Optional directed call topology (`caller -> callee`). Adds verified
   * candidate relations to the prompt and lets code-fault overrides favor a
   * downstream callee over an upstream propagator.
   */
  traceTopology?: TraceTopology | null;
}

/** Result of an adjudication call. */
export interface AdjudicationDecision {
  /** Chosen service; always one of the input candidates. */
  service: string;
  /** Model-reported confidence clamped to [0, 1]. */
  confidence: number;
  /** Short rationale (sanitized and length-bounded). */
  rationale: string;
  /** True when the statistical top candidate was kept (parse/API failure). */
  usedFallback: boolean;
  /** Error description when the provider failed or output was rejected. */
  error?: string;
  /** Token usage reported by the provider (zeros on failure). */
  usage: TokenUsage;
  /** Wall-clock latency of the provider call in milliseconds. */
  latencyMs: number;
}

/** Configuration for {@link LLMServiceAdjudicator}. */
export interface LLMAdjudicatorConfig {
  /** Injected LLM provider (tier/model chosen by the caller). */
  provider: LLMProvider;
  /** Maximum candidates shown to the model (default: 5). */
  maxCandidates?: number;
  /** Maximum metric contributions shown per candidate (default: 3). */
  maxMetricsPerCandidate?: number;
  /** Completion token cap (default: 220, or 1024 when `reasoning` is enabled). */
  maxTokens?: number;
  /** Request reasoning mode from the provider (default: false). */
  reasoning?: boolean;
  /** Sampling temperature (default: 0). */
  temperature?: number;
  /** Maximum rationale length kept in the result (default: 240). */
  maxRationaleChars?: number;
  /**
   * Minimum ratio between the chosen candidate's strongest single-metric
   * `rawScore` and the statistical leader's. Proposals below this ratio
   * contradict the peak metric evidence and fall back to the leader
   * (default: 1, i.e. the chosen candidate must at least match the leader).
   */
  minEvidenceRatio?: number;
  /**
   * For code-fault hints overriding a downward-dominated leader, the chosen
   * candidate's strongest direct (non-latency) rising raw score must reach
   * this fraction of the leader's peak raw score (default: 0.75).
   */
  codeFaultDownwardLeaderMinRatio?: number;
}

const DEFAULT_MAX_CANDIDATES = 5;
const DEFAULT_MAX_METRICS = 3;
const DEFAULT_CODE_FAULT_DOWNWARD_RATIO = 0.75;
const DEFAULT_MAX_TOKENS = 220;
const DEFAULT_REASONING_MAX_TOKENS = 1024;
const MAX_RETRY_MAX_TOKENS = 2048;
const DEFAULT_MAX_RATIONALE_CHARS = 240;
const DEFAULT_MIN_EVIDENCE_RATIO = 1;

const ZERO_USAGE: TokenUsage = { promptTokens: 0, completionTokens: 0, totalTokens: 0 };

/** Sum token usage across a primary call and a truncation retry. */
function addUsage(a: TokenUsage, b: TokenUsage): TokenUsage {
  return {
    promptTokens: a.promptTokens + b.promptTokens,
    completionTokens: a.completionTokens + b.completionTokens,
    totalTokens: a.totalTokens + b.totalTokens,
  };
}

/** Trim, collapse whitespace and cap the rationale length. */
function sanitizeRationale(value: unknown, maxChars: number): string {
  if (typeof value !== 'string') return '';
  const clean = value.replace(/\s+/g, ' ').trim();
  return clean.length > maxChars ? clean.slice(0, maxChars) : clean;
}

/** Clamp a numeric confidence into [0, 1], defaulting to `fallback` on NaN. */
function clampConfidence(value: unknown, fallback: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
  return Math.min(1, Math.max(0, value));
}

/** Format a number with two decimals for compact prompts. */
function num(v: number): string {
  return Number.isFinite(v) ? v.toFixed(2) : '0.00';
}

/** Compact metric-value formatting: 3 significant digits or scientific notation. */
function compact(v: number): string {
  if (!Number.isFinite(v)) return '0';
  const abs = Math.abs(v);
  if (abs === 0) return '0';
  if (abs >= 1e5 || abs < 1e-3) return v.toExponential(1);
  return String(Number(v.toPrecision(3)));
}

/** True when the fault hint denotes a code-level fault (`f1`–`f5` or `code`). */
function isCodeFaultHint(faultHint: string | undefined): boolean {
  if (!faultHint) return false;
  const normalized = faultHint.trim().toLowerCase();
  return /^f\d+$/.test(normalized) ||
    normalized === 'code' ||
    normalized.startsWith('code-') ||
    normalized.startsWith('code_');
}

/** Compact directed edges among the shown candidates (empty when none). */
function formatTopologyLine(
  topology: TraceTopology | null | undefined,
  shown: ReadonlyArray<AdjudicationCandidate>,
): string {
  if (!Array.isArray(topology) || topology.length === 0) return '';
  const byKey = new Map<string, string>();
  for (const candidate of shown) {
    const key = serviceTopologyKey(candidate.service);
    if (key.length > 0 && !byKey.has(key)) byKey.set(key, candidate.service);
  }
  if (byKey.size < 2) return '';
  const edges = new Set<string>();
  for (const edge of topology) {
    if (!edge || typeof edge.caller !== 'string' || typeof edge.callee !== 'string') continue;
    const caller = byKey.get(serviceTopologyKey(edge.caller));
    const callee = byKey.get(serviceTopologyKey(edge.callee));
    if (!caller || !callee || caller === callee) continue;
    edges.add(`${caller} -> ${callee}`);
  }
  if (edges.size === 0) return '';
  return `Call topology (caller -> callee among candidates): ${[...edges].sort().join('; ')}`;
}

/**
 * Build the (system, user) prompt pair for an adjudication input.
 *
 * Exported so benchmarks and tests can inspect prompt size and content
 * without calling a network provider.
 */
export function buildAdjudicationMessages(
  input: AdjudicationInput,
  maxCandidates: number,
  maxMetricsPerCandidate: number,
): { system: string; user: string; shown: AdjudicationCandidate[] } {
  const shown = input.candidates.slice(0, Math.max(1, maxCandidates));
  const system =
    'You are a root cause analysis expert for microservice systems. ' +
    'You receive statistical anomaly evidence and must pick exactly one candidate service. ' +
    'Reply with only a JSON object.';

  const codeFault = isCodeFaultHint(input.faultHint);
  const lines: string[] = [];
  if (input.system) lines.push(`System: ${input.system}`);
  if (input.faultHint) lines.push(`Fault hint: ${input.faultHint}`);
  lines.push('Candidates (ranked by robust anomaly score):');
  shown.forEach((c, i) => {
    const metrics = c.topMetrics
      .slice(0, Math.max(1, maxMetricsPerCandidate))
      .map(m => {
        const transition =
          typeof m.preMedian === 'number' && typeof m.postMedian === 'number' &&
          Number.isFinite(m.preMedian) && Number.isFinite(m.postMedian)
            ? ` ${compact(m.preMedian)}->${compact(m.postMedian)}`
            : '';
        return `${m.column}${transition} (raw=${num(m.rawScore)}, score=${num(m.score)}, scale=${m.scaleSource})`;
      })
      .join('; ');
    const latency = formatLatencyEvidence(c.latency);
    lines.push(
      `${i + 1}. ${c.service} score=${num(c.score)} share=${num(c.confidence)}` +
      (metrics ? ` | metrics: ${metrics}` : '') +
      (latency ? ` | ${latency}` : '') +
      (codeFault ? ` | risingRaw=${num(risingPeakScore(c))}` : ''),
    );
  });
  if (codeFault) {
    const topologyLine = formatTopologyLine(input.traceTopology, shown);
    if (topologyLine) lines.push('', topologyLine);
  }
  lines.push(
    '',
    'Rules:',
    '- Pick exactly one service from the candidate list above; never invent a name.',
    '- Keep candidate 1 unless another candidate shows clearly stronger direct metric evidence (compare raw scores).',
    '- Metric values show the median before->after the incident onset; raw is the relative robust shift and d= is the absolute change.',
    '- For loss or delay faults, latency and error shifts are primary evidence; do not pick a service only because CPU or memory moved while its latency evidence is weaker.',
    '- For cpu, mem or diskio faults, a strong shift in the matching own-resource metric is primary evidence.',
    '- Latency summaries list baseline latency, p50/p90 medians with absolute deltas (d=) and the shift pattern. Callers inherit callee latency: a larger relative or absolute latency change on a higher-baseline candidate does not by itself make it the root cause.',
  );
  if (codeFault) {
    lines.push(
      '- Metrics whose incident median fell (after < before) receive a large discount; a leader dominated by downward shifts or by a single upstream error/latency spike is weak evidence. Compare risingRaw and prefer rising direct metrics.',
      '- Call topology lines (when present) list verified caller -> callee relations among the candidates; an upstream caller showing propagated latency or errors is a symptom when a downstream callee has rising own-service evidence. Do not assume any other call direction.',
      '- Code-level fault hint: upstream callers often show propagated errors or latency; prefer the candidate with rising own-resource, socket or error evidence, especially over a downward-dominated leader.',
    );
  } else {
    lines.push('- Do not assume a call direction you cannot verify from the candidate list.');
  }
  lines.push('- Output exactly: {"service": "<name>", "confidence": 0.0, "reason": "<=25 words"}');

  return { system, user: lines.join('\n'), shown };
}

/** Format optional latency-hierarchy evidence for one prompt line. */
function formatLatencyEvidence(latency: CandidateLatencyEvidence | undefined): string {
  if (!latency) return '';
  const parts: string[] = [`baseline=${compact(latency.baseline)}`];
  if (typeof latency.baselinePercentile === 'number' && Number.isFinite(latency.baselinePercentile)) {
    parts.push(`pct=${num(latency.baselinePercentile)}`);
  }
  const window = (label: string, pre: number | undefined, post: number | undefined, raw: number): string => {
    if (typeof pre === 'number' && typeof post === 'number' && Number.isFinite(pre) && Number.isFinite(post)) {
      const delta = post - pre;
      const sign = delta >= 0 ? '+' : '-';
      return `${label} ${compact(pre)}->${compact(post)} (d=${sign}${compact(Math.abs(delta))}, raw=${num(raw)})`;
    }
    return `${label} (raw=${num(raw)})`;
  };
  parts.push(window('p50', latency.p50Pre, latency.p50Post, latency.p50RawScore));
  parts.push(window('p90', latency.p90Pre, latency.p90Post, latency.p90RawScore));
  parts.push(`pattern=${latency.pattern}`);
  return `latency: ${parts.join(', ')}`;
}

/** Strongest finite single-metric raw score for a candidate (0 when absent). */
function peakRawScore(candidate: AdjudicationCandidate): number {
  let peak = 0;
  for (const metric of candidate.topMetrics) {
    if (Number.isFinite(metric.rawScore) && metric.rawScore > peak) peak = metric.rawScore;
  }
  return peak;
}

/** True when a metric's incident median did not fall below its baseline. */
function metricRises(metric: { preMedian?: number; postMedian?: number }): boolean {
  const pre = metric.preMedian;
  const post = metric.postMedian;
  if (typeof pre !== 'number' || typeof post !== 'number' || !Number.isFinite(pre) || !Number.isFinite(post)) {
    return true;
  }
  return post >= pre;
}

/**
 * Strongest single-metric raw score backed by a rising (or direction-unknown)
 * median, used by the override guard and to pick the most promising audit
 * challenger. Downward resource shifts are usually traffic side-effects and
 * would make a poor challenger.
 */
function risingPeakScore(candidate: AdjudicationCandidate): number {
  let peak = 0;
  for (const metric of candidate.topMetrics) {
    if (metricRises(metric) && Number.isFinite(metric.rawScore) && metric.rawScore > peak) {
      peak = metric.rawScore;
    }
  }
  return peak;
}

/** Absolute p50 median change when both windows are available. */
/**
 * Strongest single-metric raw score backed by a rising median on a symptom
 * metric (error or latency). A related distinction for code faults: a
 * downstream callee whose only rising signal is an infrastructure counter
 * (socket, cpu, mem, diskio) must not override a leader whose own symptom
 * metric is rising strongly; real downstream roots show error or latency
 * symptoms as well.
 */
function risingSymptomPeakScore(candidate: AdjudicationCandidate): number {
  let peak = 0;
  for (const metric of candidate.topMetrics) {
    if (metricRises(metric) && /error|latency/i.test(metric.column) &&
        Number.isFinite(metric.rawScore) && metric.rawScore > peak) {
      peak = metric.rawScore;
    }
  }
  return peak;
}

/**
 * Strongest single-metric raw score backed by a rising median on a direct
 * own-service metric (cpu, mem, diskio, socket, error, workload). Latency
 * columns are excluded because callers inherit callee latency too.
 */
function risingDirectPeakScore(candidate: AdjudicationCandidate): number {
  let peak = 0;
  for (const metric of candidate.topMetrics) {
    if (metricRises(metric) && !/latency/i.test(metric.column) &&
        Number.isFinite(metric.rawScore) && metric.rawScore > peak) {
      peak = metric.rawScore;
    }
  }
  return peak;
}

function latencyMedianDelta(latency: CandidateLatencyEvidence): number | undefined {
  const pre = latency.p50Pre;
  const post = latency.p50Post;
  if (typeof pre !== 'number' || typeof post !== 'number' || !Number.isFinite(pre) || !Number.isFinite(post)) {
    return undefined;
  }
  return post - pre;
}

/**
 * Objective override guard shared by the primary proposal and the audit
 * challenger selection. When the leader has rising median evidence the chosen
 * candidate must at least match its rising raw evidence (the peak-raw floor is
 * then not required, because a leader's peak raw may come from a downward
 * shift); a leader without rising evidence requires the chosen candidate to
 * have either rising evidence or peak-raw dominance. For loss/delay faults a
 * tail-only candidate cannot displace a broad leader unless its absolute p50
 * increase is larger.
 *
 * Returns an error description when the override is rejected, or `null` when
 * it is permitted.
 */
function overrideRejection(
  top: AdjudicationCandidate,
  chosen: AdjudicationCandidate,
  faultHint: string | undefined,
  minEvidenceRatio: number,
  codeFaultDownwardRatio = DEFAULT_CODE_FAULT_DOWNWARD_RATIO,
  topology?: TraceTopology | null,
): string | null {
  if (chosen.service === top.service) return null;
  const chosenPeak = peakRawScore(chosen);
  const leaderPeak = peakRawScore(top);
  const rawOk = chosenPeak >= leaderPeak * minEvidenceRatio;
  const leaderRising = risingPeakScore(top);
  const chosenRising = risingPeakScore(chosen);
  if (isCodeFaultHint(faultHint)) {
    // Upstream callers propagate errors and latency from a failing downstream
    // callee, so a caller with a larger peak must not displace a downstream top.
    if (topology != null && isTraceReachable(topology, chosen.service, top.service)) {
      return `override rejected: ${chosen.service} is an upstream caller of ${top.service}`;
    }
    // A downstream callee may override an upstream caller when it has rising
    // direct own-service evidence (latency-only propagation is not enough).
    if (
      chosenRising > 0 &&
      (leaderRising <= 0 || chosenRising >= leaderRising * 0.1) &&
      isTraceReachable(topology ?? null, top.service, chosen.service)
    ) {
      if (risingDirectPeakScore(chosen) <= 0) {
        return `override rejected: ${chosen.service} rising evidence is latency-only ` +
          `and lacks rising direct own-service evidence`;
      }
      // A caller with rising error/latency symptoms is propagating a live
      // failure downstream; a callee whose only rising signals are resource
      // counters (socket, diskio, cpu) may still be incidental noise, so it
      // must exhibit its own rising symptom evidence to take the root cause.
      if (risingSymptomPeakScore(top) > 0 && risingSymptomPeakScore(chosen) <= 0) {
        return `override rejected: ${chosen.service} lacks rising error or latency evidence ` +
          `while ${top.service} shows a rising symptom`;
      }
      return null;
    }
    // A downward-dominated leader may be a genuine root whose own resources
    // fell; overriding it requires substantial direct rising evidence.
    if (leaderRising <= 0) {
      const direct = risingDirectPeakScore(chosen);
      if (direct <= 0) {
        return `override rejected: ${chosen.service} lacks rising direct own-service evidence`;
      }
      if (direct < leaderPeak * codeFaultDownwardRatio) {
        return `override rejected: ${chosen.service} direct rising evidence ${num(direct)} is below ` +
          `${num(leaderPeak * codeFaultDownwardRatio)} (${codeFaultDownwardRatio}x ${top.service} peak)`;
      }
    }
  }
  if (
    (faultHint === 'loss' || faultHint === 'delay') &&
    leaderRising > 0 &&
    topology != null &&
    isTraceReachable(topology, chosen.service, top.service)
  ) {
    return `override rejected: ${chosen.service} is an upstream caller of ${top.service} ` +
      `whose rising evidence dominates caller-inherited latency`;
  }
  if (leaderRising > 0) {
    // Rising evidence is authoritative when both candidates have it: a
    // downward pure spike in the leader's peak raw must not block a
    // challenger with at least as strong rising evidence.
    if (chosenRising < leaderRising * minEvidenceRatio) {
      if (!rawOk) {
        return `override rejected: ${chosen.service} peak raw ${num(chosenPeak)} is below ` +
          `${top.service} peak raw ${num(leaderPeak)}`;
      }
      return `override rejected: ${chosen.service} rising evidence ${num(chosenRising)} is below ` +
        `${top.service} rising evidence ${num(leaderRising)}`;
    }
  } else if (chosenRising <= 0 && !rawOk) {
    return `override rejected: ${chosen.service} peak raw ${num(chosenPeak)} is below ` +
      `${top.service} peak raw ${num(leaderPeak)}`;
  }
  if (faultHint === 'loss' || faultHint === 'delay') {
    if (top.latency?.pattern === 'broad' && chosen.latency?.pattern === 'tail') {
      const leaderDelta = latencyMedianDelta(top.latency);
      const chosenDelta = latencyMedianDelta(chosen.latency);
      if (leaderDelta !== undefined && leaderDelta > 0 &&
          (chosenDelta === undefined || chosenDelta <= leaderDelta)) {
        return `override rejected: ${chosen.service} tail latency lacks a larger median increase than ${top.service}`;
      }
    }
  }
  return null;
}

/** Extract the first JSON object from a model reply, tolerating code fences. */
function extractJsonObject(raw: string): Record<string, unknown> | null {
  const start = raw.indexOf('{');
  const end = raw.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  try {
    // The slice always starts with `{` and ends with `}`, so a successful
    // parse yields a JSON object.
    return JSON.parse(raw.slice(start, end + 1)) as Record<string, unknown>;
  } catch {
    return null;
  }
}

/**
 * LLM service adjudicator.
 *
 * Stateless apart from configuration; safe to reuse across cases. The caller
 * controls cost through the injected provider (e.g. `MeteredLLMProvider` with
 * a token budget, optionally wrapped in `CachingLLMProvider`).
 */
export class LLMServiceAdjudicator {
  private readonly provider: LLMProvider;
  private readonly maxCandidates: number;
  private readonly maxMetricsPerCandidate: number;
  private readonly maxTokens: number;
  private readonly reasoning: boolean;
  private readonly temperature: number;
  private readonly maxRationaleChars: number;
  private readonly minEvidenceRatio: number;
  private readonly codeFaultDownwardLeaderMinRatio: number;

  constructor(config: LLMAdjudicatorConfig) {
    this.provider = config.provider;
    this.maxCandidates = config.maxCandidates ?? DEFAULT_MAX_CANDIDATES;
    this.maxMetricsPerCandidate = config.maxMetricsPerCandidate ?? DEFAULT_MAX_METRICS;
    this.reasoning = config.reasoning ?? false;
    this.maxTokens = config.maxTokens
      ?? (this.reasoning ? DEFAULT_REASONING_MAX_TOKENS : DEFAULT_MAX_TOKENS);
    this.temperature = config.temperature ?? 0;
    this.maxRationaleChars = config.maxRationaleChars ?? DEFAULT_MAX_RATIONALE_CHARS;
    const ratio = config.minEvidenceRatio;
    this.minEvidenceRatio = typeof ratio === 'number' && Number.isFinite(ratio) && ratio >= 0
      ? ratio
      : DEFAULT_MIN_EVIDENCE_RATIO;
    const codeRatio = config.codeFaultDownwardLeaderMinRatio;
    this.codeFaultDownwardLeaderMinRatio = typeof codeRatio === 'number' &&
      Number.isFinite(codeRatio) && codeRatio >= 0
      ? codeRatio
      : DEFAULT_CODE_FAULT_DOWNWARD_RATIO;
  }

  /** True when the injected provider has credentials and can serve requests. */
  get isConfigured(): boolean {
    return this.provider.isConfigured;
  }

  /**
   * Ask the LLM to adjudicate among the supplied candidates.
   *
   * Always resolves with a candidate service. Throws only when `candidates`
   * is empty (nothing can be chosen).
   */
  async adjudicate(input: AdjudicationInput): Promise<AdjudicationDecision> {
    const top = input.candidates[0];
    if (!top) throw new Error('LLMServiceAdjudicator.adjudicate requires at least one candidate');

    const fallback = (error: string, usage: TokenUsage, latencyMs: number): AdjudicationDecision => ({
      service: top.service,
      confidence: clampConfidence(top.confidence, 0),
      rationale: sanitizeRationale(error, this.maxRationaleChars),
      usedFallback: true,
      error,
      usage,
      latencyMs,
    });

    if (!this.provider.isConfigured) {
      return fallback('provider not configured', ZERO_USAGE, 0);
    }

    const { system, user, shown } = buildAdjudicationMessages(
      input,
      this.maxCandidates,
      this.maxMetricsPerCandidate,
    );
    const started = performance.now();
    const baseRequest = {
      messages: [
        { role: 'system' as const, content: system },
        { role: 'user' as const, content: user },
      ],
      temperature: this.temperature,
      reasoning: this.reasoning,
      json: true,
    };
    let response: LLMResponse;
    try {
      response = await this.provider.chat({ ...baseRequest, maxTokens: this.maxTokens });
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      return fallback(`provider error: ${msg}`, ZERO_USAGE, performance.now() - started);
    }
    let latencyMs = performance.now() - started;
    let usage = response.usage;
    let parsed = extractJsonObject(response.content);

    // Reasoning models can spend the completion budget on hidden reasoning
    // tokens and emit truncated JSON. Retry once with a bounded larger cap.
    if (!parsed && response.finishReason === 'length' && this.maxTokens < MAX_RETRY_MAX_TOKENS) {
      const retryMaxTokens = Math.min(MAX_RETRY_MAX_TOKENS, this.maxTokens * 2);
      try {
        const retried = await this.provider.chat({ ...baseRequest, maxTokens: retryMaxTokens });
        usage = addUsage(usage, retried.usage);
        latencyMs = performance.now() - started;
        parsed = extractJsonObject(retried.content);
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : String(e);
        return fallback(`provider error: ${msg}`, usage, latencyMs);
      }
    }
    if (!parsed) {
      return fallback('invalid JSON response', usage, latencyMs);
    }
    const proposed = typeof parsed.service === 'string' ? parsed.service.trim() : '';
    const match = shown.find(c => c.service.toLowerCase() === proposed.toLowerCase());
    if (!match) {
      return fallback(`service not in candidate list: ${proposed || '(empty)'}`, usage, latencyMs);
    }
    const rejection = overrideRejection(
      top,
      match,
      input.faultHint,
      this.minEvidenceRatio,
      this.codeFaultDownwardLeaderMinRatio,
      input.traceTopology,
    );
    if (rejection) {
      return fallback(rejection, usage, latencyMs);
    }

    let final = match;
    let finalParsed = parsed;
    // Reasoning-tier propose-and-audit: an audit call re-checks the leader
    // against a challenger and may either confirm or revise the choice. When
    // the first pass already kept the leader, the challenger is the candidate
    // with the strongest rising single-metric score that can clear the
    // peak-raw guard (often not the runner-up, whose visible evidence may be a
    // discounted downward shift). When no challenger could change the guarded
    // decision, skip the extra call to keep reasoning-tier token cost bounded.
    let challenger: AdjudicationCandidate | undefined;
    if (match.service !== top.service) {
      challenger = match;
    } else if (this.reasoning) {
      let bestRisingScore = 0;
      for (const candidate of shown.slice(1)) {
        if (overrideRejection(
          top,
          candidate,
          input.faultHint,
          this.minEvidenceRatio,
          this.codeFaultDownwardLeaderMinRatio,
          input.traceTopology,
        ) !== null) continue;
        const rising = risingPeakScore(candidate);
        if (rising > bestRisingScore) {
          bestRisingScore = rising;
          challenger = candidate;
        }
      }
    }
    if (this.reasoning && challenger !== undefined) {
      const audited = await this.auditSelection(
        input,
        top,
        challenger,
        match,
        this.maxTokens,
        usage,
        started,
      );
      usage = audited.usage;
      latencyMs = audited.latencyMs;
      if (!audited.ok) {
        return fallback(audited.error, usage, latencyMs);
      }
      final = audited.chosen;
      finalParsed = audited.parsed;
    }

    return {
      service: final.service,
      confidence: clampConfidence(finalParsed.confidence, final.confidence),
      rationale: sanitizeRationale(finalParsed.reason, this.maxRationaleChars),
      usedFallback: false,
      usage,
      latencyMs,
    };
  }

  /**
   * Propose-and-audit second pass for the reasoning tier.
   *
   * Shows the leader, a challenger (the first-pass proposal when it differs,
   * otherwise the strongest rising-evidence candidate) and the initial
   * selection, and asks the model to confirm or revise it. Any malformed
   * verdict or provider error keeps the statistical leader. A truncated
   * verdict retries once at a bounded larger completion cap, mirroring the
   * primary call.
   */
  private async auditSelection(
    input: AdjudicationInput,
    top: AdjudicationCandidate,
    challenger: AdjudicationCandidate,
    initial: AdjudicationCandidate,
    maxTokens: number,
    usage: TokenUsage,
    started: number,
  ): Promise<
    | {
      ok: true;
      chosen: AdjudicationCandidate;
      parsed: Record<string, unknown>;
      usage: TokenUsage;
      latencyMs: number;
    }
    | { ok: false; error: string; usage: TokenUsage; latencyMs: number }
  > {
    const auditInput: AdjudicationInput = { candidates: [top, challenger] };
    if (input.system !== undefined) auditInput.system = input.system;
    if (input.faultHint !== undefined) auditInput.faultHint = input.faultHint;
    if (input.traceTopology !== undefined) auditInput.traceTopology = input.traceTopology;
    const check = buildAdjudicationMessages(auditInput, 2, this.maxMetricsPerCandidate);
    const downstreamCode = isCodeFaultHint(input.faultHint) &&
      isTraceReachable(input.traceTopology ?? null, top.service, challenger.service);
    const auditRule = downstreamCode
      ? `keep ${top.service} only if its rising own-service evidence exceeds ${challenger.service}; a downstream callee with rising direct and error/latency symptom evidence is the likely root cause even when the caller has a larger propagated peak`
      : `keep ${top.service} unless ${challenger.service} shows clearly stronger rising direct evidence (a higher raw magnitude from a downward shift is not enough)`;
    const user =
      `${check.user}\n\nAudit: initial selection is ${initial.service}. ` +
      `Compare ${top.service} and ${challenger.service} directly using effective scores and rising metric shifts: ` +
      `${auditRule}. Reply with the final service JSON.`;
    try {
      const request = {
        messages: [
          { role: 'system' as const, content: check.system },
          { role: 'user' as const, content: user },
        ],
        temperature: this.temperature,
        reasoning: true,
        json: true,
      };
      let verdict = await this.provider.chat({ ...request, maxTokens });
      let nextUsage = addUsage(usage, verdict.usage);
      let parsed = extractJsonObject(verdict.content);
      if (!parsed && verdict.finishReason === 'length' && maxTokens < MAX_RETRY_MAX_TOKENS) {
        const retryMax = Math.min(MAX_RETRY_MAX_TOKENS, maxTokens * 2);
        verdict = await this.provider.chat({ ...request, maxTokens: retryMax });
        nextUsage = addUsage(nextUsage, verdict.usage);
        parsed = extractJsonObject(verdict.content);
      }
      const latencyMs = performance.now() - started;
      const proposed = parsed && typeof parsed.service === 'string' ? parsed.service.trim() : '';
      const lower = proposed.toLowerCase();
      const matched = [top, challenger].find(c => c.service.toLowerCase() === lower);
      if (!parsed || !matched) {
        return {
          ok: false,
          usage: nextUsage,
          latencyMs,
          error: `audit rejected: ${proposed || 'invalid response'}`,
        };
      }
      return { ok: true, chosen: matched, parsed, usage: nextUsage, latencyMs };
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      return {
        ok: false,
        usage,
        latencyMs: performance.now() - started,
        error: `audit error: ${msg}`,
      };
    }
  }
}

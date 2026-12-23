#!/usr/bin/env node
/**
 * RCAEval LLM Adjudication Benchmark Runner.
 *
 * Measures the optional {@link LLMServiceAdjudicator} stage on top of
 * RobustScorer using the official RCAEval service-level metrics (AC@k,
 * Avg@5). Only low-margin cases are adjudicated by default so the LLM is
 * invoked exactly where the statistical ranking is ambiguous; this keeps
 * token cost bounded and makes weak-vs-strong model comparisons meaningful.
 *
 * Usage:
 *   tsx benchmark/run-rcaeval-llm.ts <datasetDir> [options]
 *     --cases <file>        cases parquet relative to datasetDir (default: cases_all.parquet)
 *     --suite <name>        suite filter: RE1 | RE2 | RE3 (default: RE1)
 *     --split <mode>        oracle (inject_time) | detect (CUSUM) (default: detect)
 *     --provider <name>     deepseek | zhipu | openai-compatible (default: deepseek)
 *     --tier <tier>         weak | strong (default: weak)
 *     --model <name>        explicit model override
 *     --threshold <n>       relative top-1/top-2 margin below which to adjudicate (default: 0.15)
 *     --all                 adjudicate every case regardless of margin
 *     --max-cases <n>       deterministic prefix of sorted case ids (blank = all)
 *     --cache <dir>         binary cache directory (default: <datasetDir>/../rcaeval-cache)
 *     --out <dir>           report output directory (default: benchmark-results)
 *     --max-tokens <n>      total token budget (default: 200000)
 *     --edges <file>        optional call topology JSON (per-case or per-system)
 *     --max-candidates <n>  candidates shown for non-code faults (default: 5)
 *     --code-fault-max-candidates <n> candidates shown for code faults (default: 10)
 *     --no-code-fault-gate disable the code-fault symptom-dominance gate
 *
 * @packageDocumentation
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { RobustScorer } from '../src/analyze/robust-scorer.js';
import type { ServiceScore } from '../src/analyze/robust-scorer.js';
import { LLMServiceAdjudicator } from '../src/agent/llm-adjudicator.js';
import type { AdjudicationCandidate, CandidateLatencyEvidence } from '../src/agent/llm-adjudicator.js';
import {
  CachingLLMProvider,
  MeteredLLMProvider,
  createLLMProvider,
} from '../src/llm/index.js';
import type { BuiltInProvider, ModelTier } from '../src/llm/index.js';
import { loadTopologyFile, resolveCaseTopology } from './rcaeval-topology.js';
import type { RcaevalTopologyMap } from './rcaeval-topology.js';

// ── CLI ────────────────────────────────────────────────────────────────

interface LlmRunnerOptions {
  datasetDir: string;
  casesFile: string;
  suite: string;
  split: 'oracle' | 'detect';
  provider: BuiltInProvider;
  tier: ModelTier;
  model: string | null;
  threshold: number;
  adjudicateAll: boolean;
  maxCases: number | null;
  cacheDir: string;
  outDir: string;
  maxTotalTokens: number;
  edgesFile: string;
  maxCandidates: number;
  codeFaultMaxCandidates: number;
  codeFaultGate: boolean;
}

function parseArgs(argv: string[]): LlmRunnerOptions {
  const datasetDir = argv[0] ?? 'benchmark-data/rcaeval';
  const flag = (name: string, fallback: string): string => {
    const i = argv.indexOf(`--${name}`);
    return i >= 0 && argv[i + 1] ? argv[i + 1]! : fallback;
  };
  const has = (name: string): boolean => argv.includes(`--${name}`);
  const casesFile = flag('cases', 'cases_all.parquet');
  const suite = flag('suite', 'RE1');
  const split = flag('split', 'detect') === 'oracle' ? 'oracle' : 'detect';
  const provider = flag('provider', 'deepseek') as BuiltInProvider;
  const tier = flag('tier', 'weak') === 'strong' ? 'strong' : 'weak';
  const rawModel = flag('model', '');
  const threshold = Number(flag('threshold', '0.15'));
  const maxCasesRaw = flag('max-cases', '');
  const maxCases = maxCasesRaw ? Number(maxCasesRaw) : null;
  const maxTotalTokens = Number(flag('max-tokens', '200000'));
  const positiveInt = (name: string, fallback: number): number => {
    const value = Number(flag(name, String(fallback)));
    return Number.isFinite(value) && value >= 1 ? Math.floor(value) : fallback;
  };
  return {
    datasetDir,
    casesFile,
    suite,
    split,
    provider,
    tier,
    model: rawModel || null,
    threshold: Number.isFinite(threshold) && threshold >= 0 ? threshold : 0.15,
    adjudicateAll: has('all'),
    maxCases: maxCases !== null && Number.isFinite(maxCases) && maxCases > 0 ? Math.floor(maxCases) : null,
    cacheDir: flag('cache', join(datasetDir, '..', 'rcaeval-cache')),
    outDir: flag('out', 'benchmark-results'),
    maxTotalTokens: Number.isFinite(maxTotalTokens) && maxTotalTokens > 0 ? maxTotalTokens : 200000,
    edgesFile: flag('edges', ''),
    maxCandidates: positiveInt('max-candidates', 5),
    codeFaultMaxCandidates: positiveInt('code-fault-max-candidates', 10),
    codeFaultGate: !has('no-code-fault-gate'),
  };
}

function isCodeFault(fault: string): boolean {
  const normalized = fault.trim().toLowerCase();
  return /^f\d+$/.test(normalized) ||
    normalized === 'code' ||
    normalized.startsWith('code-') ||
    normalized.startsWith('code_');
}

/**
 * True when a code-fault leader looks like an upstream symptom: its visible
 * evidence has no rising metric or is dominated by a single raw spike.
 */
function codeFaultUncertain(leader: ServiceScore): boolean {
  const top = leader.contributions.slice(0, 3);
  if (top.length === 0) return true;
  let maxRaw = 0;
  let secondRaw = 0;
  let hasRising = false;
  for (const c of top) {
    const raw = Number.isFinite(c.rawScore) ? Math.max(0, c.rawScore) : 0;
    if (raw > maxRaw) {
      secondRaw = maxRaw;
      maxRaw = raw;
    } else if (raw > secondRaw) {
      secondRaw = raw;
    }
    if (
      typeof c.preMedian !== 'number' ||
      typeof c.postMedian !== 'number' ||
      !Number.isFinite(c.preMedian) ||
      !Number.isFinite(c.postMedian) ||
      c.postMedian >= c.preMedian
    ) {
      hasRising = true;
    }
  }
  return !hasRising || (maxRaw > 0 && maxRaw >= 3 * secondRaw);
}

// ── Latency evidence ───────────────────────────────────────────────────

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/**
 * Median normal-window latency baseline per service (median across the
 * service's latency columns), mirroring `RobustScorer`'s hierarchy prior.
 */
function latencyBaselines(ranking: ServiceScore[]): Map<string, number> {
  const out = new Map<string, number>();
  for (const r of ranking) {
    const values = r.contributions
      .filter(c => /latency/i.test(c.column) && Number.isFinite(c.preMedian))
      .map(c => c.preMedian);
    if (values.length > 0) out.set(r.service, median(values));
  }
  return out;
}

/** Ascending percentile (0..1) per service; ties share the average rank. */
function baselinePercentiles(baselines: Map<string, number>): Map<string, number> {
  const items = [...baselines.entries()].sort((a, b) => a[1] - b[1] || a[0].localeCompare(b[0]));
  const out = new Map<string, number>();
  const maxRank = Math.max(1, items.length - 1);
  for (let i = 0; i < items.length; ) {
    let j = i;
    while (j + 1 < items.length && Math.abs(items[j + 1]![1] - items[i]![1]) <= 1e-12) j++;
    const pct = ((i + j) / 2) / maxRank;
    for (let k = i; k <= j; k++) out.set(items[k]![0], pct);
    i = j + 1;
  }
  return out;
}

/** Aggregated latency evidence for one candidate, when it exposes latency columns. */
function latencyEvidenceFor(
  service: ServiceScore,
  baselines: Map<string, number>,
  percentiles: Map<string, number>,
): CandidateLatencyEvidence | undefined {
  let p50Score = 0;
  let p90Score = 0;
  let p50RawScore = 0;
  let p90RawScore = 0;
  let p50: { pre: number; post: number } | undefined;
  let p90: { pre: number; post: number } | undefined;
  for (const c of service.contributions) {
    if (/latency-50/i.test(c.column)) {
      p50Score += Math.max(0, c.score);
      p50RawScore += Number.isFinite(c.rawScore) ? Math.max(0, c.rawScore) : 0;
      if (!p50 && Number.isFinite(c.preMedian) && Number.isFinite(c.postMedian)) {
        p50 = { pre: c.preMedian, post: c.postMedian };
      }
    } else if (/latency-90/i.test(c.column)) {
      p90Score += Math.max(0, c.score);
      p90RawScore += Number.isFinite(c.rawScore) ? Math.max(0, c.rawScore) : 0;
      if (!p90 && Number.isFinite(c.preMedian) && Number.isFinite(c.postMedian)) {
        p90 = { pre: c.preMedian, post: c.postMedian };
      }
    }
  }
  const baseline = baselines.get(service.service);
  if (baseline === undefined) return undefined;
  const pattern = p50Score > 0 && (p90Score <= 0 || p50Score >= 0.5 * p90Score) ? 'broad' : 'tail';
  return {
    baseline,
    baselinePercentile: percentiles.get(service.service),
    p50Pre: p50?.pre,
    p50Post: p50?.post,
    p90Pre: p90?.pre,
    p90Post: p90?.post,
    p50RawScore,
    p90RawScore,
    pattern,
  };
}

// ── Data loading (mirrors run-rcaeval-real.ts) ─────────────────────────

interface CaseEntry {
  caseId: string;
  dataset: string;
  suite: string;
  system: string;
  rootCauseService: string;
  fault: string;
  injectTime: number;
  nTimesteps: number;
  faultIndex: number;
  metricNames: string[];
  file: string | null;
}

function ensureCache(opts: LlmRunnerOptions): CaseEntry[] {
  const indexPath = join(opts.cacheDir, 'index.json');
  const scriptPath = join(import.meta.dirname, '..', '..', '..', 'scripts', 'load-rcaeval.py');
  const keyPath = join(opts.cacheDir, '.cache-key');
  const key = `v2:${opts.casesFile}:${opts.suite}:all`;
  const needsExport = !existsSync(indexPath) || !existsSync(keyPath) ||
    readFileSync(keyPath, 'utf-8').trim() !== key;
  if (needsExport) {
    mkdirSync(opts.cacheDir, { recursive: true });
    const args = [scriptPath, 'export_cache', opts.datasetDir, opts.casesFile, opts.cacheDir, opts.suite];
    execFileSync('python3', args, { stdio: ['ignore', 'inherit', 'inherit'], maxBuffer: 64 * 1024 * 1024 });
    writeFileSync(keyPath, key);
  }
  return JSON.parse(readFileSync(indexPath, 'utf-8')) as CaseEntry[];
}

function toService(name: string): string {
  return name.split('_')[0]!.replace(/-db$/, '');
}

/** Deterministic, fault-balanced prefix used by `--max-cases`. */
function selectBalanced(entries: CaseEntry[], maxCases: number | null): CaseEntry[] {
  const sorted = [...entries].sort((a, b) => a.caseId.localeCompare(b.caseId));
  if (maxCases === null || maxCases >= sorted.length) return sorted;
  const groups = new Map<string, CaseEntry[]>();
  for (const e of sorted) {
    const list = groups.get(e.fault);
    if (list) list.push(e);
    else groups.set(e.fault, [e]);
  }
  const keys = [...groups.keys()].sort();
  const picked: CaseEntry[] = [];
  let round = 0;
  while (picked.length < maxCases) {
    let added = false;
    for (const key of keys) {
      const item = groups.get(key)![round];
      if (item) {
        picked.push(item);
        added = true;
        if (picked.length >= maxCases) break;
      }
    }
    if (!added) break;
    round++;
  }
  return picked.sort((a, b) => a.caseId.localeCompare(b.caseId));
}

interface RankedCase {
  caseId: string;
  dataset: string;
  fault: string;
  groundTruth: string;
  baseRanks: string[];
  finalRanks: string[];
  adjudicated: boolean;
  margin: number;
  llmService: string | null;
  llmConfidence?: number;
  llmRationale?: string;
  usedFallback: boolean;
  error?: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  latencyMs: number;
}

// ── Metrics ────────────────────────────────────────────────────────────

interface Summary {
  n: number;
  ac1: number;
  ac3: number;
  ac5: number;
  avg5: number;
}

function summarize(cases: RankedCase[], ranks: (c: RankedCase) => string[]): Summary {
  const n = cases.length;
  if (n === 0) return { n: 0, ac1: 0, ac3: 0, ac5: 0, avg5: 0 };
  const ac: number[] = [];
  for (let k = 1; k <= 5; k++) {
    ac.push(cases.filter(c => {
      const pos = ranks(c).indexOf(c.groundTruth);
      return pos >= 0 && pos < k;
    }).length / n);
  }
  return {
    n,
    ac1: ac[0]!,
    ac3: ac[2]!,
    ac5: ac[4]!,
    avg5: ac.reduce((s, v) => s + v, 0) / 5,
  };
}

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function groupByFault(cases: RankedCase[]): Map<string, RankedCase[]> {
  const map = new Map<string, RankedCase[]>();
  for (const c of cases) {
    const list = map.get(c.fault);
    if (list) list.push(c);
    else map.set(c.fault, [c]);
  }
  return map;
}

function renderReport(opts: LlmRunnerOptions, cases: RankedCase[], model: string, elapsedMs: number): string {
  const base = summarize(cases, c => c.baseRanks);
  const final = summarize(cases, c => c.finalRanks);
  const adj = cases.filter(c => c.adjudicated);
  const adjBase = summarize(adj, c => c.baseRanks);
  const adjFinal = summarize(adj, c => c.finalRanks);
  const overridden = adj.filter(c => c.llmService !== null && c.llmService !== c.baseRanks[0]);
  const corrected = overridden.filter(c => c.llmService === c.groundTruth);
  const broken = overridden.filter(c => c.baseRanks[0] === c.groundTruth);
  const promptTokens = cases.reduce((s, c) => s + c.promptTokens, 0);
  const completionTokens = cases.reduce((s, c) => s + c.completionTokens, 0);
  const totalTokens = cases.reduce((s, c) => s + c.totalTokens, 0);
  const failures = adj.filter(c => c.usedFallback).length;
  const avgLatency = adj.length > 0 ? adj.reduce((s, c) => s + c.latencyMs, 0) / adj.length : 0;

  const lines: string[] = [
    '# RCAEval LLM Adjudication Benchmark',
    '',
    `> Dataset: phamquiluan/RCAEval (suite: ${opts.suite}, split: ${opts.split})`,
    `> Provider: ${opts.provider} | tier: ${opts.tier} | model: ${model}`,
    `> Adjudication gate: ${opts.adjudicateAll ? 'all cases' : `relative margin < ${opts.threshold}`}`,
    '',
    '## Overall (service-level)',
    '',
    '| Pipeline | Cases | AC@1 | AC@3 | AC@5 | Avg@5 |',
    '|----------|:---:|:---:|:---:|:---:|:---:|',
    `| RobustScorer (base) | ${base.n} | ${pct(base.ac1)} | ${pct(base.ac3)} | ${pct(base.ac5)} | ${base.avg5.toFixed(3)} |`,
    `| RobustScorer + LLM (${opts.tier}) | ${final.n} | ${pct(final.ac1)} | ${pct(final.ac3)} | ${pct(final.ac5)} | ${final.avg5.toFixed(3)} |`,
    '',
    '## Adjudicated subset',
    '',
    `- Cases sent to LLM: ${adj.length}/${cases.length}`,
    `- Base on subset: AC@1 ${pct(adjBase.ac1)}, Avg@5 ${adjBase.avg5.toFixed(3)}`,
    `- After LLM on subset: AC@1 ${pct(adjFinal.ac1)}, Avg@5 ${adjFinal.avg5.toFixed(3)}`,
    `- Overrides: ${overridden.length} (corrected ${corrected.length}, broken ${broken.length})`,
    `- Fallbacks / rejected overrides: ${failures}`,
    ...(overridden.length > 0
      ? [
        '',
        '### Overrides',
        '',
        ...overridden.map(c =>
          `- ${c.caseId}: ${c.baseRanks[0]} -> ${c.llmService} ` +
          `(ground truth ${c.groundTruth}, confidence ${c.llmConfidence?.toFixed(2) ?? 'n/a'}` +
          `${c.llmRationale ? `; ${c.llmRationale}` : ''})`,
        ),
      ]
      : []),
    '',
    '## Token usage and cost',
    '',
    '| Metric | Value |',
    '|--------|:---:|',
    `| Prompt tokens | ${promptTokens} |`,
    `| Completion tokens | ${completionTokens} |`,
    `| Total tokens | ${totalTokens} |`,
    `| Avg tokens / adjudicated case | ${adj.length > 0 ? Math.round(totalTokens / adj.length) : 0} |`,
    `| Avg latency / adjudicated case | ${avgLatency.toFixed(0)} ms |`,
    `| Total wall time | ${(elapsedMs / 1000).toFixed(1)} s |`,
    '',
    '## By fault type',
    '',
    '| Fault | Cases | Base AC@1 | LLM AC@1 | Base Avg@5 | LLM Avg@5 |',
    '|-------|:---:|:---:|:---:|:---:|:---:|',
  ];
  for (const [fault, list] of [...groupByFault(cases).entries()].sort()) {
    const b = summarize(list, c => c.baseRanks);
    const f = summarize(list, c => c.finalRanks);
    lines.push(`| ${fault} | ${list.length} | ${pct(b.ac1)} | ${pct(f.ac1)} | ${b.avg5.toFixed(3)} | ${f.avg5.toFixed(3)} |`);
  }
  lines.push('');
  return lines.join('\n');
}

// ── Main ───────────────────────────────────────────────────────────────

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));
  if (!existsSync(opts.datasetDir)) {
    console.error(`Dataset directory not found: ${opts.datasetDir}`);
    process.exit(1);
  }
  const providerConfig: Parameters<typeof createLLMProvider>[0] = {
    provider: opts.provider,
    tier: opts.tier,
  };
  if (opts.model) providerConfig.model = opts.model;
  const metered = new MeteredLLMProvider(createLLMProvider(providerConfig), {
    maxTotalTokens: opts.maxTotalTokens,
  });
  if (!metered.isConfigured) {
    console.error(`LLM provider '${opts.provider}' is not configured (missing API key).`);
    process.exit(1);
  }
  const cached = new CachingLLMProvider(metered, 2048);
  const adjudicator = new LLMServiceAdjudicator({
    provider: cached,
    reasoning: opts.tier === 'strong',
    maxCandidates: Math.max(opts.maxCandidates, opts.codeFaultMaxCandidates),
  });

  let topologyMap: RcaevalTopologyMap | null = null;
  if (opts.edgesFile) {
    if (!existsSync(opts.edgesFile)) {
      console.error(`Topology file not found: ${opts.edgesFile}`);
      process.exit(1);
    }
    topologyMap = loadTopologyFile(opts.edgesFile);
  }
  const entries = ensureCache(opts).filter(e => e.file);
  const selected = selectBalanced(entries, opts.maxCases);
  console.log(`RCAEval LLM benchmark: ${selected.length} cases (suite=${opts.suite}, split=${opts.split})`);
  mkdirSync(opts.outDir, { recursive: true });

  const started = performance.now();
  const scorer = new RobustScorer();
  const results: RankedCase[] = [];

  for (const entry of selected) {
    const raw = readFileSync(join(opts.cacheDir, entry.file!));
    const f64 = new Float64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    const nRows = entry.nTimesteps;
    const nCols = entry.metricNames.length;
    const rows: number[][] = new Array(nRows);
    for (let i = 0; i < nRows; i++) {
      const row = new Array<number>(nCols);
      const base = i * nCols;
      for (let j = 0; j < nCols; j++) row[j] = f64[base + j]!;
      rows[i] = row;
    }

    let splitIndex: number;
    if (opts.split === 'oracle' && entry.faultIndex > 0 && entry.faultIndex < nRows) {
      splitIndex = entry.faultIndex;
    } else {
      const series: Record<string, number[]> = {};
      for (let j = 0; j < nCols; j++) {
        const name = entry.metricNames[j]!;
        const col = new Array<number>(nRows);
        for (let i = 0; i < nRows; i++) col[i] = rows[i]![j]!;
        series[name] = col;
      }
      splitIndex = scorer.detectSplitColumns(series);
    }
    const split = Math.max(1, Math.min(nRows - 1, splitIndex));
    const traceTopology = resolveCaseTopology(topologyMap, entry.caseId, entry.system);
    const result = scorer.scoreSplit(rows.slice(0, split), rows.slice(split), entry.metricNames, {
      traceTopology,
      faultHint: entry.fault,
    });
    const baseRanks = result.ranking.map(r => r.service);
    const margin = result.ranking.length > 1
      ? Math.max(0, (result.ranking[0]!.score - result.ranking[1]!.score) / (result.ranking[0]!.score || 1))
      : 1;
    const gt = toService(entry.rootCauseService);
    const codeFault = isCodeFault(entry.fault);
    const candidateLimit = codeFault ? opts.codeFaultMaxCandidates : opts.maxCandidates;
    const shouldAdjudicate = opts.adjudicateAll ||
      margin < opts.threshold ||
      (codeFault && opts.codeFaultGate && codeFaultUncertain(result.ranking[0]!));

    let finalRanks = baseRanks;
    let llmService: string | null = null;
    let llmConfidence: number | undefined;
    let llmRationale: string | undefined;
    let usedFallback = false;
    let error: string | undefined;
    let promptTokens = 0;
    let completionTokens = 0;
    let totalTokens = 0;
    let latencyMs = 0;

    if (shouldAdjudicate) {
      const baselines = latencyBaselines(result.ranking);
      const percentiles = baselinePercentiles(baselines);
      const candidates: AdjudicationCandidate[] = result.ranking.slice(0, candidateLimit).map(r => ({
        service: r.service,
        score: r.score,
        confidence: r.confidence,
        topMetrics: r.contributions.slice(0, 3).map(c => ({
          column: c.column,
          score: c.score,
          rawScore: c.rawScore,
          scaleSource: c.scaleSource,
          preMedian: c.preMedian,
          postMedian: c.postMedian,
          preScale: c.preScale,
        })),
        latency: latencyEvidenceFor(r, baselines, percentiles),
      }));
      const decision = await adjudicator.adjudicate({
        candidates,
        system: entry.system,
        faultHint: entry.fault,
        traceTopology,
      });
      llmService = decision.service;
      llmConfidence = decision.confidence;
      llmRationale = decision.rationale;
      usedFallback = decision.usedFallback;
      error = decision.error;
      promptTokens = decision.usage.promptTokens;
      completionTokens = decision.usage.completionTokens;
      totalTokens = decision.usage.totalTokens;
      latencyMs = decision.latencyMs;
      if (!decision.usedFallback && decision.service !== baseRanks[0]) {
        finalRanks = [decision.service, ...baseRanks.filter(s => s !== decision.service)];
      }
    }

    results.push({
      caseId: entry.caseId,
      dataset: entry.dataset,
      fault: entry.fault,
      groundTruth: gt,
      baseRanks,
      finalRanks,
      adjudicated: shouldAdjudicate,
      margin,
      llmService,
      llmConfidence,
      llmRationale,
      usedFallback,
      error,
      promptTokens,
      completionTokens,
      totalTokens,
      latencyMs,
    });
  }

  const elapsed = performance.now() - started;
  const modelName = metered.model;
  const tag = `${opts.suite.toLowerCase()}-${opts.split}-${opts.provider}-${opts.tier}`;
  const base = summarize(results, c => c.baseRanks);
  const final = summarize(results, c => c.finalRanks);
  console.log(
    `  base AC@1=${pct(base.ac1)} Avg@5=${base.avg5.toFixed(3)} | ` +
    `LLM AC@1=${pct(final.ac1)} Avg@5=${final.avg5.toFixed(3)} | ` +
    `tokens=${metered.usage.totalTokens} cache=${cached.hits}h/${cached.misses}m`,
  );

  const report = {
    suite: opts.suite,
    split: opts.split,
    provider: opts.provider,
    tier: opts.tier,
    model: modelName,
    threshold: opts.threshold,
    adjudicateAll: opts.adjudicateAll,
    base,
    final,
    usage: metered.usage,
    cache: { hits: cached.hits, misses: cached.misses },
    elapsedMs: Math.round(elapsed),
    cases: results,
  };
  writeFileSync(join(opts.outDir, `benchmark-rcaeval-llm-${tag}.json`), JSON.stringify(report, null, 2));
  writeFileSync(
    join(opts.outDir, `benchmark-rcaeval-llm-${tag}.md`),
    renderReport(opts, results, modelName, elapsed),
  );
  console.log(`Reports: benchmark-rcaeval-llm-${tag}.{json,md}`);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});

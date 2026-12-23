#!/usr/bin/env node
/**
 * RCAEval Real-Data Benchmark Runner (official metric protocol).
 *
 * Evaluates our RobustScorer / RCAgent on the phamquiluan/RCAEval
 * microservice datasets using the *official* service-level metrics:
 *
 *   AC@k = fraction of cases whose ground-truth service appears in the
 *          top-k of the ranked service list (k = 1..5)
 *   Avg@5 = (AC@1 + AC@2 + AC@3 + AC@4 + AC@5) / 5
 *
 * This matches `RCAEval.benchmark.evaluation.Evaluator` and
 * `RCAEval.benchmark.scoring.service_ranks` (service = token before the
 * first underscore, `-db` folded, duplicates removed). The legacy runner
 * incorrectly used `Σ (1/rank) / n` as Avg@5 and truncated the time series
 * to the fault window, discarding the normal baseline.
 *
 * Data flow:
 *   1. Python bridge exports all cases once to a binary cache
 *      (`scripts/load-rcaeval.py export_cache`): float64 row-major matrices
 *      plus `index.json` with `faultIndex` derived from `inject_time`.
 *   2. Node reads each matrix, scores every metric column with
 *      RobustScorer (median shift / IQR, per-service sum).
 *   3. Official metrics are aggregated per dataset, system, and fault type.
 *   4. `predictions.jsonl` is written in the official RCAEval agent format
 *      so an independent scorer can re-score it.
 *
 * Usage:
 *   tsx benchmark/run-rcaeval-real.ts <datasetDir> [options]
 *     --cases <file>     cases parquet relative to datasetDir (default: cases_all.parquet)
 *     --suite <name>     suite filter: RE1 | RE2 | RE3 | all (default: RE1)
 *     --split <mode>     oracle (inject_time) | detect (CUSUM) (default: oracle)
 *     --limit <n>        evaluate only the first n cases
 *     --cache <dir>      binary cache directory (default: <datasetDir>/../rcaeval-cache)
 *     --out <dir>        report output directory (default: benchmark-results)
 *     --edges <file>     optional call topology JSON (per-case or per-system;
 *                        enables loss/delay call-hierarchy transfer)
 *
 * @packageDocumentation
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { basename, join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { RobustScorer, defaultServiceExtractor } from '../src/analyze/robust-scorer.js';
import { loadTopologyFile, resolveCaseTopology } from './rcaeval-topology.js';
import type { RcaevalTopologyMap } from './rcaeval-topology.js';

// ── CLI ────────────────────────────────────────────────────────────────

interface RunnerOptions {
  datasetDir: string;
  casesFile: string;
  suite: string;
  split: 'oracle' | 'detect';
  limit: number | null;
  cacheDir: string;
  outDir: string;
  edgesFile: string;
}

function parseArgs(argv: string[]): RunnerOptions {
  const datasetDir = argv[0] ?? 'benchmark-data/rcaeval';
  const flag = (name: string, fallback: string): string => {
    const i = argv.indexOf(`--${name}`);
    return i >= 0 && argv[i + 1] ? argv[i + 1]! : fallback;
  };
  const casesFile = flag('cases', 'cases_all.parquet');
  const suite = flag('suite', 'RE1');
  const split = flag('split', 'oracle') === 'detect' ? 'detect' : 'oracle';
  const limitRaw = flag('limit', '');
  return {
    datasetDir,
    casesFile,
    suite,
    split,
    limit: limitRaw ? Number(limitRaw) : null,
    cacheDir: flag('cache', join(datasetDir, '..', 'rcaeval-cache')),
    outDir: flag('out', join(import.meta.dirname, '..', 'benchmark-results')),
    edgesFile: flag('edges', ''),
  };
}

// ── Cache export ───────────────────────────────────────────────────────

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

function ensureCache(opts: RunnerOptions): CaseEntry[] {
  const indexPath = join(opts.cacheDir, 'index.json');
  const scriptPath = join(import.meta.dirname, '..', '..', '..', 'scripts', 'load-rcaeval.py');
  const keyPath = join(opts.cacheDir, '.cache-key');
  const key = `v2:${opts.casesFile}:${opts.suite}:${opts.limit ?? 'all'}`;
  const needsExport = !existsSync(indexPath) || !existsSync(keyPath) ||
    readFileSync(keyPath, 'utf-8').trim() !== key;
  if (needsExport) {
    mkdirSync(opts.cacheDir, { recursive: true });
    const args = [scriptPath, 'export_cache', opts.datasetDir, opts.casesFile, opts.cacheDir, opts.suite];
    if (opts.limit !== null) args.push(String(opts.limit));
    execFileSync('python3', args, { stdio: ['ignore', 'inherit', 'inherit'], maxBuffer: 64 * 1024 * 1024 });
    writeFileSync(keyPath, key);
  }
  return JSON.parse(readFileSync(indexPath, 'utf-8')) as CaseEntry[];
}

// ── Scoring ────────────────────────────────────────────────────────────

/** Service normalization matching official `to_service`. */
function toService(name: string): string {
  return name.split('_')[0]!.replace(/-db$/, '');
}

interface OfficialStats {
  n: number;
  ac1: number;
  ac2: number;
  ac3: number;
  ac4: number;
  ac5: number;
  avg5: number;
  mrr5: number;
}

interface CaseResult {
  caseId: string;
  dataset: string;
  system: string;
  fault: string;
  groundTruth: string;
  ranks: string[];
  rank: number;
  splitIndex: number;
  faultIndex: number;
  onsetError: number | null;
  timeMs: number;
}

function evaluateCase(
  entry: CaseEntry,
  opts: RunnerOptions,
  topologyMap: RcaevalTopologyMap | null,
): CaseResult | null {
  const t0 = performance.now();
  if (!entry.file) return null;
  const raw = readFileSync(join(opts.cacheDir, entry.file));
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

  const scorer = new RobustScorer();
  let splitIndex: number;
  let onsetError: number | null = null;
  if (opts.split === 'oracle' && entry.faultIndex > 0 && entry.faultIndex < nRows) {
    splitIndex = entry.faultIndex;
  } else {
    const series: Record<string, number[]> = {};
    for (let j = 0; j < nCols; j++) {
      const name = entry.metricNames[j]!;
      if (!defaultServiceExtractor(name)) continue;
      const col = new Array<number>(nRows);
      for (let i = 0; i < nRows; i++) col[i] = rows[i]![j]!;
      series[name] = col;
    }
    splitIndex = scorer.detectSplitColumns(series);
    onsetError = entry.faultIndex > 0 ? Math.abs(splitIndex - entry.faultIndex) : null;
  }

  const split = Math.max(1, Math.min(nRows - 1, splitIndex));
  const traceTopology = resolveCaseTopology(topologyMap, entry.caseId, entry.system);
  const result = scorer.scoreSplit(rows.slice(0, split), rows.slice(split), entry.metricNames, {
    traceTopology,
    faultHint: entry.fault,
  });
  const ranking = result.ranking.map(r => r.service);
  const gt = toService(entry.rootCauseService);
  const pos = ranking.indexOf(gt);
  const rank = pos >= 0 ? pos + 1 : ranking.length + 1;

  return {
    caseId: entry.caseId,
    dataset: entry.dataset,
    system: entry.system,
    fault: entry.fault,
    groundTruth: gt,
    ranks: ranking,
    rank,
    splitIndex: split,
    faultIndex: entry.faultIndex,
    onsetError,
    timeMs: performance.now() - t0,
  };
}

function stats(results: CaseResult[]): OfficialStats {
  const n = results.length;
  if (n === 0) return { n: 0, ac1: 0, ac2: 0, ac3: 0, ac4: 0, ac5: 0, avg5: 0, mrr5: 0 };
  const ac: number[] = [];
  for (let k = 1; k <= 5; k++) {
    ac.push(results.filter(r => r.rank <= k).length / n);
  }
  const mrr5 = results.reduce((s, r) => s + (r.rank <= 5 ? 1 / r.rank : 0), 0) / n;
  return {
    n,
    ac1: ac[0]!,
    ac2: ac[1]!,
    ac3: ac[2]!,
    ac4: ac[3]!,
    ac5: ac[4]!,
    avg5: ac.reduce((s, v) => s + v, 0) / 5,
    mrr5,
  };
}

function groupBy<T>(items: T[], key: (item: T) => string): Map<string, T[]> {
  const map = new Map<string, T[]>();
  for (const item of items) {
    const k = key(item);
    const list = map.get(k);
    if (list) list.push(item);
    else map.set(k, [item]);
  }
  return map;
}

// ── Reports ────────────────────────────────────────────────────────────

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function renderMarkdown(
  opts: RunnerOptions,
  all: CaseResult[],
  overall: OfficialStats,
  byDataset: Map<string, OfficialStats>,
  byFault: Map<string, OfficialStats>,
  scorerFingerprint: ReturnType<RobustScorer['describe']>,
  elapsedMs: number,
): string {
  const lines: string[] = [
    '# RCAEval Real-Data Benchmark Results',
    '',
    `> Dataset: phamquiluan/RCAEval (suite: ${opts.suite}, split: ${opts.split})`,
    `> Method: RobustScorer (median shift / IQR, ${scorerFingerprint.transform}, per-service ${scorerFingerprint.aggregation}) + official RCAEval service-level metrics`,
    `> Fingerprint: ${JSON.stringify(scorerFingerprint)}`,
    '',
    '## Overall (service-level)',
    '',
    '| Dataset | Cases | AC@1 | AC@3 | AC@5 | Avg@5 | MRR@5 |',
    '|---------|:---:|:---:|:---:|:---:|:---:|:---:|',
  ];
  for (const [name, s] of [...byDataset.entries()].sort()) {
    lines.push(`| ${name} | ${s.n} | ${pct(s.ac1)} | ${pct(s.ac3)} | ${pct(s.ac5)} | ${s.avg5.toFixed(3)} | ${s.mrr5.toFixed(3)} |`);
  }
  lines.push(`| **Overall** | **${overall.n}** | **${pct(overall.ac1)}** | **${pct(overall.ac3)}** | **${pct(overall.ac5)}** | **${overall.avg5.toFixed(3)}** | **${overall.mrr5.toFixed(3)}** |`);

  lines.push(
    '',
    '## By Fault Type',
    '',
    '| Fault | Cases | AC@1 | AC@3 | AC@5 | Avg@5 |',
    '|-------|:---:|:---:|:---:|:---:|:---:|',
  );
  for (const [fault, s] of [...byFault.entries()].sort()) {
    lines.push(`| ${fault} | ${s.n} | ${pct(s.ac1)} | ${pct(s.ac3)} | ${pct(s.ac5)} | ${s.avg5.toFixed(3)} |`);
  }

  if (opts.split === 'detect') {
    const errors = all.map(r => r.onsetError).filter((v): v is number => v !== null);
    const meanErr = errors.length > 0 ? errors.reduce((s, v) => s + v, 0) / errors.length : 0;
    lines.push('', '## Unsupervised Split Detection', '',
      `- Cases with detected onset: ${errors.length}/${all.length}`,
      `- Mean |onset − inject| error: ${meanErr.toFixed(1)} timesteps`);
  }

  lines.push('', '## Method', '',
    `- wall time: ${(elapsedMs / 1000).toFixed(1)}s for ${all.length} cases (${all.length > 0 ? (elapsedMs / all.length).toFixed(0) : '0'} ms/case)`,
    '- Ranking unit: service (official `service_ranks` normalization)',
    '- Split: ' + (opts.split === 'oracle' ? 'inject_time (as in the official RCAEval harness)' : 'robust CUSUM onset (unsupervised)'),
    '');
  return lines.join('\n');
}

// ── Main ───────────────────────────────────────────────────────────────

function run(): void {
  const opts = parseArgs(process.argv.slice(2));
  if (!existsSync(opts.datasetDir)) {
    console.error(`Dataset directory not found: ${opts.datasetDir}`);
    process.exit(1);
  }
  let topologyMap: RcaevalTopologyMap | null = null;
  if (opts.edgesFile) {
    if (!existsSync(opts.edgesFile)) {
      console.error(`Topology file not found: ${opts.edgesFile}`);
      process.exit(1);
    }
    topologyMap = loadTopologyFile(opts.edgesFile);
  }
  const entries = ensureCache(opts).filter(e => e.file);
  console.log(`RCAEval benchmark: ${entries.length} cases (suite=${opts.suite}, split=${opts.split})`);
  mkdirSync(opts.outDir, { recursive: true });

  const started = performance.now();
  const results: CaseResult[] = [];
  for (const entry of entries) {
    const result = evaluateCase(entry, opts, topologyMap);
    if (result) results.push(result);
  }
  const elapsedMs = performance.now() - started;

  const overall = stats(results);
  const byDataset = new Map<string, OfficialStats>();
  for (const [name, list] of groupBy(results, r => r.dataset)) byDataset.set(name, stats(list));
  const byFault = new Map<string, OfficialStats>();
  for (const [name, list] of groupBy(results, r => r.fault)) byFault.set(name, stats(list));

  const fingerprint = new RobustScorer().describe();
  for (const [name, s] of byDataset) {
    console.log(`  ${name}: AC@1=${pct(s.ac1)} AC@3=${pct(s.ac3)} AC@5=${pct(s.ac5)} Avg@5=${s.avg5.toFixed(3)} (n=${s.n})`);
  }
  console.log(`  Overall: AC@1=${pct(overall.ac1)} AC@3=${pct(overall.ac3)} AC@5=${pct(overall.ac5)} Avg@5=${overall.avg5.toFixed(3)}`);

  const suffix = opts.split === 'oracle' ? 'oracle' : 'detect';
  const mdPath = join(opts.outDir, `benchmark-rcaeval-real-${suffix}.md`);
  const jsonPath = join(opts.outDir, `benchmark-rcaeval-real-${suffix}.json`);
  const predPath = join(opts.outDir, `rcaeval-predictions-${suffix}.jsonl`);

  writeFileSync(mdPath, renderMarkdown(opts, results, overall, byDataset, byFault, fingerprint, elapsedMs));
  writeFileSync(jsonPath, JSON.stringify({
    benchmark: 'RCAEval-Real',
    source: 'phamquiluan/RCAEval',
    timestamp: new Date().toISOString(),
    config: opts,
    method: { name: 'RobustScorer', fingerprint },
    summary: {
      overall,
      byDataset: Object.fromEntries(byDataset),
      byFault: Object.fromEntries(byFault),
    },
    elapsedMs,
    cases: results,
  }, null, 2));
  writeFileSync(predPath, results
    .map(r => JSON.stringify({ case_id: r.caseId, ranks: r.ranks }))
    .join('\n') + '\n');

  console.log(`Reports: ${basename(mdPath)}, ${basename(jsonPath)}, ${basename(predPath)}`);
}

if (process.argv[1]?.includes('run-rcaeval-real')) {
  run();
}

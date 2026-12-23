#!/usr/bin/env node
/**
 * RCAEval Multi-Source Benchmark Runner (metric + trace fusion).
 *
 * Runs RobustScorer on the metric matrix, converts trace spans into compact
 * per-minute worst-case duration buckets (via scripts/export-rcaeval-traces.py),
 * and fuses both rankings with {@link MultiSourceScorer}. Reports official
 * service-level metrics (AC@k, Avg@5) for the metric-only baseline and the
 * fused ranking, plus override diagnostics.
 *
 * Usage:
 *   tsx benchmark/run-rcaeval-multisource.ts <datasetDir> [options]
 *     --cases <file>     cases parquet relative to datasetDir (default: cases_all.parquet)
 *     --suite <name>     suite filter: RE1 | RE2 | RE3 (default: RE3)
 *     --split <mode>     oracle (inject_time) | detect (CUSUM) (default: detect)
 *     --traces <file>    trace bucket JSON from export-rcaeval-traces.py
 *     --trace-operations <file> optional operation-level trace buckets JSON
 *     --edges <file>     optional per-case call topology JSON (gRPC or parentSpanID edges)
 *     --call-graph <file> optional per-case or per-system call topology JSON used
 *                        by RobustScorer loss/delay call-hierarchy transfer
 *     --logs <dir>       per-case log JSON directory from export-rcaeval-logs.py
 *     --cache <dir>      binary metric cache directory (default: <datasetDir>/../rcaeval-cache)
 *     --out <dir>        report output directory (default: benchmark-results)
 *
 * @packageDocumentation
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { RobustScorer } from '../src/analyze/robust-scorer.js';
import { MultiSourceScorer } from '../src/analyze/multi-source.js';
import type {
  TraceBuckets, TraceCallEdge, TraceOperationBuckets,
} from '../src/analyze/multi-source.js';
import type { LogEntry } from '../src/analyze/log-localizer.js';
import { loadTopologyFile, resolveCaseTopology } from './rcaeval-topology.js';
import type { RcaevalTopologyMap } from './rcaeval-topology.js';

interface MsRunnerOptions {
  datasetDir: string;
  casesFile: string;
  suite: string;
  split: 'oracle' | 'detect';
  tracesFile: string;
  traceOperationsFile: string;
  edgesFile: string;
  callGraphFile: string;
  logsDir: string;
  cacheDir: string;
  outDir: string;
}

function parseArgs(argv: string[]): MsRunnerOptions {
  const datasetDir = argv[0] ?? 'benchmark-data/rcaeval';
  const flag = (name: string, fallback: string): string => {
    const i = argv.indexOf(`--${name}`);
    return i >= 0 && argv[i + 1] ? argv[i + 1]! : fallback;
  };
  return {
    datasetDir,
    casesFile: flag('cases', 'cases_all.parquet'),
    suite: flag('suite', 'RE3'),
    split: flag('split', 'detect') === 'oracle' ? 'oracle' : 'detect',
    tracesFile: flag('traces', ''),
    traceOperationsFile: flag('trace-operations', ''),
    edgesFile: flag('edges', ''),
    callGraphFile: flag('call-graph', ''),
    logsDir: flag('logs', ''),
    cacheDir: flag('cache', join(datasetDir, '..', 'rcaeval-cache')),
    outDir: flag('out', 'benchmark-results'),
  };
}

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
  timeStart?: number;
  timeStep?: number;
  metricNames: string[];
  file: string | null;
}

function ensureCache(opts: MsRunnerOptions): CaseEntry[] {
  const indexPath = join(opts.cacheDir, 'index.json');
  const scriptPath = join(import.meta.dirname, '..', '..', '..', 'scripts', 'load-rcaeval.py');
  const keyPath = join(opts.cacheDir, '.cache-key');
  const key = `v2:${opts.casesFile}:${opts.suite}:all`;
  let needsExport = !existsSync(indexPath) || !existsSync(keyPath) ||
    readFileSync(keyPath, 'utf-8').trim() !== key;
  if (!needsExport) {
    const probe = JSON.parse(readFileSync(indexPath, 'utf-8')) as CaseEntry[];
    needsExport = probe.length > 0 && probe[0]!.timeStart === undefined;
  }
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

interface MsCaseResult {
  caseId: string;
  dataset: string;
  fault: string;
  groundTruth: string;
  metricRanks: string[];
  traceRanks: string[];
  fusedRanks: string[];
  metricRank: number;
  traceRank: number;
  fusedRank: number;
  overridden: boolean;
  source: string;
  metricMargin: number;
  traceTop: string | null;
  traceMargin: number | null;
  logTop: string | null;
  logMargin: number | null;
  logRank: number | null;
  logTopologyRelation: 'downstream' | 'upstream' | null;
  traceOverridden: boolean;
  traceOperationShifts: number;
  logOverridden: boolean;
  logVetoed: boolean;
  reason: string;
  splitIndex: number;
}

interface Stats { n: number; ac1: number; ac3: number; ac5: number; avg5: number }

function rankOf(ranks: string[], gt: string): number {
  const i = ranks.indexOf(gt);
  return i >= 0 ? i + 1 : ranks.length + 1;
}

function summarize(results: MsCaseResult[], key: (r: MsCaseResult) => number): Stats {
  const n = results.length;
  if (n === 0) return { n: 0, ac1: 0, ac3: 0, ac5: 0, avg5: 0 };
  const ac: number[] = [];
  for (let k = 1; k <= 5; k++) {
    ac.push(results.filter(r => key(r) <= k).length / n);
  }
  return { n, ac1: ac[0]!, ac3: ac[2]!, ac5: ac[4]!, avg5: ac.reduce((s, v) => s + v, 0) / 5 };
}

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function groupBy(items: MsCaseResult[], key: (r: MsCaseResult) => string): Map<string, MsCaseResult[]> {
  const map = new Map<string, MsCaseResult[]>();
  for (const item of items) {
    const k = key(item);
    const list = map.get(k);
    if (list) list.push(item);
    else map.set(k, [item]);
  }
  return map;
}

function renderMarkdown(
  opts: MsRunnerOptions,
  results: MsCaseResult[],
  scorer: MultiSourceScorer,
  elapsedMs: number,
): string {
  const metric = summarize(results, r => r.metricRank);
  const traceOnly = summarize(results, r => r.traceRank);
  const fused = summarize(results, r => r.fusedRank);
  const traceOverrides = results.filter(r => r.traceOverridden);
  const logOverrides = results.filter(r => r.logOverridden);
  const traceFixed = results.filter(r => r.traceRank === 1 && r.metricRank !== 1).length;
  const traceBroke = results.filter(r => r.metricRank === 1 && r.traceRank !== 1).length;
  const logFixed = logOverrides.filter(r => r.fusedRank === 1 && r.traceRank !== 1).length;
  const logBroke = logOverrides.filter(r => r.traceRank === 1 && r.fusedRank !== 1).length;
  const vetoed = results.filter(r => r.logVetoed).length;
  const topologyCases = results.filter(r => r.logTopologyRelation !== null);
  const topologyDownstream = topologyCases.filter(r => r.logTopologyRelation === 'downstream');
  const topologyUpstream = topologyCases.filter(r => r.logTopologyRelation === 'upstream');
  const logCases = results.filter(r => r.logRank !== null);
  const lines: string[] = [
    '# RCAEval Multi-Source (Metric + Trace + Log) Benchmark Results',
    '',
    `> Dataset: phamquiluan/RCAEval (suite: ${opts.suite}, split: ${opts.split})`,
    `> Trace evidence: scripts/export-rcaeval-traces.py (per-minute worst-case duration buckets)`,
    `> Trace topology: scripts/export-rcaeval-traces.py (caller -> callee edges from gRPC paths or parentSpanID, optional)`,
    `> Log evidence: scripts/export-rcaeval-logs.py (deterministic template + line frequency + restart localizer)`,
    `> Gate: ${JSON.stringify(scorer.describe())}`,
    '',
    '## Overall (service-level)',
    '',
    '| Pipeline | Cases | AC@1 | AC@3 | AC@5 | Avg@5 |',
    '|----------|:---:|:---:|:---:|:---:|:---:|',
    `| RobustScorer (metric only) | ${metric.n} | ${pct(metric.ac1)} | ${pct(metric.ac3)} | ${pct(metric.ac5)} | ${metric.avg5.toFixed(3)} |`,
    `| MultiSourceScorer (metric + trace) | ${traceOnly.n} | ${pct(traceOnly.ac1)} | ${pct(traceOnly.ac3)} | ${pct(traceOnly.ac5)} | ${traceOnly.avg5.toFixed(3)} |`,
    `| MultiSourceScorer (+ log evidence) | ${fused.n} | ${pct(fused.ac1)} | ${pct(fused.ac3)} | ${pct(fused.ac5)} | ${fused.avg5.toFixed(3)} |`,
    '',
    '## Evidence diagnostics',
    '',
    `- Cases with trace data: ${results.filter(r => r.traceTop !== null).length}/${results.length}`,
    `- Cases with operation-level trace evidence: ${results.filter(r => r.traceOperationShifts > 0).length}/${results.length} (${opts.traceOperationsFile ? 'enabled' : 'not supplied'})`,
    `- Cases with log data: ${logCases.length}/${results.length}`,
    `- Standalone log localizer top-1 accuracy: ${logCases.filter(r => r.logRank === 1).length}/${logCases.length}`,
    `- Metric+trace overrides: ${traceOverrides.length} (fixed top-1: ${traceFixed}, broke top-1: ${traceBroke})`,
    `- Log overrides: ${logOverrides.length} (fixed top-1: ${logFixed}, broke top-1: ${logBroke})`,
    `- Log overrides vetoed by cross-source consensus: ${vetoed}`,
    `- Log/trace topology relations: ${topologyCases.length} (downstream wins: ${topologyDownstream.length}, upstream vetoed: ${topologyUpstream.length})`,
    '',
    '## By dataset',
    '',
    '| Dataset | Cases | Metric AC@1 | Metric+trace AC@1 | +Log AC@1 | +Log Avg@5 |',
    '|---------|:---:|:---:|:---:|:---:|:---:|',
  ];
  for (const [name, list] of [...groupBy(results, r => r.dataset).entries()].sort()) {
    const m = summarize(list, r => r.metricRank);
    const t = summarize(list, r => r.traceRank);
    const f = summarize(list, r => r.fusedRank);
    lines.push(`| ${name} | ${list.length} | ${pct(m.ac1)} | ${pct(t.ac1)} | ${pct(f.ac1)} | ${f.avg5.toFixed(3)} |`);
  }
  lines.push(
    '',
    '## By fault type',
    '',
    '| Fault | Cases | Metric AC@1 | Metric+trace AC@1 | +Log AC@1 | +Log Avg@5 |',
    '|-------|:---:|:---:|:---:|:---:|:---:|',
  );
  for (const [name, list] of [...groupBy(results, r => r.fault).entries()].sort()) {
    const m = summarize(list, r => r.metricRank);
    const t = summarize(list, r => r.traceRank);
    const f = summarize(list, r => r.fusedRank);
    lines.push(`| ${name} | ${list.length} | ${pct(m.ac1)} | ${pct(t.ac1)} | ${pct(f.ac1)} | ${f.avg5.toFixed(3)} |`);
  }
  lines.push('', `Wall time: ${(elapsedMs / 1000).toFixed(1)}s`, '');
  return lines.join('\n');
}

function loadTopology(raw: Array<[string, string]> | undefined): TraceCallEdge[] | null {
  if (!Array.isArray(raw) || raw.length === 0) return null;
  const edges: TraceCallEdge[] = [];
  for (const edge of raw) {
    if (!Array.isArray(edge) || edge.length < 2) continue;
    const [caller, callee] = edge;
    if (typeof caller !== 'string' || typeof callee !== 'string') continue;
    if (caller.length === 0 || callee.length === 0) continue;
    edges.push({ caller, callee });
  }
  return edges.length > 0 ? edges : null;
}

function loadLogEntries(dir: string, caseId: string): LogEntry[] | undefined {
  const file = join(dir, caseId + '.json');
  if (!existsSync(file)) return undefined;
  const raw = JSON.parse(readFileSync(file, 'utf-8')) as unknown;
  if (!Array.isArray(raw)) return undefined;
  const entries: LogEntry[] = [];
  for (const row of raw) {
    if (!Array.isArray(row) || row.length < 3) continue;
    const timestampMs = row[0];
    const service = row[1];
    const message = row[2];
    if (typeof timestampMs !== 'number' || typeof service !== 'string' || typeof message !== 'string') continue;
    entries.push({ service, timestampMs, message });
  }
  return entries;
}

function main(): void {
  const opts = parseArgs(process.argv.slice(2));
  if (!existsSync(opts.datasetDir)) {
    console.error(`Dataset directory not found: ${opts.datasetDir}`);
    process.exit(1);
  }
  if (!opts.tracesFile || !existsSync(opts.tracesFile)) {
    console.error(`Trace bucket file not found: ${opts.tracesFile || '(missing --traces)'}`);
    process.exit(1);
  }
  const traceBuckets = JSON.parse(readFileSync(opts.tracesFile, 'utf-8')) as Record<string, TraceBuckets>;
  let operationByCase: Record<string, TraceOperationBuckets> = {};
  if (opts.traceOperationsFile) {
    if (!existsSync(opts.traceOperationsFile)) {
      console.error(`Trace operations file not found: ${opts.traceOperationsFile}`);
      process.exit(1);
    }
    operationByCase = JSON.parse(
      readFileSync(opts.traceOperationsFile, 'utf-8'),
    ) as Record<string, TraceOperationBuckets>;
  }
  let topologyByCase: Record<string, Array<[string, string]>> = {};
  if (opts.edgesFile) {
    if (!existsSync(opts.edgesFile)) {
      console.error(`Trace topology file not found: ${opts.edgesFile}`);
      process.exit(1);
    }
    topologyByCase = JSON.parse(readFileSync(opts.edgesFile, 'utf-8')) as Record<string, Array<[string, string]>>;
  }
  let callGraphMap: RcaevalTopologyMap | null = null;
  if (opts.callGraphFile) {
    if (!existsSync(opts.callGraphFile)) {
      console.error(`Call graph file not found: ${opts.callGraphFile}`);
      process.exit(1);
    }
    callGraphMap = loadTopologyFile(opts.callGraphFile);
  }
  const entries = ensureCache(opts).filter(e => e.file);
  mkdirSync(opts.outDir, { recursive: true });
  console.log(`RCAEval multi-source benchmark: ${entries.length} cases (suite=${opts.suite}, split=${opts.split})`);

  const scorer = new RobustScorer();
  const multi = new MultiSourceScorer();
  const started = performance.now();
  const results: MsCaseResult[] = [];

  for (const entry of entries) {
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
    const callGraph = resolveCaseTopology(callGraphMap, entry.caseId, entry.system);
    const metricRes = scorer.scoreSplit(rows.slice(0, split), rows.slice(split), entry.metricNames, {
      traceTopology: callGraph,
      faultHint: entry.fault,
    });
    const metricRanking = metricRes.ranking.map(r => ({ service: r.service, score: r.score }));
    const metricRanks = metricRanking.map(r => r.service);

    const timeStart = entry.timeStart ?? entry.injectTime;
    const timeStep = entry.timeStep && entry.timeStep > 0 ? entry.timeStep : 1;
    const splitTimeMs = (timeStart + split * timeStep) * 1000;
    const operationBuckets = opts.traceOperationsFile
      ? operationByCase[entry.caseId]
      : undefined;
    const logs = opts.logsDir ? loadLogEntries(opts.logsDir, entry.caseId) : undefined;
    const topology = loadTopology(topologyByCase[entry.caseId]);
    const traceOnly = multi.score(
      metricRanking,
      traceBuckets[entry.caseId],
      splitTimeMs,
      undefined,
      topology,
      operationBuckets,
    );
    const fused = logs !== undefined
      ? multi.score(metricRanking, traceBuckets[entry.caseId], splitTimeMs, logs, topology, operationBuckets, callGraph)
      : traceOnly;
    const gt = toService(entry.rootCauseService);

    results.push({
      caseId: entry.caseId,
      dataset: entry.dataset,
      fault: entry.fault,
      groundTruth: gt,
      metricRanks,
      traceRanks: traceOnly.ranking,
      fusedRanks: fused.ranking,
      metricRank: rankOf(metricRanks, gt),
      traceRank: rankOf(traceOnly.ranking, gt),
      fusedRank: rankOf(fused.ranking, gt),
      overridden: fused.overridden,
      source: fused.source,
      metricMargin: fused.metricMargin,
      traceTop: fused.traceTop,
      traceMargin: fused.traceMargin,
      logTop: fused.logTop ?? null,
      logMargin: fused.logMargin ?? null,
      logRank: fused.logTop ? rankOf(fused.logEvidence?.ranking ?? [], gt) : null,
      logTopologyRelation: fused.logTopologyRelation ?? null,
      traceOverridden: traceOnly.overridden,
      traceOperationShifts: fused.traceOperationShifts?.length ?? 0,
      logOverridden: fused.source === 'log' && fused.overridden,
      logVetoed: fused.reason.includes('vetoed'),
      reason: fused.reason,
      splitIndex: split,
    });
  }

  const elapsed = performance.now() - started;
  const metric = summarize(results, r => r.metricRank);
  const traceOnly = summarize(results, r => r.traceRank);
  const fused = summarize(results, r => r.fusedRank);
  console.log(
    `  metric AC@1=${pct(metric.ac1)} Avg@5=${metric.avg5.toFixed(3)} | ` +
    `metric+trace AC@1=${pct(traceOnly.ac1)} Avg@5=${traceOnly.avg5.toFixed(3)} | ` +
    `+logs AC@1=${pct(fused.ac1)} Avg@5=${fused.avg5.toFixed(3)} | ` +
    `overrides=${results.filter(r => r.overridden).length}`,
  );
  const tag = `${opts.suite.toLowerCase()}-${opts.split}`;
  writeFileSync(
    join(opts.outDir, `benchmark-rcaeval-multisource-${tag}.json`),
    JSON.stringify({
      suite: opts.suite,
      split: opts.split,
      config: multi.describe(),
      metric,
      traceOnly,
      fused,
      elapsedMs: Math.round(elapsed),
      cases: results,
    }, null, 2),
  );
  writeFileSync(join(opts.outDir, `benchmark-rcaeval-multisource-${tag}.md`), renderMarkdown(opts, results, multi, elapsed));
  console.log(`Reports: benchmark-rcaeval-multisource-${tag}.{json,md}`);
}

main();

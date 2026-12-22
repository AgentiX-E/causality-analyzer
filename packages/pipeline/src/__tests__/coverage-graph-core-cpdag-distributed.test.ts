import { describe, it, expect } from 'vitest';
import { orientCPDAG } from '../graph/cpdag.js';
import {
  partitionCITasks,
  fisherMethodMerge,
  weightedFisherZMerge,
  mergeDistributedCIResults,
} from '../graph/distributed-ci.js';
import type {
  CPDAGInput,
  DistributedCIResult,
  DistributedDiscoveryConfig,
} from '@agentix-e/causality-analyzer-core';

// ── CPDAG helpers ───────────────────────────────────────────────────────

function cpdagInput(
  adjacencies: Array<readonly [string, string]>,
  nodes: string[],
  sepOverrides?: Record<string, string[]>,
): CPDAGInput {
  const sepSets = new Map<string, ReadonlySet<string>>();
  if (sepOverrides) {
    for (const [key, vals] of Object.entries(sepOverrides)) {
      sepSets.set(key, new Set(vals));
    }
  }
  return { adjacencies, sepSets, nodes };
}

function orient(
  result: Map<string, { sourceMark: string; targetMark: string }>,
  a: string,
  b: string,
) {
  const key = a < b ? `${a}|${b}` : `${b}|${a}`;
  return result.get(key);
}

/** True when edge is oriented a → b for sorted key a < b. */
function isDirected(result: Map<string, { sourceMark: string; targetMark: string }>, from: string, to: string): boolean {
  const key = from < to ? `${from}|${to}` : `${to}|${from}`;
  const e = result.get(key);
  if (!e) return false;
  if (from < to) return e.sourceMark === 'tail' && e.targetMark === 'arrow';
  return e.sourceMark === 'arrow' && e.targetMark === 'tail';
}

// ── CPDAG Meek rules ─────────────────────────────────────────────────────

describe('orientCPDAG — Meek rule coverage', () => {
  it('applies R1: A→B and B—C with A,C non-adjacent orients B→C', () => {
    // A-B and B-D form an unshielded collider A→B←D.
    // B—C is a separate undirected edge; sepSets suppress A-C and C-D
    // colliders so only A→B is created, then R1 orients B→C.
    const input = cpdagInput(
      [['A', 'B'], ['B', 'C'], ['B', 'D']],
      ['A', 'B', 'C', 'D'],
      { 'A|C': ['B'], 'C|D': ['B'] },
    );
    const result = orientCPDAG(input);
    expect(result.size).toBe(3);
    expect(isDirected(result, 'A', 'B')).toBe(true);
    expect(isDirected(result, 'D', 'B')).toBe(true);
    expect(isDirected(result, 'B', 'C')).toBe(true);
    expect(isDirected(result, 'C', 'B')).toBe(false);
  });

  it('applies R2: A→B→C with A—C orients A→C', () => {
    // Edges: A-B, B-C, A-C, B-X, C-Y, A-Y.
    // sepSets isolate v-structures A→B←X and B→C←Y.
    const input = cpdagInput(
      [['A', 'B'], ['A', 'C'], ['A', 'Y'], ['B', 'C'], ['B', 'X'], ['C', 'Y']],
      ['A', 'B', 'C', 'X', 'Y'],
      { 'B|Y': ['A'], 'C|X': ['B'] },
    );
    const result = orientCPDAG(input);
    expect(isDirected(result, 'A', 'B')).toBe(true);
    expect(isDirected(result, 'B', 'C')).toBe(true);
    expect(isDirected(result, 'A', 'C')).toBe(true);
  });

  it('applies R3: A—B→D and A—C→D with B,C non-adjacent orients A→D', () => {
    // Edges: A-D (undirected), A-B, A-C, B-D, C-D. B-C absent.
    // Unshielded collider B→D←C, then R3 orients A→D.
    const input = cpdagInput(
      [['A', 'B'], ['A', 'C'], ['A', 'D'], ['B', 'D'], ['C', 'D']],
      ['A', 'B', 'C', 'D'],
    );
    const result = orientCPDAG(input);
    expect(isDirected(result, 'B', 'D')).toBe(true);
    expect(isDirected(result, 'C', 'D')).toBe(true);
    expect(isDirected(result, 'A', 'D')).toBe(true);
  });

  it('keeps four-node cycle fully undirected when sepSets shield both triples', () => {
    const input = cpdagInput(
      [['A', 'B'], ['B', 'C'], ['C', 'D'], ['A', 'D']],
      ['A', 'B', 'C', 'D'],
      { 'A|C': ['B', 'D'], 'B|D': ['C'] },
    );
    const result = orientCPDAG(input);
    for (const [, marks] of result) {
      expect(marks.sourceMark).toBe('tail');
      expect(marks.targetMark).toBe('tail');
    }
  });

  it('handles sepSet entries that do not contain the middle node', () => {
    const input = cpdagInput(
      [['A', 'B'], ['B', 'C']],
      ['A', 'B', 'C'],
      { 'A|C': ['Z'] },
    );
    const result = orientCPDAG(input);
    expect(isDirected(result, 'A', 'B')).toBe(true);
    expect(isDirected(result, 'C', 'B')).toBe(true);
  });

  it('normalizes reversed adjacency order and swaps marks', () => {
    // Adjacencies supplied as [B, A] are stored under sorted key "A|B".
    const result = orientCPDAG({
      adjacencies: [
        ['B', 'A'],
        ['C', 'B'],
      ],
      sepSets: new Map(),
      nodes: ['A', 'B', 'C'],
    });
    expect(result.has('A|B')).toBe(true);
    expect(result.has('B|C')).toBe(true);
    const ab = result.get('A|B')!;
    expect(ab.sourceMark === 'tail' || ab.sourceMark === 'arrow').toBe(true);
    expect(ab.targetMark === 'tail' || ab.targetMark === 'arrow').toBe(true);
  });
});

// ── Distributed CI helpers ───────────────────────────────────────────────

function distConfig(overrides: Partial<DistributedDiscoveryConfig> = {}): DistributedDiscoveryConfig {
  const base: DistributedDiscoveryConfig = {
    sql: { mode: 'redundancy', nodes: [], consistencyLevel: 'strong', readPreference: 'leader' },
    graph: { mode: 'redundancy', nodes: [], consistencyLevel: 'strong', readPreference: 'leader' },
    workers: { count: 2, taskStrategy: 'round-robin', ciBackend: 'parcorr' },
    coordinator: { mergeStrategy: 'fisher-method', consensusThreshold: 0.5, conflictResolution: 'fisher-method' },
    alpha: 0.05,
    maxCondVars: 2,
  };
  return { ...base, ...overrides };
}

function ciResult(overrides: Partial<DistributedCIResult> = {}): DistributedCIResult {
  return {
    taskId: 't', workerId: 'w', source: 0, target: 1, lag: 0,
    condSet: [], pValue: 0.01, testStatistic: 0.5, sampleSize: 100, runtimeMs: 1,
    ...overrides,
  };
}

describe('partitionCITasks — strategies and edge cases', () => {
  it('generates conditioning sets of size 2 and sorts them', () => {
    const cfg = distConfig({
      maxCondVars: 2,
      workers: { count: 2, taskStrategy: 'round-robin', ciBackend: 'parcorr' },
    });
    const batches = partitionCITasks(5, 0, cfg);
    const tasks = batches.flatMap(b => b.tasks);
    const size2 = tasks.filter(t => t.condSet.length === 2);
    expect(size2.length).toBeGreaterThan(0);
    for (const t of size2) {
      expect(t.condSet[0]).toBeLessThan(t.condSet[1]!);
      expect(t.condSet).not.toContain(t.source);
      expect(t.condSet).not.toContain(t.target);
    }
    // Every batch exposes sorted unique required columns covering its tasks
    for (const b of batches) {
      expect(b.requiredColumns).toEqual([...new Set(b.requiredColumns)].sort((a, c) => a - c));
      for (const t of b.tasks) {
        expect(b.requiredColumns).toContain(t.source);
        expect(b.requiredColumns).toContain(t.target);
      }
    }
  });

  it('supports least-loaded strategy', () => {
    const cfg = distConfig({
      workers: { count: 3, taskStrategy: 'least-loaded', ciBackend: 'parcorr' },
    });
    const batches = partitionCITasks(4, 0, cfg);
    const counts = batches.map(b => b.tasks.length);
    expect(counts.length).toBe(3);
    expect(Math.max(...counts) - Math.min(...counts)).toBeLessThanOrEqual(1);
  });

  it('supports partition-aware strategy preserving task set', () => {
    const cfg = distConfig({
      maxCondVars: 1,
      workers: { count: 3, taskStrategy: 'partition-aware', ciBackend: 'parcorr' },
    });
    const batches = partitionCITasks(4, 0, cfg);
    const tasks = batches.flatMap(b => b.tasks);
    const roundRobinCfg = distConfig({
      maxCondVars: 1,
      workers: { count: 3, taskStrategy: 'round-robin', ciBackend: 'parcorr' },
    });
    const rrTasks = partitionCITasks(4, 0, roundRobinCfg).flatMap(b => b.tasks);
    expect(tasks.length).toBe(rrTasks.length);
    const keys = new Set(tasks.map(t => `${t.source}-${t.target}-${t.condSet.join(',')}`));
    expect(keys.size).toBe(tasks.length);
  });

  it('skips empty worker queues when workers exceed task count', () => {
    const cfg = distConfig({
      maxCondVars: 0,
      workers: { count: 8, taskStrategy: 'round-robin', ciBackend: 'parcorr' },
    });
    const batches = partitionCITasks(2, 0, cfg);
    expect(batches.length).toBe(2);
    for (const b of batches) expect(b.tasks.length).toBe(1);
  });

  it('includes lagged tasks when tauMax > 0', () => {
    const cfg = distConfig({
      maxCondVars: 0,
      workers: { count: 2, taskStrategy: 'least-loaded', ciBackend: 'parcorr' },
    });
    const batches = partitionCITasks(2, 1, cfg);
    const tasks = batches.flatMap(b => b.tasks);
    expect(tasks.some(t => t.lag === 1)).toBe(true);
    expect(tasks.some(t => t.lag === 0)).toBe(true);
    // Self pairs only exist for positive lags
    for (const t of tasks) {
      if (t.source === t.target) expect(t.lag).toBeGreaterThan(0);
    }
  });
});

describe('fisherMethodMerge / weightedFisherZMerge / mergeDistributedCIResults', () => {
  it('filters out boundary p-values', () => {
    expect(fisherMethodMerge([0, 1, -0.2, 1.5])).toBe(1);
  });

  it('handles tiny p-values through continued-fraction tail', () => {
    const merged = fisherMethodMerge([1e-9, 1e-12, 1e-15]);
    expect(merged).toBeGreaterThanOrEqual(0);
    expect(merged).toBeLessThan(1e-6);
  });

  it('handles p-values near one through series expansion', () => {
    const merged = fisherMethodMerge([0.999999, 0.999999]);
    expect(merged).toBeGreaterThan(0.9);
    expect(merged).toBeLessThanOrEqual(1);
  });

  it('weightedFisherZMerge returns neutral result on empty input', () => {
    expect(weightedFisherZMerge([])).toEqual({ pValue: 1, correlation: 0, consensus: 0 });
  });

  it('weightedFisherZMerge handles zero correlation (z=0)', () => {
    const merged = weightedFisherZMerge([
      ciResult({ testStatistic: 0, pValue: 0.5, sampleSize: 50 }),
      ciResult({ testStatistic: 0, pValue: 0.7, sampleSize: 60 }),
    ]);
    expect(merged.correlation).toBeCloseTo(0, 5);
    expect(merged.pValue).toBeCloseTo(1, 5);
    expect(merged.consensus).toBe(0);
  });

  it('weightedFisherZMerge blends signals with sample-size weights', () => {
    const merged = weightedFisherZMerge([
      ciResult({ testStatistic: 0.8, pValue: 0.001, sampleSize: 1000 }),
      ciResult({ testStatistic: -0.2, pValue: 0.4, sampleSize: 20 }),
    ]);
    expect(merged.correlation).toBeGreaterThan(0);
    expect(merged.pValue).toBeLessThan(0.05);
    expect(merged.consensus).toBe(0.5);
  });

  it('mergeDistributedCIResults returns non-edge for empty input', () => {
    expect(mergeDistributedCIResults([], 0.05)).toEqual({
      pValue: 1, testStatistic: 0, consensus: 0, keepEdge: false,
    });
  });

  it('mergeDistributedCIResults supports all strategies and unknown fallback', () => {
    const strong = [
      ciResult({ pValue: 0.001, testStatistic: 0.6 }),
      ciResult({ pValue: 0.002, testStatistic: 0.6 }),
    ];
    const fisher = mergeDistributedCIResults(strong, 0.05);
    expect(fisher.keepEdge).toBe(true);
    expect(fisher.consensus).toBe(1);

    const weighted = mergeDistributedCIResults(strong, 0.05, 'weighted-mean');
    expect(weighted.keepEdge).toBe(true);
    expect(weighted.testStatistic).toBeGreaterThan(0);

    const majorityKeep = mergeDistributedCIResults(strong, 0.05, 'majority-vote');
    expect(majorityKeep.keepEdge).toBe(true);
    expect(majorityKeep.pValue).toBe(1);

    const weak = [
      ciResult({ pValue: 0.3, testStatistic: 0.1 }),
      ciResult({ pValue: 0.4, testStatistic: 0.1 }),
    ];
    const majorityDrop = mergeDistributedCIResults(weak, 0.05, 'majority-vote');
    expect(majorityDrop.keepEdge).toBe(false);
    expect(majorityDrop.consensus).toBe(0);

    const unknown = mergeDistributedCIResults(
      strong, 0.05, 'bogus' as DistributedDiscoveryConfig['coordinator']['mergeStrategy'],
    );
    expect(unknown).toEqual({ pValue: 1, testStatistic: 0, consensus: 0, keepEdge: false });
  });
});

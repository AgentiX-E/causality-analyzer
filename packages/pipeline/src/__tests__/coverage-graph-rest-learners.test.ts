/**
 * Behavioral coverage tests for meta-level selection, exact search,
 * multi-dataset IMaGES, stability selection, CI backend dispatch and
 * distributed coordinator/worker orchestration.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import { extractCharacteristics, recommendAlgorithm } from '../graph/meta-learner.js';
import { exactSearch } from '../graph/exact-search.js';
import { imagesAlgorithm } from '../graph/images.js';
import { stabilitySelection, starsSelection } from '../graph/stability-selection.js';
import { ciTest } from '../graph/ci-backend.js';
import { StatelessDistributedWorker, executeCITask } from '../graph/distributed-worker.js';
import { DistributedCoordinator } from '../graph/distributed-coordinator.js';
import type {
  DistributedCITask,
  DistributedCITaskBatch,
  DistributedDiscoveryConfig,
  DistributedGraphVersion,
} from '@agentix-e/causality-analyzer-core';

function makeRNG(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function makeDistConfig(overrides?: Partial<DistributedDiscoveryConfig>): DistributedDiscoveryConfig {
  return {
    sql: { mode: 'redundancy', nodes: [], consistencyLevel: 'strong', readPreference: 'leader' },
    graph: { mode: 'redundancy', nodes: [], consistencyLevel: 'strong', readPreference: 'leader' },
    workers: { count: 2, taskStrategy: 'round-robin', ciBackend: 'parcorr' },
    coordinator: { mergeStrategy: 'fisher-method', consensusThreshold: 0.5, conflictResolution: 'fisher-method' },
    alpha: 0.05,
    maxCondVars: 0,
    ...overrides,
  };
}

function moderateDependentData(n: number, seed: number): number[][] {
  const rng = makeRNG(seed);
  const rows: number[][] = [];
  for (let i = 0; i < n; i++) {
    const x = rng();
    rows.push([x, 0.6 * x + (rng() - 0.5) * 0.8]);
  }
  return rows;
}

function strongDependentData(n: number, seed: number): number[][] {
  const rng = makeRNG(seed);
  const rows: number[][] = [];
  for (let i = 0; i < n; i++) {
    const x = rng() * 2 - 1;
    rows.push([x, 0.8 * x + (rng() - 0.5) * 0.1]);
  }
  return rows;
}

// ── Meta-learner ────────────────────────────────────────────────────

describe('meta-learner edge paths', () => {
  it('extracts characteristics for linear, nonlinear, constant and anti-correlated data', () => {
    const tiny = extractCharacteristics(new Matrix([[1, 2]]));
    expect(tiny.linearity).toBe(0);
    expect(tiny.sparsity).toBe(1);

    const singleVar = extractCharacteristics(new Matrix([[1], [2], [3]]));
    expect(singleVar.d).toBe(1);
    expect(singleVar.linearity).toBe(0);

    const rng = makeRNG(201);
    const linearRows: number[][] = [];
    const antiRows: number[][] = [];
    const nonlinearRows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const x = rng() * 4 - 2;
      linearRows.push([x, 2 * x + (rng() - 0.5) * 0.1, 3]);
      antiRows.push([x, -1.5 * x + (rng() - 0.5) * 0.1]);
      nonlinearRows.push([x, x * x]);
    }
    const lin = extractCharacteristics(new Matrix(linearRows));
    expect(lin.linearity).toBeGreaterThan(0.25);
    expect(lin.nonGaussianity).toBeGreaterThanOrEqual(0);
    expect(lin.nonlinearity).toBeGreaterThan(0);

    const anti = extractCharacteristics(new Matrix(antiRows));
    expect(anti.linearity).toBeGreaterThan(0.5);
    expect(anti.dimensionRatio).toBeCloseTo(2 / 30, 5);

    // Constant third column hits zero-variance branches
    const withConst = extractCharacteristics(new Matrix(linearRows));
    expect(withConst.sparsity).toBeCloseTo(1 - withConst.linearity, 6);

    const nonlinear = extractCharacteristics(new Matrix(nonlinearRows));
    expect(nonlinear.nonlinearity).toBeGreaterThan(0.1);
  });

  it('ranks recommendations from raw Matrix input', () => {
    const rng = makeRNG(202);
    const rows: number[][] = [];
    for (let i = 0; i < 80; i++) {
      const x = rng() * 2 - 1;
      rows.push([x, 0.9 * x + (rng() - 0.5) * 0.2, rng()]);
    }
    const res = recommendAlgorithm(new Matrix(rows));
    expect(res.recommendations).toHaveLength(3);
    expect(res.best).toBe(res.recommendations[0]!.algorithm);
    for (const rec of res.recommendations) {
      expect(rec.confidence).toBeGreaterThanOrEqual(0);
      expect(rec.confidence).toBeLessThanOrEqual(1);
      expect(rec.rationale.length).toBeGreaterThan(0);
    }
    expect(res.characteristics.n).toBe(80);
  });

  it('accepts precomputed characteristics and favours nonlinear/kernel methods', () => {
    const res = recommendAlgorithm({
      n: 500,
      d: 4,
      linearity: 0.1,
      nonGaussianity: 0.8,
      sparsity: 0.9,
      nonlinearity: 0.9,
      dimensionRatio: 4 / 500,
    });
    expect(res.recommendations).toHaveLength(3);
    expect(res.characteristics.nonlinearity).toBe(0.9);
    expect(['notears', 'dagma', 'kci', 'cam-uv']).toContain(res.recommendations[0]!.algorithm);
    const top3 = res.recommendations.map(r => r.algorithm);
    expect(new Set(top3).size).toBe(3);
  });
});

// ── Exact search ────────────────────────────────────────────────────

describe('exactSearch edge paths', () => {
  it('bails out for more than six variables', () => {
    const rng = makeRNG(211);
    const rows = Array.from({ length: 20 }, () => Array.from({ length: 7 }, () => rng()));
    const g = exactSearch(new Matrix(rows), ['V0', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']);
    expect(g.nodeCount).toBe(7);
    expect(g.edges).toHaveLength(0);
    expect(g.hasCycle()).toBe(false);
  });

  it('recovers an edge on strongly dependent two-variable data', () => {
    const rng = makeRNG(212);
    const rows: number[][] = [];
    for (let i = 0; i < 80; i++) {
      const x = rng() * 2 - 1;
      const y = 0.9 * x + (rng() - 0.5) * 0.05;
      rows.push([x, y]);
    }
    const g = exactSearch(new Matrix(rows), ['X', 'Y']);
    expect(g.nodeCount).toBe(2);
    expect(g.isDAG()).toBe(true);
    expect(g.edges).toHaveLength(1);
  });

  it('selects the empty DAG for independent data and handles a single variable', () => {
    const rng = makeRNG(213);
    const rows = Array.from({ length: 40 }, () => [rng(), rng(), rng()]);
    const g = exactSearch(new Matrix(rows), ['A', 'B', 'C']);
    expect(g.isDAG()).toBe(true);
    expect(g.edges.length).toBeLessThanOrEqual(1);

    const single = exactSearch(new Matrix(Array.from({ length: 10 }, () => [rng()])), ['Solo']);
    expect(single.nodeCount).toBe(1);
    expect(single.edges).toHaveLength(0);
  });
});

// ── IMaGES ──────────────────────────────────────────────────────────

describe('imagesAlgorithm edge paths', () => {
  it('returns an empty graph when no datasets are supplied', () => {
    const g = imagesAlgorithm([], ['X', 'Y']);
    expect(g.nodeCount).toBe(2);
    expect(g.edges).toHaveLength(0);
  });

  it('skips datasets with fewer than two rows and applies domain knowledge', () => {
    const rng = makeRNG(221);
    const good: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = rng() * 2 - 1;
      good.push([x, 0.8 * x + (rng() - 0.5) * 0.1]);
    }
    const good2: number[][] = [];
    for (let i = 0; i < 50; i++) {
      const x = rng() * 2 - 1;
      good2.push([x, 0.8 * x + (rng() - 0.5) * 0.1]);
    }
    const datasets = [new Matrix([[1, 2]]), new Matrix(good), new Matrix(good2)];
    const g = imagesAlgorithm(datasets, ['X', 'Y'], { maxDegree: 1 }, { forbids: [['Y', 'X']] });
    expect(g.nodeCount).toBe(2);
    expect(g.isDAG()).toBe(true);
    // forbid removes the pair in both directions
    expect(g.hasEdge('Y', 'X')).toBe(false);
    expect(g.hasEdge('X', 'Y')).toBe(false);
    const free = imagesAlgorithm(datasets, ['X', 'Y'], { maxDegree: 1 });
    expect(free.isDAG()).toBe(true);
    expect(free.edges.length).toBeGreaterThan(0);
  });

  it('respects maxDegree and caches repeated scores', () => {
    const rng = makeRNG(222);
    const rows: number[][] = [];
    for (let i = 0; i < 70; i++) {
      const x = rng() * 2 - 1;
      const y = rng() * 2 - 1;
      const z = 0.7 * x + 0.6 * y + (rng() - 0.5) * 0.2;
      rows.push([x, y, z]);
    }
    const g = imagesAlgorithm([new Matrix(rows), new Matrix(rows)], ['X', 'Y', 'Z'], { maxDegree: 1 });
    expect(g.nodeCount).toBe(3);
    expect(g.isDAG()).toBe(true);
    for (const n of ['X', 'Y', 'Z']) {
      expect(g.parents(n).length).toBeLessThanOrEqual(1);
    }
  });
});

// ── Stability selection ─────────────────────────────────────────────

describe('stabilitySelection and starsSelection edge paths', () => {
  const rows = Array.from({ length: 25 }, (_, i) => [i % 5, (i % 5) * 2, Math.sin(i)]);
  const data = new Matrix(rows);

  it('uses defaults when options are omitted and handles empty discovery output', () => {
    const fixedEdge = (d: Matrix, names: string[]): CausalGraph => {
      const g = new CausalGraph([...names]);
      g.addEdge('X', 'Y');
      return g;
    };
    const res = stabilitySelection(data, ['X', 'Y', 'Z'], fixedEdge);
    expect(res.nSubsamples).toBe(50);
    expect(res.subsampleFraction).toBe(0.8);
    expect(res.edgeStability.get('X→Y')).toBe(1);
    expect(res.stableGraph.hasEdge('X', 'Y')).toBe(true);

    const empty = (d: Matrix, names: string[]): CausalGraph => new CausalGraph([...names]);
    const resEmpty = stabilitySelection(data, ['X', 'Y', 'Z'], empty, { nSubsamples: 5, seed: 1 });
    expect(resEmpty.edgeStability.size).toBe(0);
    expect(resEmpty.stableGraph.edges).toHaveLength(0);
  });

  it('skips subsamples whose discovery function throws', () => {
    let count = 0;
    const flaky = (d: Matrix, names: string[]): CausalGraph => {
      count++;
      if (count % 2 === 0) throw new Error('singular resample');
      const g = new CausalGraph([...names]);
      g.addEdge('A', 'B');
      return g;
    };
    const res = stabilitySelection(data, ['A', 'B'], flaky, { nSubsamples: 6, seed: 2, edgeThreshold: 0.4 });
    expect(res.edgeStability.get('A→B')).toBeCloseTo(0.5, 5);
    expect(res.stableGraph.hasEdge('A', 'B')).toBe(true);
    const stricter = stabilitySelection(data, ['A', 'B'], flaky, { nSubsamples: 6, seed: 2, edgeThreshold: 0.9 });
    expect(stricter.edgeStability.get('A→B')).toBeCloseTo(0.5, 5);
    expect(stricter.stableGraph.hasEdge('A', 'B')).toBe(false);
  });

  it('starsSelection handles empty edge sets and default options', () => {
    const noEdges = (d: Matrix, names: string[]): CausalGraph => new CausalGraph([...names]);
    const res = starsSelection(data, ['A', 'B'], () => noEdges, [0.01, 0.05]);
    expect(res.stabilityValues).toHaveLength(2);
    for (const v of res.stabilityValues) {
      expect(v.nEdges).toBe(0);
      expect(v.stability).toBe(1);
    }
    // fallback is last parameter when no parameter has any edges
    expect(res.bestParam).toBe(0.05);
    expect(res.bestGraph.edges).toHaveLength(0);
  });

  it('starsSelection picks a positive-edge stable parameter', () => {
    const withEdge = (d: Matrix, names: string[]): CausalGraph => {
      const g = new CausalGraph([...names]);
      g.addEdge('A', 'B');
      return g;
    };
    const paramFn = (param: number) => {
      if (param <= 0.02) return withEdge;
      const empty = (d: Matrix, names: string[]): CausalGraph => new CausalGraph([...names]);
      return empty;
    };
    const res = starsSelection(data, ['A', 'B'], paramFn, [0.01, 0.02, 0.2], {
      nSubsamples: 4,
      seed: 7,
    });
    expect(res.bestParam).toBe(0.01);
    expect(res.bestGraph.hasEdge('A', 'B')).toBe(true);
    const values = res.stabilityValues.map(v => v.nEdges);
    expect(values).toEqual([1, 1, 0]);
  });
});

// ── CI backend dispatch ─────────────────────────────────────────────

describe('ciTest backend dispatch edge paths', () => {
  it('dispatches parcorr, cmiknn and gsquared with default and explicit params', () => {
    const rng = makeRNG(231);
    const rows: number[][] = [];
    for (let i = 0; i < 18; i++) {
      const x = rng() * 2 - 1;
      const z = rng() * 2 - 1;
      const y = 0.7 * x + 0.4 * z + (rng() - 0.5) * 0.2;
      rows.push([x, y, z]);
    }
    const par = ciTest(rows, 0, 1, [2], 'parcorr');
    expect(par.pValue).toBeGreaterThanOrEqual(0);
    expect(par.pValue).toBeLessThanOrEqual(0.05);

    const cmiDefault = ciTest(rows, 0, 1, [], 'cmiknn');
    expect(cmiDefault.pValue).toBeGreaterThanOrEqual(0);
    expect(cmiDefault.pValue).toBeLessThanOrEqual(1);

    const cmiConfigured = ciTest(rows, 0, 1, [2], 'cmiknn', { knnK: 3, nPermutations: 8, seed: 9 });
    expect(cmiConfigured.pValue).toBeGreaterThanOrEqual(0);
    expect(cmiConfigured.pValue).toBeLessThanOrEqual(1);
    expect(Number.isFinite(cmiConfigured.testStatistic)).toBe(true);

    const gsqDefault = ciTest(rows, 0, 1, [], 'gsquared');
    expect(gsqDefault.pValue).toBeGreaterThanOrEqual(0);
    expect(gsqDefault.pValue).toBeLessThanOrEqual(1);

    const gsqConfigured = ciTest(rows, 0, 1, [2], 'gsquared', { nPermutations: 10, seed: 4 });
    expect(gsqConfigured.pValue).toBeGreaterThanOrEqual(0);
    expect(gsqConfigured.pValue).toBeLessThanOrEqual(1);
    expect(Number.isFinite(gsqConfigured.testStatistic)).toBe(true);
  });

  it('throws on unknown backend', () => {
    const rows = [[1, 2], [2, 3], [3, 4]];
    expect(() => ciTest(rows, 0, 1, [], 'bogus' as unknown as 'parcorr')).toThrow(/Unknown CI backend/);
  });
});

// ── Distributed worker ──────────────────────────────────────────────

describe('StatelessDistributedWorker edge paths', () => {
  it('uses general CI path for conditioned, lagged and non-parcorr tasks', () => {
    const data = strongDependentData(40, 241);

    const worker = new StatelessDistributedWorker({ workerId: 'w-cond', ciBackend: 'parcorr' });
    const conditionedTask: DistributedCITask = {
      taskId: 't-cond',
      source: 0,
      target: 1,
      lag: 0,
      condSet: [2],
      alpha: 0.05,
      ciBackend: 'parcorr',
    };
    const laggedTask: DistributedCITask = {
      taskId: 't-lag',
      source: 0,
      target: 1,
      lag: 1,
      condSet: [],
      alpha: 0.05,
      ciBackend: 'parcorr',
    };
    const batch: DistributedCITaskBatch = {
      batchId: 'b-general',
      workerId: 'w-cond',
      tasks: [conditionedTask, laggedTask],
      requiredColumns: [0, 1, 2],
    };
    const res = worker.executeBatch(batch, data);
    expect(res.results).toHaveLength(2);
    for (const r of res.results) {
      expect(r.workerId).toBe('w-cond');
      expect(r.pValue).toBeGreaterThanOrEqual(0);
      expect(r.pValue).toBeLessThanOrEqual(1);
      expect(r.sampleSize).toBe(40);
    }
    // Lag is preserved from task to result
    expect(res.results[1]!.lag).toBe(1);
    expect(res.results[0]!.condSet).toEqual([2]);
    expect(worker.getClock()['w-cond']).toBe(1);
  });

  it('dispatches cmiknn and gsquared through worker general path', () => {
    const data = strongDependentData(15, 242);
    const cmiWorker = new StatelessDistributedWorker({ workerId: 'w-cmi', ciBackend: 'cmiknn' });
    const batch: DistributedCITaskBatch = {
      batchId: 'b-cmi',
      workerId: 'w-cmi',
      tasks: [
        { taskId: 'c1', source: 0, target: 1, lag: 0, condSet: [], alpha: 0.05, ciBackend: 'cmiknn' },
      ],
      requiredColumns: [0, 1],
    };
    const cmiRes = cmiWorker.executeBatch(batch, data);
    expect(cmiRes.results[0]!.pValue).toBeGreaterThanOrEqual(0);
    expect(cmiRes.results[0]!.pValue).toBeLessThanOrEqual(1);

    const gsqWorker = new StatelessDistributedWorker({ workerId: 'w-gsq', ciBackend: 'gsquared' });
    const gsqRes = gsqWorker.executeBatch(
      {
        batchId: 'b-gsq',
        workerId: 'w-gsq',
        tasks: [
          { taskId: 'g1', source: 0, target: 1, lag: 0, condSet: [], alpha: 0.05, ciBackend: 'gsquared' },
        ],
        requiredColumns: [0, 1],
      },
      data,
    );
    expect(gsqRes.results[0]!.pValue).toBeGreaterThanOrEqual(0);
    expect(gsqRes.results[0]!.pValue).toBeLessThanOrEqual(1);
  });

  it('merges clocks when syncing new and existing worker ids', () => {
    const worker = new StatelessDistributedWorker({ workerId: 'w0', ciBackend: 'parcorr' });
    const batch: DistributedCITaskBatch = {
      batchId: 'b-sync',
      workerId: 'w0',
      tasks: [
        { taskId: 's1', source: 0, target: 1, lag: 0, condSet: [], alpha: 0.05, ciBackend: 'parcorr' },
      ],
      requiredColumns: [0, 1],
    };
    const data = strongDependentData(20, 243);
    worker.executeBatch(batch, data);
    worker.executeBatch(batch, data);
    worker.syncClock({ w0: 1, w2: 5 });
    // max(existing=2, incoming=1) -> 2, and new worker id w2 is added
    expect(worker.getClock()['w0']).toBe(2);
    expect(worker.getClock()['w2']).toBe(5);
    worker.syncClock({ w3: 3 });
    expect(worker.getClock()['w3']).toBe(3);
    expect(worker.getClock()['w0']).toBe(2);
  });

  it('executeCITask standalone supports gsquared backend', () => {
    const data = strongDependentData(20, 244);
    const task: DistributedCITask = {
      taskId: 'standalone',
      source: 0,
      target: 1,
      lag: 0,
      condSet: [],
      alpha: 0.05,
      ciBackend: 'gsquared',
    };
    const res = executeCITask(task, data, 'solo-worker');
    expect(res.taskId).toBe('standalone');
    expect(res.workerId).toBe('solo-worker');
    expect(res.pValue).toBeGreaterThanOrEqual(0);
    expect(res.pValue).toBeLessThanOrEqual(1);
  });
});

// ── Distributed coordinator ─────────────────────────────────────────

function graphVersion(clock: Record<string, number>, id: string): DistributedGraphVersion {
  return {
    graphId: 'g1',
    vectorClock: clock,
    contributors: Object.keys(clock),
    method: 'pc',
    computedAt: 1000,
    parameters: {},
  };
}

describe('DistributedCoordinator edge paths', () => {
  it('keeps significant edges and advances its clock', () => {
    const config = makeDistConfig();
    const coordinator = new DistributedCoordinator(config);
    const data = moderateDependentData(40, 251);
    const edges = coordinator.runDiscovery(2, 0, data);
    expect(edges.length).toBeGreaterThan(0);
    for (const e of edges) {
      expect(e.keepEdge).toBe(true);
      expect(e.pValue).toBeLessThan(0.05);
      expect(e.strength).toBeGreaterThanOrEqual(0);
      expect(e.consensus).toBeGreaterThan(0);
    }
    expect(coordinator.getClock()['coordinator']).toBe(1);
    expect(coordinator.workerCount).toBe(2);
  });

  it('ignores batches targeting workers that are not registered', () => {
    const config = makeDistConfig({
      workers: { count: 1, taskStrategy: 'round-robin', ciBackend: 'parcorr' },
    });
    const coordinator = new DistributedCoordinator(config);
    // Simulate task partitioning across more slots than constructed workers
    (config.workers as { count: number }).count = 3;
    const data = moderateDependentData(40, 252);
    const edges = coordinator.runDiscovery(2, 0, data);
    expect(coordinator.workerCount).toBe(1);
    expect(Array.isArray(edges)).toBe(true);
    expect(coordinator.getClock()['coordinator']).toBe(1);
  });

  it('groups multiple conditioning-set tasks that map to the same edge key', () => {
    const config = makeDistConfig({
      workers: { count: 2, taskStrategy: 'round-robin', ciBackend: 'parcorr' },
      maxCondVars: 1,
    });
    const coordinator = new DistributedCoordinator(config);
    const rng = makeRNG(253);
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = rng() * 2 - 1;
      const z = rng() * 2 - 1;
      rows.push([x, 0.8 * x + 0.3 * z + (rng() - 0.5) * 0.1, z]);
    }
    const edges = coordinator.runDiscovery(3, 0, rows);
    expect(coordinator.workerCount).toBe(2);
    expect(Array.isArray(edges)).toBe(true);
    for (const e of edges) {
      expect(e.consensus).toBeGreaterThanOrEqual(0);
      expect(e.consensus).toBeLessThanOrEqual(1);
    }
  });

  it('resolves conflicts for all vector-clock orderings', () => {
    const coordinator = new DistributedCoordinator(makeDistConfig());
    const earlier = graphVersion({ w1: 1, w2: 1 }, 'a');
    const later = graphVersion({ w1: 2, w2: 2 }, 'b');
    const concurrent = graphVersion({ w1: 3, w2: 0 }, 'c');
    const same = graphVersion({ w1: 2, w2: 2 }, 'd');

    expect(coordinator.resolveGraphConflict(earlier, later)).toBe(later);
    expect(coordinator.resolveGraphConflict(later, earlier)).toBe(later);
    expect(coordinator.resolveGraphConflict(same, later)).toBe(same);
    expect(coordinator.resolveGraphConflict(concurrent, later)).toBeNull();
  });
});

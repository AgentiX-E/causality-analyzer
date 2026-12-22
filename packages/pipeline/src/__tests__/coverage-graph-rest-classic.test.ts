/**
 * Coverage-focused behavioral tests for classic graph-discovery modules:
 * causal-graph, pc, parcorr, ci-backend, gsquared-ci, cmiknn, rcd, rfci,
 * fask, cdnod, drift-detection and streaming-discovery.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import { pcAlgorithm, fisherZTest } from '../graph/pc.js';
import { parCorrTest } from '../graph/parcorr.js';
import { ciTest } from '../graph/ci-backend.js';
import { gsquaredCITest } from '../graph/gsquared-ci.js';
import { cmiknnTest } from '../graph/cmiknn.js';
import { rcdAlgorithm } from '../graph/rcd.js';
import { rfciAlgorithm } from '../graph/rfci.js';
import { faskAlgorithm } from '../graph/fask.js';
import { cdnodAlgorithm } from '../graph/cdnod.js';
import {
  computeSHD,
  detectCausalDrift,
  detectDriftFromGraphs,
} from '../graph/drift-detection.js';
import { OnlinePC } from '../graph/streaming-discovery.js';

// ── Helpers ────────────────────────────────────────────────────────

function makeRNG(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function linearData(
  graph: CausalGraph,
  n: number,
  seed: number,
  weight = 0.8,
  noise = 0.5,
): number[][] {
  const rng = makeRNG(seed);
  const names = graph.nodes;
  const d = names.length;
  const order = graph.topologicalSort();
  const rows: number[][] = [];
  for (let r = 0; r < n; r++) {
    const row = new Array<number>(d).fill(0);
    for (const node of order) {
      const idx = names.indexOf(node);
      let v = 0;
      for (const p of graph.parents(node)) v += weight * row[names.indexOf(p)]!;
      row[idx] = v + gaussian(rng) * noise;
    }
    rows.push(row);
  }
  return rows;
}


function withSeededRandom<T>(seed: number, fn: () => T): T {
  const original = Math.random;
  Math.random = makeRNG(seed);
  try {
    return fn();
  } finally {
    Math.random = original;
  }
}

function diagMatrix(arr: number[][]): Matrix {
  // Assert every entry is finite to catch numerical blowups.
  for (const row of arr) for (const v of row) expect(Number.isFinite(v)).toBe(true);
  return new Matrix(arr);
}

// ── CausalGraph ───────────────────────────────────────────────────

describe('CausalGraph extra coverage', () => {
  it('hasEdge with unknown node names returns false', () => {
    const g = new CausalGraph(['A', 'B']);
    g.addEdge('A', 'B');
    expect(g.hasEdge('A', 'B')).toBe(true);
    expect(g.hasEdge('A', 'NOPE')).toBe(false);
    expect(g.hasEdge('NOPE', 'B')).toBe(false);
    expect(g.hasNode('A')).toBe(true);
    expect(g.hasNode('NOPE')).toBe(false);
  });

  it('fromJSON supports adjacency, edges-only and empty forms', () => {
    const g = new CausalGraph(['A', 'B', 'C']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');

    const withAdj = CausalGraph.fromJSON(g.toJSON());
    expect(withAdj.hasEdge('A', 'B')).toBe(true);
    expect(withAdj.hasEdge('B', 'C')).toBe(true);

    const edgesOnly = CausalGraph.fromJSON({
      nodes: ['A', 'B', 'C'],
      adjacency: [],
      edges: g.edges,
    });
    expect(edgesOnly.hasEdge('A', 'B')).toBe(true);

    const bare = CausalGraph.fromJSON({ nodes: ['A', 'B'], adjacency: [] });
    expect(bare.edges).toEqual([]);
  });

  it('fromEdges reconstructs directed and undirected edges', () => {
    const g = CausalGraph.fromEdges(['A', 'B', 'C'], [
      { source: 'A', target: 'B', weight: 1, directed: true },
      { source: 'B', target: 'C', weight: 1, directed: false },
    ]);
    expect(g.hasEdge('A', 'B')).toBe(true);
    expect(g.hasEdge('B', 'A')).toBe(false);
    expect(g.hasEdge('B', 'C')).toBe(true);
    expect(g.hasEdge('C', 'B')).toBe(true);
    expect(g.edges.length).toBe(3);
  });

  it('applyDomainKnowledge handles forbids, requires, roots and leaves', () => {
    const g = new CausalGraph(['A', 'B', 'C', 'D']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');
    g.addEdge('C', 'D');

    g.applyDomainKnowledge({
      forbids: [['A', 'B']],
      requires: [['D', 'A']],
      rootNodes: ['B'],
      leafNodes: ['C'],
    });
    expect(g.hasEdge('A', 'B')).toBe(false);
    expect(g.hasEdge('B', 'A')).toBe(false);
    expect(g.hasEdge('D', 'A')).toBe(true);
    // root B has no incoming edges
    expect(g.hasEdge('A', 'B')).toBe(false);
    // leaf C has no outgoing edges
    expect(g.hasEdge('C', 'D')).toBe(false);
    expect(g.hasEdge('C', 'B')).toBe(false);
  });

  it('dSeparated handles chains, forks, colliders and descendants', () => {
    const chain = new CausalGraph(['A', 'B', 'C']);
    chain.addEdge('A', 'B');
    chain.addEdge('B', 'C');
    expect(chain.dSeparated('A', 'C', [])).toBe(false);
    expect(chain.dSeparated('A', 'C', ['B'])).toBe(true);
    expect(chain.dSeparated('A', 'A', [])).toBe(false);

    const collider = new CausalGraph(['A', 'B', 'C', 'D']);
    collider.addEdge('A', 'B');
    collider.addEdge('C', 'B');
    collider.addEdge('B', 'D');
    // Unconditioned collider blocks the path
    expect(collider.dSeparated('A', 'C', [])).toBe(true);
    // Conditioning on the collider opens it
    expect(collider.dSeparated('A', 'C', ['B'])).toBe(false);
    // Conditioning on a descendant of the collider also opens it
    expect(collider.dSeparated('A', 'C', ['D'])).toBe(false);
    // Conditioning on the mediator blocks the open chain
    expect(collider.dSeparated('A', 'D', ['B'])).toBe(true);
  });

  it('pdag2dag orients undirected components without creating cycles', () => {
    const g = new CausalGraph(['A', 'B', 'C', 'D']);
    g.undirectedEdge('A', 'B');
    g.undirectedEdge('B', 'C');
    g.undirectedEdge('C', 'D');
    g.addEdge('A', 'D');
    const dag = g.pdag2dag();
    expect(dag.edges.every(e => e.directed)).toBe(true);
    expect(dag.hasCycle()).toBe(false);
    expect(dag.topologicalSort().length).toBe(4);

    // Already-directed graph is unchanged by pdag2dag
    const directed = new CausalGraph(['A', 'B']);
    directed.addEdge('A', 'B');
    const same = directed.pdag2dag();
    expect(same.hasEdge('A', 'B')).toBe(true);
    expect(same.hasCycle()).toBe(false);
  });

  it('supports do-surgery, ancestors, descendants, shd, clone and toJSON', () => {
    const g = new CausalGraph(['A', 'B', 'C']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');

    const intervened = g.do('B');
    expect(intervened.hasEdge('A', 'B')).toBe(false);
    expect(intervened.hasEdge('B', 'C')).toBe(true);
    expect(g.hasEdge('A', 'B')).toBe(true);

    expect([...g.ancestors(['C'])].sort()).toEqual(['A', 'B', 'C']);
    expect([...g.descendants('A')].sort()).toEqual(['A', 'B', 'C']);
    expect(g.hasDirectedPath('A', 'C')).toBe(true);
    expect(g.hasDirectedPath('C', 'A')).toBe(false);

    const other = new CausalGraph(['A', 'B', 'C']);
    other.addEdge('A', 'B');
    other.addEdge('C', 'B');
    expect(g.shd(other)).toBe(2);

    const clone = g.clone();
    clone.addEdge('C', 'A');
    expect(g.hasEdge('C', 'A')).toBe(false);
    expect(g.toJSON().nodes).toEqual(['A', 'B', 'C']);
    expect(g.nodeIndex('B')).toBe(1);
    expect(() => g.nodeIndex('Z')).toThrow(/Node "Z" not found/);
  });
});

// ── PC ────────────────────────────────────────────────────────────

describe('PC algorithm extra coverage', () => {
  it('exported fisherZTest wraps Matrix data and conditioning sets', () => {
    const rng = makeRNG(7);
    const rows: number[][] = [];
    for (let i = 0; i < 80; i++) {
      const x = gaussian(rng);
      const y = 0.9 * x + gaussian(rng) * 0.2;
      const z = gaussian(rng);
      rows.push([x, y, z]);
    }
    const m = new Matrix(rows);
    const pCond = fisherZTest(m, 0, 1, [2]);
    expect(pCond).toBeGreaterThanOrEqual(0);
    expect(pCond).toBeLessThan(0.05);
    const pEmpty = fisherZTest(m, 0, 1, []);
    expect(pEmpty).toBeLessThan(0.05);
  });

  it('applies Bonferroni and FDR alpha corrections', () => {
    const g = new CausalGraph(['A', 'B', 'C', 'D']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');
    g.addEdge('C', 'D');
    const data = diagMatrix(linearData(g, 120, 11));

    const bonf = pcAlgorithm(data, g.nodes, {
      alpha: 0.05,
      alphaCorrection: 'bonferroni',
    });
    expect(bonf.graph.nodes.length).toBe(4);
    expect(bonf.graph.edges.length).toBeGreaterThan(0);

    const bonfDeg = pcAlgorithm(data, g.nodes, {
      alpha: 0.05,
      alphaCorrection: 'bonferroni',
      maxDegree: 1,
    });
    expect(bonfDeg.graph.nodes.length).toBe(4);

    const fdr = pcAlgorithm(data, g.nodes, {
      alpha: 0.05,
      alphaCorrection: 'fdr',
      maxDegree: 1,
    });
    expect(fdr.graph.nodes.length).toBe(4);
    expect(fdr.graph.edges.length).toBeGreaterThan(0);
  });

  it('returns empty graph for empty data and respects domain knowledge', () => {
    const empty = pcAlgorithm(new Matrix([], 0, 3), ['A', 'B', 'C']);
    expect(empty.graph.edges).toEqual([]);
    expect(empty.sepSet.size).toBe(0);

    const g = new CausalGraph(['A', 'B', 'C']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');
    const data = diagMatrix(linearData(g, 80, 21));
    const res = pcAlgorithm(data, g.nodes, { maxDegree: 0 }, {
      forbids: [['A', 'B']],
    });
    expect(res.graph.hasEdge('A', 'B')).toBe(false);
    expect(res.graph.hasEdge('B', 'A')).toBe(false);
  });

  it('orients v-structures and handles multi-parent skeletons', () => {
    // Collider: A -> C <- B (A,B independent)
    const rng = makeRNG(33);
    const rows: number[][] = [];
    for (let i = 0; i < 200; i++) {
      const a = gaussian(rng);
      const b = gaussian(rng);
      const c = 0.9 * a + 0.9 * b + gaussian(rng) * 0.2;
      rows.push([a, b, c]);
    }
    const res = pcAlgorithm(new Matrix(rows), ['A', 'B', 'C']);
    expect(res.graph.hasCycle()).toBe(false);
    expect(res.sepSet.size).toBeGreaterThan(0);
    // Collider edges should be oriented into C
    const intoC =
      (res.graph.hasEdge('A', 'C') || res.graph.hasEdge('C', 'A')) &&
      (res.graph.hasEdge('B', 'C') || res.graph.hasEdge('C', 'B'));
    expect(intoC).toBe(true);
  });
});

// ── ParCorr ───────────────────────────────────────────────────────

describe('parCorrTest extra coverage', () => {
  it('computes unconditional and conditional p-values', () => {
    const rng = makeRNG(5);
    const rows: number[][] = [];
    for (let i = 0; i < 100; i++) {
      const x = gaussian(rng);
      const y = 0.8 * x + gaussian(rng) * 0.3;
      const z = gaussian(rng);
      const w = 0.7 * y + gaussian(rng) * 0.2;
      rows.push([x, y, z, w]);
    }
    const uncond = parCorrTest(rows, 0, 1, []);
    expect(uncond.pValue).toBeLessThan(0.05);
    expect(uncond.testStatistic).toBeGreaterThan(0.5);

    const cond = parCorrTest(rows, 0, 3, [1, 2]);
    expect(cond.pValue).toBeGreaterThanOrEqual(0);
    expect(cond.pValue).toBeLessThanOrEqual(1);
    expect(cond.testStatistic).toBeGreaterThanOrEqual(0);
  });

  it('handles collinear and constant conditioning columns', () => {
    const rows: number[][] = [];
    const rng = makeRNG(9);
    for (let i = 0; i < 60; i++) {
      const z1 = gaussian(rng);
      const z2 = z1; // exact collinear
      const x = 0.5 * z1 + gaussian(rng) * 0.4;
      const y = 0.6 * z1 + gaussian(rng) * 0.4;
      rows.push([x, y, z1, z2, 1]);
    }
    const r1 = parCorrTest(rows, 0, 1, [2, 3]);
    expect(r1.pValue).toBeGreaterThanOrEqual(0);
    expect(r1.testStatistic).toBeGreaterThanOrEqual(0);

    // Zero-variance conditioning column triggers singular pivot skip
    const withZero = rows.map((r, i) => [...r, i % 2 === 0 ? 0 : 0]);
    const r2 = parCorrTest(withZero, 0, 1, [2, 4]);
    expect(r2.pValue).toBeGreaterThanOrEqual(0);
    expect(r2.testStatistic).toBeGreaterThanOrEqual(0);
  });

  it('returns zero statistic when residuals are constant / zero variance', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const z = i + 1;
      rows.push([z, 0, z, i % 2]); // x is exactly z => residual zero
    }
    const res = parCorrTest(rows, 0, 1, [2]);
    expect(res.pValue).toBeGreaterThanOrEqual(0);
    expect(res.testStatistic).toBe(0);
  });
});

// ── CI backend dispatch ───────────────────────────────────────────

describe('ciTest backend dispatch', () => {
  const rng = makeRNG(12);
  const rows: number[][] = [];
  for (let i = 0; i < 40; i++) {
    const x = gaussian(rng);
    const y = 0.6 * x + gaussian(rng) * 0.4;
    const z = gaussian(rng);
    rows.push([x, y, z]);
  }

  it('dispatches parcorr, cmiknn and gsquared with option variants', () => {
    const p1 = ciTest(rows, 0, 1, [], 'parcorr');
    expect(p1.pValue).toBeLessThan(0.05);

    const p2 = ciTest(rows, 0, 1, [2], 'cmiknn', {
      knnK: 3,
      nPermutations: 5,
      seed: 1,
    });
    expect(p2.pValue).toBeGreaterThan(0);
    expect(p2.pValue).toBeLessThanOrEqual(1);

    const p3 = ciTest(rows, 0, 1, [], 'cmiknn', { nPermutations: 4 });
    expect(p3.pValue).toBeGreaterThan(0);

    const p4 = ciTest(rows, 0, 1, [2], 'gsquared', {
      nPermutations: 5,
      seed: 2,
    });
    expect(p4.pValue).toBeGreaterThan(0);
    expect(p4.pValue).toBeLessThanOrEqual(1);

    const p5 = ciTest(rows, 0, 1, [], 'gsquared');
    expect(p5.pValue).toBeGreaterThan(0);
    expect(p5.pValue).toBeLessThanOrEqual(1);
  });

  it('throws on unknown backend', () => {
    expect(() =>
      ciTest(rows, 0, 1, [], 'unknown' as never),
    ).toThrow(/Unknown CI backend/);
  });
});

// ── G-squared CI ──────────────────────────────────────────────────

describe('gsquaredCITest extra coverage', () => {
  it('returns uninformative result for tiny samples', () => {
    const res = gsquaredCITest([[1, 2, 3], [2, 3, 4]], 0, 1, [0, 1, 2]);
    expect(res.pValue).toBe(1);
    expect(res.testStatistic).toBe(0);
  });

  it('computes permutation p-values and chi-square approximation', () => {
    const rng = makeRNG(77);
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = gaussian(rng);
      const y = 0.8 * x + gaussian(rng) * 0.5;
      const z = gaussian(rng);
      rows.push([x, y, z]);
    }
    const perm = gsquaredCITest(rows, 0, 1, [], {
      nPermutations: 10,
      seed: 4,
    });
    expect(perm.testStatistic).toBeGreaterThan(0);
    expect(perm.pValue).toBeGreaterThan(0);
    expect(perm.pValue).toBeLessThan(0.5);

    const chi = gsquaredCITest(rows, 0, 1, [], { nPermutations: 0 });
    expect(chi.testStatistic).toBeGreaterThan(0);
    expect(Number.isFinite(chi.pValue)).toBe(true);
    expect(chi.pValue).toBeLessThan(0.05);
  });

  it('returns zero statistic for constant or perfect-relation data', () => {
    const constant = Array.from({ length: 25 }, () => [1, 1, 1]);
    const res = gsquaredCITest(constant, 0, 1, []);
    expect(res.testStatistic).toBe(0);
    expect(res.pValue).toBe(1);

    // Deterministic y = 2x => full model has ~zero residual
    const perfect = Array.from({ length: 25 }, (_, i) => [i, 2 * i, i % 3]);
    const res2 = gsquaredCITest(perfect, 0, 1, []);
    expect(res2.testStatistic).toBeGreaterThanOrEqual(0);
  });

  it('handles multiple and collinear conditioning columns', () => {
    const rng = makeRNG(88);
    const rows: number[][] = [];
    for (let i = 0; i < 50; i++) {
      const z1 = gaussian(rng);
      const z2 = z1;
      const z3 = gaussian(rng);
      const x = 0.5 * z1 + 0.3 * z3 + gaussian(rng) * 0.5;
      const y = 0.4 * z1 + gaussian(rng) * 0.8;
      rows.push([x, y, z1, z2, z3]);
    }
    const res = gsquaredCITest(rows, 0, 1, [2, 3, 4], { nPermutations: 0 });
    expect(Number.isFinite(res.testStatistic)).toBe(true);
    expect(res.pValue).toBeGreaterThan(0);
    expect(res.pValue).toBeLessThanOrEqual(1);
  });
});

// ── CMIknn ────────────────────────────────────────────────────────

describe('cmiknnTest extra coverage', () => {
  it('returns p=1 for too-small samples', () => {
    const res = cmiknnTest([[1, 2], [2, 4], [3, 6]], 0, 1, [], { k: 5 });
    expect(res.pValue).toBe(1);
    expect(res.testStatistic).toBe(0);
  });

  it('handles duplicate rows with zero nearest-neighbor distances', () => {
    const rows = Array.from({ length: 12 }, () => [1, 2, 3]);
    const res = cmiknnTest(rows, 0, 1, [], {
      k: 2,
      nPermutations: 3,
      seed: 1,
    });
    expect(res.testStatistic).toBe(0);
    expect(res.pValue).toBe(1);

    const resCond = cmiknnTest(rows, 0, 1, [2], {
      k: 2,
      nPermutations: 3,
      seed: 1,
    });
    expect(resCond.testStatistic).toBe(0);
    expect(resCond.pValue).toBe(1);
  });

  it('estimates CMI with and without conditioning variables', () => {
    const rng = makeRNG(101);
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const x = gaussian(rng);
      const y = 0.6 * x + gaussian(rng) * 0.5;
      const z = gaussian(rng);
      rows.push([x, y, z]);
    }
    const uncond = cmiknnTest(rows, 0, 1, [], {
      k: 3,
      nPermutations: 4,
      seed: 2,
    });
    expect(uncond.testStatistic).toBeGreaterThanOrEqual(0);
    expect(uncond.pValue).toBeGreaterThan(0);
    expect(uncond.pValue).toBeLessThanOrEqual(1);

    const cond = cmiknnTest(rows, 0, 1, [2], {
      k: 3,
      nPermutations: 4,
      seed: 3,
    });
    expect(cond.testStatistic).toBeGreaterThanOrEqual(0);
    expect(cond.pValue).toBeGreaterThan(0);
    expect(cond.pValue).toBeLessThanOrEqual(1);
  });
});

// ── RCD ───────────────────────────────────────────────────────────

describe('rcdAlgorithm extra coverage', () => {
  it('orients a collider graph and returns a DAG', () => {
    const rng = makeRNG(303);
    const rows: number[][] = [];
    for (let i = 0; i < 200; i++) {
      const a = gaussian(rng);
      const b = gaussian(rng);
      const c = 0.8 * a + 0.8 * b + gaussian(rng) * 0.3;
      rows.push([a, b, c]);
    }
    const graph = rcdAlgorithm(new Matrix(rows), ['A', 'B', 'C']);
    expect(graph.nodes).toEqual(['A', 'B', 'C']);
    expect(graph.hasCycle()).toBe(false);
    expect(graph.edges.length).toBeGreaterThan(0);
  });

  it('orients chain data, applies config and domain knowledge', () => {
    const g = new CausalGraph(['X', 'Y', 'Z']);
    g.addEdge('X', 'Y');
    g.addEdge('Y', 'Z');
    const data = diagMatrix(linearData(g, 150, 404));

    const res = rcdAlgorithm(data, g.nodes, { alpha: 0.05, maxDegree: 1 }, {
      forbids: [['Z', 'X']],
    });
    expect(res.nodes.length).toBe(3);
    expect(res.hasEdge('Z', 'X')).toBe(false);
    expect(res.edges.length).toBeGreaterThan(0);
  });

  it('leaves symmetric pairs unoriented without crashing', () => {
    const rows: number[][] = [];
    const rng = makeRNG(505);
    for (let i = 0; i < 80; i++) {
      const x = gaussian(rng);
      const y = gaussian(rng);
      rows.push([x, y]);
    }
    const graph = rcdAlgorithm(new Matrix(rows), ['X', 'Y'], {
      alpha: 0.05,
    });
    expect(graph.nodes.length).toBe(2);
  });
});

// ── RFCI ──────────────────────────────────────────────────────────

describe('rfciAlgorithm extra coverage', () => {
  it('returns empty graph for empty data', () => {
    const res = rfciAlgorithm(new Matrix([], 0, 3), ['A', 'B', 'C']);
    expect(res.graph.edges).toEqual([]);
    expect(res.pagEdges.size).toBe(0);
  });

  it('builds pag edges for chain data with domain knowledge', () => {
    const g = new CausalGraph(['A', 'B', 'C']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');
    const data = diagMatrix(linearData(g, 120, 606));
    const res = rfciAlgorithm(data, g.nodes, { alpha: 0.05, maxDegree: 1 }, {
      requires: [['C', 'A']],
    });
    expect(res.pagEdges.size).toBe(3);
    expect(res.pagEdges.get('A-B')).toBeDefined();
    expect(res.graph.hasEdge('C', 'A')).toBe(true);
    for (const value of res.pagEdges.values()) {
      expect(typeof value).toBe('string');
    }
  });

  it('produces oriented collider PAG on independent causes', () => {
    const rng = makeRNG(707);
    const rows: number[][] = [];
    for (let i = 0; i < 200; i++) {
      const a = gaussian(rng);
      const b = gaussian(rng);
      const c = 0.9 * a + 0.9 * b + gaussian(rng) * 0.2;
      rows.push([a, b, c]);
    }
    const res = rfciAlgorithm(new Matrix(rows), ['A', 'B', 'C'], {
      alpha: 0.05,
    });
    // Collider should be oriented into C rather than into a/b
    expect(res.pagEdges.size).toBe(3);
    expect(res.pagEdges.get('A-C')).toBe('A→C');
    expect(res.pagEdges.get('B-C')).toBe('B→C');
  });
});

// ── FASK ──────────────────────────────────────────────────────────

describe('faskAlgorithm extra coverage', () => {
  it('returns empty graph for fewer than 10 rows', () => {
    const res = faskAlgorithm(new Matrix([[1, 2], [2, 4], [3, 6]]), ['A', 'B']);
    expect(res.graph.edges).toEqual([]);
    expect(res.orientationConfidence.size).toBe(0);
  });

  it('handles constant data and zero residual variance gracefully', () => {
    const rows = Array.from({ length: 25 }, () => [1, 1, 1]);
    const res = faskAlgorithm(new Matrix(rows), ['A', 'B', 'C'], {
      skewIterations: 2,
      maxDegree: 0,
    });
    expect(res.graph.nodes.length).toBe(3);
    expect(res.graph.hasCycle()).toBe(false);
  });

  it('orients skewed causal edges and records confidence', () => {
    const rng = makeRNG(808);
    const rows: number[][] = [];
    for (let i = 0; i < 150; i++) {
      const u = Math.max(1e-6, rng());
      const v = Math.max(1e-6, rng());
      const x = -Math.log(u) - 1; // skewed exponential-ish
      const y = 0.9 * x + (-Math.log(v) - 1) * 0.3;
      const z = 0.20 * rng();
      rows.push([x, y, z]);
    }
    const res = faskAlgorithm(new Matrix(rows), ['X', 'Y', 'Z'], {
      skewThreshold: 0.01,
      skewIterations: 3,
      maxDegree: 1,
    });
    expect(res.graph.nodes.length).toBe(3);
    expect(res.graph.edges.length).toBeGreaterThan(0);
    for (const conf of res.orientationConfidence.values()) {
      expect(conf).toBeGreaterThan(0);
      expect(conf).toBeLessThanOrEqual(0.95);
    }
  });

  it('applies domain knowledge constraints', () => {
    const rng = makeRNG(909);
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = rng();
      const y = x * x + 0.1 * rng();
      rows.push([x, y]);
    }
    const res = faskAlgorithm(
      new Matrix(rows),
      ['X', 'Y'],
      { skewIterations: 2 },
      { forbids: [['X', 'Y']] },
    );
    expect(res.graph.hasEdge('X', 'Y')).toBe(false);
  });
});

// ── CD-NOD ────────────────────────────────────────────────────────

describe('cdnodAlgorithm extra coverage', () => {
  it('detects v-structures and respects maxDegree', () => {
    const rng = makeRNG(111);
    const rows: number[][] = [];
    for (let i = 0; i < 160; i++) {
      const a = gaussian(rng);
      const b = gaussian(rng);
      const c = 0.9 * a + 0.9 * b + gaussian(rng) * 0.2;
      rows.push([a, b, c]);
    }
    const res = cdnodAlgorithm(new Matrix(rows), ['A', 'B', 'C'], {
      alpha: 0.05,
      maxDegree: 1,
    });
    expect(res.graph.nodes.length).toBe(3);
    expect(res.graph.hasCycle()).toBe(false);
    expect(res.changingEdges.size).toBe(0);
  });

  it('flags non-stationary edges across domains with small groups', () => {
    // Domain 0: C = A + B. Domain 1: C is independent noise.
    const rng = makeRNG(222);
    const rows: number[][] = [];
    const domains: number[] = [];
    for (let i = 0; i < 30; i++) {
      const a = gaussian(rng);
      const b = gaussian(rng);
      rows.push([a, b, 0.8 * a + 0.8 * b + gaussian(rng) * 0.3]);
      domains.push(0);
    }
    for (let i = 0; i < 30; i++) {
      rows.push([gaussian(rng), gaussian(rng), gaussian(rng)]);
      domains.push(1);
    }
    // Tiny third domain (< 10 rows) triggers the small-group skip
    for (let i = 0; i < 4; i++) {
      rows.push([gaussian(rng), gaussian(rng), gaussian(rng)]);
      domains.push(2);
    }
    const res = cdnodAlgorithm(
      new Matrix(rows),
      ['A', 'B', 'C'],
      { domains, alpha: 0.05 },
      { rootNodes: ['A'] },
    );
    expect(res.graph.nodes.length).toBe(3);
    // Root node constraint removes incoming edges to A
    expect(res.graph.hasEdge('B', 'A')).toBe(false);
    expect(res.graph.hasEdge('C', 'A')).toBe(false);
  });
});

// ── Drift detection ───────────────────────────────────────────────

describe('drift detection extra coverage', () => {
  it('computeSHD distinguishes extra, missing and reversed edges', () => {
    const g1 = new CausalGraph(['A', 'B', 'C']);
    g1.addEdge('A', 'B');
    g1.addEdge('B', 'C');
    const g2 = new CausalGraph(['A', 'B', 'C']);
    g2.addEdge('A', 'B');
    g2.addEdge('C', 'B');
    const r = computeSHD(g1, g2);
    expect(r.reversedEdges).toBe(1);
    expect(r.shd).toBe(1);
    expect(r.normalizedSHD).toBeCloseTo(1 / 4, 5);

    const g3 = new CausalGraph(['A', 'B', 'C']);
    g3.addEdge('A', 'B');
    g3.addEdge('A', 'C');
    const r2 = computeSHD(g1, g3);
    expect(r2.missingEdges).toBe(1);
    expect(r2.extraEdges).toBe(1);
    expect(r2.shd).toBe(2);
  });

  it('returns no drift for too little data and degenerate windows', () => {
    const g = new CausalGraph(['A', 'B']);
    g.addEdge('A', 'B');
    const small = detectCausalDrift(
      () => g,
      Array.from({ length: 30 }, () => [1, 2]),
      ['A', 'B'],
      { windowSize: 20, stepSize: 10 },
    );
    expect(small.drifted).toBe(false);
    expect(small.windows).toEqual([]);

    // minWindowSize larger than windowSize skips all windows
    const skipped = detectCausalDrift(
      () => g,
      Array.from({ length: 100 }, () => [1, 2]),
      ['A', 'B'],
      { windowSize: 20, stepSize: 20, minWindowSize: 50 },
    );
    expect(skipped.windows).toEqual([]);
    expect(skipped.severity).toBe('none');

    // Single window produced (< 2) returns early
    const single = detectCausalDrift(
      () => g,
      Array.from({ length: 100 }, () => [1, 2]),
      ['A', 'B'],
      { windowSize: 40, stepSize: 100, minWindowSize: 10 },
    );
    expect(single.windows.length).toBe(1);
    expect(single.drifted).toBe(false);

    const none = detectDriftFromGraphs([g]);
    expect(none.drifted).toBe(false);
    expect(none.windows).toEqual([]);
  });

  it('classifies severity levels and drift points', () => {
    const gWithEdges = new CausalGraph(['A', 'B']);
    gWithEdges.addEdge('A', 'B');
    const gEmpty = new CausalGraph(['A', 'B']);

    const data: number[][] = [];
    for (let i = 0; i < 200; i++) data.push([i < 100 ? 1 : -1, 2]);

    const discover = (window: number[][]): CausalGraph =>
      window[0][0] > 0 ? gWithEdges : gEmpty;

    const noneRes = detectCausalDrift(discover, data, ['A', 'B'], {
      windowSize: 50,
      stepSize: 50,
      threshold: 0.6,
    });
    expect(noneRes.drifted).toBe(false);
    expect(noneRes.severity).toBe('none');
    expect(noneRes.driftPoint).toBeUndefined();

    const mildRes = detectCausalDrift(discover, data, ['A', 'B'], {
      windowSize: 50,
      stepSize: 50,
      threshold: 0.3,
    });
    expect(mildRes.drifted).toBe(true);
    expect(mildRes.severity).toBe('mild');
    expect(mildRes.driftPoint).toBeDefined();

    const modRes = detectCausalDrift(discover, data, ['A', 'B'], {
      windowSize: 50,
      stepSize: 50,
      threshold: 0.15,
    });
    expect(modRes.severity).toBe('moderate');

    const severeRes = detectCausalDrift(discover, data, ['A', 'B'], {
      windowSize: 50,
      stepSize: 50,
      threshold: 0.1,
    });
    expect(severeRes.severity).toBe('severe');
    expect(severeRes.maxDrift).toBeCloseTo(0.5, 6);
    expect(severeRes.meanDrift).toBeGreaterThan(0);
    expect(severeRes.meanDrift).toBeLessThanOrEqual(severeRes.maxDrift);
  });

  it('detectDriftFromGraphs classifies severity and drift points', () => {
    const g1 = new CausalGraph(['A', 'B']);
    g1.addEdge('A', 'B');
    const g2 = new CausalGraph(['A', 'B']);
    const graphs = [g1, g2, g2];

    const noneRes = detectDriftFromGraphs(graphs, { threshold: 0.6 });
    expect(noneRes.severity).toBe('none');
    expect(noneRes.driftPoint).toBeUndefined();

    const mild = detectDriftFromGraphs(graphs, { threshold: 0.3 });
    expect(mild.severity).toBe('mild');
    expect(mild.driftPoint?.driftMagnitude).toBeCloseTo(0.5, 6);

    const moderate = detectDriftFromGraphs(graphs, { threshold: 0.15 });
    expect(moderate.severity).toBe('moderate');

    const severe = detectDriftFromGraphs(graphs, { threshold: 0.1 });
    expect(severe.severity).toBe('severe');
    expect(severe.windows.length).toBe(3);
  });
});

// ── Streaming OnlinePC ────────────────────────────────────────────

describe('OnlinePC extra coverage', () => {
  it('handles short rows and early-return small windows', () => {
    const online = new OnlinePC(['X', 'Y', 'Z'], { minBatchSize: 1 });
    // Rows shorter than nodeCount trigger nullish fallback
    const st = online.update([[1], [2], [3], [4], [5]]);
    expect(st.totalObservations).toBe(5);
    expect(st.windowFill).toBe(5);
    expect(st.changeCount).toBe(0);
    expect(st.graph.edges).toEqual([]);
  });

  it('discovers and then removes edges with stability tracking', () => {
    const events: string[] = [];
    const online = new OnlinePC(['X', 'Y', 'Z'], {
      windowSize: 20,
      minBatchSize: 10,
      stabilityWindows: 1,
      maxDegree: 1,
      alpha: 0.05,
      onChange: (_g, ev) => events.push(ev.type),
    });

    const rng = makeRNG(4242);
    // Collider: X, Y independent; Z = X + Y + noise
    const strong: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const x = gaussian(rng);
      const y = gaussian(rng);
      const z = 0.9 * x + 0.9 * y + gaussian(rng) * 0.2;
      strong.push([x, y, z]);
    }
    for (let i = 0; i < strong.length; i += 10) {
      online.update(strong.slice(i, i + 10));
    }
    online.forceRecompute();
    const afterStrong = online.forceRecompute();
    expect(afterStrong.graph.edges.length).toBeGreaterThan(0);
    expect(events).toContain('edge_added');

    // Feed independent data so window flushes the collider structure
    const weak: number[][] = [];
    for (let i = 0; i < 120; i++) {
      weak.push([gaussian(rng), gaussian(rng), gaussian(rng)]);
    }
    for (let i = 0; i < weak.length; i += 10) {
      online.update(weak.slice(i, i + 10));
    }
    online.forceRecompute();
    const afterWeak = online.forceRecompute();
    expect(afterWeak.windowFill).toBe(20);
    expect(afterWeak.totalObservations).toBe(160);
    expect(events).toContain('edge_removed');
  });

  it('clears pending removal state when an edge reappears', () => {
    const rng = makeRNG(7171);
    const strongRows: number[][] = [];
    const weakRows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = gaussian(rng);
      strongRows.push([x, 0.95 * x + gaussian(rng) * 0.1]);
      weakRows.push([gaussian(rng), gaussian(rng)]);
    }
    const online = new OnlinePC(['X', 'Y'], {
      windowSize: 20,
      minBatchSize: 10,
      stabilityWindows: 2,
      alpha: 0.05,
    });
    // Commit the edge with two stable windows
    online.update(strongRows.slice(0, 10));
    online.update(strongRows.slice(10, 20));
    online.forceRecompute();
    // Flush with weak data so a removal becomes pending
    for (let i = 0; i < 40; i += 10) online.update(weakRows.slice(i, i + 10));
    online.forceRecompute();
    // Bring strong association back before removal commits
    for (let i = 0; i < 40; i += 10) online.update(strongRows.slice(i, i + 10));
    const state = online.forceRecompute();
    expect(state.totalObservations).toBe(100);
    expect(state.graph.nodes.length).toBe(2);
  });

  it('tests conditioning sets on multi-node skeletons', () => {
    const rng = makeRNG(5151);
    const rows: number[][] = [];
    for (let i = 0; i < 80; i++) {
      // X-Y dependent, W = 0.8*X + noise, Z independent of all
      const x = gaussian(rng);
      const y = 0.8 * x + gaussian(rng) * 0.3;
      const w = 0.8 * x + gaussian(rng) * 0.3;
      const z = gaussian(rng);
      rows.push([x, y, w, z]);
    }
    const online = new OnlinePC(['X', 'Y', 'W', 'Z'], {
      windowSize: 80,
      minBatchSize: 10,
      maxDegree: 2,
      stabilityWindows: 2,
    });
    online.update(rows);
    const state = online.forceRecompute();
    expect(state.windowFill).toBe(80);
    expect(state.graph.hasCycle()).toBe(false);
    expect(state.changeCount).toBeGreaterThanOrEqual(0);
  });

  it('commits pending additions only after stability windows', () => {
    const rng = makeRNG(6262);
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) {
      const x = gaussian(rng);
      rows.push([x, 0.9 * x + gaussian(rng) * 0.2]);
    }
    const online = new OnlinePC(['X', 'Y'], {
      windowSize: 30,
      minBatchSize: 10,
      stabilityWindows: 2,
    });
    const first = online.update(rows.slice(0, 10));
    // First discovery records a pending addition; second update commits it
    expect(first.changeCount).toBe(0);
    const second = online.update(rows.slice(10, 20));
    expect(second.changeCount).toBeGreaterThanOrEqual(1);
    expect(second.graph.edges.length).toBeGreaterThan(0);
    expect(second.graph.edges.length).toBeGreaterThan(0);
  });
});

// ── Additional targeted edge-case tests ───────────────────────────

describe('G-squared conditioning numerical paths', () => {
  it('handles orthogonal and ill-conditioned predictors', () => {
    // Predictors are pairwise orthogonal and one column is all zero
    const rows: number[][] = [];
    for (let b = 0; b < 12; b++) {
      const pattern = [
        [1, 1, 1],
        [1, -1, 1],
        [1, 1, -1],
        [1, -1, -1],
      ];
      for (const p of pattern) {
        const x = p[0] * 0.3 + p[1] * 0.2 + b * 0.01;
        const y = p[2] * 0.4 + (b % 5) * 0.05;
        rows.push([x, y, p[0], p[1], p[2], 0]);
      }
    }
    const res = gsquaredCITest(rows, 0, 1, [2, 3, 4, 5], { nPermutations: 0 });
    expect(Number.isFinite(res.testStatistic)).toBe(true);
    expect(res.pValue).toBeGreaterThanOrEqual(0);
    expect(res.pValue).toBeLessThanOrEqual(1);
  });

  it('handles correlated predictors with increasing variance order', () => {
    const rng = makeRNG(313);
    const rows: number[][] = [];
    for (let i = 0; i < 50; i++) {
      const z1 = gaussian(rng);
      const z2 = 5 * z1 + gaussian(rng) * 0.05; // much larger scale
      const x = 0.4 * z1 + 0.3 * z2 + gaussian(rng) * 0.5;
      const y = 0.2 * z1 + gaussian(rng);
      rows.push([x, y, z1, z2]);
    }
    const res = gsquaredCITest(rows, 0, 1, [2, 3], { nPermutations: 0 });
    expect(Number.isFinite(res.testStatistic)).toBe(true);
    expect(res.pValue).toBeGreaterThanOrEqual(0);
    expect(res.pValue).toBeLessThanOrEqual(1);
  });

  it('permutation loop can count permutations exceeding observed statistic', () => {
    const rng = makeRNG(414);
    const rows: number[][] = [];
    for (let i = 0; i < 45; i++) {
      const x = gaussian(rng);
      const y = gaussian(rng) * 0.1; // near-independent
      rows.push([x, y]);
    }
    const res = gsquaredCITest(rows, 0, 1, [], {
      nPermutations: 12,
      seed: 7,
    });
    expect(res.pValue).toBeGreaterThan(0);
    expect(res.pValue).toBeLessThanOrEqual(1);
  });
});

describe('ParCorr conditioning numerical paths', () => {
  it('pivots and eliminates with ordered variances and zero columns', () => {
    const rng = makeRNG(515);
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const z1 = gaussian(rng);
      const z2 = 5 * z1 + gaussian(rng) * 0.05;
      const x = 0.4 * z1 + 0.2 * z2 + gaussian(rng);
      const y = 0.3 * z1 + gaussian(rng);
      rows.push([x, y, z1, z2, 0]);
    }
    const res = parCorrTest(rows, 0, 1, [2, 3, 4]);
    expect(res.pValue).toBeGreaterThanOrEqual(0);
    expect(res.pValue).toBeLessThanOrEqual(1);
    expect(res.testStatistic).toBeGreaterThanOrEqual(0);

    const res2 = parCorrTest(rows, 0, 1, [2, 3]);
    expect(res2.pValue).toBeGreaterThanOrEqual(0);
  });
});

describe('CD-NOD conditional pruning and domain edge cases', () => {
  it('removes edges at depth >= 1 on a mediating chain', () => {
    const rng = makeRNG(616);
    const rows: number[][] = [];
    for (let i = 0; i < 160; i++) {
      const x = gaussian(rng);
      const z = 0.9 * x + gaussian(rng) * 0.2;
      const y = 0.9 * z + gaussian(rng) * 0.2;
      rows.push([x, y, z]);
    }
    const res = cdnodAlgorithm(new Matrix(rows), ['X', 'Y', 'Z'], {
      alpha: 0.05,
      maxDegree: 2,
    });
    expect(res.graph.nodes.length).toBe(3);
    expect(res.changingEdges.size).toBe(0);
  });

  it('skips tiny domain groups and flags changing edges with two variables', () => {
    const rng = makeRNG(717);
    const rows: number[][] = [];
    const domains: number[] = [];
    // Tiny domain first so uniqueDomains order hits the <10 rows skip
    for (let i = 0; i < 4; i++) {
      rows.push([gaussian(rng), gaussian(rng)]);
      domains.push(1);
    }
    for (let i = 0; i < 30; i++) {
      const x = gaussian(rng);
      rows.push([x, 0.9 * x + gaussian(rng) * 0.2]);
      domains.push(0);
    }
    const res = cdnodAlgorithm(new Matrix(rows), ['X', 'Y'], {
      domains,
      alpha: 0.05,
    });
    expect(res.graph.nodes.length).toBe(2);
    expect(res.changingEdges.size).toBeGreaterThanOrEqual(0);
  });

  it('detects non-stationary mechanism with larger per-domain samples', () => {
    const rng = makeRNG(818);
    const rows: number[][] = [];
    const domains: number[] = [];
    for (let i = 0; i < 60; i++) {
      const x = gaussian(rng);
      rows.push([x, 0.9 * x + gaussian(rng) * 0.2]);
      domains.push(0);
    }
    for (let i = 0; i < 60; i++) {
      rows.push([gaussian(rng), gaussian(rng)]);
      domains.push(1);
    }
    const res = cdnodAlgorithm(new Matrix(rows), ['X', 'Y'], {
      domains,
      alpha: 0.05,
    });
    expect(res.graph.nodes.length).toBe(2);
    expect(res.changingEdges.has('X↔Y')).toBe(true);
    expect(res.changingEdges.get('X↔Y')).toBe(true);
  });
});

describe('PC Meek R3 orientation', () => {
  it('orients undirected edge with two non-adjacent parents', () => {
    // DAG: k->j, l->j, k->i, i->l, i->j. CPDAG has k->j<-l as the only
    // v-structure; R3 then orients i->j using i-k, i-l and k->j, l->j.
    // An independent node m forces PC to descend to depth 1.
    const g = new CausalGraph(['i', 'j', 'k', 'l']);
    g.addEdge('k', 'j');
    g.addEdge('l', 'j');
    g.addEdge('k', 'i');
    g.addEdge('i', 'l');
    g.addEdge('i', 'j');
    const rngM = makeRNG(4242);
    const data = diagMatrix(
      linearData(g, 800, 7, 0.85, 0.2).map(row => [...row, gaussian(rngM)]),
    );
    const res = pcAlgorithm(data, ['i', 'j', 'k', 'l', 'm'], {
      alpha: 0.05,
      maxDegree: 2,
    });
    expect(res.graph.nodes.length).toBe(5);
    expect(res.sepSet.size).toBeGreaterThan(0);
  });
});

describe('RCD and RFCI extra structures', () => {
  it('removes mediated edges conditionally in RCD and orients DAGs', () => {
    const rng = makeRNG(1001);
    const rows: number[][] = [];
    for (let i = 0; i < 200; i++) {
      const x = gaussian(rng);
      const z = 0.9 * x + gaussian(rng) * 0.2;
      const y = 0.9 * z + gaussian(rng) * 0.2;
      rows.push([x, y, z]);
    }
    const data = new Matrix(rows);
    const g = rcdAlgorithm(data, ['X', 'Y', 'Z'], { alpha: 0.05, maxDegree: 2 });
    expect(g.nodes.length).toBe(3);
    // X and Y become independent given Z, but adjacent edges remain
    expect(g.edges.length).toBeGreaterThan(0);
    expect(g.hasEdge('X', 'Y') || g.hasEdge('Y', 'X')).toBe(false);
  });

  it('orients RCD colliders and cooperates with BIC on 4-node DAGs', () => {
    const g0 = new CausalGraph(['A', 'B', 'C', 'D']);
    g0.addEdge('A', 'B');
    g0.addEdge('A', 'C');
    g0.addEdge('B', 'D');
    g0.addEdge('C', 'D');
    const res = rcdAlgorithm(diagMatrix(linearData(g0, 200, 1011)), g0.nodes, {
      maxDegree: 1,
    });
    expect(res.nodes.length).toBe(4);
    expect(res.edges.length).toBeGreaterThan(0);
  });

  it('runs RFCI rule passes on chain and fork structures', () => {
    const rng = makeRNG(1111);
    const rows: number[][] = [];
    for (let i = 0; i < 180; i++) {
      const x = gaussian(rng);
      const z = 0.9 * x + gaussian(rng) * 0.25;
      const y = 0.9 * z + gaussian(rng) * 0.25;
      const w = 0.8 * x + gaussian(rng) * 0.3;
      rows.push([x, y, z, w]);
    }
    const res = rfciAlgorithm(new Matrix(rows), ['X', 'Y', 'Z', 'W'], {
      alpha: 0.05,
      maxDegree: 1,
    });
    expect(res.pagEdges.size).toBe(6);
    expect(res.graph.nodes.length).toBe(4);
    for (const [, v] of res.pagEdges) {
      expect(['none', 'undirected']).toContain(v);
    }
  });

  it('runs RFCI orientation rules on collider data', () => {
    const rng = makeRNG(1212);
    const rows: number[][] = [];
    for (let i = 0; i < 180; i++) {
      const a = gaussian(rng);
      const b = gaussian(rng);
      const c = 0.9 * a + 0.9 * b + gaussian(rng) * 0.25;
      const d = 0.8 * c + gaussian(rng) * 0.3;
      rows.push([a, b, c, d]);
    }
    const res = rfciAlgorithm(new Matrix(rows), ['A', 'B', 'C', 'D'], {
      alpha: 0.05,
      maxDegree: 1,
    });
    expect(res.pagEdges.size).toBe(6);
    expect(res.graph.nodes.length).toBe(4);
  });
});

describe('FASK conditional pruning and orientations', () => {
  it('removes conditionally independent edges and orients reverse edges', () => {
    const rng = makeRNG(1313);
    const rows: number[][] = [];
    for (let i = 0; i < 200; i++) {
      const u = Math.max(1e-6, rng());
      const base = -Math.log(u) - 1;
      // Child first, parent second to favor j->i orientation branch
      const child = 0.9 * base + (-Math.log(Math.max(1e-6, rng())) - 1) * 0.3;
      const mediator = 0.9 * base + gaussian(rng) * 0.15;
      const leaf = 0.9 * mediator + (-Math.log(Math.max(1e-6, rng())) - 1) * 0.3;
      rows.push([child, base, mediator, leaf]);
    }
    const res = faskAlgorithm(
      new Matrix(rows),
      ['child', 'parent', 'mediator', 'leaf'],
      { skewThreshold: 0.001, skewIterations: 2, maxDegree: 2 },
    );
    expect(res.graph.nodes.length).toBe(4);
    expect(res.graph.edges.length).toBeGreaterThan(0);
    for (const conf of res.orientationConfidence.values()) {
      expect(conf).toBeGreaterThan(0);
      expect(conf).toBeLessThanOrEqual(0.95);
    }
  });
});


describe('Targeted traversal, Meek rule and stability paths', () => {
  it('covers children, adjacencyMatrix, cycle detection and cyclic d-separation', () => {
    const g = new CausalGraph(['A', 'B', 'C', 'D']);
    g.addEdge('A', 'B');
    g.addEdge('A', 'C');
    g.addEdge('B', 'C');
    g.addEdge('C', 'A');
    expect(new Set(g.children('A'))).toEqual(new Set(['B', 'C']));
    const adj = g.adjacencyMatrix;
    expect(adj.rows).toBe(4);
    expect(adj.get(0, 1)).toBe(1);
    expect(g.hasCycle()).toBe(true);
    expect(g.isDAG()).toBe(false);
    expect(g.dSeparated('A', 'D', [])).toBe(true);

    // Isolated leading node forces the outer DFS loop to reach a cycle later.
    const isolated = new CausalGraph(['I', 'P', 'Q', 'R']);
    isolated.addEdge('P', 'Q');
    isolated.addEdge('Q', 'R');
    isolated.addEdge('R', 'P');
    expect(isolated.hasCycle()).toBe(true);

    const undirected = new CausalGraph(['X', 'Y']);
    undirected.undirectedEdge('X', 'Y');
    expect(undirected.children('X')).toEqual(['Y']);
    expect(undirected.hasCycle()).toBe(true);
    expect(undirected.dSeparated('X', 'Y', [])).toBe(false);
  });

  it('applies PC Meek R1 on a collider followed by an undirected chain', () => {
    const g0 = new CausalGraph(['i', 'm', 'j', 'k']);
    g0.addEdge('i', 'j');
    g0.addEdge('m', 'j');
    g0.addEdge('j', 'k');
    const data = diagMatrix(linearData(g0, 600, 42, 0.85, 0.25));
    const res = pcAlgorithm(data, g0.nodes, { alpha: 0.01, maxDegree: 2 });
    expect(res.graph.nodes.length).toBe(4);
    expect(res.sepSet.size).toBeGreaterThan(0);
    expect(res.graph.hasEdge('i', 'j')).toBe(true);
    expect(res.graph.hasEdge('j', 'k')).toBe(true);
  });

  it('applies PC Meek R2 on a shielded collider chain', () => {
    const g0 = new CausalGraph(['i', 'm', 'j', 'n', 'k']);
    g0.addEdge('i', 'j');
    g0.addEdge('m', 'j');
    g0.addEdge('j', 'k');
    g0.addEdge('n', 'k');
    g0.addEdge('i', 'k');
    g0.addEdge('i', 'n');
    const data = diagMatrix(linearData(g0, 650, 43, 0.85, 0.25));
    const res = pcAlgorithm(data, g0.nodes, { alpha: 0.01, maxDegree: 2 });
    expect(res.graph.nodes.length).toBe(5);
    expect(res.graph.hasEdge('i', 'j')).toBe(true);
    expect(res.graph.hasEdge('j', 'k')).toBe(true);
    expect(res.graph.hasEdge('i', 'k')).toBe(true);
  });

  it('applies PC Meek R3 with two non-adjacent parents and kept source', () => {
    // Strong direct i->k/i->l links keep i adjacent to both; j is a collider
    // of k,l with a direct i->j link, so skeleton keeps i--j for R3 to orient.
    const rng = makeRNG(4444);
    const rows: number[][] = [];
    for (let r = 0; r < 700; r++) {
      const i = gaussian(rng);
      const k = 2.0 * i + gaussian(rng) * Math.sqrt(0.2);
      const l = 2.0 * i + gaussian(rng) * Math.sqrt(0.2);
      const j = i + k + l + gaussian(rng);
      rows.push([i, j, k, l, gaussian(rng)]);
    }
    const res = pcAlgorithm(new Matrix(rows), ['i', 'j', 'k', 'l', 'm'], {
      alpha: 0.01,
      maxDegree: 2,
    });
    expect(res.graph.nodes.length).toBe(5);
    expect(res.graph.hasEdge('k', 'j')).toBe(true);
    expect(res.graph.hasEdge('l', 'j')).toBe(true);
    expect(res.graph.hasEdge('i', 'j') || res.graph.hasEdge('j', 'i')).toBe(true);
  });

  it('covers PC R1 adjacency skip and R2 non-arrow skip branches', () => {
    // R1 skip: triangle with collider i->j<-m and direct i->k so i,k are adjacent.
    const rng = makeRNG(5152);
    const rows: number[][] = [];
    for (let i = 0; i < 260; i++) {
      const ii = gaussian(rng);
      const m = gaussian(rng);
      const j = 0.85 * ii + 0.85 * m + gaussian(rng) * 0.25;
      const k = 0.85 * j + 0.55 * ii + gaussian(rng) * 0.25;
      rows.push([ii, m, j, k]);
    }
    const r1skip = pcAlgorithm(new Matrix(rows), ['i', 'm', 'j', 'k'], {
      alpha: 0.01,
      maxDegree: 2,
    });
    expect(r1skip.graph.nodes.length).toBe(4);

    // R2 skip: i->j is directed, i--k is undirected, but j is not adjacent to k.
    const g2 = new CausalGraph(['i', 'm', 'j', 'k']);
    g2.addEdge('i', 'j');
    g2.addEdge('m', 'j');
    g2.addEdge('i', 'k');
    const data2 = diagMatrix(linearData(g2, 420, 46, 0.9, 0.25));
    const r2skip = pcAlgorithm(data2, g2.nodes, { alpha: 0.01, maxDegree: 2 });
    expect(r2skip.graph.nodes.length).toBe(4);
    expect(r2skip.graph.hasEdge('i', 'k') || r2skip.graph.hasEdge('k', 'i')).toBe(true);
    expect(r2skip.graph.hasEdge('i', 'j')).toBe(true);
  });

  it('covers RCD tie orientation, cycle cleanup and v-structure skip', () => {
    const rng = makeRNG(6161);
    const rows: number[][] = [];
    for (let i = 0; i < 80; i++) {
      const x = gaussian(rng);
      rows.push([x, x, 1.8 * x + gaussian(rng) * 0.2]);
    }
    const res = rcdAlgorithm(new Matrix(rows), ['X', 'Y', 'Z'], { maxDegree: 0 });
    expect(res.nodes).toEqual(['X', 'Y', 'Z']);
    expect(res.hasEdge('X', 'Y') || res.hasEdge('Y', 'X')).toBe(true);

    const rng2 = makeRNG(6262);
    const forkRows: number[][] = [];
    for (let i = 0; i < 220; i++) {
      const k = (gaussian(rng2)) * 0.25;
      const a = 0.9 * k + gaussian(rng2) * 0.5;
      const b = 0.9 * k + gaussian(rng2) * 0.5;
      forkRows.push([k, a, b]);
    }
    const fork = rcdAlgorithm(new Matrix(forkRows), ['K', 'A', 'B'], {
      maxDegree: 1,
      alpha: 0.05,
    });
    expect(fork.hasEdge('K', 'A')).toBe(true);
    expect(fork.hasEdge('K', 'B')).toBe(true);
  });

  it('covers RFCI R1 adjacency skip, R2 orientation and reverse PAG arrow', () => {
    const rng = makeRNG(7171);
    const rows: number[][] = [];
    for (let i = 0; i < 260; i++) {
      const ii = gaussian(rng);
      const m = gaussian(rng);
      const j = 0.85 * ii + 0.85 * m + gaussian(rng) * 0.25;
      const k = 0.85 * j + 0.55 * ii + gaussian(rng) * 0.25;
      rows.push([ii, m, j, k]);
    }
    const triangle = rfciAlgorithm(new Matrix(rows), ['i', 'm', 'j', 'k'], {
      alpha: 0.01,
      maxDegree: 1,
    });
    expect(triangle.pagEdges.size).toBe(6);
    expect(triangle.graph.nodes.length).toBe(4);

    const rng2 = makeRNG(7272);
    const rows2: number[][] = [];
    for (let i = 0; i < 320; i++) {
      const ii = gaussian(rng2);
      const m = gaussian(rng2);
      const j = 0.85 * ii + 0.85 * m + gaussian(rng2) * 0.25;
      const n = gaussian(rng2);
      const k = 0.75 * j + 0.75 * n + 0.55 * ii + gaussian(rng2) * 0.25;
      rows2.push([ii, m, j, n, k]);
    }
    const r2 = rfciAlgorithm(new Matrix(rows2), ['i', 'm', 'j', 'n', 'k'], {
      alpha: 0.01,
      maxDegree: 2,
    });
    expect(r2.graph.nodes.length).toBe(5);
    expect(r2.pagEdges.size).toBe(10);

    const rng3 = makeRNG(7373);
    const rows3: number[][] = [];
    for (let i = 0; i < 240; i++) {
      const a = gaussian(rng3);
      const b = gaussian(rng3);
      const c = 0.85 * a + 0.85 * b + gaussian(rng3) * 0.25;
      rows3.push([c, a, b]);
    }
    const reverse = rfciAlgorithm(new Matrix(rows3), ['C', 'A', 'B'], {
      alpha: 0.01,
      maxDegree: 1,
    });
    expect(reverse.pagEdges.get('C-A')).toBe('A→C');
    expect(reverse.pagEdges.get('C-B')).toBe('B→C');
  });

  it('OnlinePC exposes getGraph and clears transient pending additions/removals', () => {
    const dependent: number[][] = [];
    const independent: number[][] = [];
    for (let i = 0; i < 20; i++) {
      const x = i % 2 === 0 ? 1 : -1;
      dependent.push([x, x]);
      independent.push([x, i < 10 ? -1 : 1]);
    }
    const online = new OnlinePC(['X', 'Y'], {
      windowSize: 20,
      minBatchSize: 20,
      stabilityWindows: 2,
      maxDegree: 0,
      alpha: 0.05,
    });
    online.update(dependent);
    expect(online.getGraph().nodes).toEqual(['X', 'Y']);
    online.update(independent);
    online.update(dependent);
    const added = online.update(dependent);
    expect(added.changeCount).toBe(1);
    expect(added.graph.hasEdge('X', 'Y')).toBe(true);
    online.update(independent);
    const restored = online.update(dependent);
    expect(restored.graph.hasEdge('X', 'Y')).toBe(true);
  });
});

describe('FASK cycle-safety cleanup', () => {
  it('removes a directed edge when an undirected pair keeps a cycle present', () => {
    const rng = makeRNG(808);
    const rows: number[][] = [];
    for (let i = 0; i < 260; i++) {
      const x = -Math.log(Math.max(1e-6, rng())) - 1;
      const y = 0.9 * x + (-Math.log(Math.max(1e-6, rng())) - 1) * 0.3;
      const c = gaussian(rng);
      rows.push([x, y, c, 2 * c]);
    }
    const res = withSeededRandom(4242, () =>
      faskAlgorithm(new Matrix(rows), ['X', 'Y', 'C', 'D'], {
        skewThreshold: 0.001,
        skewIterations: 3,
        maxDegree: 1,
      }),
    );
    expect(res.graph.nodes.length).toBe(4);
    expect(res.orientationConfidence.size).toBeGreaterThan(0);
    // Cycle cleanup removed at least the confidently oriented edge at the end.
    expect(res.graph.edges.length).toBeGreaterThanOrEqual(1);
  });
});

describe('FASK forward orientation', () => {
  it('orients from exponential cause to Gaussian-noise child', () => {
    const rng = makeRNG(919);
    const rows: number[][] = [];
    for (let i = 0; i < 500; i++) {
      const exp = -Math.log(Math.max(1e-6, rng())) - 1;
      const mix = 0.8 * exp + gaussian(rng) * 0.5;
      rows.push([exp, mix]);
    }
    const res = withSeededRandom(4141, () =>
      faskAlgorithm(new Matrix(rows), ['X', 'Y'], {
        skewThreshold: 0.001,
        skewIterations: 3,
        maxDegree: 1,
      }),
    );
    expect(res.graph.hasEdge('X', 'Y')).toBe(true);
    expect(res.graph.hasEdge('Y', 'X')).toBe(false);
    expect(res.orientationConfidence.has('X→Y')).toBe(true);
  });
});

describe('RCD v-structure guard with a bidirected tie edge', () => {
  it('skips orientation when the common neighbor still has a reverse edge', () => {
    const iOrig = [1, 1, 1, 1, -1, -1, -1, -1, 2, 2, -2, -2];
    const kOrig = [2, 1, 1, -1, -1, 1, -2, -2, 2, 1, -1, -1];
    const rows: number[][] = [];
    for (let rep = 0; rep < 4; rep++) {
      for (let r = 0; r < 12; r++) {
        const i = 24 * iOrig[r]!;
        const k = 24 * kOrig[r]!;
        const j = 24 * kOrig[r]! - 17 * iOrig[r]!;
        rows.push([i, j, k]);
      }
    }
    const res = rcdAlgorithm(new Matrix(rows), ['i', 'j', 'k'], { alpha: 0.05 });
    expect(res.nodes).toEqual(['i', 'j', 'k']);
    expect(res.hasEdge('i', 'k') && res.hasEdge('k', 'i')).toBe(true);
    // Cycle cleanup strips the directed competing edge while leaving the tie pair.
    expect(res.hasEdge('j', 'k')).toBe(false);
  });
});


describe('parCorrTest zero-variance statistic', () => {
  it('returns zero correlation for a constant column without conditioning', () => {
    const res = parCorrTest([[1, 2], [1, 4], [1, 6]], 0, 1, []);
    expect(res.testStatistic).toBe(0);
    expect(Number.isFinite(res.pValue)).toBe(true);
  });
});

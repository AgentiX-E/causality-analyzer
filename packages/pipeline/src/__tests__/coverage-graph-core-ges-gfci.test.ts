import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { gesAlgorithm, bicLocal } from '../graph/ges.js';
import { gfciAlgorithm } from '../graph/gfci.js';
import { CausalGraph } from '../graph/causal-graph.js';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function randomMatrix(n: number, d: number, seed: number): Matrix {
  const rng = mulberry32(seed);
  const rows: number[][] = [];
  for (let r = 0; r < n; r++) {
    const row: number[] = [];
    for (let c = 0; c < d; c++) row.push(gaussian(rng));
    rows.push(row);
  }
  return new Matrix(rows);
}

/** Linear Gaussian SEM for a DAG given by [sourceIdx, targetIdx, weight]. */
function semData(
  n: number,
  d: number,
  edges: Array<[number, number, number]>,
  noiseStd: number,
  seed: number,
): Matrix {
  const parents = new Map<number, Array<[number, number]>>();
  for (const [s, t, w] of edges) {
    if (!parents.has(t)) parents.set(t, []);
    parents.get(t)!.push([s, w]);
  }
  const topo: number[] = [];
  const placed = new Set<number>();
  while (topo.length < d) {
    let progressed = false;
    for (let j = 0; j < d; j++) {
      if (placed.has(j)) continue;
      if ((parents.get(j) ?? []).every(([s]) => placed.has(s))) {
        topo.push(j);
        placed.add(j);
        progressed = true;
      }
    }
    if (!progressed) break;
  }
  const rng = mulberry32(seed);
  const rows: number[][] = [];
  for (let r = 0; r < n; r++) {
    const row = new Array<number>(d).fill(0);
    for (const j of topo) {
      let v = noiseStd * gaussian(rng);
      for (const [s, w] of parents.get(j) ?? []) v += w * row[s]!;
      row[j] = v;
    }
    rows.push(row);
  }
  return new Matrix(rows);
}


/** Random linear Gaussian SEM with deterministic DAG and weights. */
function randomSem(
  n: number,
  d: number,
  edgeProb: number,
  seed: number,
): { data: Matrix; names: string[]; edges: Array<[number, number, number]> } {
  const rng = mulberry32(seed);
  const edges: Array<[number, number, number]> = [];
  for (let i = 0; i < d; i++) {
    for (let j = i + 1; j < d; j++) {
      if (rng() < edgeProb) {
        edges.push([i, j, (rng() < 0.5 ? -1 : 1) * (0.5 + rng() * 0.6)]);
      }
    }
  }
  const data = semData(n, d, edges, 1.0, seed ^ 0x9e3779b9);
  const names = Array.from({ length: d }, (_, i) => `V${i}`);
  return { data, names, edges };
}

describe('gesAlgorithm — branches and scaling paths', () => {
  it('returns empty graph with domain knowledge applied for N=0', () => {
    const data = new Matrix(0, 3);
    const g = gesAlgorithm(data, ['A', 'B', 'C'], {}, { forbids: [['A', 'B']] });
    expect(g.nodeCount).toBe(3);
    expect(g.edges.length).toBe(0);
    const plain = gesAlgorithm(data, ['A', 'B', 'C']);
    expect(plain.edges.length).toBe(0);
  });

  it('bicLocal handles singular parent covariance without NaN', () => {
    const cov = [
      [1.0, 1.0],
      [1.0, 1.0],
    ];
    const cache = new Map<string, number>();
    const score = bicLocal(1, [0, 0], cov, 100, cache, 1);
    expect(Number.isFinite(score)).toBe(true);
  });

  it('bicLocal caches scores and handles zero and multiple parents', () => {
    const cov = [
      [1.0, 0.4, 0.2],
      [0.4, 1.0, 0.5],
      [0.2, 0.5, 1.0],
    ];
    const cache = new Map<string, number>();
    const s0 = bicLocal(0, [], cov, 100, cache, 1);
    expect(Number.isFinite(s0)).toBe(true);
    expect(cache.size).toBe(1);
    const s0b = bicLocal(0, [], cov, 100, cache, 1);
    expect(s0b).toBe(s0);
    expect(cache.size).toBe(1);
    const s1 = bicLocal(2, [0, 1], cov, 100, cache, 1);
    expect(Number.isFinite(s1)).toBe(true);
    expect(cache.size).toBe(2);
    // Parent order is normalized in the cache key
    const s1b = bicLocal(2, [1, 0], cov, 100, cache, 1);
    expect(s1b).toBe(s1);
    expect(cache.size).toBe(2);
  });

  it('recovers a strong chain and removes spurious edges in backward phase', () => {
    // X→Y→Z with strong coefficients; GES forward adds, backward prunes.
    const data = semData(400, 3, [[0, 1, 1.5], [1, 2, 1.5]], 0.2, 77);
    const g = gesAlgorithm(data, ['X', 'Y', 'Z']);
    expect(g.nodeCount).toBe(3);
    expect(g.hasEdge('X', 'Y') || g.hasEdge('Y', 'X')).toBe(true);
    expect(g.hasEdge('Y', 'Z') || g.hasEdge('Z', 'Y')).toBe(true);
    expect(g.isDAG()).toBe(true);
  });

  it('applies domain knowledge on non-empty data and prunes forbidden edge', () => {
    const data = semData(300, 3, [[0, 1, 1.5], [1, 2, 1.5]], 0.2, 78);
    const g = gesAlgorithm(data, ['X', 'Y', 'Z'], {}, {
      forbids: [['X', 'Y']],
      requires: [['Y', 'Z']],
    });
    expect(g.hasEdge('X', 'Y')).toBe(false);
    expect(g.hasEdge('Y', 'Z')).toBe(true);
  });

  it('uses adaptive maxDegree for small/medium d and various N/d ratios', () => {
    // d=5, N=50  -> ratio 10 (<30)  -> maxDegree 3
    const g1 = gesAlgorithm(randomMatrix(50, 5, 1), ['A', 'B', 'C', 'D', 'E']);
    expect(g1.nodeCount).toBe(5);
    // d=5, N=250 -> ratio 50 (<100) -> maxDegree 4
    const g2 = gesAlgorithm(randomMatrix(250, 5, 2), ['A', 'B', 'C', 'D', 'E']);
    expect(g2.nodeCount).toBe(5);
    // d=5, N=600 -> ratio 120 -> maxDegree 5
    const g3 = gesAlgorithm(randomMatrix(600, 5, 3), ['A', 'B', 'C', 'D', 'E']);
    expect(g3.nodeCount).toBe(5);
  });

  it('handles d=21 (d>20 and d<=40) with adaptive defaults', () => {
    const names = Array.from({ length: 21 }, (_, i) => `V${i}`);
    const data = randomMatrix(80, 21, 5);
    const g = gesAlgorithm(data, names);
    expect(g.nodeCount).toBe(21);
    expect(() => g.isDAG()).not.toThrow();
  });

  it('handles d=41 (backwardPasses=5 branch)', () => {
    const names = Array.from({ length: 41 }, (_, i) => `V${i}`);
    const data = randomMatrix(70, 41, 6);
    const g = gesAlgorithm(data, names);
    expect(g.nodeCount).toBe(41);
    expect(() => g.isDAG()).not.toThrow();
  });

  it('respects explicit penaltyDiscount and maxDegree=-1 fallback', () => {
    const data = semData(200, 3, [[0, 1, 1.2]], 0.4, 9);
    const g = gesAlgorithm(data, ['A', 'B', 'C'], { penaltyDiscount: 2.0, maxDegree: -1 });
    expect(g.nodeCount).toBe(3);
  });

  it('enforces an explicit maxDegree bound on dense multi-parent data', () => {
    const data = semData(
      600,
      4,
      [
        [0, 2, 1.2],
        [1, 2, 1.2],
        [2, 3, 1.1],
      ],
      0.25,
      39,
    );
    const g = gesAlgorithm(data, ['A', 'B', 'C', 'D'], { maxDegree: 1 });
    expect(g.isDAG()).toBe(true);
    for (const node of g.nodes) {
      expect(g.parents(node).length).toBeLessThanOrEqual(1);
    }
  });

  it('covers medium-d graphs (d=13) with active deletion candidates', () => {
    const { data, names } = randomSem(320, 13, 0.28, 17);
    const g = gesAlgorithm(data, names);
    expect(g.nodeCount).toBe(13);
    expect(g.isDAG()).toBe(true);
    expect(g.edges.length).toBeGreaterThan(0);
  });

  it('handles dense multi-parent SEMs with backward pruning and turning', () => {
    for (const seed of [1, 2, 3, 4, 5, 6]) {
      const { data, names } = randomSem(350, 9, 0.35, seed);
      const g = gesAlgorithm(data, names);
      expect(g.nodeCount).toBe(9);
      expect(g.isDAG()).toBe(true);
      expect(g.edges.length).toBeGreaterThan(0);
      for (const e of g.edges) {
        expect(e.source).not.toBe(e.target);
        expect(names).toContain(e.source);
        expect(names).toContain(e.target);
      }
    }
  });
});

describe('gfciAlgorithm — directed inputs and domain knowledge', () => {
  it('applies domain knowledge on non-empty data', () => {
    const data = semData(300, 3, [[0, 1, 1.2], [1, 2, 1.2]], 0.3, 21);
    const res = gfciAlgorithm(data, ['A', 'B', 'C'], { alpha: 0.05, usePDS: true }, {
      forbids: [['A', 'B']],
    });
    expect(res.graph.nodeCount).toBe(3);
    expect(res.graph.hasEdge('A', 'B')).toBe(false);
    expect(res.pagEdges.size).toBe(3);
  });

  it('handles v-structures and both PDS settings', () => {
    const data = semData(500, 4, [[0, 2, 1.4], [1, 2, 1.4], [2, 3, 1.2]], 0.25, 22);
    const withPds = gfciAlgorithm(data, ['A', 'B', 'C', 'D'], { alpha: 0.05, usePDS: true });
    const noPds = gfciAlgorithm(data, ['A', 'B', 'C', 'D'], { alpha: 0.05, usePDS: false });
    expect(withPds.graph.nodeCount).toBe(4);
    expect(noPds.graph.nodeCount).toBe(4);
    // pagEdges has an entry per pair with a valid notation
    expect(withPds.pagEdges.size).toBe(6);
    for (const val of withPds.pagEdges.values()) {
      expect(val === 'none' || val === 'undirected' || val.includes('→')).toBe(true);
    }
  });

  it('uses custom alpha and maxDegree including zero', () => {
    const data = semData(250, 3, [[0, 1, 1.0], [1, 2, 1.0]], 0.4, 23);
    const a = gfciAlgorithm(data, ['X', 'Y', 'Z'], {
      alpha: 0.01, maxDegree: 0, usePDS: false,
    });
    const b = gfciAlgorithm(data, ['X', 'Y', 'Z'], { alpha: 0.2 });
    expect(a.graph.nodeCount).toBe(3);
    expect(b.pagEdges.size).toBe(3);
  });

  it('returns graph unchanged for empty data with domain knowledge', () => {
    const res = gfciAlgorithm(new Matrix(0, 3), ['A', 'B', 'C'], {}, { forbids: [['A', 'C']] });
    expect(res.graph.nodeCount).toBe(3);
    expect(res.pagEdges.size).toBe(0);
  });

  it('works with strongly correlated / complete-like data', () => {
    const data = randomMatrix(120, 6, 31);
    // Slightly perturb columns to be correlated
    for (let r = 0; r < data.rows; r++) {
      data.set(r, 1, data.get(r, 0) * 0.8 + 0.1 * data.get(r, 1));
      data.set(r, 2, data.get(r, 1) * 0.6 + 0.1 * data.get(r, 2));
    }
    const res = gfciAlgorithm(data, ['A', 'B', 'C', 'D', 'E', 'F'], {
      alpha: 0.1, maxDegree: 2, usePDS: true,
    });
    expect(res.graph.nodeCount).toBe(6);
    expect(res.pagEdges.size).toBe(15);
  });

  it('returned graph is a valid CausalGraph with expected node names', () => {
    const data = semData(200, 4, [[0, 1, 1.2], [2, 3, 1.2]], 0.3, 33);
    const res = gfciAlgorithm(data, ['W', 'X', 'Y', 'Z']);
    expect(res.graph).toBeInstanceOf(CausalGraph);
    expect(res.graph.nodes).toEqual(['W', 'X', 'Y', 'Z']);
  });

  it('FAS prunes FGES skeleton edges when alpha is zero', () => {
    const rng = mulberry32(7);
    const n = 250;
    const d = 5;
    const data = new Matrix(n, d);
    for (let r = 0; r < n; r++) {
      const a = gaussian(rng);
      const b = gaussian(rng);
      const c = 0.5 * a + 0.45 * b + 0.7 * gaussian(rng);
      const e = 0.5 * c + 0.7 * gaussian(rng);
      const f = 0.4 * b + 0.7 * gaussian(rng);
      data.set(r, 0, a);
      data.set(r, 1, b);
      data.set(r, 2, c);
      data.set(r, 3, e);
      data.set(r, 4, f);
    }
    const names = ['A', 'B', 'C', 'D', 'E'];
    const ges = gesAlgorithm(data, names);
    const res = gfciAlgorithm(data, names, { alpha: 0, usePDS: false });
    const kept = [...res.pagEdges.values()].filter(v => v !== 'none').length;
    expect(kept).toBeLessThan(ges.edges.length);
    for (const v of res.pagEdges.values()) {
      expect(v === 'none' || v === 'undirected' || v.includes('→')).toBe(true);
    }
  });

  it('PDS refinement prunes at least as many edges as it leaves untouched', () => {
    let sawPdsRemoval = false;
    for (const d of [5, 6, 7, 8]) {
      for (const p of [0.3, 0.5]) {
        for (const seed of [1, 2, 3]) {
          const { data, names } = randomSem(250, d, p, seed);
          const withPds = gfciAlgorithm(data, names, { alpha: 0.05, usePDS: true });
          const noPds = gfciAlgorithm(data, names, { alpha: 0.05, usePDS: false });
          const keptWith = [...withPds.pagEdges.values()].filter(v => v !== 'none').length;
          const keptWithout = [...noPds.pagEdges.values()].filter(v => v !== 'none').length;
          expect(keptWith).toBeLessThanOrEqual(keptWithout);
          if (keptWith < keptWithout) sawPdsRemoval = true;
          expect(withPds.pagEdges.size).toBe((d * (d - 1)) / 2);
        }
      }
    }
    expect(sawPdsRemoval).toBe(true);
  });

  it('uses large-graph default alpha and maxDegree on empty data', () => {
    for (const n of [16, 31]) {
      const names = Array.from({ length: n }, (_, i) => `N${i}`);
      const res = gfciAlgorithm(new Matrix(0, n), names);
      expect(res.graph.nodeCount).toBe(n);
      expect(res.pagEdges.size).toBe(0);
    }
  });
});

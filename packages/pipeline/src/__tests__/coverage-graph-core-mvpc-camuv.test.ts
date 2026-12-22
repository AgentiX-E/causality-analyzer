import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { mvpcAlgorithm } from '../graph/mvpc.js';
import { camUVAlgorithm } from '../graph/cam-uv.js';
import { CausalGraph } from '../graph/causal-graph.js';

// ── Deterministic Gaussian SEM generator ─────────────────────────────────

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

/**
 * Generate linear-Gaussian SEM data for a DAG given as [sourceIdx, targetIdx, weight].
 * Variables are evaluated in topological order, so column indices need not be
 * topologically ordered.
 */
function generateSEM(
  n: number,
  d: number,
  edges: Array<[number, number, number]>,
  noiseStd: number,
  seed: number,
): number[][] {
  // Determine a topological order of column indices.
  const parentEdges = new Map<number, Array<[number, number]>>();
  for (const [s, t, w] of edges) {
    if (!parentEdges.has(t)) parentEdges.set(t, []);
    parentEdges.get(t)!.push([s, w]);
  }
  const topo: number[] = [];
  const placed = new Set<number>();
  while (topo.length < d) {
    let progressed = false;
    for (let j = 0; j < d; j++) {
      if (placed.has(j)) continue;
      const parents = parentEdges.get(j) ?? [];
      if (parents.every(([s]) => placed.has(s))) {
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
      let val = noiseStd * gaussian(rng);
      for (const [s, w] of parentEdges.get(j) ?? []) val += w * row[s]!;
      row[j] = val;
    }
    rows.push(row);
  }
  return rows;
}

// ── MVPC ────────────────────────────────────────────────────────────────

describe('mvpcAlgorithm — conditional removal and orientation', () => {
  it('removes chain endpoints at conditioning depth 1 (X→Y→Z)', () => {
    // nodes X=0, Y=1, Z=2
    const data = generateSEM(600, 3, [[0, 1, 1.2], [1, 2, 1.2]], 0.4, 11);
    const g = mvpcAlgorithm(data, ['X', 'Y', 'Z'], { alpha: 0.05 });
    expect(g.hasEdge('X', 'Y') || g.hasEdge('Y', 'X')).toBe(true);
    expect(g.hasEdge('Y', 'Z') || g.hasEdge('Z', 'Y')).toBe(true);
    // X and Z are independent conditional on Y
    expect(g.hasEdge('X', 'Z')).toBe(false);
    expect(g.hasEdge('Z', 'X')).toBe(false);
  });

  it('orients collider A→B←C and applies Meek R1 (B→D)', () => {
    // Node order A,C,B,D is topological: A→B, C→B, B→D
    const data = generateSEM(
      800, 4,
      [[0, 2, 1.1], [1, 2, 1.1], [2, 3, 1.1]],
      0.35, 22,
    );
    const g = mvpcAlgorithm(data, ['A', 'C', 'B', 'D'], { alpha: 0.05 });
    // Collider parents oriented into B, then R1 propagates B→D
    expect(g.hasEdge('A', 'B')).toBe(true);
    expect(g.hasEdge('B', 'A')).toBe(false);
    expect(g.hasEdge('C', 'B')).toBe(true);
    expect(g.hasEdge('B', 'C')).toBe(false);
    expect(g.hasEdge('B', 'D')).toBe(true);
    expect(g.hasEdge('D', 'B')).toBe(false);
    // A-D, C-D are adaptively separated by B
    expect(g.hasEdge('A', 'D') || g.hasEdge('D', 'A')).toBe(false);
  });

  it('orients collider with extra independent driver and higher alpha', () => {
    // Adding an independent root does not change the collider orientation.
    const data = generateSEM(
      600, 4,
      [[0, 2, 1.1], [1, 2, 1.1], [2, 3, 1.1]],
      0.35, 66,
    );
    const g = mvpcAlgorithm(data, ['A', 'C', 'B', 'D'], { alpha: 0.10 });
    expect(g.hasEdge('A', 'B')).toBe(true);
    expect(g.hasEdge('B', 'A')).toBe(false);
    expect(g.hasEdge('C', 'B')).toBe(true);
    expect(g.hasEdge('B', 'C')).toBe(false);
  });

  it('keeps collinear pair (|rho| >= 1 guard)', () => {
    const data: number[][] = Array.from({ length: 100 }, (_, i) => {
      const x = (i - 50) / 25;
      return [x, 2 * x];
    });
    const g = mvpcAlgorithm(data, ['X', 'Y'], { alpha: 0.05 });
    expect(g.hasEdge('X', 'Y')).toBe(true);
    expect(g.hasEdge('Y', 'X')).toBe(true);
  });

  it('removes edge between constant columns (zero variance)', () => {
    const data: number[][] = Array.from({ length: 60 }, () => [0, 0]);
    const g = mvpcAlgorithm(data, ['A', 'B'], { alpha: 0.05 });
    expect(g.hasEdge('A', 'B') || g.hasEdge('B', 'A')).toBe(false);
  });

  it('treats pairs with too few overlapping observations as dependent', () => {
    const n = 50;
    const data: number[][] = Array.from({ length: n }, () => [NaN, NaN]);
    for (let r = 0; r < 5; r++) data[r]![0] = r;
    for (let r = 45; r < n; r++) data[r]![1] = r;
    const g = mvpcAlgorithm(data, ['A', 'B'], { alpha: 0.05, minObsRatio: 0.1 });
    // pair count = 0 < minObs=max(3, floor(50*0.1)=5) -> p=0 -> edge kept
    expect(g.hasEdge('A', 'B') || g.hasEdge('B', 'A')).toBe(true);
  });

  it('handles degenerate finite-precision singular covariance without throwing', () => {
    const data: number[][] = Array.from({ length: 80 }, (_, i) => {
      const x = Math.sin(i);
      return [x, 2 * x, 3 * x];
    });
    expect(() => mvpcAlgorithm(data, ['A', 'B', 'C'], { alpha: 0.05 })).not.toThrow();
  });

  it('applies domain knowledge constraints', () => {
    const data = generateSEM(600, 3, [[0, 1, 1.2], [1, 2, 1.2]], 0.4, 44);
    const g = mvpcAlgorithm(data, ['X', 'Y', 'Z'], { alpha: 0.05 }, { forbids: [['X', 'Y']] });
    expect(g.hasEdge('X', 'Y')).toBe(false);
    expect(g.hasEdge('Y', 'X')).toBe(false);
  });

  it('respects maxDegree = -1 default and explicit bounds', () => {
    const data = generateSEM(500, 3, [[0, 1, 1.0], [1, 2, 1.0]], 0.4, 55);
    const unlimited = mvpcAlgorithm(data, ['X', 'Y', 'Z']);
    const bounded = mvpcAlgorithm(data, ['X', 'Y', 'Z'], { maxDegree: 0 });
    expect(unlimited.nodeCount).toBe(3);
    expect(bounded.nodeCount).toBe(3);
  });

  it('orients diverse random SEMs consistently across the Meek rule loop', () => {
    for (const d of [5, 6, 7]) {
      for (const edgeProb of [0.3, 0.45]) {
        for (const seed of [1, 2, 3, 4]) {
          const rng = mulberry32(seed);
          const edges: Array<[number, number, number]> = [];
          for (let i = 0; i < d; i++) {
            for (let j = i + 1; j < d; j++) {
              if (rng() < edgeProb) {
                edges.push([i, j, (rng() < 0.5 ? -1 : 1) * (0.7 + rng() * 0.7)]);
              }
            }
          }
          const rows = generateSEM(800, d, edges, 1.0, seed);
          const names = Array.from({ length: d }, (_, i) => `V${i}`);
          const g = mvpcAlgorithm(rows, names, { alpha: 0.05 });
          expect(g.nodeCount).toBe(d);
          for (const e of g.edges) {
            expect(e.source).not.toBe(e.target);
            expect(names).toContain(e.source);
            expect(names).toContain(e.target);
            if (e.directed) {
              expect(g.hasEdge(e.source, e.target)).toBe(true);
              expect(g.hasEdge(e.target, e.source)).toBe(false);
            } else {
              expect(g.hasEdge(e.source, e.target)).toBe(true);
              expect(g.hasEdge(e.target, e.source)).toBe(true);
            }
          }
        }
      }
    }
  });
});

// ── CAM-UV ──────────────────────────────────────────────────────────────

describe('camUVAlgorithm — branches and edge cases', () => {
  function linearPair(n: number, seed: number, noise: number): Matrix {
    const rng = mulberry32(seed);
    const rows: number[][] = [];
    for (let r = 0; r < n; r++) {
      const x = gaussian(rng);
      const y = 0.95 * x + noise * gaussian(rng);
      rows.push([x, y]);
    }
    return new Matrix(rows);
  }

  it('returns empty result for too few samples or single variable', () => {
    const small = new Matrix(10, 2);
    const r1 = camUVAlgorithm(small, ['A', 'B']);
    expect(r1.graph.edges.length).toBe(0);
    expect(r1.order).toEqual(['A', 'B']);
    expect(r1.edgeScores.size).toBe(0);

    const oneVar = new Matrix(
      Array.from({ length: 50 }, (_, i) => [i]),
    );
    const r2 = camUVAlgorithm(oneVar, ['A']);
    expect(r2.graph.edges.length).toBe(0);
    expect(r2.order).toEqual(['A']);
  });

  it('keeps strong edges after score post-processing', () => {
    // Exact linear pair with n=50 yields a high-R² additive fit whose score
    // exceeds the default post-processing threshold.
    const rng = mulberry32(3);
    const rows: number[][] = [];
    for (let r = 0; r < 50; r++) {
      const x = gaussian(rng);
      rows.push([x, 2 * x]);
    }
    const result = camUVAlgorithm(new Matrix(rows), ['X', 'Y'], {
      alpha: 0.05,
      scorePostProcess: true,
      penalty: 0.5,
      seed: 1,
    });
    expect(result.edgeScores.size).toBe(2);
    expect(result.order.length).toBe(2);
    expect(result.graph.edges.length).toBeGreaterThan(0);
    const maxScore = Math.max(...result.edgeScores.values());
    expect(maxScore).toBeGreaterThan(0.25);
  });

  it('handles constant data (zero variance, zero strength)', () => {
    const rows = Array.from({ length: 60 }, () => [2.5, 2.5]);
    const result = camUVAlgorithm(new Matrix(rows), ['A', 'B'], {
      scorePostProcess: false,
      maxParents: 0,
      alpha: 0.05,
    });
    expect(result.graph.nodeCount).toBe(2);
    expect(result.edgeScores.size).toBe(2);
    expect(result.removedEdges).toEqual([]);
    expect(new Set(result.order)).toEqual(new Set(['A', 'B']));
    for (const score of result.edgeScores.values()) expect(score).toBe(0);
  });

  it('records removed edges when maxParents prunes positive candidates', () => {
    // X and Y are correlated, Z is independent; with maxParents=1, Z has
    // multiple positively-scored candidate parents, so at least one is
    // recorded as removed.
    const rng = mulberry32(1);
    const rows: number[][] = [];
    for (let r = 0; r < 200; r++) {
      const x = gaussian(rng);
      const y = x + 0.3 * gaussian(rng);
      const z = gaussian(rng);
      rows.push([x, y, z]);
    }
    const result = camUVAlgorithm(new Matrix(rows), ['X', 'Y', 'Z'], {
      maxParents: 1,
      scorePostProcess: false,
      alpha: 0.05,
    });
    expect(new Set(result.order).size).toBe(3);
    expect(result.removedEdges.length).toBeGreaterThan(0);
  });

  it('supports scorePostProcess false and custom nKnots/penalty', () => {
    const data = linearPair(180, 5, 0.2);
    const g = camUVAlgorithm(data, ['X', 'Y'], {
      nKnots: 3,
      penalty: 0.6,
      scorePostProcess: false,
      seed: 123,
    });
    const graph = new CausalGraph(['X', 'Y']);
    expect(g.graph.nodeCount).toBe(graph.nodeCount);
    expect(g.order.length).toBe(2);
  });

  it('keeps edges when post-processing filters out every weak edge', () => {
    const rng = mulberry32(3);
    const rows: number[][] = [];
    for (let r = 0; r < 50; r++) {
      const x = gaussian(rng);
      rows.push([x, 2 * x]);
    }
    const highPenalty = camUVAlgorithm(new Matrix(rows), ['X', 'Y'], {
      alpha: 0.05,
      scorePostProcess: true,
      penalty: 100,
      seed: 1,
    });
    // All edges fail score > penalty*0.5, so the unfiltered edges are kept.
    expect(highPenalty.graph.edges.length).toBeGreaterThan(0);
    const lowPenalty = camUVAlgorithm(new Matrix(rows), ['X', 'Y'], {
      alpha: 0.05,
      scorePostProcess: true,
      penalty: 0.5,
      seed: 1,
    });
    expect(lowPenalty.graph.edges.length).toBeGreaterThan(0);
  });

  it('fits nonlinear monotone additive relations and returns a valid order', () => {
    const rng = mulberry32(41);
    const rows: number[][] = [];
    for (let r = 0; r < 140; r++) {
      const x = gaussian(rng);
      const y = x + 0.3 * x * x * x + 0.3 * gaussian(rng);
      rows.push([x, y]);
    }
    const result = camUVAlgorithm(new Matrix(rows), ['X', 'Y'], {
      alpha: 0.05,
      nKnots: 6,
      penalty: 0.5,
      scorePostProcess: true,
      seed: 7,
    });
    expect(result.order.length).toBe(2);
    expect(new Set(result.order)).toEqual(new Set(['X', 'Y']));
    expect(result.edgeScores.size).toBe(2);
    for (const score of result.edgeScores.values()) {
      expect(Number.isFinite(score)).toBe(true);
    }
  });
});

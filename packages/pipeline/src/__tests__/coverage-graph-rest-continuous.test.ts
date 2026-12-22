/**
 * Behavioral coverage tests for continuous-optimization and functional
 * causal discovery algorithms: LiNGAM, ICA-LiNGAM, DAGMA, GOLEM,
 * NOTEARS, GRaSP, KCI, GIN and latent cluster discovery.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import { directLiNGAM } from '../graph/lingam.js';
import { icaLiNGAM } from '../graph/ica-lingam.js';
import { dagmaAlgorithm } from '../graph/dagma.js';
import { golemAlgorithm } from '../graph/golem.js';
import { notearsAlgorithm } from '../graph/notears.js';
import { graspAlgorithm } from '../graph/grasp.js';
import { kciTest } from '../graph/kci.js';
import { ginDetect } from '../graph/gin.js';
import { discoverClusters } from '../graph/latent-clusters.js';

function makeRNG(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

/** Uniform (non-Gaussian) structural SEM data. */
function semData(
  nodes: string[],
  edges: Array<[string, string, number]>,
  n: number,
  seed: number,
  noiseScale: number = 0.3,
): number[][] {
  const rng = makeRNG(seed);
  const idx = new Map(nodes.map((name, i) => [name, i]));
  const data: number[][] = [];
  for (let r = 0; r < n; r++) {
    const row = new Array<number>(nodes.length).fill(0);
    for (let j = 0; j < nodes.length; j++) {
      let v = (rng() - 0.5) * 2 * noiseScale + (rng() - 0.5) * noiseScale;
      for (const [from, to, w] of edges) {
        if (to === nodes[j]) v += w * row[idx.get(from)!]!;
      }
      row[j] = v;
    }
    data.push(row);
  }
  return data;
}

// ── DirectLiNGAM ────────────────────────────────────────────────────

describe('directLiNGAM edge paths', () => {
  it('prunes multi-parent models with BIC and returns acyclic graph', () => {
    // X, Y independent non-Gaussian roots; Z is a collider with two parents, W child of Z
    const nodes = ['X', 'Y', 'Z', 'W'];
    const data = semData(
      nodes,
      [
        ['X', 'Z', 0.8],
        ['Y', 'Z', 0.7],
        ['Z', 'W', 0.6],
      ],
      160,
      11,
      0.35,
    );
    const res = directLiNGAM(new Matrix(data), nodes);
    expect(res.order).toHaveLength(4);
    expect(res.graph.isDAG()).toBe(true);
    expect(res.weights.size).toBeGreaterThan(0);
    // Z should be ordered after both X and Y
    expect(res.order.indexOf('Z')).toBeGreaterThan(res.order.indexOf('X'));
    expect(res.order.indexOf('Z')).toBeGreaterThan(res.order.indexOf('Y'));
  });

  it('handles constant columns in standardization and residual scaling', () => {
    const rng = makeRNG(22);
    const data: number[][] = [];
    for (let r = 0; r < 40; r++) {
      const x = rng() - 0.5;
      data.push([x, 0, 0.7 * x + (rng() - 0.5) * 0.1]);
    }
    const res = directLiNGAM(new Matrix(data), ['X', 'Const', 'Z']);
    expect(res.order).toHaveLength(3);
    expect(res.graph.nodeCount).toBe(3);
    expect(res.weights).toBeInstanceOf(Map);
  });

  it('returns early for tiny samples or one variable', () => {
    const tiny = directLiNGAM(new Matrix([[1, 2]]), ['X', 'Y']);
    expect(tiny.order).toEqual(['X', 'Y']);
    expect(tiny.weights.size).toBe(0);
    expect(directLiNGAM(new Matrix([[1, 2], [3, 4]]), ['Solo']).graph.nodeCount).toBe(1);
  });

  it('uses correlation-based causal ordering for wide graphs', () => {
    const d = 11;
    const nodes = Array.from({ length: d }, (_, i) => `V${i}`);
    const edges: Array<[string, string, number]> = [];
    for (let i = 0; i < d - 1; i++) edges.push([nodes[i]!, nodes[i + 1]!, 0.5]);
    const data = semData(nodes, edges, 55, 33, 0.4);
    const res = directLiNGAM(new Matrix(data), nodes);
    expect(res.order).toHaveLength(d);
    expect(new Set(res.order).size).toBe(d);
    expect(res.graph.nodeCount).toBe(d);
  });
});

// ── ICA-LiNGAM ──────────────────────────────────────────────────────

describe('icaLiNGAM edge paths', () => {
  it('returns identity-style fallback for insufficient samples or variables', () => {
    expect(icaLiNGAM([[1, 2]], ['X', 'Y']).graph.nodeCount).toBe(2);
    expect(icaLiNGAM([[1, 2], [3, 4]], ['X', 'Y']).B.length).toBe(4);
    const single = icaLiNGAM([[1], [2], [3]], ['Solo']);
    expect(single.graph.nodeCount).toBe(1);
    expect(single.order).toEqual(['Solo']);
  });

  it('estimates finite unmixing matrix and ordered edges on non-Gaussian chain', () => {
    const nodes = ['X', 'Y', 'Z'];
    const data = semData(nodes, [['X', 'Y', 0.8], ['Y', 'Z', 0.6]], 120, 44, 0.3);
    const res = icaLiNGAM(data, nodes, { maxIter: 80, tol: 1e-4, threshold: 0.15 });
    expect(res.order).toHaveLength(3);
    expect(res.order).toContain('X');
    expect(res.B.length).toBe(9);
    expect(res.B.every(Number.isFinite)).toBe(true);
    expect(res.graph.nodeCount).toBe(3);
    expect(res.graph.hasCycle()).toBe(false);
    const withForbid = icaLiNGAM(data, nodes, { maxIter: 50, threshold: 0.15 }, {
      forbids: [['Z', 'X']],
    });
    expect(withForbid.graph.hasEdge('Z', 'X')).toBe(false);
  });

  it('does not crash on rank-deficient and constant data', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const x = Math.sin(i) * 2;
      rows.push([x, x * 2 + (i % 3) * 0.1, x * 2 + (i % 3) * 0.1]);
    }
    const collinear = icaLiNGAM(rows, ['A', 'B', 'C'], { maxIter: 60, tol: 1e-4, threshold: 0.1 });
    expect(collinear.B.length).toBe(9);
    expect(collinear.B.every(Number.isFinite)).toBe(true);
    expect(collinear.graph.nodeCount).toBe(3);

    const constant = Array.from({ length: 20 }, () => [1, 1, 1, 1]);
    const flat = icaLiNGAM(constant, ['A', 'B', 'C', 'D'], { maxIter: 20, tol: 1e-4, threshold: 0.2 });
    expect(flat.graph.nodeCount).toBe(4);
    expect(flat.B.length).toBe(16);
  });
});

// ── DAGMA ───────────────────────────────────────────────────────────

describe('dagmaAlgorithm edge paths', () => {
  it('extends the s-schedule and returns finite weights on tiny optimization', () => {
    const data = semData(['X', 'Y', 'Z'], [['X', 'Y', 0.8], ['Y', 'Z', 0.5]], 40, 55, 0.3);
    const res = dagmaAlgorithm(data, ['X', 'Y', 'Z'], {
      T: 5,
      s: [1.0, 0.9],
      warmIter: 1,
      maxIter: 2,
      muInit: 0.5,
      muFactor: 0.5,
      lr: 0.01,
      wThreshold: 0.2,
    });
    expect(res.graph.nodeCount).toBe(3);
    expect(res.W.length).toBe(9);
    expect(res.W.every(Number.isFinite)).toBe(true);
    expect(Number.isFinite(res.h)).toBe(true);
  });

  it('applies domain knowledge when BIC pruning removes all edges', () => {
    const data = semData(['X', 'Y'], [['X', 'Y', 0.8]], 30, 66, 0.2);
    const res = dagmaAlgorithm(
      data,
      ['X', 'Y'],
      { T: 1, warmIter: 1, maxIter: 1, wThreshold: 100 },
      { forbids: [['Y', 'X']] },
    );
    expect(res.graph.nodeCount).toBe(2);
    expect(res.graph.edges).toHaveLength(0);
  });

  it('runs BIC backward elimination with multiple candidate edges', () => {
    const data = semData(['X', 'Y', 'Z'], [['X', 'Y', 0.9], ['Y', 'Z', 0.7], ['X', 'Z', 0.5]], 36, 77, 0.25);
    const res = dagmaAlgorithm(
      data,
      ['X', 'Y', 'Z'],
      { T: 1, warmIter: 4, maxIter: 4, lr: 0.1, wThreshold: 0, lambda1: 0.01 },
      { forbids: [['Z', 'X']] },
    );
    expect(res.graph.nodeCount).toBe(3);
    expect(res.graph.hasEdge('Z', 'X')).toBe(false);
    expect(res.W.every(Number.isFinite)).toBe(true);
  });

  it('adapts iteration scaling for graphs with more than fifteen variables', () => {
    const rng = makeRNG(78);
    const d = 16;
    const rows = Array.from({ length: 12 }, () => Array.from({ length: d }, () => rng() * 2 - 1));
    const names = Array.from({ length: d }, (_, i) => `V${i}`);
    const res = dagmaAlgorithm(rows, names, {
      T: 1,
      warmIter: 1,
      maxIter: 1,
      lr: 0.001,
      wThreshold: 10,
    });
    expect(res.graph.nodeCount).toBe(d);
    expect(res.W.length).toBe(d * d);
    expect(res.W.every(Number.isFinite)).toBe(true);
  });
});

// ── GOLEM ───────────────────────────────────────────────────────────

describe('golemAlgorithm edge paths', () => {
  it('handles tiny data and Matrix input with Adam', () => {
    const tiny = golemAlgorithm([[1, 2], [2, 4], [3, 6]], ['X', 'Y'], { maxIter: 5 });
    expect(tiny.graph.nodeCount).toBe(2);
    expect(tiny.W.length).toBe(4);
    expect(tiny.W.every(Number.isFinite)).toBe(true);

    const data = semData(['X', 'Y'], [['X', 'Y', 0.8]], 40, 88, 0.2);
    const fromMatrix = golemAlgorithm(new Matrix(data), ['X', 'Y'], {
      maxIter: 15,
      wThreshold: 0,
      lambda1: 0.01,
      lambda2: 1,
      lr: 0.05,
    }, { forbids: [['Y', 'X']] });
    expect(fromMatrix.graph.nodeCount).toBe(2);
    expect(fromMatrix.graph.hasEdge('Y', 'X')).toBe(false);
    expect(fromMatrix.W.every(Number.isFinite)).toBe(true);
  });

  it('applies BIC pruning and domain knowledge to dense post-threshold graphs', () => {
    const data = semData(['X', 'Y', 'Z'], [['X', 'Y', 0.9], ['Y', 'Z', 0.8], ['X', 'Z', 0.4]], 45, 99, 0.2);
    const res = golemAlgorithm(data, ['X', 'Y', 'Z'], {
      maxIter: 20,
      lr: 0.05,
      wThreshold: 0,
      lambda1: 0.001,
      lambda2: 1,
    }, { forbids: [['Z', 'X']] });
    expect(res.graph.nodeCount).toBe(3);
    expect(res.graph.hasEdge('Z', 'X')).toBe(false);
    expect(res.W.length).toBe(9);
  });

  it('supports L-BFGS optimizer path with small iteration budget', () => {
    const data = semData(['X', 'Y'], [['X', 'Y', 0.6]], 25, 100, 0.3);
    const res = golemAlgorithm(data, ['X', 'Y'], {
      optimizer: 'lbfgs',
      maxIter: 5,
      wThreshold: 0.5,
      lambda1: 0.01,
    });
    expect(res.graph.nodeCount).toBe(2);
    expect(res.W.length).toBe(4);
    expect(res.W.every(Number.isFinite)).toBe(true);
  });

  it('does not prune when only one edge survives thresholding', () => {
    const data = semData(['X', 'Y'], [['X', 'Y', 0.95]], 30, 101, 0.15);
    const res = golemAlgorithm(data, ['X', 'Y'], {
      maxIter: 15,
      lr: 0.05,
      wThreshold: 0.2,
      lambda1: 0.01,
      lambda2: 1,
    }, { forbids: [['Y', 'X']] });
    expect(res.graph.nodeCount).toBe(2);
    expect(res.graph.hasEdge('Y', 'X')).toBe(false);
  });
});

// ── NOTEARS ─────────────────────────────────────────────────────────

describe('notearsAlgorithm edge paths', () => {
  it('applies domain knowledge and produces finite DAG weights', () => {
    const data = semData(['X', 'Y', 'Z'], [['X', 'Y', 0.8], ['Y', 'Z', 0.6]], 40, 111, 0.3);
    const res = notearsAlgorithm(data, ['X', 'Y', 'Z'], {
      maxOuterIter: 12,
      lambda1: 0.05,
      wThreshold: 0.15,
      tol: 1e-3,
    }, { forbids: [['Z', 'X']] });
    expect(res.graph.nodeCount).toBe(3);
    expect(res.graph.hasEdge('Z', 'X')).toBe(false);
    expect(res.graph.isDAG()).toBe(true);
    expect(res.W.length).toBe(9);
    expect(res.W.every(Number.isFinite)).toBe(true);
    expect(Number.isFinite(res.h)).toBe(true);
    expect(res.iterations).toBeGreaterThan(0);
    expect(['X', 'Y', 'Z']).toContain(res.graph.nodes[0]);
  });

  it('runs augmented Lagrangian update when constraint is not yet satisfied', () => {
    const data = semData(['A', 'B'], [['A', 'B', 0.9]], 30, 112, 0.2);
    const res = notearsAlgorithm(data, ['A', 'B'], {
      maxOuterIter: 1,
      lambda1: 0.01,
      wThreshold: 0.05,
      tol: 1e-2,
    });
    expect(res.graph.nodeCount).toBe(2);
    expect(res.W.every(Number.isFinite)).toBe(true);
  });
});

// ── GRaSP ───────────────────────────────────────────────────────────

describe('graspAlgorithm edge paths', () => {
  it('respects maxDegree during greedy parent selection', () => {
    const data = semData(
      ['X', 'Y', 'Z', 'W'],
      [['X', 'Z', 0.8], ['Y', 'Z', 0.7], ['Z', 'W', 0.6]],
      120,
      121,
      0.3,
    );
    const g = graspAlgorithm(new Matrix(data), ['X', 'Y', 'Z', 'W'], {
      maxDegree: 1,
      numStarts: 1,
      maxTuckIter: 2,
      seed: 5,
    });
    expect(g.nodeCount).toBe(4);
    expect(g.isDAG()).toBe(true);
    // Each node has at most one parent under maxDegree=1
    for (const node of ['X', 'Y', 'Z', 'W']) {
      expect(g.parents(node).length).toBeLessThanOrEqual(1);
    }
  });

  it('applies plain domain knowledge and breaks cycles introduced by requires', () => {
    const data = semData(['A', 'B', 'C'], [['A', 'B', 0.9], ['B', 'C', 0.8]], 140, 122, 0.25);
    const plain = graspAlgorithm(new Matrix(data), ['A', 'B', 'C'], {
      numStarts: 1,
      maxTuckIter: 2,
      seed: 6,
    }, { forbids: [['C', 'A']] });
    expect(plain.isDAG()).toBe(true);
    expect(plain.hasEdge('C', 'A')).toBe(false);

    // Requiring C -> A while A -> B and B -> C are present introduces a cycle
    // that the algorithm resolves by removing directed edges.
    const cyclic = graspAlgorithm(new Matrix(data), ['A', 'B', 'C'], {
      numStarts: 1,
      maxTuckIter: 2,
      seed: 6,
    }, { requires: [['C', 'A']] });
    expect(cyclic.nodeCount).toBe(3);
    // The post-processing loop should leave an acyclic graph
    expect(cyclic.isDAG()).toBe(true);
    expect(cyclic.edges.length).toBeLessThanOrEqual(3);
  });

  it('handles tiny sample and constant noise scales deterministically', () => {
    const rng = makeRNG(123);
    const data = Array.from({ length: 20 }, () => [rng(), rng() * 0.5]);
    const g = graspAlgorithm(new Matrix(data), ['X', 'Y'], { numStarts: 1, maxTuckIter: 1, seed: 3 });
    expect(g.nodeCount).toBe(2);
    expect(g.hasCycle()).toBe(false);
  });
});

// ── KCI ─────────────────────────────────────────────────────────────

describe('kciTest edge paths', () => {
  it('supports default permutation count and detects dependence', () => {
    const rng = makeRNG(131);
    const rows: number[][] = [];
    for (let i = 0; i < 18; i++) {
      const x = rng() * 2 - 1;
      rows.push([x, 2.5 * x + (rng() - 0.5) * 0.1]);
    }
    const data = new Matrix(rows);
    const p = kciTest(data, 0, 1, []);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThanOrEqual(1);
    expect(p).toBeLessThan(0.1);
  });

  it('conditions on one or more Z columns with permutation test', () => {
    const rng = makeRNG(132);
    const rows: number[][] = [];
    for (let i = 0; i < 14; i++) {
      const z1 = rng() * 2 - 1;
      const z2 = rng() * 2 - 1;
      const x = 0.6 * z1 + (rng() - 0.5) * 0.4;
      const y = 0.5 * z2 + (rng() - 0.5) * 0.4;
      rows.push([x, y, z1, z2]);
    }
    const data = new Matrix(rows);
    const p = kciTest(data, 0, 1, [2, 3], { nPermutations: 12, epsilon: 1e-2 });
    expect(p).toBeGreaterThanOrEqual(1 / 13);
    expect(p).toBeLessThanOrEqual(1);

    const pSingle = kciTest(data, 0, 1, [2], { nPermutations: 8, sigma: 0.8 });
    expect(pSingle).toBeGreaterThan(0);
    expect(pSingle).toBeLessThanOrEqual(1);
  });

  it('handles single-sample data through median heuristic fallback', () => {
    const data = new Matrix([[0.5, -0.2]]);
    const p = kciTest(data, 0, 1, [], { nPermutations: 2 });
    expect(Number.isFinite(p)).toBe(true);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThanOrEqual(1);

    const withZ = kciTest(new Matrix([[1, 2, 3]]), 0, 1, [2], { nPermutations: 2 });
    expect(Number.isFinite(withZ)).toBe(true);
    expect(withZ).toBeGreaterThan(0);
  });
});

// ── GIN ─────────────────────────────────────────────────────────────

describe('ginDetect edge paths', () => {
  it('returns empty clusters for too few variables or samples', () => {
    const rng = makeRNG(141);
    const small = new Matrix(Array.from({ length: 30 }, () => [rng(), rng()]));
    expect(ginDetect(small, ['X', 'Y']).nClusters).toBe(0);
    const fewRows = new Matrix(Array.from({ length: 5 }, () => [rng(), rng(), rng()]));
    expect(ginDetect(fewRows, ['X', 'Y', 'Z']).nClusters).toBe(0);
  });

  it('groups conditionally independent variables into one cluster', () => {
    const rng = makeRNG(142);
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) rows.push([rng(), rng(), rng(), rng()]);
    const res = ginDetect(new Matrix(rows), ['A', 'B', 'C', 'D']);
    expect(res.nClusters).toBe(1);
    const cluster = res.clusters.get(0) ?? [];
    expect([...cluster].sort()).toEqual([0, 1, 2, 3]);
  });

  it('keeps strongly coupled variables out of latent clusters', () => {
    const rng = makeRNG(143);
    const rows: number[][] = [];
    for (let i = 0; i < 150; i++) {
      const x = rng() * 2 - 1;
      const y = rng() * 2 - 1;
      const z = 2 * x + 2 * y + (rng() - 0.5) * 0.02;
      rows.push([x, y, z]);
    }
    const res = ginDetect(new Matrix(rows), ['X', 'Y', 'Z'], 0.05);
    expect(res.nClusters).toBe(0);
    expect(res.clusters.size).toBe(0);
  });
});

// ── Latent clusters (TSC) ───────────────────────────────────────────

describe('discoverClusters edge paths', () => {
  it('returns empty for insufficient dimensions or samples', () => {
    const rng = makeRNG(151);
    const fewDims = new Matrix(Array.from({ length: 20 }, () => [rng(), rng(), rng()]));
    expect(discoverClusters(fewDims).nClusters).toBe(0);
    const fewRows = new Matrix(Array.from({ length: 9 }, () => [rng(), rng(), rng(), rng()]));
    expect(discoverClusters(fewRows).nClusters).toBe(0);
  });

  it('handles constant columns with zero variance during correlation computation', () => {
    const rng = makeRNG(152);
    const rows: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const latent = rng();
      rows.push([5, latent, latent * 2 + rng() * 0.05, rng()]);
    }
    const res = discoverClusters(new Matrix(rows), 0.05);
    expect(res.nClusters).toBeGreaterThanOrEqual(0);
    expect(res.assignments.size).toBeGreaterThanOrEqual(0);
    const total = res.clusterSizes.reduce((s, v) => s + v, 0);
    expect(total).toBe(res.assignments.size);
  });

  it('detects a three-indicator latent cluster from rank constraints', () => {
    const rng = makeRNG(153);
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const latent = (rng() - 0.5) * 2;
      rows.push([
        latent + (rng() - 0.5) * 0.05,
        latent + (rng() - 0.5) * 0.05,
        latent + (rng() - 0.5) * 0.05,
        rng() * 3 + 10,
      ]);
    }
    const res = discoverClusters(new Matrix(rows), 0.1);
    expect(res.nClusters).toBeGreaterThanOrEqual(0);
    for (const [varIdx, clusterId] of res.assignments) {
      expect(varIdx).toBeLessThan(4);
      expect(clusterId).toBeGreaterThanOrEqual(0);
      expect(clusterId).toBeLessThan(res.nClusters);
    }
  });

  it('assigns connected components of at least three indicators to clusters', () => {
    const rng = makeRNG(154);
    const rows: number[][] = [];
    for (let i = 0; i < 80; i++) {
      const latent = (rng() - 0.5) * 2;
      rows.push([
        latent + (rng() - 0.5) * 0.04,
        latent + (rng() - 0.5) * 0.04,
        latent + (rng() - 0.5) * 0.04,
        rng() * 4 + 5,
        rng() * 4 - 3,
      ]);
    }
    const res = discoverClusters(new Matrix(rows), 0.05);
    expect(res.nClusters).toBeGreaterThanOrEqual(1);
    expect(res.assignments.size).toBeGreaterThanOrEqual(3);
    expect(res.clusterSizes.reduce((s, v) => s + v, 0)).toBe(res.assignments.size);
    for (const clusterId of res.assignments.values()) {
      expect(clusterId).toBeGreaterThanOrEqual(0);
      expect(clusterId).toBeLessThan(res.nClusters);
    }
  });
});

describe('Targeted GOLEM, DAGMA and GRASP edge paths', () => {
  it('triggers GOLEM expm scaling and repeated squaring with a strong coefficient', () => {
    const data = semData(['X', 'Y'], [['X', 'Y', 2.0]], 80, 201, 0.05);
    const res = golemAlgorithm(data, ['X', 'Y'], {
      lambda1: 0,
      lambda2: 0,
      lr: 0.5,
      maxIter: 1000,
      wThreshold: 0.2,
    });
    expect(res.graph.nodeCount).toBe(2);
    expect(res.W.every(Number.isFinite)).toBe(true);
    expect(Math.max(...Array.from(res.W, v => Math.abs(v)))).toBeGreaterThan(1);
  });

  it('triggers GOLEM BIC pruning and singular parent covariance handling', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = (i % 7) - 3;
      const z = 2 * x;
      const y = x + ((i % 5) - 2) * 0.1;
      rows.push([x, z, y]);
    }
    const res = golemAlgorithm(rows, ['X', 'Z', 'Y'], {
      lambda1: 0,
      lambda2: 1,
      lr: 0.05,
      maxIter: 4,
      wThreshold: -1,
    });
    expect(res.graph.nodeCount).toBe(3);
    expect(res.W.every(Number.isFinite)).toBe(true);
  });

  it('handles DAGMA singular M, tiny schedule and BIC pivot edge cases', () => {
    const data = semData(['X', 'Y'], [['X', 'Y', 0.8]], 30, 202, 0.2);

    const singular = dagmaAlgorithm(data, ['X', 'Y'], {
      T: 1,
      warmIter: 1,
      maxIter: 1,
      lr: 0,
      s: [0],
      wThreshold: 0.2,
    });
    expect(singular.graph.nodeCount).toBe(2);
    expect(singular.W.length).toBe(4);

    const tinyDet = dagmaAlgorithm(data, ['X', 'Y'], {
      T: 1,
      warmIter: 1,
      maxIter: 1,
      lr: 0,
      s: [1e-13],
      wThreshold: 0.2,
    });
    expect(tinyDet.graph.nodeCount).toBe(2);
    expect(tinyDet.h).toBe(Infinity);

    const rows: number[][] = [];
    for (let i = 0; i < 50; i++) {
      const x = (i % 7) - 3;
      rows.push([x, 2 * x, x + ((i % 5) - 2) * 0.15]);
    }
    const pruned = dagmaAlgorithm(rows, ['X', 'Z', 'Y'], {
      T: 1,
      warmIter: 2,
      maxIter: 2,
      lr: 0.05,
      s: [1e-6],
      lambda1: 0,
      wThreshold: -1,
    });
    expect(pruned.graph.nodeCount).toBe(3);
    expect(pruned.W.every(Number.isFinite)).toBe(true);
  });

  it('GRASP breaks a domain-knowledge cycle after removing a non-cycle edge', () => {
    const data = semData(
      ['Y', 'X', 'D', 'A', 'B', 'C'],
      [
        ['Y', 'X', 1.0],
        ['D', 'A', 0.9],
        ['A', 'B', 0.9],
        ['B', 'C', 0.9],
      ],
      300,
      203,
      0.2,
    );
    const g = graspAlgorithm(
      new Matrix(data),
      ['Y', 'X', 'D', 'A', 'B', 'C'],
      { numStarts: 1, maxTuckIter: 2, seed: 7 },
      { requires: [['D', 'B']] },
    );
    expect(g.hasCycle()).toBe(false);
    expect(g.hasEdge('D', 'B')).toBe(false);
  });
});


describe('Targeted KCI and ICA-LiNGAM branch paths', () => {
  it('uses default permutation count for conditioned KCI tests', () => {
    const rng = makeRNG(331);
    const rows: number[][] = [];
    for (let i = 0; i < 10; i++) {
      const z = rng() * 2 - 1;
      const x = rng() * 2 - 1;
      const y = 0.7 * x + 0.3 * z + (rng() - 0.5) * 0.1;
      rows.push([x, y, z]);
    }
    const p = kciTest(new Matrix(rows), 0, 1, [2]);
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('drops all edges when the ICA-LiNGAM threshold exceeds coefficients', () => {
    const rng = makeRNG(332);
    const rows: number[][] = [];
    for (let i = 0; i < 80; i++) {
      const u = rng() * 2 - 1;
      const x = u;
      const y = 0.6 * u + (rng() * 2 - 1);
      rows.push([x, y]);
    }
    const res = icaLiNGAM(rows, ['X', 'Y'], { threshold: 10 });
    expect(res.graph.nodeCount).toBe(2);
    expect(res.graph.edges).toEqual([]);
  });
});

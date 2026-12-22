/**
 * Behavioral coverage tests for time-series and sequential causal discovery:
 * ts-data-generators, tsicd, var-lingam, pcmci, timino, tsfci.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import {
  generateVARTimeSeries,
  generateNonlinearVARTimeSeries,
  generateSCMTimeSeries,
  simpleTestTimeSeries,
  chainTimeSeries,
  fullyConnectedVAR1,
} from '../graph/ts-data-generators.js';
import { tsIcdAlgorithm } from '../graph/tsicd.js';
import { varLingam } from '../graph/var-lingam.js';
import { pcmciAlgorithm } from '../graph/pcmci.js';
import { timinoAlgorithm } from '../graph/timino.js';
import { tsFciAlgorithm } from '../graph/tsfci.js';

function makeRNG(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

// ── TS data generators ──────────────────────────────────────────────

describe('ts-data-generators edge paths', () => {
  it('uses time-based seed and nonlinear contemporaneous terms', () => {
    const config = {
      T: 40,
      d: 3,
      maxLag: 1,
      coeffMatrices: [[[0.5, 0.4, 0], [0, 0.2, 0], [0, 0, 0.1]]] as number[][][],
      contemporaneousCoeffs: [[0, 0.3, 0], [0, 0, 0.2], [0, 0, 0]] as number[][],
      noiseStd: [0.2, 0.3, 0.4],
      nonlinearity: 'tanh' as const,
      nonlinearityStrength: 0.7,
      seed: null,
    };
    const result = generateNonlinearVARTimeSeries(['A', 'B', 'C'], config);
    expect(result.data).toHaveLength(40);
    expect(result.data[0]).toHaveLength(3);
    expect(result.truthGraph.isCPDAG).toBe(false);
    // lag 0 contemporaneous edges A->B and B->C are recorded
    expect(result.truthGraph.edges.some(e => e.lag === 0 && e.source === 'A' && e.target === 'B')).toBe(true);
    expect(result.truthGraph.edges.some(e => e.lag === 0 && e.source === 'B' && e.target === 'C')).toBe(true);
    expect(result.truthGraph.edges.some(e => e.lag === 1 && e.source === 'A' && e.target === 'B')).toBe(true);
    // nonlinear contributions should produce finite values
    expect(result.data.flat().every(Number.isFinite)).toBe(true);
  });

  it('handles every nonlinearity transform and unknown fallback', () => {
    for (const nonlinearity of ['tanh', 'sin', 'quadratic', 'cubic'] as const) {
      const res = generateNonlinearVARTimeSeries(['X', 'Y'], {
        T: 25,
        d: 2,
        maxLag: 1,
        coeffMatrices: [[[0.4, 0.5], [0.3, 0.2]]],
        contemporaneousCoeffs: [[0, 0.5], [0, 0]],
        noiseStd: 0.1,
        seed: 7,
        nonlinearity,
        nonlinearityStrength: 0.6,
      });
      expect(res.data).toHaveLength(25);
      expect(res.data.flat().every(Number.isFinite)).toBe(true);
    }
    const unknown = generateNonlinearVARTimeSeries(['X', 'Y'], {
      T: 20,
      d: 2,
      maxLag: 1,
      coeffMatrices: [[[0.5, 0], [0, 0.3]]],
      noiseStd: 0.1,
      seed: 9,
      nonlinearity: 'mystery' as unknown as 'tanh',
      nonlinearityStrength: 1,
    });
    expect(unknown.data).toHaveLength(20);
    expect(unknown.truthGraph.edges.length).toBe(2);
  });

  it('linear VAR generator supports scalar noise, null seed and contemporaneous terms', () => {
    const withTerms = generateVARTimeSeries(['X', 'Y', 'Z'], {
      T: 30,
      d: 3,
      maxLag: 1,
      coeffMatrices: [[[0.6, 0, 0], [0.5, 0, 0], [0, 0, 0]]],
      contemporaneousCoeffs: [[0, 0.4, 0], [0, 0, 0.3], [0, 0, 0]],
      noiseStd: 0.25,
      seed: null,
    });
    expect(withTerms.truthGraph.edges.filter(e => e.lag === 0)).toHaveLength(2);
    expect(withTerms.truthGraph.edges.filter(e => e.lag === 1)).toHaveLength(2);
    expect(withTerms.data.flat().every(Number.isFinite)).toBe(true);
  });

  it('SCM generator evaluates lagged and current mechanisms plus noise', () => {
    const mechanisms = [
      {
        target: 'X',
        parents: [['X', 1]] as Array<[string, number]>,
        fn: (past: ReadonlyMap<string, Readonly<Record<number, number>>>) => 0.7 * (past.get('X')?.[1] ?? 0),
      },
      {
        target: 'Y',
        parents: [['X', 0], ['Y', 1]] as Array<[string, number]>,
        fn: (
          past: ReadonlyMap<string, Readonly<Record<number, number>>>,
          current: ReadonlyMap<string, number>,
        ) => 0.5 * (current.get('X') ?? 0) + 0.3 * (past.get('Y')?.[1] ?? 0),
      },
    ];
    const result = generateSCMTimeSeries(['X', 'Y'], {
      T: 40,
      maxLag: 2,
      noiseStd: [0.1, 0.2],
      mechanisms,
      seed: 13,
    });
    expect(result.data).toHaveLength(40);
    expect(result.truthGraph.edges).toHaveLength(3);
    expect(result.truthGraph.edges.some(e => e.source === 'X' && e.target === 'Y' && e.lag === 0)).toBe(true);
    expect(result.truthGraph.edges.some(e => e.source === 'Y' && e.target === 'Y' && e.lag === 1)).toBe(true);
    expect(result.data.flat().every(Number.isFinite)).toBe(true);
  });

  it('convenience generators produce deterministic valid series', () => {
    const simple = simpleTestTimeSeries(60);
    expect(simple.data).toHaveLength(60);
    expect(simple.truthGraph.edges.some(e => e.lag === 0)).toBe(true);
    const chain = chainTimeSeries(50, 4);
    expect(chain.data).toHaveLength(50);
    expect(chain.truthGraph.edges).toHaveLength(3);
    const dense = fullyConnectedVAR1(30, 3, 1, 5);
    expect(dense.data).toHaveLength(30);
    expect(dense.truthGraph.edges.length).toBeGreaterThan(0);
    const sparse = fullyConnectedVAR1(20, 3, 0, 5);
    expect(sparse.truthGraph.edges).toHaveLength(0);
  });

  it('falls back to current time when seeds are omitted', () => {
    const v = generateVARTimeSeries(['X', 'Y'], {
      T: 20,
      d: 2,
      maxLag: 1,
      coeffMatrices: [[[0.4, 0.2], [0, 0.3]]],
      contemporaneousCoeffs: [[0, 0.2], [0, 0]],
      noiseStd: [0.1, 0.2],
    });
    expect(v.data).toHaveLength(20);
    const nl = generateNonlinearVARTimeSeries(['X', 'Y'], {
      T: 20,
      d: 2,
      maxLag: 1,
      coeffMatrices: [[[0.4, 0.2], [0, 0.3]]],
      contemporaneousCoeffs: [[0, 0.2], [0, 0]],
      noiseStd: [0.1, 0.2],
      nonlinearity: 'sin',
      nonlinearityStrength: 0.5,
    });
    expect(nl.data).toHaveLength(20);
    const scm = generateSCMTimeSeries(['X', 'Y'], {
      T: 20,
      maxLag: 1,
      noiseStd: 0.2,
      mechanisms: [
        { target: 'X', parents: [['X', 1]] as Array<[string, number]>, fn: () => 0.1 },
        { target: 'Y', parents: [['X', 0]] as Array<[string, number]>, fn: (_p, c) => (c.get('X') ?? 0) * 0.5 },
      ],
    });
    expect(scm.data).toHaveLength(20);
  });
});

// ── TS-ICD ──────────────────────────────────────────────────────────

describe('TS-ICD branches', () => {
  it('returns empty for too few effective samples after lag windowing', () => {
    const T = 12;
    const rows: number[][] = [];
    for (let t = 0; t < T; t++) rows.push([t, t * 2 + 0.1]);
    // T >= 10 passes the first guard, but N = T - maxLag = 10 < 20 returns early
    const res = tsIcdAlgorithm(rows, ['X', 'Y'], { maxLag: 2, maxDegree: 1 });
    expect(res.edges).toEqual([]);
    expect(res.contemporaneous.nodeCount).toBe(2);
  });

  it('orients collider-like data and applies domain knowledge', () => {
    const rng = makeRNG(4242);
    const rows: number[][] = [];
    for (let t = 0; t < 120; t++) {
      const u = rng() * 2 - 1;
      const v = rng() * 2 - 1;
      const w = 1.5 * u + 1.2 * v + (rng() - 0.5) * 0.1;
      rows.push([u, v, w]);
    }
    const res = tsIcdAlgorithm(rows, ['A', 'B', 'C'], { maxLag: 1, alpha: 0.05, maxDegree: 2 });
    expect(res.contemporaneous.nodeCount).toBe(3);
    expect(res.contemporaneous.hasCycle()).toBe(false);

    const resWithKnowledge = tsIcdAlgorithm(rows, ['A', 'B', 'C'], { maxLag: 1, alpha: 0.05, maxDegree: 2 }, {
      forbids: [['A', 'B']],
    });
    expect(resWithKnowledge.contemporaneous.hasEdge('A', 'B')).toBe(false);
    expect(resWithKnowledge.contemporaneous.hasEdge('B', 'A')).toBe(false);
  });

  it('returns empty for fewer than ten time steps', () => {
    const rows = Array.from({ length: 8 }, (_, i) => [i, i * 0.5]);
    const res = tsIcdAlgorithm(rows, ['X', 'Y'], { maxLag: 2 });
    expect(res.edges).toEqual([]);
    expect(res.contemporaneous.nodeCount).toBe(2);
  });

  it('uses the separating middle node on a chain without orienting a v-structure', () => {
    const rng = makeRNG(6363);
    const rows: number[][] = [];
    for (let t = 0; t < 180; t++) {
      const a = rng() * 2 - 1;
      const b = 0.9 * a + (rng() - 0.5) * 0.2;
      const c = 0.85 * b + (rng() - 0.5) * 0.2;
      rows.push([a, b, c]);
    }
    const res = tsIcdAlgorithm(rows, ['A', 'B', 'C'], { maxLag: 1, alpha: 0.05, maxDegree: 2 });
    expect(res.contemporaneous.nodeCount).toBe(3);
    expect(res.contemporaneous.hasCycle()).toBe(false);
    expect(res.contemporaneous.edges.length).toBeGreaterThanOrEqual(2);
  });

  it('handles perfectly collinear contemporaneous variables conditionally', () => {
    const rng = makeRNG(7474);
    const rows: number[][] = [];
    for (let t = 0; t < 90; t++) {
      const x = rng() * 2 - 1;
      rows.push([x, 0.6 * x + (rng() - 0.5) * 0.1, x]);
    }
    const res = tsIcdAlgorithm(rows, ['X', 'Y', 'Xcopy'], { maxLag: 1, alpha: 0.05, maxDegree: 2 });
    expect(res.contemporaneous.nodeCount).toBe(3);
    expect(res.contemporaneous.edges.every(e => Number.isFinite(e.weight))).toBe(true);
    expect(res.edges.every(e => Number.isFinite(e.weight))).toBe(true);
  });

  it('uses BIC direction for contemporaneous pairs with unequal variances', () => {
    const rng = makeRNG(5252);
    const rows: number[][] = [];
    for (let t = 0; t < 70; t++) {
      const x = rng() * 2 - 1;
      const ySmall = 0.5 * x + (rng() - 0.5) * 0.05;
      const zBig = 1.0 * x + (rng() - 0.5) * 4;
      rows.push([x, ySmall, zBig]);
    }
    const res = tsIcdAlgorithm(rows, ['X', 'Y', 'Z'], { maxLag: 1, alpha: 0.05, maxDegree: 2 });
    expect(res.edges.length).toBeGreaterThan(0);
    expect(res.contemporaneous.nodeCount).toBe(3);
    // Lagged edges store lag > 0 and absolute partial correlation weights <= 1
    for (const e of res.edges) {
      expect(Number.isFinite(e.weight)).toBe(true);
      expect(e.weight).toBeGreaterThanOrEqual(0);
      expect(e.lag).toBeGreaterThanOrEqual(0);
    }
    const lagged = res.edges.filter(e => e.lag > 0);
    for (const e of lagged) expect(e.weight).toBeLessThanOrEqual(1 + 1e-9);
  });

  it('handles degenerate constant lagged columns', () => {
    const rows: number[][] = [];
    for (let t = 0; t < 45; t++) {
      const x = t % 2 === 0 ? 1 : 0;
      const y = 0.4 * x + (t % 3 === 0 ? 0.1 : -0.1);
      rows.push([x, y, 0]);
    }
    const res = tsIcdAlgorithm(rows, ['X', 'Y', 'Z'], { maxLag: 2, alpha: 0.05, maxDegree: 1 });
    expect(res.contemporaneous.nodeCount).toBe(3);
    expect(res.contemporaneous.hasCycle()).toBe(false);
    expect(res.edges.every(e => Number.isFinite(e.weight))).toBe(true);
  });
});

// ── VAR-LiNGAM ──────────────────────────────────────────────────────

describe('VAR-LiNGAM branches', () => {
  it('applies domain knowledge and pivots on scaled lagged designs', () => {
    const rng = makeRNG(3131);
    const T = 90;
    const data: number[][] = [];
    for (let t = 0; t < T; t++) {
      const x = (rng() - 0.5) * 80;
      const y = (t > 0 ? 0.6 * (data[t - 1]![0]! / 40) * 40 : 0) + (rng() - 0.5) * 10;
      data.push([x, y]);
    }
    const res = varLingam(data, ['X', 'Y'], { maxLag: 1, threshold: 0.05 }, {
      forbids: [['Y', 'X']],
    });
    expect(res.instantaneousGraph.hasEdge('Y', 'X')).toBe(false);
    expect(res.B0).toBeInstanceOf(Float64Array);
    expect(res.B0.length).toBe(4);
    expect(res.laggedMatrices).toHaveLength(1);
    expect(res.order).toHaveLength(2);
    expect(res.laggedMatrices[0]!.every(Number.isFinite)).toBe(true);
  });

  it('skips singular lag design columns without NaN output', () => {
    const data: number[][] = [];
    for (let t = 0; t < 50; t++) {
      data.push([0, Math.sin(t) + (t % 3) * 0.1]);
    }
    const res = varLingam(data, ['Zero', 'Y'], { maxLag: 2, threshold: 0.1 });
    expect(res.instantaneousGraph.nodeCount).toBe(2);
    expect(res.laggedMatrices).toHaveLength(2);
    for (const mat of res.laggedMatrices) {
      expect(mat.every(Number.isFinite)).toBe(true);
    }
    expect(res.B0.every(Number.isFinite)).toBe(true);
  });

  it('returns signed lagged coefficients above threshold', () => {
    const rng = makeRNG(8282);
    const data: number[][] = [];
    for (let t = 0; t < 150; t++) {
      const x = (rng() - 0.5) * 2;
      const y = (t > 0 ? -0.8 * data[t - 1]![0]! : 0) + (rng() - 0.5) * 0.2;
      data.push([x, y]);
    }
    const res = varLingam(data, ['X', 'Y'], { maxLag: 1, threshold: 0.05 });
    // B_1[Y, X] is stored at index j*d + i = 1*2 + 0 = 2
    expect(Math.abs(res.laggedMatrices[0]![2]!)).toBeGreaterThan(0.05);
    expect(res.laggedMatrices[0]![2]).toBeLessThan(0);
  });

  it('handles tiny inputs and single variable early return', () => {
    const tiny = varLingam([[1, 2], [3, 4]], ['X', 'Y'], { maxLag: 1 });
    expect(tiny.laggedMatrices).toEqual([]);
    expect(tiny.B0.length).toBe(4);
    const single = varLingam([[1], [2], [3], [4], [5], [6], [7]], ['X'], { maxLag: 1 });
    expect(single.instantaneousGraph.nodeCount).toBe(1);
  });
});

// ── PCMCI ───────────────────────────────────────────────────────────

describe('PCMCI branches', () => {
  it('returns empty when too few rows for lag order', () => {
    const data = Array.from({ length: 6 }, (_, i) => [i, i * 2]);
    expect(pcmciAlgorithm(data, ['X', 'Y'], { tauMax: 2 }).edges).toEqual([]);
    expect(pcmciAlgorithm([[1, 2], [3, 4]], ['X'], { tauMax: 1 }).edges).toEqual([]);
  });

  it('breaks out of conditional testing when conditioning cap is exceeded', () => {
    const rng = makeRNG(9191);
    const rows: number[][] = [];
    for (let t = 0; t < 220; t++) {
      const x = rng() * 2 - 1;
      const y = rng() * 2 - 1;
      const z = (t > 0 ? 0.9 * rows[t - 1]![0]! + 0.7 * rows[t - 1]![1]! : 0) + (rng() - 0.5) * 0.2;
      const w = (t > 0 ? 0.5 * rows[t - 1]![2]! : 0) + (rng() - 0.5) * 0.3;
      rows.push([x, y, z, w]);
    }
    // maxCondVars = 0 forces the loop to stop as soon as a parent is accepted
    const res = pcmciAlgorithm(rows, ['X', 'Y', 'Z', 'W'], { tauMax: 1, alpha: 0.05, maxCondVars: 0 });
    expect(res.tauMax).toBe(1);
    expect(res.parents.has('Z')).toBe(true);
    for (const e of res.edges) {
      expect(e.strength).toBeGreaterThanOrEqual(0);
      expect(e.strength).toBeLessThanOrEqual(1);
      expect(e.to).toBeTruthy();
    }
  });

  it('filters false positives in the MCI phase on weakly associated series', () => {
    const rng = makeRNG(1234);
    const rows: number[][] = [];
    for (let t = 0; t < 120; t++) {
      const x = rng();
      const y = rng();
      const z = rng();
      rows.push([x, y, z]);
    }
    const res = pcmciAlgorithm(rows, ['X', 'Y', 'Z'], { tauMax: 1, alpha: 0.01 });
    // Every MCI edge must also have been a phase-1 parent candidate
    for (const e of res.edges) {
      const parentList = res.parents.get(e.to) ?? [];
      expect(parentList.some(p => p.from === e.from && p.lag === e.lag)).toBe(true);
    }
    expect(res.edges.length).toBeLessThanOrEqual(3 * 3);
  });

  it('uses the default alpha and tauMax when configuration is omitted', () => {
    const rng = makeRNG(4321);
    const rows: number[][] = [];
    for (let t = 0; t < 80; t++) {
      const x = rng() * 2 - 1;
      rows.push([x, 0.7 * x + (rng() - 0.5) * 0.3, rng()]);
    }
    const res = pcmciAlgorithm(rows, ['X', 'Y', 'Z']);
    expect(res.alpha).toBe(0.05);
    expect(res.tauMax).toBe(Math.min(5, Math.floor(80 / 20)));
    expect(res.parents.size).toBe(3);
    for (const e of res.edges) {
      expect(e.strength).toBeGreaterThanOrEqual(0);
      expect(e.strength).toBeLessThanOrEqual(1);
    }
  });

  it('rejects candidate parents once conditional association disappears', () => {
    const rng = makeRNG(5555);
    const rows: number[][] = [];
    for (let t = 0; t < 160; t++) {
      const x = rng() * 2 - 1;
      const yLag = (t > 0 ? 0.9 * rows[t - 1]![0]! : 0) + (rng() - 0.5) * 0.15;
      const z = (t > 0 ? 0.85 * rows[t - 1]![0]! : 0) + (rng() - 0.5) * 0.15;
      rows.push([x, yLag, z]);
    }
    const res = pcmciAlgorithm(rows, ['X', 'Y', 'Z'], { tauMax: 1, alpha: 0.05, maxCondVars: 5 });
    expect(res.tauMax).toBe(1);
    for (const p of res.parents.values()) {
      expect(Array.isArray(p)).toBe(true);
    }
  });
});

// ── TiMINo ──────────────────────────────────────────────────────────

describe('TiMINo branches', () => {
  it('returns empty for tiny data and detects independent residual pairs', () => {
    expect(timinoAlgorithm([[1, 2], [2, 3]], ['X', 'Y'], 3, 0.05).edges).toEqual([]);
    expect(timinoAlgorithm([[1, 2], [2, 3]], ['Only'], 1, 0.05).edges).toEqual([]);

    const rng = makeRNG(7777);
    const rows: number[][] = [];
    for (let t = 0; t < 40; t++) {
      rows.push([rng() * 2 - 1, 0]);
    }
    const res = timinoAlgorithm(rows, ['X', 'Const'], 2, 0.05);
    // Constant predictor makes the polynomial fit singular and residuals independent
    expect(res.tauMax).toBe(2);
    expect(res.edges.every(e => e.pValue >= 0 && e.pValue <= 1)).toBe(true);
    expect(res.edges.length).toBeGreaterThan(0);
  });

  it('pivots on large positive quadratic design contributions', () => {
    const rng = makeRNG(8080);
    const rows: number[][] = [];
    for (let t = 0; t < 40; t++) rows.push([rng() * 10, rng() * 10]);
    const res = timinoAlgorithm(rows, ['A', 'B'], 1, 0.05);
    expect(res.tauMax).toBe(1);
    expect(res.edges.every(e => e.pValue >= 0 && e.pValue <= 1)).toBe(true);
  });

  it('finds no edge when residual independence test rejects dependence', () => {
    const rng = makeRNG(1111);
    const rows: number[][] = [];
    for (let t = 0; t < 50; t++) {
      const x = rng() * 2 - 1;
      const y = rng() * 2 - 1;
      rows.push([x, y]);
    }
    const res = timinoAlgorithm(rows, ['A', 'B'], 2, 0.01);
    for (const e of res.edges) {
      expect(['A', 'B']).toContain(e.from);
      expect(['A', 'B']).toContain(e.to);
      expect(e.from).not.toBe(e.to);
      expect(e.lag).toBeGreaterThanOrEqual(1);
    }
  });
});

// ── tsFCI ───────────────────────────────────────────────────────────

describe('tsFCI branches', () => {
  it('returns empty structures for too few effective rows or one variable', () => {
    const rows = Array.from({ length: 8 }, (_, i) => [i, i % 2]);
    const res = tsFciAlgorithm(rows, ['X', 'Y'], { maxLag: 2 });
    expect(res.instantaneousGraph.nodeCount).toBe(2);
    expect(res.laggedGraphs.size).toBe(0);
    const single = tsFciAlgorithm(rows, ['X'], { maxLag: 1 });
    expect(single.instantaneousGraph.nodeCount).toBe(1);
    expect(single.laggedGraphs.size).toBe(0);
  });

  it('discovers instantaneous and lagged edges on autocorrelated data', () => {
    const rng = makeRNG(2468);
    const rows: number[][] = [];
    for (let t = 0; t < 60; t++) {
      const x = (rng() - 0.5) * 2;
      const y = (t > 0 ? 0.9 * rows[t - 1]![0]! : 0) + (rng() - 0.5) * 0.1;
      const z = 0.8 * y + (rng() - 0.5) * 0.2;
      rows.push([x, y, z]);
    }
    const res = tsFciAlgorithm(rows, ['X', 'Y', 'Z'], { alpha: 0.05, maxLag: 1 });
    expect(res.instantaneousGraph.nodeCount).toBe(3);
    expect(res.laggedGraphs.has(1)).toBe(true);
    const lagGraph = res.laggedGraphs.get(1)!;
    expect(lagGraph.nodeCount).toBe(3);
    // Cross-time mapped edges must use original node names only
    for (const e of lagGraph.edges) {
      expect(['X', 'Y', 'Z']).toContain(e.source);
      expect(['X', 'Y', 'Z']).toContain(e.target);
    }
    expect(res.pagEdges).toBeInstanceOf(Map);
  });
});


describe('Targeted varLingam default path', () => {
  it('uses default maxLag when varLingam config is omitted', () => {
    const rows: number[][] = [];
    for (let t = 0; t < 60; t++) {
      const x = Math.sin(t * 0.4);
      const y = 0.7 * (t > 0 ? rows[t - 1]![0]! : 0) + Math.cos(t * 0.2) * 0.3;
      rows.push([x, y]);
    }
    const res = varLingam(rows, ['X', 'Y']);
    expect(res.instantaneousGraph.nodeCount).toBe(2);
    expect(res.laggedMatrices.length).toBeGreaterThanOrEqual(1);
    expect(res.B0.every(Number.isFinite)).toBe(true);
  });
});

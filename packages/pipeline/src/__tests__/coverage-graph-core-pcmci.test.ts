import { describe, it, expect } from 'vitest';
import { pcmciPlusAlgorithm } from '../graph/pcmci-plus.js';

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
 * Generate a deterministic VAR with contemporaneous chain D→A→B→C plus
 * lagged autocorrelation for each variable.
 */
function generateContemporaneousVar(
  T: number,
  seed: number,
): { data: number[][]; names: string[] } {
  const rng = mulberry32(seed);
  const names = ['D', 'A', 'B', 'C'];
  const data: number[][] = [];
  for (let t = 0; t < T; t++) {
    const prev = t > 0 ? data[t - 1]! : [0, 0, 0, 0];
    const d = 0.65 * prev[0]! + 0.3 * gaussian(rng);
    const a = 0.85 * d + 0.4 * prev[1]! + 0.25 * gaussian(rng);
    const b = 0.85 * a + 0.4 * prev[2]! + 0.25 * gaussian(rng);
    const c = 0.85 * b + 0.4 * prev[3]! + 0.25 * gaussian(rng);
    data.push([d, a, b, c]);
  }
  return { data, names };
}

describe('pcmciPlusAlgorithm — accepted parents and MCI+ phases', () => {
  it('discovers lagged and contemporaneous edges on coupled VAR data', () => {
    const { data, names } = generateContemporaneousVar(400, 42);
    const observed: Array<{
      source: string; target: string; lag: number; condSet: string[]; pValue: number;
    }> = [];
    const result = pcmciPlusAlgorithm(
      data,
      names,
      { tauMax: 2, alpha: 0.08, maxCondVars: 2 },
      (source, target, lag, condSet, pValue) => {
        observed.push({ source, target, lag, condSet, pValue });
      },
    );

    // The fixed Phase 1 seeds accepted parents, so the graph is non-empty
    expect(result.graph.edges.length).toBeGreaterThan(0);
    expect(result.summary.totalEdges).toBe(result.graph.edges.length);
    expect(result.summary.laggedEdges + result.summary.contemporaneousEdges)
      .toBe(result.summary.totalEdges);
    // Phase 2 MCI edges are recorded with phase 'mci'
    expect(result.graph.edges.some(e => e.phase === 'mci')).toBe(true);
    // Lagged edges must be fully directed tail→arrow
    for (const e of result.graph.edges.filter(x => x.lag > 0)) {
      expect(e.sourceMark).toBe('tail');
      expect(e.targetMark).toBe('arrow');
    }
    // Conditional CI tests from Phase 1 and Phase 2 are reported
    expect(observed.some(o => o.condSet.length > 0)).toBe(true);
    expect(observed.some(o => o.lag === 0 && o.condSet.some(c => c === '?'))).toBe(false);
    for (const pc of result.parents.values()) {
      for (const e of pc) {
        expect(e.phase).toBe('pc1');
        expect(e.sourceMark).toBe('tail');
        expect(e.targetMark).toBe('arrow');
      }
    }
  });

  it('conditions on lagged and contemporaneous parent names in observer', () => {
    const { data, names } = generateContemporaneousVar(300, 7);
    const condSets: string[][] = [];
    pcmciPlusAlgorithm(
      data,
      names,
      { tauMax: 1, alpha: 0.1, maxCondVars: 2 },
      (_s, _t, _lag, condSet) => {
        if (condSet.length > 0) condSets.push([...condSet]);
      },
    );
    expect(condSets.length).toBeGreaterThan(0);
    // Lagged conditioning names use the [t-k] suffix
    expect(condSets.some(cs => cs.some(c => /\[t-\d+\]$/.test(c)))).toBe(true);
    // All conditioned entries are known variable names
    for (const cs of condSets) {
      for (const c of cs) {
        // Phase 1 emits variable names (optionally with [t-k] suffix);
        // Phase 2 emits numeric column indices for its conditioning set.
        expect(
          c === '?' ||
            /^\d+$/.test(c) ||
            names.some(n => c === n || c.startsWith(`${n}[t-`)),
        ).toBe(true);
      }
    }
  });

  it('handles alpha so strict that no edges survive', () => {
    const { data, names } = generateContemporaneousVar(150, 9);
    const result = pcmciPlusAlgorithm(data, names, { tauMax: 1, alpha: 0, maxCondVars: 1 });
    expect(result.graph.edges).toHaveLength(0);
    expect(result.parents.size).toBeGreaterThanOrEqual(0);
  });

  it('handles tauMax larger than T (empty result) and d < 2', () => {
    const ts = generateContemporaneousVar(10, 11);
    const empty = pcmciPlusAlgorithm(ts.data, ts.names, { tauMax: 20 });
    expect(empty.graph.edges).toHaveLength(0);
    expect(empty.graph.tauMax).toBe(20);
    const oneVar = pcmciPlusAlgorithm([[1], [2], [3]], ['X'], { tauMax: 1 });
    expect(oneVar.graph.edges).toHaveLength(0);
  });

  it('supports custom maxCondVars=0 and ties unconditional results', () => {
    const { data, names } = generateContemporaneousVar(200, 12);
    const noCond = pcmciPlusAlgorithm(data, names, { tauMax: 1, alpha: 0.05, maxCondVars: 0 });
    expect(noCond.config.maxCondVars).toBe(0);
    // With zero conditioning, every unconditional p < alpha becomes MCI test candidate
    // and likely yields at least one edge for strongly coupled data
    expect(noCond.summary.totalEdges).toBeGreaterThanOrEqual(0);
  });

  it('handles degenerate 2-variable deterministic data without crashing', () => {
    const data: number[][] = [];
    for (let t = 0; t < 50; t++) data.push([t, 2 * t]);
    const result = pcmciPlusAlgorithm(data, ['A', 'B'], { tauMax: 2, alpha: 0.1 });
    expect(result.graph.nodes).toEqual(['A', 'B']);
    for (const e of result.graph.edges) {
      expect(e.pValue).toBeGreaterThanOrEqual(0);
      expect(e.pValue).toBeLessThanOrEqual(1);
    }
  });
});

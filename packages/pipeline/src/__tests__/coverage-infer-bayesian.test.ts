/**
 * Coverage-focused behavioral tests for Bayesian network inference:
 * factor algebra fallbacks, junction-tree edge cases, approximate inference
 * guards, CPT estimation with anomalies, and Dirichlet parameter learning.
 */
import { describe, it, expect } from 'vitest';
import {
  cptToFactor,
  factorMultiply,
  factorMarginalize,
  factorReduce,
  factorNormalize,
  variableElimination,
  junctionTreeInference,
  loopyBeliefPropagation,
  likelihoodWeighting,
  gibbsSampling,
  estimateCPTs,
  bruteForceOracle,
  DirichletLearner,
  type CPT,
  type Factor,
} from '../infer/bayesian-network.js';

function makeChain(): {
  cpts: Map<string, CPT>;
  names: string[];
  parents: Map<string, string[]>;
  factors: Factor[];
} {
  const names = ['Memory', 'CPU', 'Latency'];
  const parents = new Map<string, string[]>([
    ['Memory', []],
    ['CPU', ['Memory']],
    ['Latency', ['CPU']],
  ]);
  const cpts = new Map<string, CPT>([
    ['Memory', { entries: { '': 0.3 }, domainSize: 2 }],
    ['CPU', { entries: { '0': 0.1, '1': 0.7 }, domainSize: 2 }],
    ['Latency', { entries: { '0': 0.05, '1': 0.8 }, domainSize: 2 }],
  ]);
  const domainSizes = new Map<string, number>([
    ['Memory', 2],
    ['CPU', 2],
    ['Latency', 2],
  ]);
  const factors = names.map(n =>
    cptToFactor(n, parents.get(n) ?? [], cpts.get(n)!, domainSizes),
  );
  return { cpts, names, parents, factors };
}

describe('factor algebra fallback paths', () => {
  it('cptToFactor defaults domain sizes and missing CPT entries', () => {
    const emptySizes = new Map<string, number>();
    const cpt: CPT = { entries: {} }; // no entries, no domainSize
    const f = cptToFactor('B', ['A'], cpt, emptySizes);
    expect(f.variables).toEqual(['A', 'B']);
    expect(f.table.size).toBe(4);
    // Missing entry defaults to 0.5 so child=1 is 0.5, child=0 is 0.5
    expect(f.table.get('0,1')).toBeCloseTo(0.5);
    expect(f.table.get('1,0')).toBeCloseTo(0.5);

    // Parent size known, child size defaults
    const partial = cptToFactor('B', ['A'], cpt, new Map([['A', 2]]));
    expect(partial.table.size).toBe(4);
  });

  it('factorMarginalize/factorReduce return the factor when variable is absent', () => {
    const f = cptToFactor(
      'A',
      [],
      { entries: { '': 0.4 }, domainSize: 2 },
      new Map([['A', 2]]),
    );
    expect(factorMarginalize(f, 'Z')).toBe(f);
    expect(factorReduce(f, 'Z', 1)).toBe(f);
    expect(factorNormalize(f).table.get('1')).toBeCloseTo(0.4);
    const zero: Factor = { variables: ['A'], table: new Map([['0', 0], ['1', 0]]) };
    expect(factorNormalize(zero)).toBe(zero);
  });

  it('factorMultiply skips inconsistent assignments on shared variables', () => {
    const a = cptToFactor(
      'A',
      [],
      { entries: { '': 0.5 }, domainSize: 2 },
      new Map([['A', 2]]),
    );
    const b = cptToFactor(
      'B',
      ['A'],
      { entries: { '0': 0.2, '1': 0.8 }, domainSize: 2 },
      new Map([['A', 2], ['B', 2]]),
    );
    const product = factorMultiply(a, b);
    expect(product.table.size).toBe(4);
    expect(product.table.get('1,1')).toBeCloseTo(0.4);
  });
});

describe('variableElimination degenerate paths', () => {
  it('returns uniform fallback when conflicting evidence eliminates all factors', () => {
    const f = cptToFactor(
      'A',
      [],
      { entries: { '': 0.3 }, domainSize: 2 },
      new Map([['A', 2]]),
    );
    // Evidence value 2 has no matching assignment -> all tables empty
    const result = variableElimination([f], 'A', { A: 2 });
    expect(result.get(0)).toBe(0.5);
    expect(result.get(1)).toBe(0.5);
  });

  it('computes a normal posterior with evidence', () => {
    const { factors } = makeChain();
    const posterior = variableElimination(factors, 'Latency', { Memory: 1 });
    const sum = [...posterior.values()].reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 5);
    expect(posterior.get(1)!).toBeGreaterThan(posterior.get(0)!);
  });

  it('maps posterior to key 0 when query variable is not in factors', () => {
    const f = cptToFactor(
      'A',
      [],
      { entries: { '': 0.3 }, domainSize: 2 },
      new Map([['A', 2]]),
    );
    const posterior = variableElimination([f], 'Z', {});
    expect(posterior.get(0)).toBeCloseTo(1, 10);
  });
});

describe('junctionTreeInference edge paths', () => {
  it('handles a single factor with multiple variables (empty later groups)', () => {
    const f = cptToFactor(
      'B',
      ['A'],
      { entries: { '0': 0.2, '1': 0.9 }, domainSize: 2 },
      new Map([['A', 2], ['B', 2]]),
    );
    const result = junctionTreeInference([f], {});
    expect(result.posteriors.size).toBe(2);
    expect(result.messageCount).toBe(0);
    for (const dist of result.posteriors.values()) {
      const sum = [...dist.values()].reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1, 5);
    }
  });

  it('returns empty posteriors for empty factor list', () => {
    const result = junctionTreeInference([], {});
    expect(result.posteriors.size).toBe(0);
    expect(result.messageCount).toBe(0);
  });

  it('runs on a small chain without evidence', () => {
    const { factors } = makeChain();
    const result = junctionTreeInference(factors, {});
    expect(result.posteriors.get('Memory')).toBeDefined();
    expect(result.posteriors.get('Latency')).toBeDefined();
  });

  it('handles evidence reduction and fallback marginals for evidence vars', () => {
    const { factors } = makeChain();
    const result = junctionTreeInference(factors, { Memory: 1 });
    expect(result.posteriors.get('Memory')).toBeDefined();
    expect(result.posteriors.get('CPU')).toBeDefined();
    // Evidence variable is absent from the calibrated joint -> uniform fallback
    const memDist = result.posteriors.get('Memory')!;
    expect(memDist.get(0)).toBe(0.5);
    expect(memDist.get(1)).toBe(0.5);
  });
});

describe('approximate inference guard paths', () => {
  it('loopyBeliefPropagation handles conflicting evidence and missing messages', () => {
    const factors: Factor[] = [
      {
        variables: ['A', 'B'],
        table: new Map([
          ['0,0', 0.25],
          ['0,1', 0.25],
          ['1,0', 0.25],
          ['1,1', 0.25],
        ]),
      },
    ];
    // Evidence B=2 makes the factor table empty -> skipped, A gets no message
    const res = loopyBeliefPropagation(factors, { B: 2 }, { maxIter: 3 });
    expect(res.posteriors.get('A')?.get(0)).toBe(0.5);
    expect(res.posteriors.get('A')?.get(1)).toBe(0.5);
    expect(res.posteriors.get('B')?.get(2)).toBe(1);
    expect(res.iterations).toBeGreaterThanOrEqual(1);
  });

  it('loopyBeliefPropagation converges with partial evidence and default options', () => {
    const { factors } = makeChain();
    // Omit options entirely -> exercises maxIter/tolerance/damping defaults
    const res = loopyBeliefPropagation(factors, { Memory: 1 });
    expect(res.posteriors.has('CPU')).toBe(true);
    expect(res.posteriors.has('Latency')).toBe(true);
    const lat = res.posteriors.get('Latency')!;
    expect((lat.get(1) ?? 0) + (lat.get(0) ?? 0)).toBeCloseTo(1, 4);
  });

  it('loopyBeliefPropagation supports damping=0 and multiple incoming messages', () => {
    const chain = makeChain();
    const noDamping = loopyBeliefPropagation(chain.factors, { Memory: 1 }, {
      maxIter: 3,
      damping: 0,
    });
    expect(noDamping.posteriors.has('Latency')).toBe(true);

    // Three factors sharing variable A => two incoming messages in variable→factor
    const mk = (vars: string[], keys: string[]): Factor => ({
      variables: vars,
      table: new Map(keys.map(k => [k, 0.5])),
    });
    const factors = [
      mk(['A', 'B'], ['0,0', '0,1', '1,0', '1,1']),
      mk(['A', 'C'], ['0,0', '0,1', '1,0', '1,1']),
      mk(['A', 'D'], ['0,0', '0,1', '1,0', '1,1']),
    ];
    const res = loopyBeliefPropagation(factors, {}, { maxIter: 2 });
    expect(res.posteriors.has('A')).toBe(true);
    expect(res.posteriors.has('D')).toBe(true);
  });

  it('loopyBeliefPropagation handles skipped factors and empty factor tables', () => {
    // factor0 contains evidence E=2 -> table empties and is skipped;
    // variable A is shared with factor1 so the missing message branch runs.
    const f0: Factor = {
      variables: ['A', 'E'],
      table: new Map([
        ['0,0', 0.3],
        ['0,1', 0.2],
        ['1,0', 0.25],
        ['1,1', 0.25],
      ]),
    };
    const f1: Factor = {
      variables: ['A'],
      table: new Map([
        ['0', 0.4],
        ['1', 0.6],
      ]),
    };
    const res = loopyBeliefPropagation([f0, f1], { E: 2 }, { maxIter: 2 });
    expect(res.posteriors.get('E')?.get(2)).toBe(1);
    expect((res.posteriors.get('A')?.get(0) ?? 0) +
      (res.posteriors.get('A')?.get(1) ?? 0)).toBeCloseTo(1, 4);

    // Empty table factor => domain inference falls back to binary 2
    const emptyFactor: Factor = { variables: ['Z'], table: new Map() };
    const resEmpty = loopyBeliefPropagation([emptyFactor], {}, { maxIter: 1 });
    expect(resEmpty.posteriors.get('Z')?.get(0)).toBe(0.5);
    expect(resEmpty.posteriors.get('Z')?.get(1)).toBe(0.5);
  });

  it('likelihoodWeighting handles missing CPT and zero samples', () => {
    const cpts = new Map<string, CPT>([
      ['A', { entries: { '': 0.4 }, domainSize: 2 }],
    ]);
    const parents = new Map<string, string[]>([['A', []]]);
    const res = likelihoodWeighting(
      cpts,
      ['A', 'Ghost'],
      parents,
      'A',
      { A: 1 },
      30,
      11,
    );
    expect(res.posterior.get(1)).toBeCloseTo(1, 5);
    expect(res.effectiveSampleSize).toBeGreaterThan(0);

    const zeroSamples = likelihoodWeighting(
      cpts,
      ['A'],
      parents,
      'A',
      {},
      0,
      3,
    );
    expect(zeroSamples.posterior.size).toBe(0);
    expect(zeroSamples.effectiveSampleSize).toBe(0);
  });

  it('likelihoodWeighting samples non-evidence nodes and handles missing entries', () => {
    // Empty CPT entries + missing parent map => default 0.5 probability paths
    const cpts = new Map<string, CPT>([
      ['A', { entries: {}, domainSize: 2 }],
      ['B', { entries: {}, domainSize: 2 }],
    ]);
    const parents = new Map<string, string[]>();
    const res = likelihoodWeighting(
      cpts,
      ['A', 'B'],
      parents,
      'A',
      { A: 1, B: 0 },
      20,
      5,
    );
    expect(res.posterior.get(1)).toBeCloseTo(1, 5);
    expect(res.effectiveSampleSize).toBeGreaterThan(0);

    // Random forward sampling path (no evidence, no seed)
    const sampleCpts = new Map<string, CPT>([
      ['Memory', { entries: { '': 0.3 }, domainSize: 2 }],
      ['CPU', { entries: { '0': 0.1, '1': 0.8 }, domainSize: 2 }],
    ]);
    const sampleParents = new Map<string, string[]>([
      ['Memory', []],
      ['CPU', ['Memory']],
    ]);
    const sampled = likelihoodWeighting(
      sampleCpts,
      ['Memory', 'CPU'],
      sampleParents,
      'CPU',
      {},
      80,
    );
    const total = [...sampled.posterior.values()].reduce((a, b) => a + b, 0);
    expect(total).toBeCloseTo(1, 5);
    expect(sampled.effectiveSampleSize).toBeGreaterThan(0);

    // Evidence on a non-root node samples its parent first
    const conditioned = likelihoodWeighting(
      sampleCpts,
      ['Memory', 'CPU'],
      sampleParents,
      'Memory',
      { CPU: 1 },
      40,
      13,
    );
    expect(conditioned.posterior.get(0)! + conditioned.posterior.get(1)!)
      .toBeCloseTo(1, 5);
    expect(conditioned.effectiveSampleSize).toBeGreaterThan(0);

    // Non-evidence node with missing parents map entry and missing CPT key
    const lonely = likelihoodWeighting(
      new Map<string, CPT>([['Solo', { entries: {}, domainSize: 2 }]]),
      ['Solo'],
      new Map(),
      'Solo',
      {},
      40,
      17,
    );
    expect(lonely.posterior.size).toBeGreaterThan(0);
    const lonelyTotal = [...lonely.posterior.values()].reduce((a, b) => a + b, 0);
    expect(lonelyTotal).toBeCloseTo(1, 5);
  });

  it('gibbsSampling handles missing node and child CPTs', () => {
    const cpts = new Map<string, CPT>([
      ['A', { entries: { '': 0.5 }, domainSize: 2 }],
    ]);
    const parents = new Map<string, string[]>([
      ['A', []],
      ['B', ['A']],
    ]);
    const res = gibbsSampling(cpts, ['A', 'B', 'C'], parents, 'A', {}, {
      iterations: 30,
      burnIn: 5,
      seed: 7,
    });
    expect(res.posterior.size).toBeGreaterThan(0);
    const total = [...res.posterior.values()].reduce((a, b) => a + b, 0);
    expect(total).toBeCloseTo(1, 6);
    expect(res.acceptanceRate).toBeGreaterThanOrEqual(0);
    expect(res.acceptanceRate).toBeLessThanOrEqual(1);
  });

  it('gibbsSampling covers empty/default iteration behavior and child combinatorics', () => {
    const cpts = new Map<string, CPT>([
      ['A', { entries: {}, domainSize: 2 }],
      ['B', { entries: { '': 0.6 }, domainSize: 2 }],
      ['C', { entries: { '0,0': 0.2 }, domainSize: 2 }],
    ]);
    const parents = new Map<string, string[]>([
      ['A', []],
      ['B', []],
      ['C', ['A', 'B']],
    ]);
    const res = gibbsSampling(cpts, ['A', 'B', 'C'], parents, 'C', {}, {
      iterations: 25,
      burnIn: 2,
      seed: 3,
    });
    const total = [...res.posterior.values()].reduce((a, b) => a + b, 0);
    expect(total).toBeCloseTo(1, 6);

    // Zero iterations => no samples collected, acceptance rate 0
    const zeroIter = gibbsSampling(cpts, ['A'], new Map([['A', []]]), 'A', {}, {
      iterations: 0,
      burnIn: 0,
      seed: 1,
    });
    expect(zeroIter.posterior.size).toBe(0);
    expect(zeroIter.acceptanceRate).toBe(0);

    // Defaults (iterations=10000, burnIn=1000) on a tiny network
    const defaultRun = gibbsSampling(
      new Map<string, CPT>([['A', { entries: { '': 0.5 }, domainSize: 2 }]]),
      ['A'],
      new Map([['A', []]]),
      'A',
      {},
      { seed: 2 },
    );
    expect((defaultRun.posterior.get(0) ?? 0) + (defaultRun.posterior.get(1) ?? 0))
      .toBeCloseTo(1, 6);
  });

  it('gibbsSampling works on full chain with default options shape', () => {
    const { cpts, names, parents } = makeChain();
    const res = gibbsSampling(cpts, names, parents, 'Latency', { Memory: 1 }, {
      iterations: 40,
      burnIn: 5,
      seed: 9,
    });
    const lat = res.posterior;
    expect((lat.get(1) ?? 0) + (lat.get(0) ?? 0)).toBeCloseTo(1, 5);
  });
});

describe('CPT estimation and brute-force oracle fallbacks', () => {
  it('estimateCPTs counts anomalies with outliers and custom options', () => {
    // 20 normal rows plus one extreme outlier so threshold (mean + 2.5*sd)
    // is exceeded for both root and child nodes.
    const data: number[][] = Array.from({ length: 20 }, () => [0, 0]);
    data.push([100, 100]);
    const nodeIndex = new Map([['A', 0], ['B', 1]]);
    const graph = { parents: (n: string) => (n === 'B' ? ['A'] : []) };
    const cpts = estimateCPTs(data, ['A', 'B'], graph, nodeIndex);
    expect(cpts.get('A')?.entries['']).toBeGreaterThan(0.05);
    expect(cpts.get('A')?.entries['']).toBeLessThan(0.5);
    const bEntries = cpts.get('B')!.entries;
    expect(Object.keys(bEntries).sort()).toEqual(['0', '1']);
    // Parent A=1 (anomaly) co-occurs with B=1, so P(B=1|A=1) is higher
    expect(bEntries['1']!).toBeGreaterThan(bEntries['0']!);

    // Custom alpha and fixed threshold path
    const custom = estimateCPTs(data, ['A'], { parents: () => [] }, nodeIndex, {
      alpha: 2,
      threshold: 50,
    });
    expect(custom.get('A')?.entries['']).toBeDefined();
  });

  it('estimateCPTs fills unobserved parent configurations with prior counts', () => {
    // Parent A is always normal (0); only B has an anomaly, so parent config
    // "1" is unobserved and relies on the default count fallback.
    const data: number[][] = Array.from({ length: 19 }, () => [0, 0]);
    data.push([0, 100]);
    const nodeIndex = new Map([['A', 0], ['B', 1]]);
    const graph = { parents: (n: string) => (n === 'B' ? ['A'] : []) };
    const cpts = estimateCPTs(data, ['A', 'B'], graph, nodeIndex);
    const bEntries = cpts.get('B')!.entries;
    // Observed config 0: (1 anomaly + 1) / (20 + 2); unobserved config 1: 0.5 prior
    expect(bEntries['0']).toBeCloseTo(2 / 22, 5);
    expect(bEntries['1']).toBeCloseTo(0.5, 5);
  });

  it('bruteForceOracle skips missing CPTs and applies evidence filtering', () => {
    const cpts = new Map<string, CPT>([
      ['A', { entries: { '': 0.3 }, domainSize: 2 }],
      ['B', { entries: { '0': 0.2, '1': 0.9 }, domainSize: 2 }],
    ]);
    const parents = new Map<string, string[]>([
      ['A', []],
      ['B', ['A']],
    ]);
    // Include a node missing from the CPT map and a parentless node missing
    // from the parents map to exercise skip and default branches.
    cpts.set('C', { entries: {}, domainSize: 2 });
    const post = bruteForceOracle(cpts, ['A', 'B', 'C', 'Ghost'], parents, 'A', {});
    expect(post.size).toBe(2);
    expect((post.get(1) ?? 0) + (post.get(0) ?? 0)).toBeCloseTo(1, 5);

    // Evidence filters inconsistent assignments (and breaks early)
    const withEvidence = bruteForceOracle(cpts, ['A', 'B'], parents, 'B', { A: 1 });
    expect(withEvidence.get(1)).toBeGreaterThan(withEvidence.get(0) ?? 0);
  });
});

describe('DirichletLearner', () => {
  it('starts with uniform defaults and tracks unknown keys', () => {
    const learner = new DirichletLearner();
    expect(learner.getCPT('A', '')).toBe(0.5);
    expect(learner.getCount('A', '')).toBe(0);
    expect(learner.totalObservations).toBe(0);
    const ci = learner.getCredibleInterval('A', '');
    expect(ci).toEqual({ low: 0, estimate: 0.5, high: 1, concentration: 2 });
    expect(learner.getCPTs().size).toBe(0);
  });

  it('updates CPTs, counts, credible intervals, and exports', () => {
    const learner = new DirichletLearner({ alpha: 1 });
    learner.update('A', '', true);
    expect(learner.getCPT('A', '')).toBeCloseTo(2 / 3, 10);
    learner.update('A', '', false);
    expect(learner.getCPT('A', '')).toBeCloseTo(2 / 4, 10);
    expect(learner.getCount('A', '')).toBe(4);
    learner.update('A', '1', true);
    learner.update('A', '1', true);
    learner.update('B', '', false);
    expect(learner.getCount('A', '1')).toBe(4);
    expect(learner.getCPT('A', '1')).toBeCloseTo(3 / 4, 10);
    expect(learner.totalObservations).toBe(5);

    const ci = learner.getCredibleInterval('A', '1');
    expect(ci.estimate).toBeCloseTo(0.75, 10);
    expect(ci.low).toBeLessThanOrEqual(ci.estimate);
    expect(ci.high).toBeGreaterThanOrEqual(ci.estimate);
    expect(ci.concentration).toBe(4);

    const cpts = learner.getCPTs();
    expect(cpts.get('A')?.entries['']).toBeCloseTo(0.5, 10);
    expect(cpts.get('A')?.entries['1']).toBeCloseTo(0.75, 10);
    expect(cpts.get('B')?.entries['']).toBeCloseTo(1 / 3, 10);
  });

  it('supports custom alpha and prior-adjusted counts', () => {
    const learner = new DirichletLearner({ alpha: 3 });
    learner.update('X', '', true);
    expect(learner.getCount('X', '')).toBe(7);
    expect(learner.getCPT('X', '')).toBeCloseTo(4 / 7, 10);
    expect(learner.totalObservations).toBe(1);
    const ci = learner.getCredibleInterval('X', '');
    expect(ci.concentration).toBe(7);
  });
});

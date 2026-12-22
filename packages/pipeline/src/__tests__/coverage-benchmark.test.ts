/**
 * Additional coverage tests for benchmark network constructors and metrics.
 */
import { describe, it, expect } from 'vitest';
import {
  barleyGraph,
  mildewGraph,
  win95ptsGraph,
  pathfinderGraph,
  computeSHD,
  formatBenchmarkTable,
  runBenchmark,
  type BenchmarkResult,
} from '../benchmark.js';
import { CausalGraph } from '../graph/causal-graph.js';

describe('benchmark network constructors', () => {
  it('builds the BARLEY network with stable topology', () => {
    const g = barleyGraph();
    expect(g.nodeCount).toBe(48);
    expect(g.hasNode('B1')).toBe(true);
    expect(g.hasNode('B48')).toBe(true);
    expect(g.edges).toHaveLength(84);
    for (const edge of g.edges) {
      expect(g.hasNode(edge.source)).toBe(true);
      expect(g.hasNode(edge.target)).toBe(true);
      expect(edge.source).not.toBe(edge.target);
    }
    expect(g.parents('B1')).toEqual([]);
    expect(g.children('B1').length).toBeGreaterThan(1);
  });

  it('builds the MILDEW network with stable topology', () => {
    const g = mildewGraph();
    expect(g.nodeCount).toBe(35);
    expect(g.hasNode('M1')).toBe(true);
    expect(g.hasNode('M35')).toBe(true);
    expect(g.edges).toHaveLength(46);
    expect(g.parents('M1')).toEqual([]);
    for (const edge of g.edges) {
      expect(g.hasNode(edge.source)).toBe(true);
      expect(g.hasNode(edge.target)).toBe(true);
    }
  });

  it('builds the WIN95PTS network with stable topology', () => {
    const g = win95ptsGraph();
    expect(g.nodeCount).toBe(76);
    expect(g.hasNode('W1')).toBe(true);
    expect(g.hasNode('W76')).toBe(true);
    expect(g.edges).toHaveLength(112);
    expect(g.parents('W1')).toEqual([]);
    // Skip connections should connect early nodes to the later block.
    expect(g.children('W1').length).toBeGreaterThan(1);
    for (const edge of g.edges) {
      expect(g.hasNode(edge.source)).toBe(true);
      expect(g.hasNode(edge.target)).toBe(true);
    }
  });

  it('builds the PATHFINDER network with stable topology', () => {
    const g = pathfinderGraph();
    expect(g.nodeCount).toBe(109);
    expect(g.hasNode('P1')).toBe(true);
    expect(g.hasNode('P109')).toBe(true);
    expect(g.edges).toHaveLength(195);
    expect(g.parents('P1')).toEqual([]);
    expect(g.children('P1').length).toBeGreaterThan(1);
    for (const edge of g.edges) {
      expect(g.hasNode(edge.source)).toBe(true);
      expect(g.hasNode(edge.target)).toBe(true);
    }
  });
});

describe('computeSHD edge cases', () => {
  function edgeGraph(edges: Array<[string, string]>): CausalGraph {
    const nodes = [...new Set(edges.flat())];
    const g = new CausalGraph(nodes.length > 0 ? nodes : ['X']);
    for (const [s, t] of edges) g.addEdge(s, t);
    return g;
  }

  it('handles an empty truth graph', () => {
    const predicted = edgeGraph([['A', 'B']]);
    const truth = new CausalGraph([]);
    const metrics = computeSHD(predicted, truth);
    expect(metrics).toMatchObject({
      shd: 1,
      nCorrect: 0,
      nMissing: 0,
      nExtra: 1,
      tpr: 1,
      fpr: 1,
    });
    expect(metrics.f1).toBe(0);
  });

  it('handles an empty predicted graph', () => {
    const predicted = new CausalGraph([]);
    const truth = edgeGraph([['A', 'B']]);
    const metrics = computeSHD(predicted, truth);
    expect(metrics).toMatchObject({
      shd: 1,
      nCorrect: 0,
      nMissing: 1,
      nExtra: 0,
      tpr: 0,
      fpr: 0,
    });
    expect(metrics.f1).toBe(0);
  });

  it('handles two empty graphs and identical graphs', () => {
    const empty = new CausalGraph([]);
    expect(computeSHD(empty, empty)).toEqual({
      shd: 0, tpr: 1, fpr: 0, f1: 1, nCorrect: 0, nMissing: 0, nExtra: 0,
    });

    const truth = edgeGraph([['A', 'B'], ['B', 'C']]);
    const predicted = edgeGraph([['A', 'B'], ['B', 'C']]);
    const metrics = computeSHD(predicted, truth);
    expect(metrics).toEqual({
      shd: 0, tpr: 1, fpr: 0, f1: 1, nCorrect: 2, nMissing: 0, nExtra: 0,
    });
  });

  it('handles disjoint graphs', () => {
    const truth = edgeGraph([['A', 'B']]);
    const predicted = edgeGraph([['C', 'D']]);
    const metrics = computeSHD(predicted, truth);
    expect(metrics).toMatchObject({
      shd: 2, nCorrect: 0, nMissing: 1, nExtra: 1, tpr: 0, fpr: 1, f1: 0,
    });
  });

  it('formats benchmark tables with every algorithm row', () => {
    const results: BenchmarkResult[] = [{
      name: 'ASIA',
      nodes: 8,
      trueEdges: 8,
      algorithms: [
        {
          algorithm: 'PC', graph: 'ASIA', shd: 1, tpr: 0.875, fpr: 0.1,
          f1: 0.9, nCorrect: 7, nMissing: 1, nExtra: 0, nEdges: 8, timeMs: 12,
        },
        {
          algorithm: 'GES', graph: 'ASIA', shd: 0, tpr: 1, fpr: 0,
          f1: 1, nCorrect: 8, nMissing: 0, nExtra: 0, nEdges: 8, timeMs: 30,
        },
      ],
    }];
    const table = formatBenchmarkTable(results);
    expect(table).toContain('# Causal Discovery Benchmark Results');
    expect(table).toContain('| ASIA | 8 | 8 | PC | 1 | 0.875 | 0.100 | 0.900 | 8 | 12 |');
    expect(table).toContain('| ASIA | 8 | 8 | GES | 0 | 1.000 | 0.000 | 1.000 | 8 | 30 |');
  });

  it('runBenchmark can skip all algorithms and returns an empty result list', () => {
    const truth = new CausalGraph(['A', 'B']);
    truth.addEdge('A', 'B');
    const result = runBenchmark('tiny', truth, [[0, 0], [1, 1], [2, 2]], ['A', 'B'], [
      'PC', 'GES', 'BOSS', 'NOTEARS', 'LiNGAM', 'FCI', 'GFCI',
    ]);
    expect(result).toEqual({ name: 'tiny', nodes: 2, trueEdges: 1, algorithms: [] });
  });
});

/**
 * Branch-coverage tests for graph-similarity.ts, table invariants,
 * and distributed clock helpers.
 *
 * @packageDocumentation
 */

import { describe, it, expect } from 'vitest';
import { computeFingerprint } from '../graph-similarity.js';
import { ColumnarTable } from '../table/index.js';
import { compareClocks } from '../types/distributed.js';

describe('computeFingerprint structural edge cases', () => {
  it('handles graphs with unreachable cycle components', () => {
    const fp = computeFingerprint({
      nodes: ['A', 'B', 'C', 'D'],
      edges: [
        { source: 'A', target: 'B' },
        { source: 'C', target: 'D' },
        { source: 'D', target: 'C' },
      ],
    });
    expect(fp.length).toBe(13);
    expect(fp.every(Number.isFinite)).toBe(true);
  });

  it('handles pure cycles with no roots', () => {
    const fp = computeFingerprint({
      nodes: ['A', 'B'],
      edges: [
        { source: 'A', target: 'B' },
        { source: 'B', target: 'A' },
      ],
    });
    expect(fp[2]).toBe(0); // no roots
    expect(fp.every(Number.isFinite)).toBe(true);
  });

  it('handles node-only graphs with no adjacency information', () => {
    const fp = computeFingerprint({ nodes: ['A', 'B', 'C'] });
    expect(fp[2]).toBe(1); // every node is a root
    expect(fp[3]).toBe(1); // every node is a leaf
    expect(fp.every(Number.isFinite)).toBe(true);
  });

  it('does not count v-structures when parents are connected', () => {
    const fp = computeFingerprint({
      nodes: ['A', 'B', 'C'],
      edges: [
        { source: 'A', target: 'C' },
        { source: 'B', target: 'C' },
        { source: 'A', target: 'B' },
      ],
    });
    expect(fp[4]).toBe(0);
  });

  it('counts v-structures when parents are unconnected', () => {
    const fp = computeFingerprint({
      nodes: ['A', 'B', 'C'],
      edges: [
        { source: 'A', target: 'C' },
        { source: 'B', target: 'C' },
      ],
    });
    expect(fp[4]).toBeGreaterThan(0);
  });

  it('works with an adjacency matrix provider', () => {
    const nodes = ['A', 'B'];
    const matrix = [[0, 1], [0, 0]];
    const fp = computeFingerprint({
      nodes,
      adjacencyMatrix: { get: (i, j) => matrix[i]![j]! },
    });
    expect(fp.length).toBe(13);
    expect(fp.every(Number.isFinite)).toBe(true);
  });
});

describe('ColumnarTable row serialization invariants', () => {
  it('produces consistent rows and JSON for every column', () => {
    const table = ColumnarTable.fromRows([
      { a: 1, b: 10 },
      { a: 2, b: 20 },
    ]);
    expect(table.toRows()).toEqual([{ a: 1, b: 10 }, { a: 2, b: 20 }]);
    expect(table.toJSON()).toEqual({ a: [1, 2], b: [10, 20] });
  });
});

describe('compareClocks with asymmetric clocks', () => {
  it('compares clocks with disjoint keys as concurrent', () => {
    expect(compareClocks({ a: 1 }, { b: 1 })).toBe('concurrent');
  });

  it('orders comparable clocks as before/after/equal', () => {
    expect(compareClocks({ a: 2 }, { a: 1 })).toBe('after');
    expect(compareClocks({ a: 1 }, { a: 2 })).toBe('before');
    expect(compareClocks({ a: 1 }, { a: 1 })).toBe('equal');
  });
});

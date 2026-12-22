/**
 * Coverage tests for embedded storage stores: edge persistence,
 * defensive paths, default configuration, and health checks.
 *
 * @packageDocumentation
 */

import { describe, it, expect, afterEach } from 'vitest';
import { createRequire } from 'module';
import { mkdtempSync, rmSync } from 'fs';
import { join } from 'path';
import { tmpdir } from 'os';
import { EmbedGraphStore } from '../embed-graph-store.js';
import { EmbedRelationalStore } from '../embed-relational-store.js';

interface RawNode { id: number; key: string; }
interface RawGraph {
  upsertNode(label: string, key: string, props: Record<string, unknown>): number;
  upsertEdge(src: number, tgt: number, label: string): void;
  getNodesByLabels(label: string): RawNode[];
  close(): void;
}
const rawRequire = createRequire(import.meta.url);
const OverGraph = (rawRequire('overgraph') as {
  OverGraph: { open(path: string): RawGraph };
}).OverGraph;

const meta = (id: string) => ({
  id,
  method: 'pc' as const,
  computedAt: 1,
  parameters: {},
  confidence: 0.9,
});

describe('EmbedGraphStore edge persistence and defensive paths', () => {
  let stores: EmbedGraphStore[] = [];
  let dirs: string[] = [];

  afterEach(() => {
    for (const s of stores) { try { s.close(); } catch { /* already closed */ } }
    for (const d of dirs) { try { rmSync(d, { recursive: true, force: true }); } catch { /* best effort */ } }
    stores = [];
    dirs = [];
  });

  const newStore = (): { store: EmbedGraphStore; dir: string } => {
    const dir = mkdtempSync(join(tmpdir(), 'ca-graph-cov-'));
    const store = new EmbedGraphStore({ dbPath: dir });
    stores.push(store);
    dirs.push(dir);
    return { store, dir };
  };

  it('loads directed and undirected edges with correct direction flags', async () => {
    const { store } = newStore();
    const directed = { nodes: ['A', 'B'], edges: [{ source: 'A', target: 'B', weight: 1, directed: true }] };
    await store.saveGraph(directed, meta('g-dir'));
    const gd = await store.loadGraph('g-dir');
    expect(gd?.edges).toEqual([{ source: 'A', target: 'B', weight: 1, directed: true }]);

    const undirected = { nodes: ['A', 'B'], edges: [{ source: 'B', target: 'A', weight: 1, directed: false }] };
    await store.saveGraph(undirected, meta('g-undir'));
    const gu = await store.loadGraph('g-undir');
    expect(gu?.edges).toEqual([{ source: 'B', target: 'A', weight: 1, directed: false }]);
  });

  it('skips edges that reference missing nodes', async () => {
    const { store } = newStore();
    const graph = {
      nodes: ['A'],
      edges: [
        { source: 'A', target: 'Ghost', weight: 1, directed: true },
        { source: 'Ghost', target: 'A', weight: 1, directed: true },
      ],
    };
    await store.saveGraph(graph, meta('g-missing'));
    const loaded = await store.loadGraph('g-missing');
    expect(loaded?.nodes).toEqual(['A']);
    expect(loaded?.edges).toEqual([]);
  });

  it('ignores malformed nodes, foreign labels, and foreign endpoints', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'ca-graph-raw-'));
    dirs.push(dir);

    const store1 = new EmbedGraphStore({ dbPath: dir });
    stores.push(store1);
    const graph = { nodes: ['A', 'B'], edges: [{ source: 'A', target: 'B', weight: 1, directed: true }] };
    await store1.saveGraph(graph, meta('g-mal'));
    store1.close();

    const raw = OverGraph.open(dir);
    const label = 'g_g-mal_v1';
    const existing = raw.getNodesByLabels(label);
    const idA = existing.find(n => n.key === 'g-mal_A')!.id;
    raw.upsertNode(label, '', {}); // empty key
    raw.upsertNode(label, 'noseparator', {}); // no underscore
    const out1 = raw.upsertNode('foreign', 'f1', {});
    const out2 = raw.upsertNode('foreign', 'f2', {});
    raw.upsertEdge(idA, out1, 'DEPENDS_ON_dir'); // one foreign endpoint
    raw.upsertEdge(out1, out2, 'DEPENDS_ON_dir'); // both foreign
    raw.upsertEdge(out1, out2, 'OTHER_RELATION'); // unrelated label
    raw.close();

    const store2 = new EmbedGraphStore({ dbPath: dir });
    stores.push(store2);
    const loaded = await store2.loadGraphVersion('g-mal', 1);
    expect(loaded?.nodes).toEqual(['A', 'B']);
    expect(loaded?.edges).toEqual([{ source: 'A', target: 'B', weight: 1, directed: true }]);
  });

  it('findSimilarGraphs handles null loads, caps iterations, and sorts candidates', async () => {
    const { store } = newStore();
    // An empty graph registers a version whose load returns null.
    await store.saveGraph({ nodes: [], edges: [] }, meta('g-empty'));
    for (let i = 0; i < 4; i++) {
      await store.saveGraph(
        { nodes: ['A', 'B', 'C'], edges: [{ source: 'A', target: 'B', weight: 1, directed: true }] },
        meta(`g-sim-${i}`),
      );
    }
    const target = { nodes: ['A', 'B', 'C'], edges: [{ source: 'A', target: 'B', weight: 1, directed: true }] };
    const results = await store.findSimilarGraphs(target, 1);
    expect(results.length).toBe(1);
  });

  it('supports the default database directory and existing directories', () => {
    const tmp = mkdtempSync(join(tmpdir(), 'ca-cwd-'));
    const orig = process.cwd();
    try {
      process.chdir(tmp);
      const s1 = new EmbedGraphStore(); // creates ./causality-analyzer-graph
      expect(s1.healthCheck()).toBe(true);
      s1.close();
      const s2 = new EmbedGraphStore(); // directory already exists
      expect(s2.healthCheck()).toBe(true);
      s2.close();
    } finally {
      process.chdir(orig);
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('EmbedRelationalStore coverage paths', () => {
  it('supports the default database path', () => {
    const tmp = mkdtempSync(join(tmpdir(), 'ca-sqlite-cwd-'));
    const orig = process.cwd();
    try {
      process.chdir(tmp);
      const store = new EmbedRelationalStore();
      expect(store.healthCheck()).toBe(true);
      store.close();
    } finally {
      process.chdir(orig);
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('filters metrics by name when metrics are specified', async () => {
    const store = new EmbedRelationalStore({ dbPath: ':memory:' });
    await store.writeDetections([
      { isAnomalous: true, labels: new Float64Array([1, 0]), scores: new Float64Array([0.9, 0.2]), timestamp: 10, metadata: {} },
    ]);
    const all = await store.readMetrics({ start: 0, end: 100 });
    expect(all.rowCount).toBe(2);
    const filtered = await store.readMetrics({ start: 0, end: 100, metrics: ['m0'] });
    expect(filtered.rowCount).toBe(1);
    store.close();
  });

  it('stores null root cause when RCA result has no root causes', async () => {
    const store = new EmbedRelationalStore({ dbPath: ':memory:' });
    const r: any = { rootCauses: [], paths: [], toJSON: () => ({ rc: null }) };
    await store.saveRCAResult('empty-rc', r);
    const rows = await store.queryHistoricalResults({});
    expect(rows.length).toBe(1);
    store.close();
  });

  it('reports unhealthy after close and when the database handle is broken', () => {
    const store = new EmbedRelationalStore({ dbPath: ':memory:' });
    expect(store.healthCheck()).toBe(true);
    store.close();
    expect(store.healthCheck()).toBe(false);

    const broken = new EmbedRelationalStore({ dbPath: ':memory:' });
    (broken as unknown as { db: { close(): void } }).db.close();
    expect(broken.healthCheck()).toBe(false);
  });
});

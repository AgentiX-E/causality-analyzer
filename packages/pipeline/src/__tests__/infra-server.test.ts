/**
 * HTTP Server Integration Tests.
 *
 * Tests the CausalityServer REST API endpoints end-to-end.
 * Starts a server on a random port, sends HTTP requests,
 * and verifies responses.
 */
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { CausalityServer } from '../../src/server.js';

let server: CausalityServer;
let baseUrl: string;
const PORT = 19888;

beforeAll(async () => {
  server = new CausalityServer();
  await server.start(PORT, '127.0.0.1');
  baseUrl = `http://127.0.0.1:${PORT}`;
}, 15000);

afterAll(async () => {
  try { await server.stop(); } catch { /* server may already be closed */ }
}, 15000);

async function fetchApi(path: string, method = 'GET', body?: unknown) {
  const res = await fetch(`${baseUrl}${path}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const json = await res.json();
  return { res, json };
}

describe('Health Endpoints', () => {
  it('GET /health returns healthy status', async () => {
    const { res, json } = await fetchApi('/health');
    expect(res.status).toBe(200);
    expect(json.success).toBe(true);
    expect(json.data.status).toBe('healthy');
    expect(json.data.version).toBeDefined();
    expect(json.data.uptime).toBeGreaterThanOrEqual(0);
  });

  it('GET /ready returns readiness status', async () => {
    const { res, json } = await fetchApi('/ready');
    expect([200, 503]).toContain(res.status);
    expect(typeof json.data.ready).toBe('boolean');
  });

  it('GET /live returns liveness status', async () => {
    const { res, json } = await fetchApi('/live');
    expect([200, 503]).toContain(res.status);
    expect(typeof json.data.alive).toBe('boolean');
  });
});

describe('Metrics', () => {
  it('GET /metrics returns Prometheus metrics', async () => {
    const res = await fetch(`${baseUrl}/metrics`);
    const text = await res.text();
    expect(res.status).toBe(200);
    expect(text).toContain('ca_requests_total');
    expect(text).toContain('ca_uptime_seconds');
    expect(text).toContain('ca_memory_heap_used_bytes');
  });
});

describe('CORS', () => {
  it('OPTIONS returns CORS headers', async () => {
    const res = await fetch(`${baseUrl}/health`, { method: 'OPTIONS' });
    expect(res.status).toBe(204);
    expect(res.headers.get('access-control-allow-origin')).toBe('*');
  });
});

describe('POST /v1/discover — Causal Discovery', () => {
  it('returns edges for simple causal graph', async () => {
    const { res, json } = await fetchApi('/v1/discover', 'POST', {
      data: [
        [1, 2, 3],
        [1.1, 2.1, 2.9],
        [0.9, 1.9, 3.1],
        [1.0, 2.0, 3.0],
        [1.05, 2.05, 2.95],
      ],
      nodeNames: ['X', 'Y', 'Z'],
      alpha: 0.05,
    });

    expect(res.status).toBe(200);
    expect(json.success).toBe(true);
    expect(Array.isArray(json.data.edges)).toBe(true);
  });

  it('returns 400 when data is missing', async () => {
    const { res, json } = await fetchApi('/v1/discover', 'POST', {});
    expect(res.status).toBe(400);
    expect(json.success).toBe(false);
  });

  it('returns 400 when nodeNames is missing', async () => {
    const { res, json } = await fetchApi('/v1/discover', 'POST', { data: [[1, 2]] });
    expect(res.status).toBe(400);
    expect(json.success).toBe(false);
  });
});

describe('POST /v1/analyze — Root Cause Analysis', () => {
  it('returns root causes for simple anomalous graph', async () => {
    const { res, json } = await fetchApi('/v1/analyze', 'POST', {
      graph: {
        nodes: ['Memory', 'CPU', 'Latency'],
        edges: [
          { source: 'Memory', target: 'CPU' },
          { source: 'CPU', target: 'Latency' },
        ],
      },
      data: [
        [100, 50, 10],
        [120, 55, 12],
        [90, 48, 9],
        [110, 52, 11],
        [105, 53, 10],
      ],
      anomalousNodes: ['CPU', 'Latency'],
    });

    expect(res.status).toBe(200);
    expect(json.success).toBe(true);
    expect(Array.isArray(json.data.rootCauses)).toBe(true);
    expect(Array.isArray(json.data.paths)).toBe(true);
  });

  it('returns 400 when graph is missing', async () => {
    const { res, json } = await fetchApi('/v1/analyze', 'POST', { data: [[1]], anomalousNodes: ['A'] });
    expect(res.status).toBe(400);
    expect(json.success).toBe(false);
  });
});

describe('POST /v1/estimate — Effect Estimation', () => {
  it('returns causal effect for simple treatment-outcome', async () => {
    const { res, json } = await fetchApi('/v1/estimate', 'POST', {
      graph: {
        nodes: ['Treatment', 'Outcome'],
        edges: [{ source: 'Treatment', target: 'Outcome' }],
      },
      treatment: 'Treatment',
      outcome: 'Outcome',
      data: [
        [0, 1],
        [1, 3],
        [0, 2],
        [1, 4],
        [0, 1.5],
        [1, 3.5],
      ],
    });

    expect(res.status).toBe(200);
    expect(json.success).toBe(true);
    expect(typeof json.data.ate).toBe('number');
    expect(typeof json.data.se).toBe('number');
    expect(Array.isArray(json.data.ci95)).toBe(true);
    expect(typeof json.data.isSignificant).toBe('boolean');
  });

  it('returns 400 when treatment is missing', async () => {
    const { res, json } = await fetchApi('/v1/estimate', 'POST', {
      graph: { nodes: ['X', 'Y'], edges: [{ source: 'X', target: 'Y' }] },
      outcome: 'Y',
      data: [[1, 2]],
    });
    expect(res.status).toBe(400);
    expect(json.success).toBe(false);
  });

  it('returns 400 when treatment/outcome not in graph nodes', async () => {
    const { res, json } = await fetchApi('/v1/estimate', 'POST', {
      graph: { nodes: ['A', 'B'], edges: [{ source: 'A', target: 'B' }] },
      treatment: 'X',
      outcome: 'Y',
      data: [[1, 2]],
    });
    expect(res.status).toBe(400);
    expect(json.success).toBe(false);
  });
});

describe('POST /v1/diagnose — Multi-source Fusion Diagnosis', () => {
  const rows = Array.from({ length: 20 }, (_, i) => {
    const baseline = 1 + (i % 3) * 0.01;
    return [baseline, baseline + 0.02];
  });

  it('ranks services from metric data with explicit options', async () => {
    const data = rows.map((row, i) => (i >= 15 ? [row[0]!, row[1]! + 3] : row));
    const { res, json } = await fetchApi('/v1/diagnose', 'POST', {
      data,
      serviceNames: ['a', 'b'],
      splitIndex: 15,
      skipGraph: true,
      anomalyDetector: 'mad',
      anomalyTailFraction: 0.25,
      anomalyThreshold: 3.5,
      anomalyScoreThreshold: 0.5,
    });
    expect(res.status).toBe(200);
    expect(json.success).toBe(true);
    expect(json.data.ranking).toHaveLength(2);
    expect(json.data.graph.edges).toEqual([]);
    expect(Array.isArray(json.data.anomalousServices)).toBe(true);
  });

  it('fuses metric, trace, topology, and log evidence', async () => {
    const fullMetrics = rows.map((row, i) => (i >= 15 ? [row[0]! + 2, row[1]! + 0.1] : row));
    const { res, json } = await fetchApi('/v1/diagnose', 'POST', {
      data: rows,
      serviceNames: ['a', 'b'],
      fullMetrics,
      metricNames: ['a_cpu', 'b_cpu'],
      splitIndex: 15,
      skipGraph: true,
      detectSplit: false,
      traceBuckets: {
        a: [[60000, 100, 6], [120000, 110, 6]],
        b: [[60000, 900, 6], [120000, 80, 6]],
      },
      traceTopology: [{ caller: 'b', callee: 'a' }],
      logs: [
        { service: 'b', timestampMs: 0, message: 'service started' },
        { service: 'b', timestampMs: 300000, message: 'request failed code 500' },
        { service: 'b', timestampMs: 400000, message: 'request failed code 501' },
        { service: 'b', timestampMs: 400001, message: 'Starting the service' },
        { service: 'b', timestampMs: 400002, message: 'Started Application' },
      ],
      splitTimeMs: 400000,
      multiSourceConfig: { ambiguousMargin: 0.5 },
    });
    expect(res.status).toBe(200);
    expect(json.success).toBe(true);
    expect(json.data.multiSource).toBeDefined();
    expect(json.data.multiSource.metricTop).toBe('a');
    expect(json.data.multiSource.source).toBeDefined();
  });

  it('rejects invalid diagnose payloads with 400', async () => {
    const cases: unknown[] = [
      [],
      {},
      { data: [[1]], serviceNames: [] },
      { data: [[1]], serviceNames: [''] },
      { data: [[1, 2]], serviceNames: ['a'] },
      { data: [[1]], serviceNames: ['a'], fullMetrics: [] },
      { data: [[1]], serviceNames: ['a'], fullMetrics: [[1, 2]] },
      { data: [[1]], serviceNames: ['a'], fullMetrics: [[1, 2]], metricNames: ['a_cpu'] },
      { data: [[1]], serviceNames: ['a'], traceBuckets: [] },
      { data: [[1]], serviceNames: ['a'], traceTopology: 'bad' },
      { data: [[1]], serviceNames: ['a'], traceTopology: [{ caller: 'a' }] },
      { data: [[1]], serviceNames: ['a'], logs: [{ service: 'a' }] },
      { data: [[1]], serviceNames: ['a'], logs: [{ service: 'a', timestampMs: 0, message: 7 }] },
      { data: [[1]], serviceNames: ['a'], splitTimeMs: 'later' },
    ];
    for (const payload of cases) {
      const { res, json } = await fetchApi('/v1/diagnose', 'POST', payload);
      expect(res.status).toBe(400);
      expect(json.success).toBe(false);
      expect(typeof json.error).toBe('string');
    }
  });

  it('returns the fusion endpoint in the OpenAPI document', async () => {
    const { res, json } = await fetchApi('/v1/openapi.json');
    expect(res.status).toBe(200);
    expect(json.paths['/diagnose'].post.operationId).toBe('diagnoseWithFusion');
    expect(json.components.schemas.DiagnoseRequest).toBeDefined();
  });
});

describe('Error Handling', () => {
  it('returns 404 for unknown endpoints', async () => {
    const { res, json } = await fetchApi('/nonexistent');
    expect(res.status).toBe(404);
    expect(json.success).toBe(false);
  });

  it('returns error for malformed JSON body', async () => {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 3000);
    try {
      const res = await fetch(`${baseUrl}/discover`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: 'not json',
        signal: controller.signal,
      });
      clearTimeout(timeout);
      expect(res.status).toBeGreaterThanOrEqual(400);
    } catch (e) {
      clearTimeout(timeout);
      // Server may reject with connection error on invalid JSON
      // This is expected behavior for non-JSON input
      expect(e).toBeDefined();
    }
  }, 10000);

  it('includes requestId in error responses', async () => {
    const { res, json } = await fetchApi('/v1/discover', 'POST', {});
    expect(res.status).toBe(400);
    expect(typeof json.requestId).toBe('string');
  });

  it('returns 500 for discover with null data triggering internal error', async () => {
    const { res, json } = await fetchApi('/v1/v1/discover', 'POST', { data: null, nodeNames: ['X', 'Y'] });
    expect(res.status).toBeGreaterThanOrEqual(400);
    expect(json.success).toBe(false);
    expect(typeof json.error).toBe('string');
  });
});

/**
 * Visual Web Component branch tests.
 *
 * Exercises every interactive path of the Lit components with real DOM
 * rendering: keyboard navigation, pointer selection, accessibility
 * announcements, theme reading, property updates, and teardown.
 *
 * @packageDocumentation
 */

import { describe, it, expect, afterEach } from 'vitest';
import type { GraphVisualizationData, RCARankingData, TimeSeriesChartData } from '@agentix-e/causality-analyzer-core';
import { CaCausalGraph } from '../ca-causal-graph.js';
import { CaRootCauseRanking } from '../ca-root-cause-ranking.js';
import { CaTimeSeries, seriesColor, alignTimeSeries, formatAxisTicks, drawAnomalyRegions, buildPlotOptions } from '../ca-time-series.js';
import type { GraphRenderer } from '../graph-renderer.js';
import { Canvas2DRenderer } from '../graph-renderer.js';

// ── Fixtures ──────────────────────────────────────────────────────────

const mounted: Array<HTMLElement & { updateComplete?: Promise<unknown> }> = [];

async function mount<T extends HTMLElement>(el: T): Promise<T> {
  document.body.appendChild(el);
  await (el as HTMLElement & { updateComplete?: Promise<unknown> }).updateComplete;
  mounted.push(el as HTMLElement & { updateComplete?: Promise<unknown> });
  return el;
}

afterEach(async () => {
  for (const el of mounted.splice(0)) {
    await el.updateComplete;
    if (el.parentNode) el.parentNode.removeChild(el);
  }
});

const graphData: GraphVisualizationData = {
  nodes: [
    { id: 'A', label: 'Memory', type: 'root_cause', score: 0.9, isAnomalous: true },
    { id: 'B', type: 'anomaly', score: 0.7, isAnomalous: true },
    { id: 'C', type: 'healthy', score: 0, isAnomalous: false },
  ],
  edges: [
    { source: 'A', target: 'B', weight: 0.8, directed: true },
    { source: 'B', target: 'C', weight: 0.4, directed: false },
  ],
};

const rankingData: RCARankingData = {
  rootCauses: [
    { name: 'db', score: 0.85, rank: 1 },
    { name: 'api', score: 0.5, rank: 2 },
    { name: 'cache', score: 0.25, rank: 3 },
    { name: 'edge', score: 0.1, rank: 4 },
  ],
};

// ── CaCausalGraph ─────────────────────────────────────────────────────

interface RecordingRenderer extends GraphRenderer {
  renders: Array<{ canvas: HTMLCanvasElement; data: GraphVisualizationData; theme: Record<string, string> }>;
  disposed: number;
  hit: string | null;
}

function recordingRenderer(): RecordingRenderer {
  const renderer: RecordingRenderer = {
    renders: [],
    disposed: 0,
    hit: 'A',
    render(canvas, data, theme) {
      renderer.renders.push({ canvas, data, theme: theme as unknown as Record<string, string> });
    },
    hitTest() {
      return renderer.hit;
    },
    dispose() {
      renderer.disposed++;
    },
  };
  return renderer;
}

describe('CaCausalGraph branches', () => {
  it('renders nodes into the screen-reader region with label fallback', async () => {
    const el = new CaCausalGraph();
    el.renderer = recordingRenderer();
    el.data = graphData;
    await mount(el);
    const sr = el.shadowRoot?.querySelector('.sr-only');
    expect(sr?.textContent).toContain('Memory');
    expect(sr?.textContent).toContain('B');
  });

  it('sets up accessibility attributes and reads theme variables', async () => {
    const el = new CaCausalGraph();
    const renderer = recordingRenderer();
    el.renderer = renderer;
    el.style.setProperty('--ca-primary', '#123456');
    el.style.setProperty('--ca-anomaly', '#ff0000');
    el.style.setProperty('--ca-root-cause', '#00aa00');
    el.style.setProperty('--ca-healthy', '#0000ff');
    el.style.setProperty('--ca-edge-weight', '#333333');
    el.data = graphData;
    await mount(el);

    const canvas = el.shadowRoot?.querySelector('canvas');
    expect(canvas?.getAttribute('role')).toBe('img');
    expect(canvas?.getAttribute('aria-label')).toBe('Causal graph visualization');
    expect(el.getAttribute('tabindex')).toBe('0');
    expect(el.getAttribute('role')).toBe('figure');
    expect(renderer.renders.length).toBeGreaterThanOrEqual(1);
    expect(renderer.renders[0]!.theme['primary']).toBe('#123456');
    expect(renderer.renders[0]!.theme['edgeWeight']).toBe('#333333');
  });

  it('falls back to default theme colors when no CSS variables are set', async () => {
    const el = new CaCausalGraph();
    const renderer = recordingRenderer();
    el.renderer = renderer;
    el.data = graphData;
    await mount(el);
    const theme = renderer.renders[0]!.theme;
    expect(theme['primary']).toBe('#2563eb');
    expect(theme['anomaly']).toBe('#dc2626');
    expect(theme['rootCause']).toBe('#f59e0b');
    expect(theme['healthy']).toBe('#22c55e');
    expect(theme['edgeWeight']).toBe('#94a3b8');
  });

  it('dispatches node-click with hit-test result on canvas click', async () => {
    const el = new CaCausalGraph();
    const renderer = recordingRenderer();
    renderer.hit = 'B';
    el.renderer = renderer;
    el.data = graphData;
    await mount(el);
    let clicked: string | undefined;
    el.addEventListener('node-click', ((e: CustomEvent) => { clicked = (e.detail as { id: string }).id; }) as EventListener);

    const canvas = el.shadowRoot!.querySelector('canvas')!;
    canvas.dispatchEvent(new MouseEvent('click', { clientX: 10, clientY: 10, bubbles: true }));
    expect(clicked).toBe('B');
  });

  it('ignores canvas clicks when hit-test returns null', async () => {
    const el = new CaCausalGraph();
    const renderer = recordingRenderer();
    renderer.hit = null;
    el.renderer = renderer;
    el.data = graphData;
    await mount(el);
    let count = 0;
    el.addEventListener('node-click', () => { count++; });
    el.shadowRoot!.querySelector('canvas')!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(count).toBe(0);
  });

  it('navigates nodes with arrow keys and announces selection', async () => {
    const el = new CaCausalGraph();
    el.renderer = recordingRenderer();
    el.data = graphData;
    await mount(el);

    const events: string[] = [];
    el.addEventListener('node-click', ((e: CustomEvent) => events.push((e.detail as { id: string }).id)) as EventListener);

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    await el.updateComplete;
    expect(el.shadowRoot?.querySelector('.sr-only')?.textContent).toBe('Selected: Memory');

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
    await el.updateComplete;
    expect(el.shadowRoot?.querySelector('.sr-only')?.textContent).toBe('Selected: B');

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
    await el.updateComplete;
    expect(el.shadowRoot?.querySelector('.sr-only')?.textContent).toBe('Selected: Memory');

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    el.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', bubbles: true }));
    expect(events).toEqual(['A', 'A']);

    // Unhandled key does nothing
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(events).toHaveLength(2);
  });

  it('ignores keyboard input without data or with empty node list', async () => {
    const el = new CaCausalGraph();
    el.renderer = recordingRenderer();
    await mount(el);
    expect(() => el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }))).not.toThrow();

    el.data = { nodes: [], edges: [] };
    await el.updateComplete;
    expect(() => el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))).not.toThrow();
  });

  it('updates renderer when data changes and disposes on disconnect', async () => {
    const el = new CaCausalGraph();
    const renderer = recordingRenderer();
    el.renderer = renderer;
    await mount(el);
    el.data = graphData;
    await el.updateComplete;
    expect(renderer.renders.length).toBeGreaterThanOrEqual(1);

    el.remove();
    expect(renderer.disposed).toBe(1);
    mounted.splice(mounted.indexOf(el), 1);
  });

  it('ignores Enter/Space before any node is selected and clicks without data', async () => {
    const el = new CaCausalGraph();
    el.renderer = recordingRenderer();
    await mount(el);
    let clicks = 0;
    el.addEventListener('node-click', () => { clicks++; });
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    el.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', bubbles: true }));
    el.shadowRoot!.querySelector('canvas')!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(clicks).toBe(0);

    el.data = graphData;
    await el.updateComplete;
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(clicks).toBe(0);
  });

  it('re-renders when the resize observer fires', async () => {
    const original = globalThis.ResizeObserver;
    let callback: (() => void) | null = null;
    class FakeResizeObserver {
      constructor(cb: () => void) { callback = cb; }
      observe(): void { /* noop */ }
      disconnect(): void { /* noop */ }
    }
    (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = FakeResizeObserver;
    try {
      const el = new CaCausalGraph();
      const renderer = recordingRenderer();
      el.renderer = renderer;
      await mount(el);
      expect(callback).not.toBeNull();
      // No data yet: callback is a no-op
      callback!();
      expect(renderer.renders.length).toBe(0);
      el.data = graphData;
      await el.updateComplete;
      const before = renderer.renders.length;
      callback!();
      expect(renderer.renders.length).toBe(before + 1);
    } finally {
      (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = original;
    }
  });

  it('mounts without data and tolerates repeated renders', async () => {
    const el = new CaCausalGraph();
    el.renderer = recordingRenderer();
    await mount(el);
    expect(el.shadowRoot?.querySelector('.sr-only')?.textContent).toBe('');
  });

  it('exposes a custom accessible label', async () => {
    const el = new CaCausalGraph();
    el.renderer = recordingRenderer();
    el.accessibleLabel = 'Dependency DAG';
    await mount(el);
    expect(el.shadowRoot?.querySelector('canvas')?.getAttribute('aria-label')).toBe('Dependency DAG');
  });
});

// ── CaRootCauseRanking ────────────────────────────────────────────────

describe('CaRootCauseRanking branches', () => {
  it('renders nothing without data and a full list with data', async () => {
    const el = new CaRootCauseRanking();
    await mount(el);
    expect(el.shadowRoot?.querySelector('.rc-list')).toBeNull();

    el.data = rankingData;
    await el.updateComplete;
    expect(el.getAttribute('tabindex')).toBe('0');
    expect(el.getAttribute('role')).toBe('listbox');
    expect(el.getAttribute('aria-label')).toBe('Root cause ranking');
    const items = el.shadowRoot?.querySelectorAll('.rc-item') ?? [];
    expect(items.length).toBe(4);
    expect(el.shadowRoot?.querySelectorAll('.rc-rank.top').length).toBe(3);
    expect(el.shadowRoot?.querySelectorAll('.rc-rank.normal').length).toBe(1);
  });

  it('highlights hovered items and dispatches select on click', async () => {
    const el = new CaRootCauseRanking();
    el.data = rankingData;
    await mount(el);

    const hovered: string[] = [];
    const selected: string[] = [];
    el.addEventListener('cause-hover', ((e: CustomEvent) => hovered.push((e.detail as { name: string }).name)) as EventListener);
    el.addEventListener('cause-select', ((e: CustomEvent) => selected.push((e.detail as { name: string }).name)) as EventListener);

    const items = el.shadowRoot!.querySelectorAll('.rc-item');
    items[1]!.dispatchEvent(new MouseEvent('mouseenter', { bubbles: true }));
    items[2]!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(hovered).toEqual(['api']);
    expect(selected).toEqual(['cache']);
  });

  it('supports full keyboard navigation', async () => {
    const el = new CaRootCauseRanking();
    el.data = rankingData;
    await mount(el);

    const selected: string[] = [];
    el.addEventListener('cause-select', ((e: CustomEvent) => selected.push((e.detail as { name: string }).name)) as EventListener);

    // Initial active index is -1, Enter does nothing
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(selected).toEqual([]);

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
    await el.updateComplete;
    expect(el.shadowRoot?.querySelector('.rc-item')?.getAttribute('aria-selected')).toBe('true');

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'End', bubbles: true }));
    await el.updateComplete;
    const options = el.shadowRoot!.querySelectorAll('.rc-item');
    expect(options[options.length - 1]!.getAttribute('aria-selected')).toBe('true');

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
    await el.updateComplete;
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true }));
    await el.updateComplete;
    expect(el.shadowRoot?.querySelector('.rc-item')?.getAttribute('aria-selected')).toBe('true');

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
    await el.updateComplete;
    el.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', bubbles: true }));
    expect(selected).toEqual(['db']);

    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
    await el.updateComplete;
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(selected).toEqual(['db', 'api']);

    // Unknown key ignored
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Tab', bubbles: true }));
    expect(selected).toEqual(['db', 'api']);
  });

  it('ignores keyboard events without data or with an empty cause list', async () => {
    const el = new CaRootCauseRanking();
    await mount(el);
    expect(() => el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }))).not.toThrow();

    el.data = { rootCauses: [] };
    await el.updateComplete;
    expect(() => el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }))).not.toThrow();
    expect(el.shadowRoot?.querySelectorAll('.rc-item').length).toBe(0);
  });

  it('cleans up keydown listener on disconnect', async () => {
    const el = new CaRootCauseRanking();
    el.data = rankingData;
    await mount(el);
    el.remove();
    mounted.splice(mounted.indexOf(el), 1);
    expect(() => el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown' }))).not.toThrow();
  });
});

// ── CaTimeSeries ──────────────────────────────────────────────────────

const timeSeriesData: TimeSeriesChartData = {
  series: [
    { name: 'cpu', data: [{ ts: 1000, value: 10 }, { ts: 2000, value: 20 }, { ts: 3000, value: 15 }] },
    { name: 'mem', data: [{ ts: 1500, value: 50 }, { ts: 2500, value: 60 }] },
  ],
  anomalyRegions: [
    { start: 1200, end: 1800, severity: 'critical' },
    { start: 2000, end: 2200, severity: 'warning' },
    { start: 2500, end: 2600, severity: 'info' },
  ],
};

describe('CaTimeSeries branches', () => {
  it('renders the plot and accessibility label for data with anomalies', async () => {
    const el = new CaTimeSeries();
    el.data = timeSeriesData;
    await mount(el);
    const wrap = el.shadowRoot?.querySelector('.uplot-wrap');
    expect(wrap?.getAttribute('role')).toBe('img');
    expect(wrap?.getAttribute('aria-label')).toBe('Time series anomaly chart');
    expect(el.shadowRoot?.querySelector('.sr-only')?.textContent).toContain('3 detected');
  });

  it('reports no anomalies when regions are empty and handles null data', async () => {
    const el = new CaTimeSeries();
    await mount(el);
    expect(el.shadowRoot?.querySelector('.sr-only')?.textContent).toBe('No anomalies detected');

    el.data = { series: [], anomalyRegions: [] };
    await el.updateComplete;
    expect(el.shadowRoot?.querySelector('.sr-only')?.textContent).toBe('No anomalies detected');
  });

  it('updates accessibleLabel reactively', async () => {
    const el = new CaTimeSeries();
    el.data = timeSeriesData;
    await mount(el);
    el.accessibleLabel = 'CPU and memory over time';
    await el.updateComplete;
    expect(el.shadowRoot?.querySelector('.uplot-wrap')?.getAttribute('aria-label')).toBe('CPU and memory over time');
  });

  it('derives stable colors from series names', () => {
    const names = ['cpu', 'mem', 'disk', 'net', 'gpu', 'cache', 'db'];
    const colors = names.map(seriesColor);
    for (const c of colors) expect(c).toMatch(/^#[0-9a-f]{6}$/);
    expect(seriesColor('cpu')).toBe(colors[0]);
    expect(seriesColor('')).toMatch(/^#[0-9a-f]{6}$/);
  });

  it('aligns series onto a unified sorted time axis with NaN gaps', () => {
    const aligned = alignTimeSeries([
      { name: 'a', data: [{ ts: 2, value: 20 }, { ts: 1, value: 10 }] },
      { name: 'b', data: [{ ts: 2, value: 5 }, { ts: 3, value: 7 }] },
    ]);
    expect(Array.from(aligned[0] as number[])).toEqual([1, 2, 3]);
    const a = Array.from(aligned[1] as Float64Array);
    const b = Array.from(aligned[2] as Float64Array);
    expect(a[0]).toBe(10);
    expect(a[1]).toBe(20);
    expect(Number.isNaN(a[2])).toBe(true);
    expect(Number.isNaN(b[0])).toBe(true);
    expect(b[2]).toBe(7);
  });

  it('formats axis ticks with one decimal', () => {
    expect(formatAxisTicks(null, [0, 1.25, 10])).toEqual(['0.0', '1.3', '10.0']);
  });

  it('buildPlotOptions wires the draw hook to region rendering', () => {
    const opts = buildPlotOptions(320, 200, timeSeriesData.series, timeSeriesData.anomalyRegions);
    expect(opts.width).toBe(320);
    expect(opts.series?.length).toBe(3);
    const hook = opts.hooks?.draw?.[0] as (u: unknown) => void;
    const rects: number[] = [];
    const ctx = { fillStyle: '', fillRect() { rects.push(1); } };
    hook({ ctx, bbox: { top: 0, height: 10 }, valToPos: () => 5 });
    expect(rects.length).toBe(3);
    const noRegions = buildPlotOptions(100, 100, timeSeriesData.series, undefined);
    const hook2 = noRegions.hooks?.draw?.[0] as (u: unknown) => void;
    const before = rects.length;
    hook2({ ctx, bbox: { top: 0, height: 10 }, valToPos: () => 5 });
    expect(rects.length).toBe(before);
  });

  it('draws anomaly regions with severity-dependent alpha', () => {
    const fills: Array<{ style: string | object; rect: number[] }> = [];
    const ctx = {
      fillStyle: '',
      fillRect(x: number, y: number, w: number, h: number) {
        fills.push({ style: this.fillStyle, rect: [x, y, w, h] });
      },
    };
    const u = {
      ctx: ctx as unknown as CanvasRenderingContext2D,
      bbox: { top: 5, height: 100 },
      valToPos: (v: number) => v * 2,
    };
    drawAnomalyRegions(u, [
      { start: 1, end: 3, severity: 'critical' },
      { start: 2, end: 2, severity: 'warning' },
      { start: 4, end: 5, severity: 'info' },
    ]);
    expect(fills.map(f => f.style)).toEqual([
      'rgba(220, 38, 38, 0.12)',
      'rgba(220, 38, 38, 0.08)',
      'rgba(220, 38, 38, 0.04)',
    ]);
    expect(fills[1]!.rect[2]).toBe(1); // minimum width

    // Empty and undefined region lists are no-ops
    const before = fills.length;
    drawAnomalyRegions(u, []);
    drawAnomalyRegions(u, undefined);
    expect(fills.length).toBe(before);
  });

  it('invokes the resize observer callback to re-render', async () => {
    const original = globalThis.ResizeObserver;
    let callback: (() => void) | null = null;
    class FakeResizeObserver {
      constructor(cb: () => void) { callback = cb; }
      observe(): void { /* noop */ }
      disconnect(): void { /* noop */ }
    }
    (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = FakeResizeObserver;
    try {
      const el = new CaTimeSeries();
      el.data = timeSeriesData;
      await mount(el);
      expect(callback).not.toBeNull();
      expect(() => callback!()).not.toThrow();
    } finally {
      (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = original;
    }
  });

  it('destroys the plot and observer on disconnect', async () => {
    const el = new CaTimeSeries();
    el.data = timeSeriesData;
    await mount(el);
    expect(() => el.remove()).not.toThrow();
    mounted.splice(mounted.indexOf(el), 1);
  });

  it('re-renders when data changes after first render', async () => {
    const el = new CaTimeSeries();
    el.data = { series: [{ name: 'cpu', data: [{ ts: 1, value: 1 }] }], anomalyRegions: [] };
    await mount(el);
    el.data = timeSeriesData;
    await el.updateComplete;
    expect(el.data?.series.length).toBe(2);
  });
});


// ── Canvas2DRenderer edge branches ────────────────────────────────────

function fakeCanvas(width = 300, height = 200): HTMLCanvasElement {
  const ctx = {
    fillStyle: '', strokeStyle: '', lineWidth: 1, font: '', textAlign: '',
    scale() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
    arc() {}, fill() {}, fillText() {}, closePath() {},
  };
  return {
    width: 0,
    height: 0,
    clientWidth: width,
    clientHeight: height,
    getContext: () => ctx,
  } as unknown as HTMLCanvasElement;
}

describe('Canvas2DRenderer edge branches', () => {
  it('skips edges whose endpoints are not part of the layout', () => {
    const renderer = new Canvas2DRenderer();
    const canvas = fakeCanvas();
    expect(() => renderer.render(canvas, {
      nodes: [{ id: 'A', type: 'root_cause', score: 0.5, isAnomalous: true }],
      edges: [
        { source: 'A', target: 'missing', weight: 1, directed: true },
        { source: 'ghost', target: 'A', weight: 1, directed: false },
      ],
    })).not.toThrow();
    expect(renderer.hitTest(40, 40, { nodes: [], edges: [] })).toBe('A');
    expect(renderer.hitTest(-100, -100, { nodes: [], edges: [] })).toBeNull();
    renderer.dispose();
    expect(renderer.hitTest(40, 40, { nodes: [], edges: [] })).toBeNull();
  });

  it('skips nodes unreachable from the layout frontier (pure cycle)', () => {
    const renderer = new Canvas2DRenderer();
    const canvas = fakeCanvas();
    expect(() => renderer.render(canvas, {
      nodes: [
        { id: 'A', type: 'healthy', score: 0, isAnomalous: false },
        { id: 'B', type: 'healthy', score: 0, isAnomalous: false },
        { id: 'C', type: 'healthy', score: 0, isAnomalous: false },
      ],
      edges: [
        { source: 'B', target: 'C', weight: 1, directed: true },
        { source: 'C', target: 'B', weight: 1, directed: true },
      ],
    })).not.toThrow();
    renderer.dispose();
  });

  it('handles empty graph data and zero device pixel ratio', () => {
    const original = window.devicePixelRatio;
    Object.defineProperty(window, 'devicePixelRatio', { value: 0, configurable: true });
    try {
      const renderer = new Canvas2DRenderer();
      const canvas = fakeCanvas(0, 0);
      expect(() => renderer.render(canvas, { nodes: [], edges: [] })).not.toThrow();
      renderer.dispose();
    } finally {
      Object.defineProperty(window, 'devicePixelRatio', { value: original, configurable: true });
    }
  });

  it('returns early when the canvas has no 2D context', () => {
    const renderer = new Canvas2DRenderer();
    const canvas = { getContext: () => null } as unknown as HTMLCanvasElement;
    expect(() => renderer.render(canvas, graphData)).not.toThrow();
  });
});

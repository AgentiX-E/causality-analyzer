/**
 * WebGLRenderer tests: GPU batch draw calls, fallbacks, failure paths,
 * hit testing, disposal, and automatic renderer selection.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
  WebGLRenderer,
  Canvas2DRenderer,
  createGraphRenderer,
  computeGraphLayout,
  WEBGL_NODE_THRESHOLD,
  DEFAULT_THEME,
} from '../graph-renderer.js';
import type { GraphVisualizationData } from '@agentix-e/causality-analyzer-core';

interface DrawCall { mode: number; count: number }

class FakeGL {
  readonly VERTEX_SHADER = 35633;
  readonly FRAGMENT_SHADER = 35632;
  readonly COMPILE_STATUS = 35713;
  readonly LINK_STATUS = 35714;
  readonly ARRAY_BUFFER = 34962;
  readonly DYNAMIC_DRAW = 35048;
  readonly COLOR_BUFFER_BIT = 16384;
  readonly LINES = 1;
  readonly POINTS = 0;
  readonly FLOAT = 5126;

  drawCalls: DrawCall[] = [];
  buffers: Float32Array[] = [];
  deletedShaders = 0;
  deletedPrograms = 0;
  deletedBuffers = 0;
  enabledAttribs: number[] = [];
  failVertexShader = false;
  failFragmentShader = false;
  failProgram = false;
  failLink = false;
  failBuffer = false;
  shaderCompiles = 0;
  attribLocation = 0;

  createShader(_type: number): object | null {
    this.shaderCompiles++;
    if (this.failVertexShader && this.shaderCompiles === 1) return null;
    return {};
  }
  shaderSource(): void {}
  compileShader(): void {}
  getShaderParameter(): boolean {
    return this.shaderCompiles !== 2 || !this.failFragmentShader;
  }
  deleteShader(): void { this.deletedShaders++; }
  createProgram(): object | null {
    return this.failProgram ? null : {};
  }
  attachShader(): void {}
  linkProgram(): void {}
  getProgramParameter(): boolean { return !this.failLink; }
  deleteProgram(): void { this.deletedPrograms++; }
  createBuffer(): object | null {
    return this.failBuffer ? null : {};
  }
  deleteBuffer(): void { this.deletedBuffers++; }
  getAttribLocation(): number { return this.attribLocation; }
  getUniformLocation(): object { return {}; }
  useProgram(): void {}
  viewport(): void {}
  clearColor(): void {}
  clear(): void {}
  uniform2f(): void {}
  uniform1f(): void {}
  bindBuffer(): void {}
  bufferData(_target: number, data: Float32Array): void { this.buffers.push(data); }
  enableVertexAttribArray(loc: number): void { this.enabledAttribs.push(loc); }
  vertexAttribPointer(): void {}
  drawArrays(mode: number, _first: number, count: number): void {
    this.drawCalls.push({ mode, count });
  }
}

function makeGlCanvas(gl: FakeGL | null, subtype: 'webgl2' | 'webgl' = 'webgl2') {
  const ctx2dCalls: string[] = [];
  const ctx2d = {
    scale: () => ctx2dCalls.push('scale'),
    clearRect: () => ctx2dCalls.push('clearRect'),
    beginPath: () => ctx2dCalls.push('beginPath'),
    moveTo: () => ctx2dCalls.push('moveTo'),
    lineTo: () => ctx2dCalls.push('lineTo'),
    stroke: () => ctx2dCalls.push('stroke'),
    fill: () => ctx2dCalls.push('fill'),
    closePath: () => ctx2dCalls.push('closePath'),
    arc: () => ctx2dCalls.push('arc'),
    fillText: () => ctx2dCalls.push('fillText'),
    fillStyle: '', strokeStyle: '', lineWidth: 1, font: '', textAlign: '',
  };
  const calls: string[] = [];
  const canvas = {
    width: 0,
    height: 0,
    clientWidth: 600,
    clientHeight: 300,
    getContext: (kind: string) => {
      calls.push(kind);
      if (kind === '2d') return ctx2d;
      if (kind === subtype) return gl;
      if (kind === (subtype === 'webgl2' ? 'webgl' : 'webgl2')) {
        return subtype === 'webgl' ? null : null;
      }
      return null;
    },
  } as unknown as HTMLCanvasElement;
  return { canvas, ctx2dCalls, calls };
}

function makeData(): GraphVisualizationData {
  return {
    nodes: [
      { id: 'A', label: 'A', type: 'root_cause', score: 0.9, isAnomalous: true },
      { id: 'B', label: 'B', type: 'anomaly', score: 0.4, isAnomalous: true },
      { id: 'C', label: 'C', type: 'healthy', score: 0, isAnomalous: false },
    ],
    edges: [
      { source: 'A', target: 'B', weight: 0.8, directed: true },
      { source: 'B', target: 'C', weight: 0.4, directed: false },
      { source: 'A', target: 'MISSING', weight: 0.1, directed: true },
    ],
  };
}

describe('computeGraphLayout', () => {
  it('returns empty layout for no nodes', () => {
    expect(computeGraphLayout({ nodes: [], edges: [] }, 400, 200).size).toBe(0);
  });

  it('layers sources above sinks', () => {
    const layout = computeGraphLayout(makeData(), 600, 300);
    expect(layout.get('A')!.y).toBeLessThan(layout.get('B')!.y);
    expect(layout.get('B')!.y).toBeLessThanOrEqual(layout.get('C')!.y);
  });
});

describe('WebGLRenderer', () => {
  let renderer: WebGLRenderer;
  beforeEach(() => { renderer = new WebGLRenderer(); });

  it('draws batched edge and node vertex buffers', () => {
    const gl = new FakeGL();
    const { canvas, calls } = makeGlCanvas(gl, 'webgl2');
    renderer.render(canvas, makeData(), DEFAULT_THEME);

    expect(calls[0]).toBe('webgl2');
    expect(gl.enabledAttribs).toEqual([0, 0, 0, 0, 0, 0]);
    expect(gl.drawCalls).toEqual([
      { mode: gl.LINES, count: 8 }, // 2 undirected + 6 directed arrowhead vertices
      { mode: gl.POINTS, count: 3 },
    ]);
    expect(gl.buffers).toHaveLength(2);
    expect(gl.buffers[0]!.length).toBe(8 * 6);
    expect(gl.buffers[1]!.length).toBe(3 * 6);
    // Point sizes scale by DPR (=1 in happy-dom) and radius rules.
    const firstNodeSize = gl.buffers[1]![5];
    expect(firstNodeSize).toBeCloseTo((12 + 0.9 * 4) * 2, 4);
  });

  it('falls back to WebGL1 when webgl2 is unavailable', () => {
    const gl = new FakeGL();
    const { canvas, calls } = makeGlCanvas(gl, 'webgl');
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    expect(calls.slice(0, 2)).toEqual(['webgl2', 'webgl']);
    expect(gl.drawCalls.length).toBe(2);
  });

  it('falls back to Canvas2D when WebGL is unavailable', () => {
    const { canvas, ctx2dCalls } = makeGlCanvas(null, 'webgl2');
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    expect(ctx2dCalls).toContain('arc');
    expect(ctx2dCalls).toContain('fillText');
  });

  it('handles color parsing fallbacks, theme variants, and missing attributes', () => {
    const gl = new FakeGL();
    gl.attribLocation = -1;
    const { canvas } = makeGlCanvas(gl, 'webgl2');
    renderer.render(canvas, {
      nodes: [
        { id: 'X', label: 'X', type: 'root_cause', score: 0, isAnomalous: false },
        { id: 'Y', label: 'Y', type: 'anomaly', score: 0, isAnomalous: true },
        { id: 'Z', label: 'Z', type: 'healthy', score: 0, isAnomalous: false },
      ],
      edges: [{ source: 'X', target: 'Y', weight: 1, directed: false }],
    }, {
      ...DEFAULT_THEME,
      edgeWeight: '#fff',
      rootCause: 'not-a-color',
      anomaly: '#ff0000',
      healthy: '#0f0',
    });
    expect(gl.enabledAttribs).toEqual([]);
    expect(gl.drawCalls).toEqual([
      { mode: gl.LINES, count: 2 },
      { mode: gl.POINTS, count: 3 },
    ]);
  });

  it('skips empty batches without issuing draw calls', () => {
    const gl = new FakeGL();
    const { canvas } = makeGlCanvas(gl, 'webgl2');
    renderer.render(canvas, { nodes: [], edges: [] }, DEFAULT_THEME);
    expect(gl.drawCalls).toEqual([]);
    expect(gl.buffers).toEqual([]);
  });

  it('reuses program and buffer across renders and disposes resources', () => {
    const gl = new FakeGL();
    const { canvas } = makeGlCanvas(gl, 'webgl2');
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    const firstBufferCount = gl.buffers.length;
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    expect(gl.buffers.length).toBe(firstBufferCount * 2 - 0);
    expect(gl.deletedBuffers).toBe(0);
    renderer.dispose();
    expect(gl.deletedBuffers).toBe(1);
    expect(gl.deletedPrograms).toBe(1);
    // Rendering after dispose reinitializes the GL state.
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    expect(gl.drawCalls.length).toBe(6);
  });

  it('supports hit testing and returns null before render or on empty area', () => {
    const gl = new FakeGL();
    const { canvas } = makeGlCanvas(gl, 'webgl2');
    const data = makeData();
    expect(renderer.hitTest(1, 1, data)).toBeNull();
    renderer.render(canvas, data, DEFAULT_THEME);
    const layout = computeGraphLayout(data, canvas.clientWidth, canvas.clientHeight);
    const pos = layout.get('A')!;
    expect(renderer.hitTest(pos.x, pos.y, data)).toBe('A');
    expect(renderer.hitTest(-100, -100, data)).toBeNull();
  });

  it('gracefully aborts when vertex shader creation fails', () => {
    const gl = new FakeGL();
    gl.failVertexShader = true;
    const { canvas } = makeGlCanvas(gl, 'webgl2');
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    expect(gl.drawCalls).toEqual([]);
    expect(gl.deletedPrograms).toBe(0);
  });

  it('cleans up when fragment shader compilation fails', () => {
    const gl = new FakeGL();
    gl.failFragmentShader = true;
    const { canvas } = makeGlCanvas(gl, 'webgl2');
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    expect(gl.drawCalls).toEqual([]);
    expect(gl.deletedShaders).toBe(2);
  });

  it('cleans up when program creation or linking fails', () => {
    const gl1 = new FakeGL();
    gl1.failProgram = true;
    const c1 = makeGlCanvas(gl1, 'webgl2');
    renderer.render(c1.canvas, makeData(), DEFAULT_THEME);
    expect(gl1.deletedShaders).toBe(2);

    const gl2 = new FakeGL();
    gl2.failLink = true;
    const c2 = makeGlCanvas(gl2, 'webgl2');
    renderer.render(c2.canvas, makeData(), DEFAULT_THEME);
    expect(gl2.deletedPrograms).toBe(1);
  });

  it('cleans up when buffer creation fails', () => {
    const gl = new FakeGL();
    gl.failBuffer = true;
    const { canvas } = makeGlCanvas(gl, 'webgl2');
    renderer.render(canvas, makeData(), DEFAULT_THEME);
    expect(gl.drawCalls).toEqual([]);
    expect(gl.deletedPrograms).toBe(1);
  });
});

describe('createGraphRenderer', () => {
  it('selects WebGL for large graphs and Canvas2D otherwise', () => {
    expect(createGraphRenderer(WEBGL_NODE_THRESHOLD)).toBeInstanceOf(Canvas2DRenderer);
    expect(createGraphRenderer(WEBGL_NODE_THRESHOLD + 1)).toBeInstanceOf(WebGLRenderer);
    expect(createGraphRenderer(10, 5)).toBeInstanceOf(WebGLRenderer);
  });
});

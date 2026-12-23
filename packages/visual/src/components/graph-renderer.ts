/**
 * GraphRenderer — pluggable graph rendering interfaces.
 *
 * Canvas2DRenderer is the default (zero deps, < 500 nodes).
 * WebGLRenderer batches nodes/edges into GPU buffers for 500+ node graphs.
 * Use createGraphRenderer(nodeCount) to pick a renderer automatically.
 */
import type { GraphVisualizationData, GraphVizNode } from '@agentix-e/causality-analyzer-core';

export interface ThemeVars {
  primary: string; anomaly: string; rootCause: string; healthy: string; edgeWeight: string;
}

export interface GraphRenderer {
  render(canvas: HTMLCanvasElement, data: GraphVisualizationData, theme: ThemeVars): void;
  hitTest(x: number, y: number, data: GraphVisualizationData): string | null;
  dispose(): void;
}

/** Node count above which {@link createGraphRenderer} selects WebGL. */
export const WEBGL_NODE_THRESHOLD = 500;

export const DEFAULT_THEME: ThemeVars = {
  primary: '#2563eb', anomaly: '#dc2626', rootCause: '#f59e0b',
  healthy: '#22c55e', edgeWeight: '#94a3b8',
};

type Point = { x: number; y: number };

/** Layered BFS layout shared by the Canvas2D and WebGL renderers. */
export function computeGraphLayout(
  data: GraphVisualizationData,
  w: number,
  h: number,
): Map<string, Point> {
  const layout = new Map<string, Point>();
  const { nodes, edges } = data;
  if (nodes.length === 0) return layout;

  const children = new Map<string, string[]>();
  const parents = new Map<string, string[]>();
  for (const n of nodes) { children.set(n.id, []); parents.set(n.id, []); }
  for (const e of edges) {
    children.get(e.source)?.push(e.target);
    parents.get(e.target)?.push(e.source);
  }

  const layers: GraphVizNode[][] = [];
  const assigned = new Set<string>();
  let frontier = nodes.filter(n => parents.get(n.id)!.length === 0);
  if (frontier.length === 0) frontier = [nodes[0]!];

  while (frontier.length > 0) {
    layers.push(frontier);
    for (const n of frontier) assigned.add(n.id);
    const nextIds = new Set<string>();
    for (const n of frontier) {
      for (const c of children.get(n.id)!) {
        if (!assigned.has(c)) nextIds.add(c);
      }
    }
    frontier = [...nextIds].map(id => nodes.find(n => n.id === id)!).filter(Boolean);
  }

  const pad = 40;
  const layerH = layers.length > 1 ? (h - pad * 2) / (layers.length - 1) : h - pad * 2;
  for (let li = 0; li < layers.length; li++) {
    const ln = layers[li]!;
    const layerW = ln.length > 1 ? (w - pad * 2) / (ln.length - 1) : w - pad * 2;
    for (let ni = 0; ni < ln.length; ni++) {
      const n = ln[ni]!;
      layout.set(n.id, {
        x: pad + layerW * (ln.length > 1 ? ni : 0),
        y: pad + layerH * li,
      });
    }
  }
  return layout;
}

function hitTestLayout(layout: Map<string, Point> | null, x: number, y: number): string | null {
  if (!layout) return null;
  for (const [id, pos] of layout) {
    if (Math.hypot(x - pos.x, y - pos.y) < 14) return id;
  }
  return null;
}

export class Canvas2DRenderer implements GraphRenderer {
  private layoutCache: Map<string, Point> | null = null;

  render(canvas: HTMLCanvasElement, data: GraphVisualizationData, theme: ThemeVars = DEFAULT_THEME): void {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio > 0 ? window.devicePixelRatio : 1;
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);

    const layout = computeGraphLayout(data, canvas.clientWidth, canvas.clientHeight);
    this.layoutCache = layout;

    ctx.strokeStyle = theme.edgeWeight;
    ctx.lineWidth = 1;
    for (const edge of data.edges) {
      const s = layout.get(edge.source);
      const t = layout.get(edge.target);
      if (s && t) {
        ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y); ctx.stroke();
        if (edge.directed) this.drawArrow(ctx, s.x, s.y, t.x, t.y);
      }
    }

    for (const node of data.nodes) {
      const pos = layout.get(node.id);
      if (!pos) continue;
      const color = node.type === 'root_cause' ? theme.rootCause :
        node.type === 'anomaly' ? theme.anomaly : theme.healthy;
      const radius = node.isAnomalous ? 12 + node.score * 4 : 8;

      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();

      ctx.fillStyle = '#1e293b'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(node.label, pos.x, pos.y + radius + 12);
    }
  }

  hitTest(x: number, y: number, _data: GraphVisualizationData): string | null {
    return hitTestLayout(this.layoutCache, x, y);
  }

  dispose(): void { this.layoutCache = null; }

  private drawArrow(ctx: CanvasRenderingContext2D, sx: number, sy: number, tx: number, ty: number) {
    const angle = Math.atan2(ty - sy, tx - sx);
    const len = 8;
    ctx.beginPath();
    ctx.moveTo(tx - Math.cos(angle) * 12, ty - Math.sin(angle) * 12);
    ctx.lineTo(tx - Math.cos(angle - 0.4) * len, ty - Math.sin(angle - 0.4) * len);
    ctx.lineTo(tx - Math.cos(angle + 0.4) * len, ty - Math.sin(angle + 0.4) * len);
    ctx.closePath(); ctx.fill();
  }
}

// ── WebGL renderer ───────────────────────────────────────────────────

interface GLState {
  gl: WebGLRenderingContext | WebGL2RenderingContext;
  program: WebGLProgram;
  buffer: WebGLBuffer;
  positionLoc: number;
  colorLoc: number;
  sizeLoc: number;
  resolutionLoc: WebGLUniformLocation | null;
  roundLoc: WebGLUniformLocation | null;
}

const VERTEX_SHADER = `
attribute vec2 a_position;
attribute vec3 a_color;
attribute float a_size;
uniform vec2 u_resolution;
varying vec3 v_color;
void main() {
  vec2 clip = (a_position / u_resolution) * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  gl_PointSize = a_size;
  v_color = a_color;
}`;

const FRAGMENT_SHADER = `
precision mediump float;
varying vec3 v_color;
uniform float u_round;
void main() {
  if (u_round > 0.5) {
    vec2 c = gl_PointCoord - vec2(0.5);
    if (dot(c, c) > 0.25) discard;
  }
  gl_FragColor = vec4(v_color, 1.0);
}`;

/** Floats per vertex: x, y, r, g, b, pointSize. */
const FLOATS_PER_VERTEX = 6;
const STRIDE_BYTES = FLOATS_PER_VERTEX * 4;

function hexToRgb(hex: string, fallback: [number, number, number]): [number, number, number] {
  const match = /^#?([0-9a-f]{6}|[0-9a-f]{3})$/i.exec(hex.trim());
  if (!match) return fallback;
  const raw = match[1]!;
  const full = raw.length === 3
    ? raw.split('').map(ch => ch + ch).join('')
    : raw;
  return [
    parseInt(full.slice(0, 2), 16) / 255,
    parseInt(full.slice(2, 4), 16) / 255,
    parseInt(full.slice(4, 6), 16) / 255,
  ];
}

function compileShader(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

/**
 * GPU-accelerated graph renderer for large graphs (500+ nodes).
 *
 * Nodes and directed/undirected edges are uploaded as interleaved vertex
 * buffers (position, RGB, point size) and drawn in two batched draw calls.
 * Falls back to {@link Canvas2DRenderer} when WebGL is unavailable.
 */
export class WebGLRenderer implements GraphRenderer {
  private state: GLState | null = null;
  private layoutCache: Map<string, Point> | null = null;
  private readonly fallback = new Canvas2DRenderer();

  render(canvas: HTMLCanvasElement, data: GraphVisualizationData, theme: ThemeVars = DEFAULT_THEME): void {
    const gl = canvas.getContext('webgl2') ?? canvas.getContext('webgl');
    if (!gl) {
      this.fallback.render(canvas, data, theme);
      return;
    }

    const state = this.ensureState(gl);
    if (!state) return;

    const dpr = window.devicePixelRatio > 0 ? window.devicePixelRatio : 1;
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const layout = computeGraphLayout(data, canvas.clientWidth, canvas.clientHeight);
    this.layoutCache = layout;
    gl.useProgram(state.program);
    gl.uniform2f(state.resolutionLoc, canvas.clientWidth, canvas.clientHeight);

    const edgeColor = hexToRgb(theme.edgeWeight, [0.58, 0.64, 0.72]);
    const edgeVerts: number[] = [];
    for (const edge of data.edges) {
      const s = layout.get(edge.source);
      const t = layout.get(edge.target);
      if (!s || !t) continue;
      pushVertex(edgeVerts, s.x, s.y, edgeColor, 0);
      pushVertex(edgeVerts, t.x, t.y, edgeColor, 0);
      if (edge.directed) {
        const angle = Math.atan2(t.y - s.y, t.x - s.x);
        const tipX = t.x - Math.cos(angle) * 2;
        const tipY = t.y - Math.sin(angle) * 2;
        for (const side of [-0.4, 0.4]) {
          pushVertex(edgeVerts, tipX, tipY, edgeColor, 0);
          pushVertex(edgeVerts, t.x - Math.cos(angle + side) * 12, t.y - Math.sin(angle + side) * 12, edgeColor, 0);
        }
      }
    }

    const rootColor = hexToRgb(theme.rootCause, [0.96, 0.62, 0.04]);
    const anomalyColor = hexToRgb(theme.anomaly, [0.86, 0.15, 0.15]);
    const healthyColor = hexToRgb(theme.healthy, [0.13, 0.77, 0.37]);
    const nodeVerts: number[] = [];
    for (const node of data.nodes) {
      const pos = layout.get(node.id);
      if (!pos) continue;
      const color = node.type === 'root_cause' ? rootColor :
        node.type === 'anomaly' ? anomalyColor : healthyColor;
      const radius = node.isAnomalous ? 12 + node.score * 4 : 8;
      pushVertex(nodeVerts, pos.x, pos.y, color, radius * 2 * dpr);
    }

    gl.uniform1f(state.roundLoc, 0);
    this.drawBatch(state, edgeVerts, gl.LINES);
    gl.uniform1f(state.roundLoc, 1);
    this.drawBatch(state, nodeVerts, gl.POINTS);
  }

  hitTest(x: number, y: number, _data: GraphVisualizationData): string | null {
    return hitTestLayout(this.layoutCache, x, y);
  }

  dispose(): void {
    this.layoutCache = null;
    if (this.state) {
      const { gl, program, buffer } = this.state;
      gl.deleteBuffer(buffer);
      gl.deleteProgram(program);
      this.state = null;
    }
    this.fallback.dispose();
  }

  private ensureState(gl: WebGLRenderingContext | WebGL2RenderingContext): GLState | null {
    if (this.state) return this.state;
    const vertex = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
    if (!vertex) return null;
    const fragment = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    if (!fragment) {
      gl.deleteShader(vertex);
      return null;
    }
    const program = gl.createProgram();
    if (!program) {
      gl.deleteShader(vertex);
      gl.deleteShader(fragment);
      return null;
    }
    gl.attachShader(program, vertex);
    gl.attachShader(program, fragment);
    gl.linkProgram(program);
    gl.deleteShader(vertex);
    gl.deleteShader(fragment);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      return null;
    }
    const buffer = gl.createBuffer();
    if (!buffer) {
      gl.deleteProgram(program);
      return null;
    }
    const state: GLState = {
      gl,
      program,
      buffer,
      positionLoc: gl.getAttribLocation(program, 'a_position'),
      colorLoc: gl.getAttribLocation(program, 'a_color'),
      sizeLoc: gl.getAttribLocation(program, 'a_size'),
      resolutionLoc: gl.getUniformLocation(program, 'u_resolution'),
      roundLoc: gl.getUniformLocation(program, 'u_round'),
    };
    this.state = state;
    return state;
  }

  private drawBatch(state: GLState, verts: number[], mode: number): void {
    if (verts.length === 0) return;
    const { gl, buffer, program } = state;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.DYNAMIC_DRAW);
    gl.useProgram(program);
    this.enableAttribute(gl, state.positionLoc, 2, 0);
    this.enableAttribute(gl, state.colorLoc, 3, 2 * 4);
    this.enableAttribute(gl, state.sizeLoc, 1, 5 * 4);
    gl.drawArrays(mode, 0, verts.length / FLOATS_PER_VERTEX);
  }

  private enableAttribute(
    gl: WebGLRenderingContext | WebGL2RenderingContext,
    loc: number,
    size: number,
    offsetBytes: number,
  ): void {
    if (loc < 0) return;
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, STRIDE_BYTES, offsetBytes);
  }
}

function pushVertex(
  target: number[],
  x: number,
  y: number,
  color: [number, number, number],
  pointSize: number,
): void {
  target.push(x, y, color[0], color[1], color[2], pointSize);
}

/**
 * Pick a renderer based on graph size.
 *
 * Returns {@link WebGLRenderer} when `nodeCount` exceeds `threshold`
 * (default {@link WEBGL_NODE_THRESHOLD}), otherwise {@link Canvas2DRenderer}.
 */
export function createGraphRenderer(nodeCount: number, threshold: number = WEBGL_NODE_THRESHOLD): GraphRenderer {
  return nodeCount > threshold ? new WebGLRenderer() : new Canvas2DRenderer();
}

/**
 * Causality Analyzer Visual — Framework-Agnostic Web Components.
 *
 * Built on Lit 3 + uPlot 1.6. Zero framework binding — works in
 * vanilla HTML, React, Vue, Angular, Svelte.
 *
 * Components: <ca-causal-graph>, <ca-time-series>, <ca-root-cause-ranking>
 * Theme: CSS Custom Properties on Shadow DOM :host
 */
export { CaCausalGraph } from './components/ca-causal-graph.js';
export { CaTimeSeries } from './components/ca-time-series.js';
export { CaRootCauseRanking } from './components/ca-root-cause-ranking.js';
export type { GraphRenderer, ThemeVars } from './components/graph-renderer.js';
export {
  Canvas2DRenderer,
  WebGLRenderer,
  createGraphRenderer,
  computeGraphLayout,
  WEBGL_NODE_THRESHOLD,
  DEFAULT_THEME,
} from './components/graph-renderer.js';
export { seriesColor, alignTimeSeries, formatAxisTicks, drawAnomalyRegions, buildPlotOptions } from './components/ca-time-series.js';
export type { AnomalyRegionLike, PlotDrawContext } from './components/ca-time-series.js';

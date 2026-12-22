/**
 * <ca-time-series> — Web Component for time series anomaly visualization.
 *
 * Built on uPlot 1.6 for high-performance Canvas rendering.
 * Accepts TimeSeriesChartData. Emits 'region-select' for anomaly range.
 *
 * Accessibility: Includes sr-only region for anomaly descriptions.
 */
import { LitElement, html, css, type PropertyValues } from 'lit';
import { customElement, property } from 'lit/decorators.js';
import uPlot from 'uplot';
import type { AlignedData } from 'uplot';
import type { TimeSeriesChartData } from '@agentix-e/causality-analyzer-core';

export interface AnomalyRegionLike {
  start: number;
  end: number;
  severity: 'info' | 'warning' | 'critical';
}

export interface PlotDrawContext {
  ctx: CanvasRenderingContext2D;
  bbox: { top: number; height: number };
  valToPos: (value: number, scale: string, pixel?: boolean) => number;
}

const SERIES_COLORS = ['#2563eb', '#f59e0b', '#22c55e', '#dc2626', '#8b5cf6'];

/** Deterministic color for a series name (stable across renders). */
export function seriesColor(name: string): string {
  let hash = 0;
  for (let i = 0; i < name.length; i++) hash = ((hash << 5) - hash + name.charCodeAt(i)) | 0;
  const idx = Math.abs(hash) % SERIES_COLORS.length;
  return SERIES_COLORS[idx]!;
}

/** Union the timestamps of all series and align values onto the unified axis. */
export function alignTimeSeries(series: TimeSeriesChartData['series']): AlignedData {
  const tsSet = new Set<number>();
  for (const s of series) for (const d of s.data) tsSet.add(d.ts);
  const ts = Array.from(tsSet).sort((a, b) => a - b);
  const aligned: AlignedData = [ts] as AlignedData;
  for (const s of series) {
    const valueMap = new Map(s.data.map(d => [d.ts, d.value]));
    aligned.push(Float64Array.from(ts.map(t => valueMap.get(t) ?? Number.NaN)));
  }
  return aligned;
}

/** Axis tick formatter used on the y scale. */
export function formatAxisTicks(_u: unknown, vals: number[]): string[] {
  return vals.map(v => v.toFixed(1));
}

/** Build uPlot options including the anomaly-region draw hook. */
export function buildPlotOptions(
  width: number,
  height: number,
  series: TimeSeriesChartData['series'],
  regions: readonly AnomalyRegionLike[] | undefined,
): uPlot.Options {
  return {
    width,
    height,
    series: [{}, ...series.map((s: { name: string }) => ({ label: s.name, stroke: seriesColor(s.name) }))],
    axes: [{}, { values: formatAxisTicks }],
    cursor: { show: true },
    hooks: {
      draw: [
        (u: uPlot) => drawAnomalyRegions(u as unknown as PlotDrawContext, regions),
      ],
    },
  };
}

/** Draw severity-shaded anomaly regions onto the plot canvas. */
export function drawAnomalyRegions(u: PlotDrawContext, regions: readonly AnomalyRegionLike[] | undefined): void {
  if (!regions || regions.length === 0) return;
  for (const region of regions) {
    const x0 = u.valToPos(region.start, 'x', true);
    const x1 = u.valToPos(region.end, 'x', true);
    const alpha = region.severity === 'critical' ? 0.12 : region.severity === 'warning' ? 0.08 : 0.04;
    u.ctx.fillStyle = `rgba(220, 38, 38, ${alpha})`;
    u.ctx.fillRect(x0, u.bbox.top, Math.max(x1 - x0, 1), u.bbox.height);
  }
}

@customElement('ca-time-series')
export class CaTimeSeries extends LitElement {
  static override styles = css`
    :host { display: block; width: 100%; height: 240px; }
    .uplot-wrap { width: 100%; height: 100%; }
    .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0; }
  `;

  @property({ type: Object }) data: TimeSeriesChartData | null = null;
  @property({ type: String }) accessibleLabel = 'Time series anomaly chart';

  private plot: uPlot | null = null;
  private _resizeObserver: ResizeObserver | null = null;
  private container: HTMLDivElement | null = null;

  override firstUpdated() {
    const container = this.renderRoot.querySelector('.uplot-wrap') as HTMLDivElement;
    this.container = container;
    container.setAttribute('role', 'img');
    container.setAttribute('aria-label', this.accessibleLabel);
    this._render();
    this._resizeObserver = new ResizeObserver(() => this._render());
    this._resizeObserver.observe(container);
  }

  override updated(changed: PropertyValues) {
    if (changed.has('data')) this._render();
    if (changed.has('accessibleLabel') && this.container) {
      this.container.setAttribute('aria-label', this.accessibleLabel);
    }
  }

  override render() {
    const anomalyDesc = this.data?.anomalyRegions?.length
      ? `Anomaly regions: ${this.data.anomalyRegions.length} detected`
      : 'No anomalies detected';
    return html`
      <div class="uplot-wrap"></div>
      <span class="sr-only" aria-live="polite">${anomalyDesc}</span>
    `;
  }

  private _render() {
    if (!this.container || !this.data || this.data.series.length === 0) return;
    if (this.plot) { this.plot.destroy(); this.plot = null; }

    const aligned = alignTimeSeries(this.data.series);
    const opts = buildPlotOptions(
      this.container.clientWidth,
      this.container.clientHeight,
      this.data.series,
      this.data.anomalyRegions,
    );
    this.plot = new uPlot(opts, aligned, this.container);
  }

  override disconnectedCallback() { super.disconnectedCallback(); this.plot?.destroy(); this._resizeObserver?.disconnect(); }
}

/**
 * Additional behavioral coverage for detection modules:
 * bocd, multivariate-bocpd, spectral-residual, spot, voting-detector.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import type { DetectionResult } from '@agentix-e/causality-analyzer-core';
import { BOCDDetector } from '../detect/bocd.js';
import { MultivariateBOCPDDetector } from '../detect/multivariate-bocpd.js';
import { SpectralResidualDetector } from '../detect/spectral-residual.js';
import { SPOTDetector, DSPOTDetector } from '../detect/spot.js';
import { VotingDetector } from '../detect/voting-detector.js';

function detResult(labels: number[], scores: number[] = labels): DetectionResult {
  return {
    isAnomalous: labels.some(l => l === 1),
    labels: new Float64Array(labels),
    scores: new Float64Array(scores),
    timestamp: 0,
    metadata: {},
  };
}

// ── bocd.ts ───────────────────────────────────────────────────────────
describe('detect/bocd edge coverage', () => {
  it('detectOnline is a no-op returning zero changepoint probability', () => {
    const b = new BOCDDetector();
    expect(b.detectOnline(123)).toEqual({ changepointProb: 0 });
    expect(b.detectOnline(-5).changepointProb).toBe(0);
  });

  it('detectAllColumns handles short columns and zero-std prefixes', () => {
    const short = new Matrix([[1, 10], [2, 20], [3, 30]]);
    const resShort = new BOCDDetector().detectAllColumns(short, ['a', 'b']);
    expect(resShort).toHaveLength(2);
    for (const r of resShort) {
      expect(r.changepoint.detected).toBe(false);
      expect(r.preStd).toBe(1);
      expect(r.service === 'a' || r.service === 'b').toBe(true);
    }

    // 20 points: first half constant 0, second half constant 1 → detected with MAD=0 baseline
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) rows.push([i < 10 ? 0 : 1]);
    const result = new BOCDDetector().detectAllColumns(new Matrix(rows), ['step']);
    const r = result[0]!;
    expect(r.changepoint.detected).toBe(true);
    expect(r.changepoint.mostLikelyIndex).toBe(10);
    expect(r.preMean).toBe(0);
    expect(r.postMean).toBe(1);
    expect(r.preStd).toBe(1); // zero variance falls back to 1
  });

  it('detectAllColumns tolerates empty column fallbacks', () => {
    const empty = new Matrix(0, 1);
    const res = new BOCDDetector().detectAllColumns(empty, ['empty']);
    expect(res).toHaveLength(1);
    expect(res[0]!.preMean).toBe(0);
    expect(res[0]!.postMean).toBe(0);
    expect(res[0]!.changepoint.dataPoints).toBe(0);
  });

  it('DSPOT transform initializes drift EMA and removes local average', () => {
    const d = new DSPOTDetector({ initSize: 10, driftWindow: 3, q: 1e-2 });
    const first = d.update(10);
    expect(first.metadata.method).toBe('dspot');
    expect(first.metadata.stage).toBe('warming');
    // Exceed drift window so EMA is initialized for subsequent points
    d.update(10);
    d.update(10);
    for (let i = 0; i < 8; i++) d.update(10);
    const warm = d.update(10);
    expect(warm.metadata.method).toBe('dspot');
  });
});

// ── multivariate-bocpd.ts ─────────────────────────────────────────────
describe('detect/multivariate-bocpd edge coverage', () => {
  it('handles d=4 via Cholesky predictive and identity fallback update', () => {
    const det = new MultivariateBOCPDDetector(4);
    const r = det.step([0.1, 0.2, 0.3, 0.4]);
    expect(r.runLengthProbs.length).toBe(2);
    expect(r.argmaxRL).toBeGreaterThanOrEqual(0);
    // Second step exercises predictive with updated (identity) scale matrix
    const r2 = det.step([0.15, 0.25, 0.35, 0.45]);
    expect(r2.argmaxRL).toBeGreaterThanOrEqual(0);
  });

  it('handles d=4 with singular prior scale (Cholesky null fallbacks)', () => {
    const zero = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    const det = new MultivariateBOCPDDetector(4, { priorScale: zero });
    const r = det.step([0, 0, 0, 0]);
    expect(Array.isArray(r.runLengthProbs)).toBe(true);
    expect(r.runLengthProbs.every(v => Number.isFinite(v))).toBe(true);
  });

  it('covers singular inverses for d=1, d=2, d=3 prior scales', () => {
    const d1 = new MultivariateBOCPDDetector(1, { priorScale: [[0]] });
    expect(d1.step([2]).runLengthProbs.length).toBe(2);

    const d2 = new MultivariateBOCPDDetector(2, { priorScale: [[0, 0], [0, 0]] });
    expect(d2.step([1, -1]).runLengthProbs.length).toBe(2);

    const d3 = new MultivariateBOCPDDetector(3, { priorScale: [[0, 0, 0], [0, 0, 0], [0, 0, 0]] });
    expect(d3.step([1, 2, 3]).runLengthProbs.length).toBe(2);
  });

  it('returns improper-prior fallback when effective dof is non-positive', () => {
    const det = new MultivariateBOCPDDetector(2, { priorNu: 0 });
    const r = det.step([0.5, 0.5]);
    // Extremely tiny predictive masses still normalize to a valid distribution
    expect(r.runLengthProbs.length).toBe(2);
    expect(r.runLengthProbs.every(v => Number.isFinite(v))).toBe(true);
  });

  it('handles fractional effective dof (<0.5) via lgamma reflection branch', () => {
    const det = new MultivariateBOCPDDetector(2, { priorNu: 1.5 });
    const r = det.step([0.1, 0.2]);
    expect(r.runLengthProbs.length).toBe(2);
    expect(r.runLengthProbs.some(v => v > 0)).toBe(true);
  });

  it('clamps underflowing predictive density to total-mass fallback', () => {
    const det = new MultivariateBOCPDDetector(2);
    const r = det.step([1e150, 1e150]);
    // Both branches collapse to a point mass in valid range
    expect(r.runLengthProbs.length).toBe(2);
    expect(r.runLengthProbs[0]).toBeCloseTo(1, 5);
    expect(r.runLengthProbs[1]).toBe(0);
  });

  it('buildResult returns early for single-row input', () => {
    const det = new MultivariateBOCPDDetector(2);
    const res = det.detect(new Matrix([[0.1, 0.2]]));
    expect(res.dataPoints).toBe(1);
    expect(res.detected).toBe(false);
    expect(res.confidence).toBe(0);
    expect(res.mostLikelyIndex).toBe(-1);
  });
});

// ── spectral-residual.ts ──────────────────────────────────────────────
describe('detect/spectral-residual edge coverage', () => {
  it('uses default configuration when constructed with no config', () => {
    const sr = new SpectralResidualDetector();
    expect(sr.config).toEqual({ magWindow: 3, scoreWindow: 21, threshold: 3.0, minPoints: 32 });
    const res = sr.update(1);
    expect(res.isAnomalous).toBe(false);
    expect(res.metadata.stage).toBe('warming');
  });

  it('handles tiny buffers (n=1, n=2, scores<5 SEM fallback)', () => {
    const sr1 = new SpectralResidualDetector({ minPoints: 1 });
    const r1 = sr1.update(0);
    expect(r1.isAnomalous).toBe(false);
    expect(r1.scores.length).toBe(1);
    expect(Number.isFinite(r1.scores[0])).toBe(true);

    const sr2 = new SpectralResidualDetector({ minPoints: 2 });
    sr2.update(0);
    const r2 = sr2.update(0);
    expect(r2.isAnomalous).toBe(false);
    expect(r2.scores.length).toBe(1);
    expect(Number.isFinite(r2.scores[0])).toBe(true);
  });

  it('handles zero local-average saliency on all-zero buffers', () => {
    const sr = new SpectralResidualDetector({ minPoints: 4, scoreWindow: 2 });
    for (let i = 0; i < 4; i++) sr.update(0);
    const res = sr.update(0);
    expect(Number.isFinite(res.scores[0])).toBe(true);
    expect(res.isAnomalous).toBe(false);
  });

  it('quirky deprecated computeScoreForWindow returns a finite score', () => {
    const sr = new SpectralResidualDetector({ minPoints: 8 });
    for (let i = 0; i < 8; i++) sr.update(i + 1);
    const score = (sr as unknown as { computeScoreForWindow(data: number[]): number })
      .computeScoreForWindow([]);
    expect(Number.isFinite(score)).toBe(true);
    expect(score).toBeGreaterThanOrEqual(0);
  });

  it('computeSEM falls back to 0.1 when recent scores have zero variance', () => {
    const sr = new SpectralResidualDetector({ minPoints: 8 });
    const internal = sr as unknown as {
      buffer: number[];
      _cachedScores: Float64Array | null;
      _cachedBufferLen: number;
      computeSEM(): number;
    };
    internal.buffer = [1, 2, 3, 4, 5, 6, 7, 8];
    internal._cachedScores = new Float64Array(8).fill(2);
    internal._cachedBufferLen = 8;
    expect(internal.computeSEM()).toBe(0.1);
  });
});

// ── spot.ts ───────────────────────────────────────────────────────────
describe('detect/spot edge coverage', () => {
  it('drops oldest peak when exceeding maxPeaks and recomputes GPD', () => {
    const spot = new SPOTDetector({
      initThresholdQuantile: 0.5,
      maxPeaks: 6,
      q: 0.01,
      initSize: 10,
    });
    spot.initialize(Array.from({ length: 20 }, (_, i) => i + 1));
    const before = (spot as unknown as { peaks: number[] }).peaks.length;
    expect(before).toBeGreaterThan(6);
    const extreme = (spot as unknown as { extremeQuantile: number }).extremeQuantile;
    const threshold = (spot as unknown as { threshold: number }).threshold;
    const probe = (threshold + extreme) / 2;
    const res = spot.update(probe);
    expect(res.metadata.method).toBe('spot');
    // initialize keeps all initial exceedances; update shifts only one oldest peak per push
    expect((spot as unknown as { peaks: number[] }).peaks.length).toBe(before);
  });

  it('tiny exceedance peaks trigger sigma<=1e-10 fallback and gamma clamp at 0.5', () => {
    const peaks = Array.from({ length: 10 }, (_, i) => (i + 1) * 1e-12);
    const spot = new SPOTDetector({ initThresholdQuantile: 0, q: 1e-4 });
    spot.initialize([0, ...peaks]);
    const gpd = (spot as unknown as { gpd: { gamma: number; sigma: number } }).gpd;
    expect(gpd.gamma).toBe(0.5);
    expect(gpd.sigma).toBeGreaterThan(0);
    const res = spot.update(1e-13);
    expect(typeof res.isAnomalous).toBe('boolean');
  });

  it('handles Gamma<0 negative-gamma clamp with bounded-peak dataset', () => {
    // Deterministic peaks whose raw Grimshaw estimate is < -0.5
    const peaks = [
      0.9981214435663129, 0.03860871511177017, 0.10045011992675021,
      0.787061773336367, 0.10815685645698633, 0.7840286664314993,
      0.15754903244496945, 0.17561132298429067, 0.2864503533276614,
    ];
    const spot = new SPOTDetector({ initThresholdQuantile: 0, q: 1e-4 });
    spot.initialize([0, ...peaks]);
    const gpd = (spot as unknown as { gpd: { gamma: number; sigma: number } }).gpd;
    expect(gpd.gamma).toBe(-0.5);
    const res = spot.update(0.5);
    expect(res.metadata.method).toBe('spot');
  });

  it('refined tiny-sigma candidate hits gpdLogLikelihood sigma fallback and MoM', () => {
    const tinyPeaks = [
      8.71408267133572e-13, 1.2269410605723993e-13, 9.048960934890666e-13,
      1.9278863405117555e-16, 1.5809307374141363e-14, 4.9885317072369096e-14,
      1.2750366911013882e-15, 3.2975442130437313e-14,
    ];
    const spot = new SPOTDetector({ initThresholdQuantile: 0, q: 1e-4 });
    spot.initialize([0, ...tinyPeaks]);
    const gpd = (spot as unknown as { gpd: { gamma: number; sigma: number } }).gpd;
    expect(gpd.gamma).toBeCloseTo(-0.2724067518605683, 6);
    expect(gpd.sigma).toBeGreaterThan(0);
    expect(gpd.sigma).toBeLessThan(1e-10);
  });

  it('default constructors populate SPOT and DSPOT defaults', () => {
    const spot = new SPOTDetector();
    expect(spot.config).toEqual({
      q: 1e-4,
      initThresholdQuantile: 0.98,
      maxPeaks: 10000,
      initSize: 1000,
    });
    const dspot = new DSPOTDetector();
    expect((dspot.config as { driftWindow: number }).driftWindow).toBe(100);
  });

  it('computeQuantile gamma≈0 branch and small-peak initialization path', () => {
    const spot = new SPOTDetector({ initThresholdQuantile: 0.9, q: 1e-2 });
    // Few peaks → estimateGPD n<5 branch is hit through update after init state
    const internal = spot as unknown as {
      gpd: { gamma: number; sigma: number } | null;
      threshold: number;
      extremeQuantile: number;
      initialized: boolean;
      n: number;
      Nt: number;
      peaks: number[];
      initData: number[];
      computeQuantile(): number;
      update(v: number): DetectionResult;
    };
    internal.gpd = { gamma: 0, sigma: 2 };
    internal.threshold = 0;
    internal.extremeQuantile = 100;
    internal.initialized = true;
    internal.n = 100;
    internal.Nt = 10;
    internal.peaks = [];
    internal.initData = [];
    const res = internal.update(1);
    expect(res.metadata.method).toBe('spot');
    expect(Number.isFinite((spot as unknown as { extremeQuantile: number }).extremeQuantile)).toBe(true);
    expect((spot as unknown as { extremeQuantile: number }).extremeQuantile).toBeGreaterThan(1);
    // gpd now from single peak via n<5 branch → gamma remains 0
    expect((spot as unknown as { gpd: { gamma: number } }).gpd.gamma).toBe(0);

    // computeQuantile with no gpd returns 2 * threshold
    const noGpd = new SPOTDetector();
    const internals = noGpd as unknown as { threshold: number; computeQuantile(): number };
    internals.threshold = 7;
    expect(internals.computeQuantile()).toBe(14);
  });

  it('SPOT default update warming path accumulates samples until initSize', () => {
    const spot = new SPOTDetector({ initSize: 5, q: 1e-2 });
    for (let i = 0; i < 4; i++) {
      const r = spot.update(i);
      expect(r.metadata.stage).toBe('warming');
      expect(r.isAnomalous).toBe(false);
    }
    const r5 = spot.update(4);
    expect(r5.isAnomalous).toBe(false);
  });
});

// ── voting-detector.ts ────────────────────────────────────────────────
describe('detect/voting-detector edge coverage', () => {
  it('empty detector list yields neutral result', () => {
    const v = new VotingDetector([]);
    const r = v.update([1, 2]);
    expect(r.isAnomalous).toBe(false);
    expect(r.labels.length).toBe(0);
    expect(r.scores.length).toBe(0);
    expect(r.metadata.method).toBe('voting_empty');
  });

  it('throws when detector label lengths differ', () => {
    const d1 = { detect: () => [], update: () => detResult([0]) };
    const d2 = { detect: () => [], update: () => detResult([0, 1]) };
    const v = new VotingDetector([d1, d2]);
    expect(() => v.update([1])).toThrow(/same label length/);
  });

  it('maximum strategy selects the detector with highest score', () => {
    const low = { detect: () => [], update: () => ({
      ...detResult([0], [0.1]), metadata: { tag: 'low' },
    }) };
    const high = { detect: () => [], update: () => ({
      ...detResult([1], [9.9]), metadata: { tag: 'high' },
    }) };
    const v = new VotingDetector([low, high], { strategy: 'maximum' });
    const r = v.update([1]);
    expect(r.isAnomalous).toBe(true);
    expect(r.scores[0]).toBe(9.9);
    expect(r.metadata.method).toBe('voting_maximum');
    expect(r.metadata.tag).toBe('high');

    // Reverse order plus empty-score entries exercises ?? 0 fallbacks
    const emptyScores = { detect: () => [], update: () => detResult([0], []) };
    const v2 = new VotingDetector([emptyScores, low], { strategy: 'maximum' });
    const r2 = v2.update([1]);
    expect(r2.scores[0]).toBe(0.1);

    const v3 = new VotingDetector([low, emptyScores], { strategy: 'maximum' });
    const r3 = v3.update([1]);
    expect(r3.scores[0]).toBe(0.1);
  });

  it('weighted strategy tolerates missing weights and short score arrays', () => {
    const d1 = { detect: () => [], update: () => detResult([0], [0.8]) };
    const d2 = { detect: () => [], update: () => detResult([0], []) };
    const v = new VotingDetector([d1, d2], { strategy: 'weighted', weights: [1] });
    const r = v.update([1]);
    expect(r.metadata.method).toBe('voting_weighted');
    expect(r.scores[0]).toBeCloseTo(0.8, 5);
    expect(r.isAnomalous).toBe(true);

    const v2 = new VotingDetector([d2, d1], { strategy: 'weighted', weights: [0.5] });
    const r2 = v2.update([1]);
    // d2 empty scores → 0, d1 weight missing → 0
    expect(r2.scores[0]).toBe(0);
    expect(r2.isAnomalous).toBe(false);
  });

  it('majority voting aggregates per-label votes and batch detect maps rows', () => {
    const mk = (anom: boolean, label: number) => ({
      detect: () => [],
      update: () => detResult([label], [anom ? 1 : 0]),
    });
    const v = new VotingDetector([mk(true, 1), mk(false, 0), mk(true, 1)], {
      strategy: 'majority',
      minAgreement: 2,
    });
    const batch = v.detect([[1, 2], [3, 4]]);
    expect(batch).toHaveLength(2);
    expect(batch[0]!.isAnomalous).toBe(true);
    expect(batch[0]!.labels[0]).toBe(1);
    expect(batch[0]!.metadata.nAnomalous).toBe(2);
  });
});

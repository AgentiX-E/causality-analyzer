/**
 * Real multi-process verification of the `causal-analyzer evaluate` command.
 *
 * Each test spawns a real Node child process running the TypeScript CLI
 * through tsx, writes real artifacts on disk, and checks exit codes and
 * cross-process byte identity.
 */
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const pipelineRoot = fileURLToPath(new URL('../..', import.meta.url));
const cliPath = fileURLToPath(new URL('../cli.ts', import.meta.url));
let tempDir: string;

function runCli(args: string[]): ReturnType<typeof spawnSync> & { stdout: string; stderr: string } {
  const result = spawnSync(process.execPath, ['--import', 'tsx', cliPath, ...args], {
    cwd: pipelineRoot,
    encoding: 'utf8',
    timeout: 20000,
  });
  return result as ReturnType<typeof spawnSync> & { stdout: string; stderr: string };
}

beforeAll(() => {
  tempDir = mkdtempSync(join(tmpdir(), 'ca-eval-cli-'));
});

afterAll(() => {
  rmSync(tempDir, { recursive: true, force: true });
});

describe('causal-analyzer evaluate (real child processes)', () => {
  it('produces byte-identical evidence across separate processes', () => {
    const firstPath = join(tempDir, 'nested', 'evidence-a.json');
    const secondPath = join(tempDir, 'evidence-b.json');

    const first = runCli(['evaluate', '--artifact', firstPath]);
    expect(first.status).toBe(0);
    expect(first.stdout).toContain('Accepted: true (14/14 probes passed');
    const second = runCli(['evaluate', '--artifact', secondPath]);
    expect(second.status).toBe(0);

    const firstBytes = readFileSync(firstPath);
    const secondBytes = readFileSync(secondPath);
    expect(firstBytes.equals(secondBytes)).toBe(true);

    const artifact = JSON.parse(firstBytes.toString('utf8')) as {
      accepted: boolean;
      digest: string;
      summary: { total: number; passed: number };
      adapter: { id: string; version: string };
    };
    expect(artifact.accepted).toBe(true);
    expect(artifact.summary).toMatchObject({ total: 14, passed: 14 });
    expect(artifact.adapter.id).toBe('reference-pc-deviation');
    expect(artifact.digest).toHaveLength(64);
  });

  it('exits non-zero on a threshold violation while still writing the artifact', () => {
    const thresholdsPath = join(tempDir, 'strict-thresholds.json');
    writeFileSync(thresholdsPath, JSON.stringify({ recallAtK: { min: 0.99 } }), 'utf8');
    const artifactPath = join(tempDir, 'threshold-failure.json');

    const result = runCli([
      'evaluate',
      '--artifact',
      artifactPath,
      '--thresholds',
      thresholdsPath,
    ]);
    expect(result.status).toBe(1);
    expect(result.stdout).toContain('Accepted: false');
    const artifact = JSON.parse(readFileSync(artifactPath, 'utf8')) as {
      accepted: boolean;
      thresholdResults: Record<string, { pass: boolean }>;
    };
    expect(artifact.accepted).toBe(false);
    expect(artifact.thresholdResults['recallAtK']?.pass).toBe(false);
  });

  it('exits non-zero on an unexpected allow', () => {
    const matrixPath = join(tempDir, 'unexpected-allow.json');
    writeFileSync(
      matrixPath,
      JSON.stringify({
        schemaVersion: '1.0.0',
        matrixId: 'unexpected-allow-process',
        epoch: 1,
        thresholds: { directionAccuracy: { min: 0 } },
        cases: [
          {
            id: 'valid-but-expects-error',
            group: 'edge-cases',
            input: { graph: { nodes: ['A'], edges: [] } },
            expected: { errorCode: 'DEGENERATE_GRAPH' },
          },
        ],
      }),
      'utf8',
    );
    const artifactPath = join(tempDir, 'unexpected-allow-evidence.json');

    const result = runCli(['evaluate', matrixPath, '--artifact', artifactPath]);
    expect(result.status).toBe(1);
    const artifact = JSON.parse(readFileSync(artifactPath, 'utf8')) as {
      accepted: boolean;
      summary: { unexpectedAllows: number; failed: number };
    };
    expect(artifact.accepted).toBe(false);
    expect(artifact.summary.unexpectedAllows).toBe(1);
    expect(artifact.summary.failed).toBe(1);
  });

  it('exits non-zero with typed errors for invalid thresholds and invalid schemas', () => {
    const thresholdsPath = join(tempDir, 'invalid-thresholds.json');
    writeFileSync(thresholdsPath, JSON.stringify({ directionAccuracy: { min: 1.5 } }), 'utf8');
    const badThreshold = runCli([
      'evaluate',
      '--artifact',
      join(tempDir, 'unused.json'),
      '--thresholds',
      thresholdsPath,
    ]);
    expect(badThreshold.status).toBe(1);
    expect(badThreshold.stderr).toContain('EvaluationError[INVALID_THRESHOLD]');

    const badMatrixPath = join(tempDir, 'bad-matrix.json');
    writeFileSync(badMatrixPath, JSON.stringify({}), 'utf8');
    const badSchema = runCli([
      'evaluate',
      badMatrixPath,
      '--artifact',
      join(tempDir, 'unused2.json'),
    ]);
    expect(badSchema.status).toBe(1);
    expect(badSchema.stderr).toContain('EvaluationError[INVALID_SCHEMA]');
  });

  it('loads custom provider-agnostic adapters from module paths', () => {
    const adapterPath = join(tempDir, 'custom-adapter.mjs');
    writeFileSync(
      adapterPath,
      "export const adapter = { id: 'process-adapter', version: '9.9.9', predict() { return { orientations: [] }; } };\n",
      'utf8',
    );
    const artifactPath = join(tempDir, 'custom-adapter-evidence.json');

    const result = runCli(['evaluate', '--artifact', artifactPath, '--adapter', adapterPath]);
    expect(result.status).toBe(1);
    const artifact = JSON.parse(readFileSync(artifactPath, 'utf8')) as {
      accepted: boolean;
      adapter: { id: string; version: string };
    };
    expect(artifact.accepted).toBe(false);
    expect(artifact.adapter).toEqual({ id: 'process-adapter', version: '9.9.9' });
  });

  it('supports default-exported adapters as well', () => {
    const adapterPath = join(tempDir, 'default-adapter.mjs');
    writeFileSync(
      adapterPath,
      "export default { id: 'default-process-adapter', version: '1.2.3', predict() { return { orientations: [] }; } };\n",
      'utf8',
    );
    const artifactPath = join(tempDir, 'default-adapter-evidence.json');
    const result = runCli(['evaluate', '--artifact', artifactPath, '--adapter', adapterPath]);
    expect(result.status).toBe(1);
    const artifact = JSON.parse(readFileSync(artifactPath, 'utf8')) as {
      adapter: { id: string; version: string };
    };
    expect(artifact.adapter).toEqual({ id: 'default-process-adapter', version: '1.2.3' });
  });
});

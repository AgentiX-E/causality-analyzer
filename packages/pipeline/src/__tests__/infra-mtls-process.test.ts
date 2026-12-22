/**
 * Real multi-process mTLS verification for the HTTP server.
 *
 * Spawns `causal-analyzer serve` in a child process with HTTPS/mTLS enabled
 * and exercises real TLS sockets with a valid client certificate, no
 * certificate, and an untrusted (invalid) client certificate.
 */
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { spawn, type ChildProcess } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { request as httpsRequest } from 'node:https';
import { createServer as createNetServer } from 'node:net';
import { fileURLToPath } from 'node:url';

const pipelineRoot = fileURLToPath(new URL('../..', import.meta.url));
const cliPath = fileURLToPath(new URL('../cli.ts', import.meta.url));

function fixturePath(name: string): string {
  return fileURLToPath(new URL(`./fixtures/tls/${name}`, import.meta.url));
}

function readFixture(name: string): string {
  return readFileSync(fixturePath(name), 'utf8');
}

function findFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createNetServer();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address();
      const port = typeof address === 'object' && address !== null ? address.port : 0;
      server.close(error => (error ? reject(error) : resolve(port)));
    });
  });
}

let serverProcess: ChildProcess | undefined;
let serverPort = 0;

function waitForServerReady(process: ChildProcess, timeoutMs: number): Promise<void> {
  return new Promise((resolve, reject) => {
    let output = '';
    const timer = setTimeout(() => {
      reject(new Error(`Server did not start in time. Output:\n${output}`));
    }, timeoutMs);

    const onData = (chunk: Buffer): void => {
      output += chunk.toString();
      if (output.includes('listening on')) {
        clearTimeout(timer);
        resolve();
      }
    };
    process.stdout?.on('data', onData);
    process.stderr?.on('data', onData);
    process.once('exit', code => {
      clearTimeout(timer);
      reject(new Error(`Server exited early with code ${String(code)}. Output:\n${output}`));
    });
  });
}

function httpsGetHealth(options: { cert?: string; key?: string }): Promise<{
  status: number;
  body: string;
}> {
  return new Promise((resolve, reject) => {
    const request = httpsRequest(
      {
        host: '127.0.0.1',
        port: serverPort,
        path: '/health',
        method: 'GET',
        agent: false,
        rejectUnauthorized: true,
        ca: readFixture('ca.crt'),
        ...(options.cert !== undefined ? { cert: options.cert } : {}),
        ...(options.key !== undefined ? { key: options.key } : {}),
      },
      response => {
        let body = '';
        response.setEncoding('utf8');
        response.on('data', (chunk: string) => {
          body += chunk;
        });
        response.on('end', () => {
          resolve({ status: response.statusCode ?? 0, body });
        });
      },
    );
    request.on('error', reject);
    request.setTimeout(5000, () => {
      request.destroy(new Error('TLS request timed out'));
    });
    request.end();
  });
}

beforeAll(async () => {
  serverPort = await findFreePort();
  serverProcess = spawn(
    process.execPath,
    ['--import', 'tsx', cliPath, 'serve', '--port', String(serverPort)],
    {
      cwd: pipelineRoot,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: {
        ...process.env,
        CAUSALITY_TLS_CERT: readFixture('server.crt'),
        CAUSALITY_TLS_KEY: readFixture('server.key'),
        CAUSALITY_TLS_CA: readFixture('ca.crt'),
        CAUSALITY_MTLS_REQUEST_CERT: 'true',
        CAUSALITY_MTLS_REJECT_UNAUTHORIZED: 'true',
      },
    },
  );
  await waitForServerReady(serverProcess, 15000);
}, 25000);

afterAll(async () => {
  const process = serverProcess;
  if (!process || process.exitCode !== null) return;
  await new Promise<void>(resolve => {
    const timer = setTimeout(() => {
      process.kill('SIGKILL');
      resolve();
    }, 2000);
    process.once('exit', () => {
      clearTimeout(timer);
      resolve();
    });
    process.kill('SIGTERM');
  });
}, 10000);

describe('mTLS server over real sockets (child process)', () => {
  it('accepts a client with a valid certificate signed by the trusted CA', async () => {
    const response = await httpsGetHealth({
      cert: readFixture('client.crt'),
      key: readFixture('client.key'),
    });
    expect(response.status).toBe(200);
    const payload = JSON.parse(response.body) as {
      success: boolean;
      data: { status: string; checks: { tls: { detail: string } } };
    };
    expect(payload.success).toBe(true);
    expect(payload.data.status).toBe('healthy');
    expect(payload.data.checks.tls.detail).toBe('mTLS');
  });

  it('rejects a client without a certificate', async () => {
    await expect(httpsGetHealth({})).rejects.toThrow();
  });

  it('rejects a client with an untrusted (invalid) certificate', async () => {
    await expect(
      httpsGetHealth({
        cert: readFixture('rogue.crt'),
        key: readFixture('rogue.key'),
      }),
    ).rejects.toThrow();
  });

  it('keeps serving valid clients after rejected handshakes', async () => {
    const response = await httpsGetHealth({
      cert: readFixture('client.crt'),
      key: readFixture('client.key'),
    });
    expect(response.status).toBe(200);
  });
});

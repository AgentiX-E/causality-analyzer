import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    globals: true,
    environment: 'node',
    testTimeout: 30000,
    hookTimeout: 180000,
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json', 'lcov'],
      include: ['src/**/*.ts'],
      exclude: [
        'src/**/*.test.ts',
        'src/**/__tests__/**',
        'src/**/index.ts',
        'src/cli.ts',
        'src/server.ts',
        'src/smart-runner.ts',
        'src/ci-worker.ts',
        'src/parallel/**',
        // Infrastructure modules requiring integration environment
        'src/audit-trail.ts',       // Security audit — needs full stack
        'src/encrypted-store.ts',   // AES-256-GCM — key management integration
        'benchmark/**',
      ],
      thresholds: {
        statements: 95,
        branches: 95,
        functions: 95,
        lines: 95,
      },
    },
  },
});

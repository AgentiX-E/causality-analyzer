import { defineConfig } from 'vitest/config';
// Neo4j integration tests — requires an external Neo4j 5.x service and NEO4J_BOLT_URI.
// Run via `pnpm test:neo4j` (CI) or manually with env var set (local dev).
export default defineConfig({  test: { globals: true, environment: 'node', include: ['src/__tests__/remote-graph-store-neo4j.test.ts'], coverage: { enabled: false } } });

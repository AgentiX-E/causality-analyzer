# Neo4j Integration Testing Guide

## Overview

The `@agentix-e/causality-analyzer-storage-remote` package includes integration
tests against a real Neo4j 5.x instance. Two transport modes are supported:

| Mode | URI Scheme | Authentication | When to use |
|------|-----------|---------------|-------------|
| **Plain** | `bolt://` | Username/password | Local development, internal CI |
| **mTLS** | `bolt+ssc://` | Client certificate | Production-like environments |

The integration tests are skipped automatically when `NEO4J_BOLT_URI` is not
set, so the default test suite runs without an external database.

## Prerequisites

- A reachable Neo4j 5.x instance (self-hosted or managed) with Bolt enabled
- OpenSSL (for mTLS certificate generation)
- pnpm

## Plain Mode (No TLS)

Set the connection environment variables and run the storage-remote tests:

```bash
NEO4J_BOLT_URI=bolt://localhost:7687 \
NEO4J_USER=neo4j \
NEO4J_PASSWORD=password \
pnpm --filter @agentix-e/causality-analyzer-storage-remote test
```

## mTLS Mode

```bash
# 1. Generate certificates (client cert, CA and server material)
bash packages/storage-remote/scripts/generate-neo4j-certs.sh
# Certificates are created in /tmp/neo4j-certs/

# 2. Configure your Neo4j 5.x server to present the generated server
#    certificate for Bolt TLS and to trust /tmp/neo4j-certs/ca.pem for
#    client authentication (see your Neo4j TLS configuration guide).

# 3. Run tests with mTLS
NEO4J_BOLT_URI=bolt+ssc://localhost:7687 \
NEO4J_USER=neo4j \
NEO4J_PASSWORD=password \
NEO4J_MTLS_CA_FILE=/tmp/neo4j-certs/ca.pem \
NEO4J_MTLS_CERT_FILE=/tmp/neo4j-certs/client.pem \
NEO4J_MTLS_KEY_FILE=/tmp/neo4j-certs/client.key \
pnpm --filter @agentix-e/causality-analyzer-storage-remote test
```

For a managed Neo4j service, install the managed CA certificate as
`NEO4J_MTLS_CA_FILE` and provide the client certificate/key issued by that
service.

## Certificate Generation

`packages/storage-remote/scripts/generate-neo4j-certs.sh` creates a complete
PKI:

```
/tmp/neo4j-certs/
├── ca.key              # CA private key
├── ca.pem              # CA certificate (self-signed root)
├── server.key          # Neo4j server private key
├── server.pem          # Neo4j server certificate (signed by CA)
├── server.csr          # Server certificate signing request
├── client.key          # Client private key
├── client.pem          # Client certificate (signed by CA)
├── client.csr          # Client certificate signing request
└── neo4j/
    └── https/
        ├── public.crt   # Server cert + CA cert (concatenated)
        ├── private.key  # Server private key
        └── trusted/
            └── root.crt # CA cert (trusted for client auth)
```

- All certificates are valid for 365 days
- Server cert SAN: `DNS:localhost`, `DNS:neo4j-test`, `IP:127.0.0.1`
- Client cert SAN: `DNS:causality-analyzer`
- CA has `basicConstraints CA:TRUE` for proper chain validation

## Environment Variables

| Variable | Required | Description |
|----------|:---:|-------------|
| `NEO4J_BOLT_URI` | Yes | Neo4j Bolt URI (`bolt://` or `bolt+ssc://`) |
| `NEO4J_USER` | No | Username (default: `neo4j`) |
| `NEO4J_PASSWORD` | No | Password (default: `password`) |
| `NEO4J_MTLS_CA_FILE` | mTLS only | Path to CA certificate PEM file |
| `NEO4J_MTLS_CERT_FILE` | mTLS only | Path to client certificate PEM file |
| `NEO4J_MTLS_KEY_FILE` | mTLS only | Path to client private key PEM file |

## Test Suite

The test file `src/__tests__/remote-graph-store-neo4j.test.ts` covers:

| Test | Category | Description |
|------|----------|-------------|
| connect | Basic | Verifies connection to Neo4j |
| round-trip | CRUD | saveGraph → loadGraph preserves nodes and edges |
| edge fidelity | CRUD | Edge weight and direction are preserved |
| unknown ID | Edge case | `loadGraph` returns null for nonexistent IDs |
| versioned storage | History | Multiple graph versions accessible |
| list versions | History | Version count and monotonic ordering |
| latest version | History | `loadGraph` returns the latest version |
| similarity search | Query | `findSimilarGraphs` with structural fingerprinting |
| large graph | Scale | 50-node, 90+ edge graph round-trip |
| empty graph | Edge case | Graph with zero nodes and edges |

All tests run in both plain and mTLS mode.

## CI Integration

Provision a Neo4j 5.x instance for the job (for example as a managed service
or a dedicated runner host), then expose its Bolt endpoint through job-level
environment variables or repository secrets:

```yaml
jobs:
  neo4j-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: pnpm install --frozen-lockfile
      - run: pnpm --filter @agentix-e/causality-analyzer-storage-remote test
        env:
          NEO4J_BOLT_URI: ${{ secrets.NEO4J_BOLT_URI }}
          NEO4J_USER: ${{ secrets.NEO4J_USER }}
          NEO4J_PASSWORD: ${{ secrets.NEO4J_PASSWORD }}
```

The default repository CI keeps these tests skipped because no Neo4j instance
is provisioned there; the suite exits cleanly with 11 skipped integration
cases.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ECONNREFUSED` | Verify the Neo4j instance is running and Bolt port 7687 is reachable |
| `UNABLE_TO_VERIFY_LEAF_SIGNATURE` | Check that `NEO4J_MTLS_CA_FILE` points to the correct CA cert |
| `certificate has expired` | Re-run `bash packages/storage-remote/scripts/generate-neo4j-certs.sh` |
| Connection timeout | Check server firewall rules and Bolt TLS listener settings |
| mTLS tests skipped | Verify all mTLS env vars are set and certificate files exist |

#!/usr/bin/env python3
"""Export compact per-minute worst-case trace duration buckets for RCAEval.

Usage:
  python3 scripts/export-rcaeval-traces.py <dataset_dir> <cases_parquet> <out_json> [suite] [edges_json]

Output JSON:
  { "<case_id>": { "<service>": [[bucket_timestamp_ms, max_duration, span_count], ...] } }

Each span is aggregated into its UTC-minute bucket with the maximum duration
(ms) and the number of spans. Cases without a traces.parquet file are omitted.

When `edges_json` is given, the script also writes the directed service call
topology. Edges are inferred from gRPC operation paths (for example
`hipstershop.CartService/GetCart` owned by `frontend` becomes the edge
`frontend -> cartservice`); when a case has no gRPC operation paths, edges
are derived from the parentSpanID hierarchy across services (parent service
-> child service). The output shape is the same for both sources:

  { "<case_id>": [["<caller>", "<callee>"], ...] }
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


GRPC_PEER = re.compile(r'(?:^|[./])([A-Z][A-Za-z0-9]*)Service/[A-Za-z0-9_]+')


def extract_edges(tr: pd.DataFrame) -> list[list[str]]:
    """Infer directed service call edges from gRPC operation names."""
    if 'operationName' not in tr.columns:
        return []
    edges: set[tuple[str, str]] = set()
    pairs = tr[['serviceName', 'operationName']].drop_duplicates()
    for service, op in pairs.itertuples(index=False):
        op_text = str(op)
        if op_text.startswith('opentelemetry.'):
            continue
        match = GRPC_PEER.search(op_text)
        if not match:
            continue
        peer = match.group(1).lower() + 'service'
        caller = str(service)
        if peer != caller:
            edges.add((caller, peer))
    return [list(edge) for edge in sorted(edges)]


def extract_parent_edges(tr: pd.DataFrame) -> list[list[str]]:
    """Infer directed service call edges from parentSpanID linkage."""
    needed = {'traceID', 'spanID', 'parentSpanID', 'serviceName'}
    if not needed.issubset(tr.columns):
        return []
    spans = tr[['traceID', 'spanID', 'serviceName']].dropna()
    children = tr[['traceID', 'parentSpanID', 'serviceName']].dropna()
    if spans.empty or children.empty:
        return []
    parent_map = spans.drop_duplicates(['traceID', 'spanID']).set_index(
        ['traceID', 'spanID'])['serviceName']
    keys = pd.MultiIndex.from_arrays([children['traceID'], children['parentSpanID']])
    parent_services = pd.Series(
        parent_map.reindex(keys).to_numpy(), index=children.index)
    child_services = children['serviceName']
    mask = parent_services.notna() & child_services.notna() & (parent_services != child_services)
    edges = set(zip(parent_services[mask].astype(str), child_services[mask].astype(str)))
    return [list(edge) for edge in sorted(edges)]


def export(dataset_dir: str, cases_file: str, out_json: str, suite: str | None = None,
           edges_json: str | None = None) -> None:
    cases_path = cases_file if os.path.isabs(cases_file) else os.path.join(dataset_dir, cases_file)
    df = pd.read_parquet(cases_path)
    if suite and suite.lower() != 'all':
        df = df[df['suite'].astype(str) == suite]

    out = {}
    edges_out: dict[str, list[list[str]]] = {}
    with_traces = 0
    with_edges = 0
    grpc_edge_cases = 0
    parent_edge_cases = 0
    for case_id in df['case'].astype(str):
        path = os.path.join(dataset_dir, case_id, 'traces.parquet')
        if not os.path.exists(path):
            continue
        try:
            columns = pq.read_schema(path).names
            selected = ['serviceName', 'duration', 'startTimeMillis']
            has_op = 'operationName' in columns
            if has_op:
                selected.append('operationName')
            tr = pd.read_parquet(path, columns=selected)
        except Exception:
            continue
        tr = tr.dropna(subset=['serviceName', 'duration', 'startTimeMillis'])
        if len(tr) == 0:
            continue
        if edges_json:
            edges = extract_edges(tr) if has_op else []
            if edges:
                grpc_edge_cases += 1
            else:
                # Parent linkage is only read for cases without gRPC edges,
                # keeping the heavy span ID columns out of the common path.
                if all(c in columns for c in ('traceID', 'spanID', 'parentSpanID')):
                    try:
                        parents = pd.read_parquet(
                            path, columns=['serviceName', 'traceID', 'spanID', 'parentSpanID'])
                        edges = extract_parent_edges(parents)
                    except Exception:
                        edges = []
                if edges:
                    parent_edge_cases += 1
            if edges:
                edges_out[case_id] = edges
                with_edges += 1
        tr['bucket'] = (tr['startTimeMillis'].astype('int64') // 60000) * 60000
        grouped = tr.groupby(['serviceName', 'bucket'])['duration'].agg(['max', 'size'])
        buckets: dict[str, list] = {}
        for (service, bucket), row in grouped.iterrows():
            buckets.setdefault(str(service), []).append(
                [int(bucket), float(row['max']), int(row['size'])]
            )
        for series in buckets.values():
            series.sort(key=lambda x: x[0])
        out[case_id] = buckets
        with_traces += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    summary = {'casesWithTraces': with_traces, 'totalCases': int(len(df)), 'out': out_json}
    if edges_json:
        os.makedirs(os.path.dirname(os.path.abspath(edges_json)), exist_ok=True)
        with open(edges_json, 'w') as f:
            json.dump(edges_out, f, separators=(',', ':'))
        summary['casesWithEdges'] = with_edges
        summary['edgesBySource'] = {'grpc': grpc_edge_cases, 'parentSpan': parent_edge_cases}
        summary['edgesOut'] = edges_json
    print(json.dumps(summary))


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    export(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None,
        sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None,
    )

#!/usr/bin/env python3
"""Export compact per-minute worst-case trace duration buckets for RCAEval.

Usage:
  python3 scripts/export-rcaeval-traces.py <dataset_dir> <cases_parquet> <out_json> [suite] [edges_json] [operations_json]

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

When `operations_json` is given, the script also writes operation-level call
tree buckets matching `bucketTraceOperations`: a span with at least one child
owned by a different service is a client call whose network time (duration
minus summed different-service child durations) is attributed to the callee
chosen by the longest child span, keyed by the client operation name; every
other span contributes its self time (duration minus summed child durations)
to its own service and operation. Bucket rows are
`[bucket_timestamp_ms, self_duration_sum_ms, self_span_count,
network_duration_sum_ms, network_span_count]`:

  { "<case_id>": { "<service>": { "<operation>": [[ts, selfSum, selfCount, netSum, netCount], ...] } } }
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


def extract_operation_buckets(tr: pd.DataFrame) -> dict[str, dict[str, list]]:
    """Aggregate spans into per-service, per-operation call-tree buckets."""
    n = len(tr)
    if n == 0:
        return {}
    service = tr['serviceName'].astype(str).to_numpy()
    duration = tr['duration'].astype('float64').to_numpy()
    start = tr['startTimeMillis'].astype('float64').to_numpy()
    op_series = tr['operationName'] if 'operationName' in tr.columns else pd.Series([''] * n)
    operation = op_series.fillna('').astype(str).to_numpy()
    trace = tr['traceID'].fillna('').astype(str).to_numpy() if 'traceID' in tr.columns else np.full(n, '')
    span = tr['spanID'].fillna('').astype(str).to_numpy() if 'spanID' in tr.columns else np.full(n, '')
    parent = (tr['parentSpanID'].fillna('').astype(str).to_numpy()
              if 'parentSpanID' in tr.columns else np.full(n, ''))

    indexes = np.arange(n)
    has_span = span != ''
    span_keys = np.where(has_span, np.char.add(np.char.add(trace, '\u0000'), span), '')
    key_frame = pd.DataFrame({'key': span_keys[has_span], 'idx': indexes[has_span]})
    first = key_frame.drop_duplicates('key', keep='first')
    child_mask = has_span & (parent != '')
    parent_keys = pd.Series(np.where(child_mask, np.char.add(np.char.add(trace, '\u0000'), parent), ''),
                            index=indexes)
    mapped = parent_keys.map(first.set_index('key')['idx'])
    matched = child_mask & mapped.notna().to_numpy()
    parent_idx = np.full(n, -1, dtype='int64')
    parent_idx[matched] = mapped[matched].astype('int64').to_numpy()

    same_mask = matched & (service == service[np.where(matched, parent_idx, 0)])
    diff_mask = matched & ~same_mask
    same_sum = np.bincount(parent_idx[same_mask], weights=duration[same_mask],
                           minlength=n) if same_mask.any() else np.zeros(n)
    diff_sum = np.bincount(parent_idx[diff_mask], weights=duration[diff_mask],
                           minlength=n) if diff_mask.any() else np.zeros(n)

    callee = np.full(n, '', dtype=object)
    if diff_mask.any():
        diff = pd.DataFrame({
            'parent': parent_idx[diff_mask],
            'duration': duration[diff_mask],
            'service': service[diff_mask],
        })
        diff = diff.sort_values(['parent', 'duration', 'service'], ascending=[True, False, True],
                                kind='mergesort')
        best = diff.drop_duplicates('parent', keep='first')
        callee[best['parent'].to_numpy()] = best['service'].to_numpy()

    buckets = (np.floor(start / 60000.0) * 60000.0).astype('int64')
    call_mask = callee != ''
    self_mask = ~call_mask
    self_values = np.maximum(0.0, duration - (same_sum + diff_sum))
    net_values = np.maximum(0.0, duration - diff_sum)

    frames = []
    if self_mask.any():
        frames.append(pd.DataFrame({
            'service': service[self_mask],
            'operation': operation[self_mask],
            'bucket': buckets[self_mask],
            'selfSum': self_values[self_mask],
            'selfCount': np.ones(int(self_mask.sum()), dtype='int64'),
            'netSum': np.zeros(int(self_mask.sum()), dtype='float64'),
            'netCount': np.zeros(int(self_mask.sum()), dtype='int64'),
        }))
    if call_mask.any():
        frames.append(pd.DataFrame({
            'service': callee[call_mask],
            'operation': operation[call_mask],
            'bucket': buckets[call_mask],
            'selfSum': np.zeros(int(call_mask.sum()), dtype='float64'),
            'selfCount': np.zeros(int(call_mask.sum()), dtype='int64'),
            'netSum': net_values[call_mask],
            'netCount': np.ones(int(call_mask.sum()), dtype='int64'),
        }))
    if not frames:
        return {}
    all_rows = pd.concat(frames, ignore_index=True)
    grouped = all_rows.groupby(['service', 'operation', 'bucket'], sort=False).agg(
        selfSum=('selfSum', 'sum'),
        selfCount=('selfCount', 'sum'),
        netSum=('netSum', 'sum'),
        netCount=('netCount', 'sum'),
    ).reset_index()

    out: dict[str, dict[str, list]] = {}
    for row in grouped.itertuples(index=False):
        service_map = out.setdefault(str(row.service), {})
        service_map.setdefault(str(row.operation), []).append([
            int(row.bucket),
            float(row.selfSum),
            int(row.selfCount),
            float(row.netSum),
            int(row.netCount),
        ])
    for service_map in out.values():
        for series in service_map.values():
            series.sort(key=lambda item: item[0])
    return {service: {op: service_map[op] for op in sorted(service_map)}
            for service, service_map in sorted(out.items())}


def export(dataset_dir: str, cases_file: str, out_json: str, suite: str | None = None,
           edges_json: str | None = None, operations_json: str | None = None) -> None:
    cases_path = cases_file if os.path.isabs(cases_file) else os.path.join(dataset_dir, cases_file)
    df = pd.read_parquet(cases_path)
    if suite and suite.lower() != 'all':
        df = df[df['suite'].astype(str) == suite]

    out = {}
    edges_out: dict[str, list[list[str]]] = {}
    operations_out: dict[str, dict[str, dict[str, list]]] = {}
    with_traces = 0
    with_operations = 0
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
            if operations_json:
                selected.extend([c for c in ('traceID', 'spanID', 'parentSpanID') if c in columns])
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
        if operations_json:
            clean = tr[
                (tr['serviceName'].astype(str).str.len() > 0)
                & np.isfinite(tr['duration'].to_numpy(dtype='float64'))
                & (tr['duration'].to_numpy(dtype='float64') >= 0)
                & np.isfinite(tr['startTimeMillis'].to_numpy(dtype='float64'))
            ]
            try:
                operations_out[case_id] = extract_operation_buckets(clean)
                with_operations += 1
            except Exception:
                pass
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
    if operations_json:
        os.makedirs(os.path.dirname(os.path.abspath(operations_json)), exist_ok=True)
        with open(operations_json, 'w') as f:
            json.dump(operations_out, f, separators=(',', ':'))
        summary['casesWithOperations'] = with_operations
        summary['operationsOut'] = operations_json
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
        sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else None,
    )

#!/usr/bin/env python3
"""Export compact per-minute worst-case trace duration buckets for RCAEval.

Usage:
  python3 scripts/export-rcaeval-traces.py <dataset_dir> <cases_parquet> <out_json> [suite]

Output JSON:
  { "<case_id>": { "<service>": [[bucket_timestamp_ms, max_duration, span_count], ...] } }

Each span is aggregated into its UTC-minute bucket with the maximum duration
(ms) and the number of spans. Cases without a traces.parquet file are omitted.
"""
import json
import os
import sys

import numpy as np
import pandas as pd


def export(dataset_dir: str, cases_file: str, out_json: str, suite: str | None = None) -> None:
    cases_path = cases_file if os.path.isabs(cases_file) else os.path.join(dataset_dir, cases_file)
    df = pd.read_parquet(cases_path)
    if suite and suite.lower() != 'all':
        df = df[df['suite'].astype(str) == suite]

    out = {}
    with_traces = 0
    for case_id in df['case'].astype(str):
        path = os.path.join(dataset_dir, case_id, 'traces.parquet')
        if not os.path.exists(path):
            continue
        try:
            tr = pd.read_parquet(path, columns=['serviceName', 'duration', 'startTimeMillis'])
        except Exception:
            continue
        tr = tr.dropna(subset=['serviceName', 'duration', 'startTimeMillis'])
        if len(tr) == 0:
            continue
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
    print(json.dumps({'casesWithTraces': with_traces, 'totalCases': int(len(df)), 'out': out_json}))


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    export(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)

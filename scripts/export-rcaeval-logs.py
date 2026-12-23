#!/usr/bin/env python3
"""Export RCAEval raw log entries into per-case compact JSON arrays.

Usage:
  python3 scripts/export-rcaeval-logs.py <dataset_dir> <cases_parquet> <out_dir> [suite]

Each case with a ``logs.parquet`` file becomes ``<out_dir>/<case_id>.json``
containing ``[[timestampMs, service, message], ...]``. Messages are truncated
to 400 characters (the deterministic template normalizer only inspects 160)
to keep the cached files compact. Cases without logs are skipped.
"""
import json
import os
import sys

import pandas as pd


def export(dataset_dir: str, cases_file: str, out_dir: str, suite: str | None = None) -> None:
    cases_path = cases_file if os.path.isabs(cases_file) else os.path.join(dataset_dir, cases_file)
    df = pd.read_parquet(cases_path)
    if suite and suite.lower() != 'all':
        df = df[df['suite'].astype(str).str.upper() == suite.upper()]

    os.makedirs(out_dir, exist_ok=True)
    written = 0
    total_rows = 0
    for case_id in df['case'].astype(str):
        logs_path = os.path.join(dataset_dir, case_id, 'logs.parquet')
        if not os.path.exists(logs_path):
            continue
        try:
            logs = pd.read_parquet(logs_path, columns=['timestamp', 'container_name', 'message'])
        except Exception:
            continue
        if len(logs) == 0:
            continue
        timestamps = logs['timestamp'].to_numpy(dtype='int64')
        services = logs['container_name'].astype(str).to_numpy()
        messages = logs['message'].fillna('').astype(str).str.slice(0, 400).to_numpy()
        rows = [
            [int(t) * 1000, str(s), str(m)]
            for t, s, m in zip(timestamps, services, messages)
            if s and s != 'nan'
        ]
        out_path = os.path.join(out_dir, f'{case_id}.json')
        with open(out_path, 'w') as handle:
            json.dump(rows, handle, separators=(',', ':'))
        written += 1
        total_rows += len(rows)
        if written % 20 == 0:
            print(json.dumps({'exportedCases': written, 'rows': total_rows}), flush=True)

    print(json.dumps({'casesWithLogs': written, 'totalCases': int(len(df)), 'rows': total_rows, 'outDir': out_dir}))


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    export(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4] if len(sys.argv) > 4 else None,
    )

"""Save and load benchmark results in JSON/CSV."""
from __future__ import annotations
import csv
import json
import os
from typing import List, Dict


def save_json(data: dict, path: str, indent: int = 2):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=indent, default=str)


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def save_csv(rows: List[Dict], path: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def results_to_csv_rows(results: List) -> List[Dict]:
    """Flatten TaskResult list to a list of flat dicts for CSV export."""
    rows = []
    for r in results:
        row = {
            'sample_id':    r.sample_id,
            'strategy':     r.strategy,
            'model':        r.model,
            'question':     r.question[:120],
            'ground_truth': (r.ground_truth or '')[:80],
            'prediction':   r.prediction[:120],
            'latency_ms':   round(r.latency_ms, 1),
        }
        row.update(r.scores)
        rows.append(row)
    return rows


def merge_reports(paths: List[str]) -> dict:
    """Merge multiple JSON result files into a single report."""
    all_results = []
    for p in paths:
        data = load_json(p)
        all_results.extend(data.get('results', []))
    return {'n_total': len(all_results), 'results': all_results}

"""
Analyse error patterns in benchmark results.

Usage:
  python scripts/analyze_errors.py \
      --results results/run.json \
      --out results/error_analysis.json
"""
from __future__ import annotations
import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils.result_store import load_json, save_json
from src.utils.visualization import plot_error_distribution


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results', required=True)
    p.add_argument('--out',     default='results/error_analysis.json')
    p.add_argument('--plot',    default='results/plots/error_distribution.png')
    return p.parse_args()


def classify_error(r: dict) -> str:
    pred = (r.get('prediction') or '').lower().strip()
    gt   = (r.get('ground_truth') or '').lower().strip()
    if not pred or len(pred) < 2:
        return 'no_answer'
    if not gt:
        return 'correct'
    if gt in pred or pred in gt:
        return 'correct'
    # Check overlap
    pred_words = set(pred.split())
    gt_words   = set(gt.split())
    overlap    = len(pred_words & gt_words)
    if overlap >= max(1, len(gt_words) * 0.5):
        return 'partial'
    return 'wrong_answer'


def main():
    args = parse_args()
    data = load_json(args.results)

    results = data.get('results', [])
    if not results:
        print('No results found.')
        return

    type_counts: dict = defaultdict(int)
    strategy_errors: dict = defaultdict(lambda: defaultdict(int))

    for r in results:
        etype = classify_error(r)
        type_counts[etype] += 1
        strategy_errors[r.get('strategy', 'unknown')][etype] += 1

    total = len(results)
    dist  = {k: round(v / total, 3) for k, v in type_counts.items()}
    acc   = round(type_counts.get('correct', 0) / total, 4)

    print(f'\n── Error Analysis ({total} samples) ──────────────────────────')
    print(f'  Overall accuracy : {acc:.4f}')
    for etype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f'  {etype:20s}: {count:4d}  ({dist[etype]*100:.1f}%)')

    print('\nPer-strategy breakdown:')
    for strat, counts in strategy_errors.items():
        strat_total = sum(counts.values())
        strat_acc   = round(counts.get('correct', 0) / max(strat_total, 1), 4)
        print(f'  {strat:22s}  acc={strat_acc:.4f}  '
              + '  '.join(f'{k}={v}' for k, v in counts.items()))

    analysis = {
        'n_samples':          total,
        'accuracy':           acc,
        'error_distribution': dist,
        'per_strategy':       {
            s: {k: v for k, v in c.items()}
            for s, c in strategy_errors.items()
        },
    }
    save_json(analysis, args.out)
    print(f'\nSaved error analysis → {args.out}')

    plot_error_distribution(dist, path=args.plot)
    print(f'Saved error plot → {args.plot}')


if __name__ == '__main__':
    main()

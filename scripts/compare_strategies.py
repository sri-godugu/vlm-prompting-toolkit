"""
Compare prompting strategies across tasks and models, then render plots.

Usage:
  python scripts/compare_strategies.py \
      --results-dir results/ \
      --out-dir results/comparison_plots
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils.result_store import load_json
from src.utils.visualization import (
    plot_strategy_comparison,
    plot_multi_metric_radar,
    plot_latency_vs_accuracy,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', default='results')
    p.add_argument('--out-dir',     default='results/plots')
    p.add_argument('--metric',      default='vqa_accuracy')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Load all strategy_comparison.json files
    files = glob.glob(os.path.join(args.results_dir, '**', 'strategy_comparison.json'),
                       recursive=True)
    if not files:
        print('No strategy_comparison.json files found.')
        return

    for path in files:
        comp  = load_json(path)
        label = os.path.basename(os.path.dirname(path))

        # Bar chart
        metric = args.metric
        if comp and metric not in list(comp.values())[0].get('scores', {}):
            metric = list(list(comp.values())[0]['scores'].keys())[0]

        plot_strategy_comparison(
            comp, metric=metric,
            title=f'Strategy Comparison — {label}',
            path=os.path.join(args.out_dir, f'{label}_bar.png'))
        print(f'Saved bar chart for {label}')

        # Radar chart (if multiple metrics)
        all_metrics = list(list(comp.values())[0]['scores'].keys())
        if len(all_metrics) >= 3:
            plot_multi_metric_radar(
                comp, metrics=all_metrics,
                title=f'Multi-Metric Radar — {label}',
                path=os.path.join(args.out_dir, f'{label}_radar.png'))
            print(f'Saved radar chart for {label}')

        # Latency vs accuracy
        plot_latency_vs_accuracy(
            comp, metric=metric,
            path=os.path.join(args.out_dir, f'{label}_latency.png'))
        print(f'Saved latency plot for {label}')


if __name__ == '__main__':
    main()

"""Visualization utilities for benchmark results."""
from __future__ import annotations
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_strategy_comparison(comparison: Dict[str, dict],
                               metric: str = 'vqa_accuracy',
                               title: str = 'Prompting Strategy Comparison',
                               path: str = None):
    """Bar chart comparing strategies on a single metric."""
    strategies = list(comparison.keys())
    values     = [comparison[s]['scores'].get(metric, 0) for s in strategies]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = plt.cm.Set2(np.linspace(0, 1, len(strategies)))
    bars    = ax.bar(strategies, values, color=colors, edgecolor='white', linewidth=1.2)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.set_ylim(0, min(max(values) * 1.2, 1.05))
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=20, ha='right', fontsize=9)
    plt.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        plt.savefig(path, dpi=150)
        plt.close()
    return fig


def plot_multi_metric_radar(comparison: Dict[str, dict],
                              metrics: List[str],
                              title: str = 'Strategy Radar Chart',
                              path: str = None):
    """Radar / spider chart for multiple metrics across strategies."""
    n_metrics  = len(metrics)
    angles     = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles    += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'polar': True})
    colors  = plt.cm.tab10(np.linspace(0, 1, len(comparison)))

    for (strat, data), color in zip(comparison.items(), colors):
        vals  = [data['scores'].get(m, 0) for m in metrics]
        vals += vals[:1]
        ax.plot(angles, vals, '-o', label=strat, color=color, linewidth=2)
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_thetagrids(np.degrees(angles[:-1]),
                       [m.replace('_', '\n') for m in metrics], fontsize=9)
    ax.set_title(title, fontsize=13, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
    return fig


def plot_latency_vs_accuracy(comparison: Dict[str, dict],
                               metric: str = 'vqa_accuracy',
                               path: str = None):
    """Scatter plot: latency vs. accuracy per strategy."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors  = plt.cm.Set1(np.linspace(0, 1, len(comparison)))

    for (strat, data), color in zip(comparison.items(), colors):
        acc     = data['scores'].get(metric, 0)
        lat     = data.get('mean_latency_ms', 0)
        ax.scatter(lat, acc, s=120, color=color, zorder=3, label=strat)
        ax.annotate(strat, (lat, acc), textcoords='offset points',
                    xytext=(5, 5), fontsize=8)

    ax.set_xlabel('Mean Latency (ms)', fontsize=11)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11)
    ax.set_title('Accuracy vs. Latency Trade-off', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        plt.savefig(path, dpi=150)
        plt.close()
    return fig


def plot_error_distribution(error_dist: Dict[str, float],
                              title: str = 'Error Type Distribution',
                              path: str = None):
    """Pie chart of error types."""
    labels = list(error_dist.keys())
    sizes  = list(error_dist.values())
    colors = ['#4CAF50', '#F44336', '#FF9800', '#2196F3', '#9C27B0'][:len(labels)]

    fig, ax = plt.subplots(figsize=(7, 6))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=140,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
    for t in autotexts:
        t.set_fontsize(9)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        plt.savefig(path, dpi=150)
        plt.close()
    return fig

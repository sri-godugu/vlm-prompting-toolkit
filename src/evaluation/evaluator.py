"""
Main evaluation pipeline.

Runs one or more (model, strategy, task, dataset) combinations
and produces a structured comparison report.
"""
from __future__ import annotations
import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Optional

from ..tasks.base import TaskSample, TaskResult
from .metrics import aggregate_scores


class BenchmarkEvaluator:
    """
    Orchestrates benchmark runs across multiple models, strategies, and tasks.

    Usage:
        evaluator = BenchmarkEvaluator()
        evaluator.register_model('gpt-4o', model_instance)
        evaluator.register_strategy('zero_shot', strategy_instance)
        evaluator.register_task('vqa', task_instance)
        results = evaluator.run(samples, model_name='gpt-4o',
                                 strategy_name='zero_shot', task_name='vqa')
        evaluator.save_report('results/report.json')
    """

    def __init__(self, out_dir: str = 'results'):
        self.models     = {}
        self.strategies = {}
        self.tasks      = {}
        self.out_dir    = out_dir
        self._all_results: List[TaskResult] = []

    def register_model(self, name: str, model):
        self.models[name] = model

    def register_strategy(self, name: str, strategy):
        self.strategies[name] = strategy

    def register_task(self, name: str, task):
        self.tasks[name] = task

    def run(self, samples: List[TaskSample],
             model_name: str,
             strategy_name: str,
             task_name: str,
             max_samples: Optional[int] = None,
             verbose: bool = True) -> List[TaskResult]:

        model    = self.models[model_name]
        strategy = self.strategies[strategy_name]
        task     = self.tasks[task_name]

        if max_samples:
            samples = samples[:max_samples]

        results = []
        t_start = time.time()
        for i, sample in enumerate(samples):
            try:
                result = task.run(strategy, model, sample, sample_id=i)
                results.append(result)
            except Exception as exc:
                if verbose:
                    print(f'  [!] Sample {i} failed: {exc}')
                continue

            if verbose and (i + 1) % 10 == 0:
                elapsed = time.time() - t_start
                agg = aggregate_scores([r.scores for r in results])
                print(f'  [{i+1}/{len(samples)}] {elapsed:.1f}s  '
                      + '  '.join(f'{k}={v:.3f}' for k, v in agg.items()))

        self._all_results.extend(results)
        return results

    def compare_strategies(self, samples: List[TaskSample],
                            model_name: str,
                            strategy_names: List[str],
                            task_name: str,
                            max_samples: Optional[int] = None) -> Dict:
        comparison = {}
        for strat_name in strategy_names:
            print(f'\n── Strategy: {strat_name} ──')
            results = self.run(samples, model_name, strat_name,
                                task_name, max_samples, verbose=True)
            agg = aggregate_scores([r.scores for r in results])
            comparison[strat_name] = {
                'scores':     agg,
                'n_samples':  len(results),
                'mean_latency_ms': round(
                    sum(r.latency_ms for r in results) / max(len(results), 1), 2),
            }
        return comparison

    def save_report(self, path: str, extra: dict = None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        report = {
            'n_total': len(self._all_results),
            'results': [
                {
                    'sample_id':    r.sample_id,
                    'strategy':     r.strategy,
                    'model':        r.model,
                    'question':     r.question,
                    'ground_truth': r.ground_truth,
                    'prediction':   r.prediction[:200],  # truncate for readability
                    'scores':       r.scores,
                    'latency_ms':   r.latency_ms,
                }
                for r in self._all_results
            ],
        }
        if extra:
            report.update(extra)
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'Saved report → {path}')

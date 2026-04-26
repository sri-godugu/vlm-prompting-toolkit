"""
Run a single task with a single model and strategy.

Usage:
  python scripts/run_task.py \
      --model gpt-4o \
      --strategy chain_of_thought \
      --task vqa \
      --dataset vqa_v2 --data-root /data/vqa_v2 \
      --n-samples 50 \
      --out results/run.json
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models.registry import build_model
from src.evaluation.evaluator import BenchmarkEvaluator
from src.evaluation.metrics import aggregate_scores
from src.utils.result_store import save_json, save_csv, results_to_csv_rows


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model',     required=True)
    p.add_argument('--strategy',  required=True,
                   choices=['zero_shot', 'few_shot', 'chain_of_thought',
                            'structured_json', 'self_consistency',
                            'role_based', 'prompt_ensemble'])
    p.add_argument('--task',      required=True,
                   choices=['vqa', 'gqa', 'vizwiz', 'captioning',
                            'scene', 'objects', 'comparison'])
    p.add_argument('--dataset',   required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--n-samples', type=int, default=50)
    p.add_argument('--out',       default='results/run.json')
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--verbose',   action='store_true')
    return p.parse_args()


def build_strategy(name):
    from src.prompts.zero_shot import ZeroShotStrategy
    from src.prompts.few_shot import FewShotStrategy, FewShotExample
    from src.prompts.chain_of_thought import ChainOfThoughtStrategy
    from src.prompts.structured_json import StructuredJSONStrategy, VQA_SCHEMA
    from src.prompts.self_consistency import SelfConsistencyStrategy
    from src.prompts.role_based import RoleBasedStrategy
    from src.prompts.ensembling import PromptEnsembleStrategy, VQA_TEMPLATES

    mapping = {
        'zero_shot':        ZeroShotStrategy(),
        'few_shot':         FewShotStrategy([
            FewShotExample('How many objects are there?', '2'),
            FewShotExample('What is the main color?', 'blue'),
        ]),
        'chain_of_thought': ChainOfThoughtStrategy(mode='structured'),
        'structured_json':  StructuredJSONStrategy(VQA_SCHEMA),
        'self_consistency': SelfConsistencyStrategy(ZeroShotStrategy(), n_samples=5),
        'role_based':       RoleBasedStrategy(role='vision_expert'),
        'prompt_ensemble':  PromptEnsembleStrategy(VQA_TEMPLATES),
    }
    return mapping[name]


def build_task(name):
    from src.tasks.vqa import VQATask, GQATask, VizWizTask
    from src.tasks.captioning import CaptioningTask
    from src.tasks.scene_classification import (SceneClassificationTask,
                                                  ObjectReasoningTask,
                                                  FineGrainedComparisonTask)
    mapping = {
        'vqa':        VQATask(),
        'gqa':        GQATask(),
        'vizwiz':     VizWizTask(),
        'captioning': CaptioningTask(),
        'scene':      SceneClassificationTask(),
        'objects':    ObjectReasoningTask(),
        'comparison': FineGrainedComparisonTask(),
    }
    return mapping[name]


def load_samples(dataset, root, n):
    from scripts.run_benchmark import build_dataset
    return build_dataset(dataset, root, n)


def main():
    args     = parse_args()
    model    = build_model(args.model, temperature=args.temperature)
    strategy = build_strategy(args.strategy)
    task     = build_task(args.task)

    evaluator = BenchmarkEvaluator()
    evaluator.register_model(args.model, model)
    evaluator.register_strategy(args.strategy, strategy)
    evaluator.register_task(args.task, task)

    from scripts.run_benchmark import build_dataset
    samples = build_dataset(args.dataset, args.data_root, args.n_samples)
    print(f'Running {args.strategy} on {args.task} [{len(samples)} samples]')

    results = evaluator.run(samples, args.model, args.strategy,
                             args.task, verbose=args.verbose)
    agg = aggregate_scores([r.scores for r in results])

    print('\n── Results ─────────────────────────────────────────────────')
    for k, v in agg.items():
        print(f'  {k:20s}: {v:.4f}')
    print(f'  mean latency     : {sum(r.latency_ms for r in results)/max(len(results),1):.1f} ms')

    evaluator.save_report(args.out, extra={'aggregate': agg})
    save_csv(results_to_csv_rows(results), args.out.replace('.json', '.csv'))


if __name__ == '__main__':
    main()

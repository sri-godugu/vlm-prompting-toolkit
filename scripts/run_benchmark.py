"""
Run a full prompting strategy benchmark across all strategies and tasks.

Usage:
  python scripts/run_benchmark.py \
      --model gpt-4o \
      --dataset vqa_v2 --data-root /data/vqa_v2 \
      --n-samples 200 \
      --out-dir results/gpt4o_vqa
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models.registry import build_model
from src.prompts.zero_shot import ZeroShotStrategy
from src.prompts.few_shot import FewShotStrategy, FewShotExample
from src.prompts.chain_of_thought import ChainOfThoughtStrategy
from src.prompts.structured_json import StructuredJSONStrategy, VQA_SCHEMA
from src.prompts.self_consistency import SelfConsistencyStrategy
from src.prompts.role_based import RoleBasedStrategy
from src.prompts.ensembling import PromptEnsembleStrategy, VQA_TEMPLATES
from src.tasks.vqa import VQATask, GQATask, VizWizTask
from src.tasks.captioning import CaptioningTask
from src.tasks.scene_classification import SceneClassificationTask, ObjectReasoningTask
from src.evaluation.evaluator import BenchmarkEvaluator
from src.utils.result_store import save_json, save_csv, results_to_csv_rows
from src.utils.visualization import plot_strategy_comparison, plot_latency_vs_accuracy


STRATEGIES = {
    'zero_shot':        ZeroShotStrategy(),
    'chain_of_thought': ChainOfThoughtStrategy(mode='structured'),
    'structured_json':  StructuredJSONStrategy(VQA_SCHEMA),
    'role_based':       RoleBasedStrategy(role='vision_expert'),
    'prompt_ensemble':  PromptEnsembleStrategy(VQA_TEMPLATES, aggregation='majority'),
    'few_shot': FewShotStrategy([
        FewShotExample('How many people are in the image?', '3'),
        FewShotExample('What color is the car?', 'red'),
    ]),
}

TASKS = {
    'vqa':         VQATask(),
    'gqa':         GQATask(),
    'vizwiz':      VizWizTask(),
    'captioning':  CaptioningTask(),
    'scene':       SceneClassificationTask(),
    'objects':     ObjectReasoningTask(),
}


def build_dataset(name, root, n):
    if name == 'vqa_v2':
        from src.datasets.vqa_v2 import VQAv2Dataset
        return VQAv2Dataset(root, max_samples=n).subset(n)
    if name == 'gqa':
        from src.datasets.gqa import GQADataset
        return GQADataset(root, max_samples=n).subset(n)
    if name == 'vizwiz':
        from src.datasets.vizwiz import VizWizDataset
        return VizWizDataset(root, max_samples=n).subset(n)
    if name == 'coco':
        from src.datasets.coco import COCOCaptionDataset
        return COCOCaptionDataset(root, max_samples=n).subset(n)
    if name == 'mmbench':
        from src.datasets.mmbench import MMBenchDataset
        return MMBenchDataset(root, max_samples=n).subset(n)
    raise ValueError(f'Unknown dataset: {name}')


def parse_args():
    p = argparse.ArgumentParser(description='Run VLM prompting benchmark')
    p.add_argument('--model',      required=True)
    p.add_argument('--dataset',    required=True,
                   choices=['vqa_v2', 'gqa', 'vizwiz', 'coco', 'mmbench'])
    p.add_argument('--data-root',  required=True)
    p.add_argument('--task',       default='vqa',
                   choices=list(TASKS.keys()))
    p.add_argument('--strategies', nargs='+', default=list(STRATEGIES.keys()))
    p.add_argument('--n-samples',  type=int, default=100)
    p.add_argument('--out-dir',    default='results/benchmark')
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--max-tokens',  type=int, default=256)
    return p.parse_args()


def main():
    args    = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model = build_model(args.model,
                         temperature=args.temperature,
                         max_tokens=args.max_tokens)
    samples = build_dataset(args.dataset, args.data_root, args.n_samples)
    print(f'Loaded {len(samples)} samples from {args.dataset}')

    evaluator = BenchmarkEvaluator(args.out_dir)
    evaluator.register_model(args.model, model)
    for name, task in TASKS.items():
        evaluator.register_task(name, task)
    for name, strat in STRATEGIES.items():
        evaluator.register_strategy(name, strat)

    strategy_names = [s for s in args.strategies if s in STRATEGIES]
    comparison = evaluator.compare_strategies(
        samples, args.model, strategy_names, args.task)

    save_json(comparison, os.path.join(args.out_dir, 'strategy_comparison.json'))
    print('\n── Final comparison ─────────────────────────────────────────')
    for strat, data in comparison.items():
        scores_str = '  '.join(f'{k}={v:.3f}' for k, v in data['scores'].items())
        print(f'  {strat:22s}  {scores_str}  ({data["mean_latency_ms"]:.0f}ms)')

    # Plots
    metric = list(list(comparison.values())[0]['scores'].keys())[0]
    plot_strategy_comparison(
        comparison, metric=metric,
        title=f'{args.model} — {args.task} — {args.dataset}',
        path=os.path.join(args.out_dir, 'strategy_bar.png'))
    plot_latency_vs_accuracy(
        comparison, metric=metric,
        path=os.path.join(args.out_dir, 'latency_vs_accuracy.png'))


if __name__ == '__main__':
    main()

"""Error analysis task — compare model predictions against ground truth."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import re

from .base import BaseTask, TaskSample, TaskResult
from ..evaluation.metrics import normalize_answer


@dataclass
class ErrorRecord:
    sample_id:    int
    question:     str
    ground_truth: str
    prediction:   str
    strategy:     str
    model:        str
    error_type:   str    # correct | wrong_answer | hallucination | no_answer | partial
    severity:     str    # none | low | medium | high
    scores:       dict   = field(default_factory=dict)


ERROR_TYPES = {
    'correct':       'Model answer matches ground truth.',
    'wrong_answer':  'Model gave a confident but incorrect answer.',
    'hallucination': 'Model described objects or details not present.',
    'no_answer':     'Model refused to answer or returned empty/vague response.',
    'partial':       'Model answer is partially correct.',
}


class ErrorAnalysisTask(BaseTask):
    """
    Wraps any other task and classifies errors in model predictions.
    Useful for identifying systematic failure patterns across strategies.
    """

    name = 'error_analysis'

    def __init__(self, base_task: BaseTask):
        self.base_task = base_task

    def build_question(self, sample: TaskSample) -> str:
        return self.base_task.build_question(sample)

    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        return self.base_task.score(prediction, ground_truth, sample)

    def classify_error(self, result: TaskResult) -> ErrorRecord:
        pred = normalize_answer(result.prediction)
        gt   = normalize_answer(result.ground_truth or '')

        if not pred or len(pred) < 3:
            etype, severity = 'no_answer', 'high'
        elif gt and gt in pred:
            etype, severity = 'correct', 'none'
        elif gt and pred and _partial_match(pred, gt):
            etype, severity = 'partial', 'low'
        elif gt and pred:
            etype = 'wrong_answer'
            severity = 'medium' if _semantically_close(pred, gt) else 'high'
        else:
            etype, severity = 'correct', 'none'   # no GT to compare

        return ErrorRecord(
            sample_id=result.sample_id,
            question=result.question,
            ground_truth=result.ground_truth or '',
            prediction=result.prediction,
            strategy=result.strategy,
            model=result.model,
            error_type=etype,
            severity=severity,
            scores=result.scores,
        )

    def analyse_batch(self, results: List[TaskResult]) -> dict:
        records = [self.classify_error(r) for r in results]
        total   = len(records)

        type_counts = {}
        for r in records:
            type_counts[r.error_type] = type_counts.get(r.error_type, 0) + 1

        severity_counts = {}
        for r in records:
            severity_counts[r.severity] = severity_counts.get(r.severity, 0) + 1

        accuracy = type_counts.get('correct', 0) / max(total, 1)

        return {
            'total':            total,
            'accuracy':         round(accuracy, 4),
            'error_type_dist':  {k: round(v/total, 3) for k, v in type_counts.items()},
            'severity_dist':    {k: round(v/total, 3) for k, v in severity_counts.items()},
            'records':          records,
        }


def _partial_match(pred: str, gt: str) -> bool:
    gt_words = set(gt.split())
    pred_words = set(pred.split())
    overlap = len(gt_words & pred_words)
    return overlap >= max(1, len(gt_words) * 0.5)


def _semantically_close(pred: str, gt: str) -> bool:
    pred_words = set(pred.split())
    gt_words   = set(gt.split())
    overlap = len(pred_words & gt_words)
    return overlap > 0

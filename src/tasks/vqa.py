"""Visual Question Answering task."""
from __future__ import annotations
import re
from typing import Dict, Optional
from .base import BaseTask, TaskSample
from ..evaluation.metrics import vqa_accuracy, exact_match, normalize_answer


class VQATask(BaseTask):
    """
    Answer a free-form question about an image.
    Evaluated with VQA accuracy (soft-match against multiple answer candidates).
    """

    name = 'vqa'

    def build_question(self, sample: TaskSample) -> str:
        return sample.question

    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        if not ground_truth:
            return {}
        # ground_truth may be pipe-separated list (VQA v2 has 10 answers)
        gt_answers = [a.strip() for a in ground_truth.split('|')]
        pred_norm  = normalize_answer(prediction)
        return {
            'vqa_accuracy': vqa_accuracy(pred_norm, gt_answers),
            'exact_match':  float(exact_match(pred_norm, gt_answers)),
        }


class GQATask(VQATask):
    """GQA compositional reasoning — same interface as VQA."""
    name = 'gqa'

    def build_question(self, sample: TaskSample) -> str:
        return f'{sample.question}\nAnswer with a single word or short phrase.'


class VizWizTask(VQATask):
    """VizWiz real-world VQA — adds 'unanswerable' class handling."""
    name = 'vizwiz'
    UNANSWERABLE = 'unanswerable'

    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        if not ground_truth:
            return {}
        gt_answers = [a.strip() for a in ground_truth.split('|')]
        pred_norm  = normalize_answer(prediction)

        # VizWiz: if >5 of 10 annotators say unanswerable, mark as such
        is_unans = sum(1 for a in gt_answers if a == self.UNANSWERABLE) > len(gt_answers) / 2
        scores   = super().score(prediction, ground_truth, sample)
        scores['is_unanswerable_gt'] = float(is_unans)
        scores['pred_unanswerable']  = float(self.UNANSWERABLE in pred_norm)
        return scores

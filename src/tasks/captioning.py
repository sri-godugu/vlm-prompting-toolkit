"""Image captioning task."""
from __future__ import annotations
from typing import Dict, Optional
from .base import BaseTask, TaskSample
from ..evaluation.metrics import bleu_score, meteor_score, rouge_l


class CaptioningTask(BaseTask):
    """
    Generate a free-form caption and evaluate with BLEU-4, METEOR, ROUGE-L.
    Ground truth may be a single reference or pipe-separated multiple references.
    """

    name = 'captioning'

    def __init__(self, detail_level: str = 'detailed'):
        assert detail_level in ('brief', 'detailed', 'comprehensive')
        self.detail_level = detail_level

    def build_question(self, sample: TaskSample) -> str:
        if self.detail_level == 'brief':
            return 'Describe this image briefly in one sentence.'
        if self.detail_level == 'comprehensive':
            return ('Provide a comprehensive description of this image, including '
                    'objects, their attributes, relationships, background, '
                    'lighting, and any notable details.')
        return 'Describe this image in detail.'

    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        if not ground_truth:
            return {}
        refs = [r.strip() for r in ground_truth.split('|')]
        return {
            'bleu4':   bleu_score(prediction, refs, n=4),
            'bleu1':   bleu_score(prediction, refs, n=1),
            'meteor':  meteor_score(prediction, refs),
            'rouge_l': rouge_l(prediction, refs[0]),
        }

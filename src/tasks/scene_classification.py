"""Scene classification and object reasoning tasks."""
from __future__ import annotations
import re
from typing import Dict, List, Optional
from .base import BaseTask, TaskSample
from ..evaluation.metrics import normalize_answer


class SceneClassificationTask(BaseTask):
    """
    Classify the scene (indoor / outdoor / urban / natural / etc.).
    Evaluated with exact-match accuracy after normalization.
    """

    name = 'scene_classification'

    INDOOR_OUTDOOR_Q  = 'Is this scene indoor or outdoor? Answer with one word: "indoor" or "outdoor".'
    FINE_GRAINED_Q    = ('Classify this scene into one of: urban street, indoor room, '
                          'natural landscape, industrial, transportation, crowd, or other. '
                          'Answer with the category name only.')

    def __init__(self, mode: str = 'indoor_outdoor'):
        assert mode in ('indoor_outdoor', 'fine_grained', 'custom')
        self.mode = mode

    def build_question(self, sample: TaskSample) -> str:
        if sample.question:
            return sample.question
        return (self.INDOOR_OUTDOOR_Q if self.mode == 'indoor_outdoor'
                else self.FINE_GRAINED_Q)

    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        if not ground_truth:
            return {}
        pred = normalize_answer(prediction.split('.')[0])   # take first sentence
        gt   = normalize_answer(ground_truth)
        return {
            'accuracy': float(pred == gt or gt in pred),
        }


class ObjectReasoningTask(BaseTask):
    """
    Identify objects in the image and reason about their use.
    Evaluated with precision / recall of mentioned objects.
    """

    name = 'object_reasoning'

    def build_question(self, sample: TaskSample) -> str:
        if sample.question:
            return sample.question
        return ('List all the significant objects you can see in this image. '
                'For each object, briefly describe what it is being used for or '
                'what purpose it likely serves in this scene.')

    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        if not ground_truth:
            return {}
        gt_objects   = {normalize_answer(o) for o in ground_truth.split('|')}
        pred_lower   = prediction.lower()
        tp = sum(1 for obj in gt_objects if obj in pred_lower)
        precision = tp / max(len(prediction.split()), 1)   # rough proxy
        recall    = tp / max(len(gt_objects), 1)
        f1        = (2 * precision * recall / max(precision + recall, 1e-9))
        return {
            'object_recall':    round(recall, 4),
            'object_precision': round(precision, 4),
            'object_f1':        round(f1, 4),
        }


class FineGrainedComparisonTask(BaseTask):
    """
    Compare two images on a given attribute (more dangerous, cleaner, etc.).
    Expects the question to specify the comparison; ground truth is 'A' or 'B'.
    """

    name = 'comparison'

    def build_question(self, sample: TaskSample) -> str:
        q = sample.question or 'Which image looks more organized?'
        return (f'{q}\nRespond with only "A" or "B" followed by a brief explanation.')

    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        if not ground_truth:
            return {}
        first_word = prediction.strip().split()[0].upper().rstrip('.,;:') if prediction.strip() else ''
        correct    = first_word in ('A', 'B') and first_word == ground_truth.strip().upper()
        return {'accuracy': float(correct)}

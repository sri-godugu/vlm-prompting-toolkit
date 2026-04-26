"""Abstract task interface."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from pathlib import Path


@dataclass
class TaskSample:
    image:     Union[str, Path]        # path to image file
    question:  str                     # the question / prompt for this sample
    answer:    Optional[str] = None    # ground truth (None for open-ended)
    metadata:  dict = field(default_factory=dict)


@dataclass
class TaskResult:
    sample_id:    int
    question:     str
    ground_truth: Optional[str]
    prediction:   str
    strategy:     str
    model:        str
    latency_ms:   float
    scores:       dict = field(default_factory=dict)   # metric_name → value
    metadata:     dict = field(default_factory=dict)


class BaseTask(ABC):
    """A task defines how to evaluate model responses for a given objective."""

    name: str = 'base'

    @abstractmethod
    def build_question(self, sample: TaskSample) -> str:
        """Convert a TaskSample into the question string sent to the prompt strategy."""

    @abstractmethod
    def score(self, prediction: str,
               ground_truth: Optional[str],
               sample: TaskSample) -> Dict[str, float]:
        """Return a dict of metric_name → score for one prediction."""

    def run(self, strategy, model,
             sample: TaskSample, sample_id: int = 0) -> TaskResult:
        """Run the full pipeline for one sample."""
        question     = self.build_question(sample)
        prompt_result = strategy.run(model, sample.image, question)
        scores       = self.score(prompt_result.response, sample.answer, sample)

        return TaskResult(
            sample_id=sample_id,
            question=question,
            ground_truth=sample.answer,
            prediction=prompt_result.response,
            strategy=strategy.name,
            model=prompt_result.model,
            latency_ms=prompt_result.latency_ms,
            scores=scores,
            metadata=prompt_result.metadata,
        )

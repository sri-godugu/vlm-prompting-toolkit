"""Base prompt strategy interface."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import numpy as np


@dataclass
class PromptResult:
    strategy:   str
    prompt:     str                      # final prompt sent to the model
    response:   str                      # model's text response
    model:      str
    latency_ms: float
    tokens_in:  int   = 0
    tokens_out: int   = 0
    metadata:   dict  = field(default_factory=dict)


class BasePromptStrategy(ABC):
    """
    A prompting strategy takes a task specification and an image,
    builds one or more prompts, calls the VLM, and returns a PromptResult.
    """

    name: str = 'base'

    def __init__(self, task_description: str = '',
                 system_prompt: Optional[str] = None):
        self.task_description = task_description
        self.system_prompt    = system_prompt

    @abstractmethod
    def build_prompt(self, question: str, **kwargs) -> str:
        """Construct the prompt string from the question and strategy config."""

    def run(self, model, image: Union[str, Path, np.ndarray],
             question: str, **kwargs) -> PromptResult:
        """Build prompt, call model, wrap in PromptResult."""
        from ..models.base import VLMResponse
        prompt   = self.build_prompt(question, **kwargs)
        response: VLMResponse = model.generate(prompt, image, self.system_prompt)
        return PromptResult(
            strategy=self.name,
            prompt=prompt,
            response=response.text,
            model=response.model,
            latency_ms=response.latency_ms,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
        )

    def __repr__(self):
        return f'{self.__class__.__name__}(name={self.name!r})'

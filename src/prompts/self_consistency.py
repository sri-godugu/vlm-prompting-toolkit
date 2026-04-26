"""
Self-consistency prompting (Wang et al., 2022).

Sample the model N times with temperature > 0, then aggregate
answers via majority vote or answer normalization.
"""
from __future__ import annotations
import re
from collections import Counter
from typing import List, Optional, Union
from pathlib import Path
import numpy as np

from .base import BasePromptStrategy, PromptResult


class SelfConsistencyStrategy(BasePromptStrategy):
    """
    Runs the same prompt N times with non-zero temperature,
    then selects the most frequent answer (majority vote).
    """

    name = 'self_consistency'

    def __init__(self, base_strategy: BasePromptStrategy,
                  n_samples: int = 5,
                  temperature: float = 0.7,
                  aggregation: str = 'majority'):
        super().__init__(base_strategy.task_description,
                          base_strategy.system_prompt)
        self.base_strategy = base_strategy
        self.n_samples     = n_samples
        self.temperature   = temperature
        self.aggregation   = aggregation   # 'majority' | 'longest'

    def build_prompt(self, question: str, **kwargs) -> str:
        return self.base_strategy.build_prompt(question, **kwargs)

    def run(self, model, image: Union[str, Path, np.ndarray],
             question: str, **kwargs) -> PromptResult:
        from ..models.base import encode_image_b64, VLMResponse

        original_temp = model.config.temperature
        model.config.temperature = self.temperature

        image_b64 = encode_image_b64(image)
        prompt    = self.build_prompt(question, **kwargs)

        responses: List[str] = []
        latencies: List[float] = []
        tokens_in_total = tokens_out_total = 0

        for _ in range(self.n_samples):
            try:
                resp: VLMResponse = model._call(prompt, image_b64,
                                                  self.system_prompt)
                responses.append(resp.text)
                latencies.append(resp.latency_ms)
                tokens_in_total  += resp.tokens_in
                tokens_out_total += resp.tokens_out
            except Exception:
                pass

        model.config.temperature = original_temp

        final_answer = self._aggregate(responses)

        return PromptResult(
            strategy=self.name,
            prompt=prompt,
            response=final_answer,
            model=model.name,
            latency_ms=sum(latencies),
            tokens_in=tokens_in_total,
            tokens_out=tokens_out_total,
            metadata={
                'all_responses': responses,
                'n_samples':     len(responses),
                'aggregation':   self.aggregation,
            },
        )

    def _aggregate(self, responses: List[str]) -> str:
        if not responses:
            return ''
        if self.aggregation == 'majority':
            normalized = [self._normalize(r) for r in responses]
            counter    = Counter(normalized)
            most_common = counter.most_common(1)[0][0]
            # Return the original response that matches the most common normalized form
            for r in responses:
                if self._normalize(r) == most_common:
                    return r
        # Fallback: longest response
        return max(responses, key=len)

    @staticmethod
    def _normalize(text: str) -> str:
        """Lowercase, strip punctuation, collapse whitespace."""
        text = text.lower().strip()
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text

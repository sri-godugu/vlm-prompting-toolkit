"""
Prompt ensembling — run multiple distinct prompts and aggregate answers.

Useful when no single phrasing dominates; reduces sensitivity to exact wording.
"""
from __future__ import annotations
import re
from collections import Counter
from typing import List, Optional, Union
from pathlib import Path
import numpy as np

from .base import BasePromptStrategy, PromptResult


class PromptEnsembleStrategy(BasePromptStrategy):
    """
    Runs a list of prompt variants for the same question, then aggregates.

    Aggregation options:
      majority  — most frequent normalized answer
      union     — concatenate unique answers (useful for captioning)
      longest   — return the most detailed response
    """

    name = 'prompt_ensemble'

    def __init__(self, prompt_templates: List[str],
                  task_description: str = '',
                  system_prompt: Optional[str] = None,
                  aggregation: str = 'majority'):
        super().__init__(task_description, system_prompt)
        self.prompt_templates = prompt_templates
        self.aggregation      = aggregation

    def build_prompt(self, question: str, **kwargs) -> str:
        return self.prompt_templates[0].format(question=question, **kwargs)

    def run(self, model, image: Union[str, Path, np.ndarray],
             question: str, **kwargs) -> PromptResult:
        from ..models.base import encode_image_b64, VLMResponse

        image_b64 = encode_image_b64(image)
        responses: List[str] = []
        prompts_used: List[str] = []
        latency_total = tokens_in = tokens_out = 0

        for tmpl in self.prompt_templates:
            prompt = tmpl.format(question=question, **kwargs)
            prompts_used.append(prompt)
            try:
                resp: VLMResponse = model._call(prompt, image_b64,
                                                  self.system_prompt)
                responses.append(resp.text)
                latency_total += resp.latency_ms
                tokens_in     += resp.tokens_in
                tokens_out    += resp.tokens_out
            except Exception:
                pass

        final = self._aggregate(responses, question)

        return PromptResult(
            strategy=self.name,
            prompt='\n|||\n'.join(prompts_used),
            response=final,
            model=model.name,
            latency_ms=latency_total,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            metadata={
                'all_responses':   responses,
                'n_prompts':       len(responses),
                'aggregation':     self.aggregation,
            },
        )

    def _aggregate(self, responses: List[str], question: str) -> str:
        if not responses:
            return ''
        if self.aggregation == 'majority':
            normed  = [self._normalize(r) for r in responses]
            counter = Counter(normed)
            best    = counter.most_common(1)[0][0]
            for r in responses:
                if self._normalize(r) == best:
                    return r
        if self.aggregation == 'union':
            seen, parts = set(), []
            for r in responses:
                key = self._normalize(r)
                if key not in seen:
                    seen.add(key)
                    parts.append(r.strip())
            return ' '.join(parts)
        return max(responses, key=len)

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', text.lower())).strip()


# ── Ready-made template sets ──────────────────────────────────────────────

CAPTION_TEMPLATES = [
    'Describe this image in detail.',
    'What do you see in this image? Provide a thorough description.',
    'Write a detailed caption for this image.',
    'Explain the contents and context of this image.',
]

VQA_TEMPLATES = [
    '{question}',
    'Look carefully at the image. {question}',
    'Based on what you see in this image, {question}',
    'Answer concisely: {question}',
]

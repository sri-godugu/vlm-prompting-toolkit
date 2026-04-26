"""Chain-of-thought prompting — encourage step-by-step reasoning."""
from __future__ import annotations
from typing import Optional
from .base import BasePromptStrategy


COT_SUFFIX = (
    "\nThink through this carefully, step by step, before giving your final answer."
)

COT_STRUCTURED_SUFFIX = (
    "\nPlease reason through this step by step:\n"
    "1. First, describe what you observe in the image.\n"
    "2. Then, reason about what the question is asking.\n"
    "3. Finally, give your answer.\n\n"
    "Your final answer:"
)


class ChainOfThoughtStrategy(BasePromptStrategy):
    """
    Appends a 'think step by step' instruction to elicit reasoning traces.

    Two modes:
      simple     — single-line CoT suffix
      structured — numbered observation → reasoning → answer scaffold
    """

    name = 'chain_of_thought'

    def __init__(self, task_description: str = '',
                  system_prompt: Optional[str] = None,
                  mode: str = 'structured'):
        super().__init__(task_description, system_prompt)
        assert mode in ('simple', 'structured')
        self.mode = mode
        self._suffix = COT_SUFFIX if mode == 'simple' else COT_STRUCTURED_SUFFIX

    def build_prompt(self, question: str, **kwargs) -> str:
        parts = []
        if self.task_description:
            parts.append(self.task_description)
        parts.append(question)
        parts.append(self._suffix)
        return '\n\n'.join(parts)


class ZeroShotCoTStrategy(ChainOfThoughtStrategy):
    """Alias for zero-shot CoT (Wei et al., 2022)."""
    name = 'zero_shot_cot'

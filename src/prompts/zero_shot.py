"""Zero-shot prompting — ask directly with no examples."""
from __future__ import annotations
from typing import Optional
from .base import BasePromptStrategy


class ZeroShotStrategy(BasePromptStrategy):
    """
    Simplest baseline: pass the question directly to the model.
    Optionally prepend a brief task instruction.
    """

    name = 'zero_shot'

    def __init__(self, task_description: str = '',
                 system_prompt: Optional[str] = None,
                 instruction_prefix: str = ''):
        super().__init__(task_description, system_prompt)
        self.instruction_prefix = instruction_prefix

    def build_prompt(self, question: str, **kwargs) -> str:
        parts = []
        if self.instruction_prefix:
            parts.append(self.instruction_prefix)
        if self.task_description:
            parts.append(self.task_description)
        parts.append(question)
        return '\n\n'.join(parts)

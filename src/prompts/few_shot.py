"""Few-shot prompting — prepend k (question, answer) examples."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
from .base import BasePromptStrategy


@dataclass
class FewShotExample:
    question: str
    answer:   str
    context:  str = ''   # optional extra context per example


class FewShotStrategy(BasePromptStrategy):
    """
    Prepend k demonstration examples before the actual question.
    Examples are text-only (the model sees one image per call).
    """

    name = 'few_shot'

    def __init__(self, examples: List[FewShotExample],
                  task_description: str = '',
                  system_prompt: Optional[str] = None,
                  separator: str = '\n---\n'):
        super().__init__(task_description, system_prompt)
        self.examples  = examples
        self.separator = separator

    def build_prompt(self, question: str, **kwargs) -> str:
        lines = []
        if self.task_description:
            lines.append(self.task_description)
            lines.append('')

        lines.append('Here are some examples:')
        for i, ex in enumerate(self.examples, 1):
            if ex.context:
                lines.append(f'Example {i} context: {ex.context}')
            lines.append(f'Q: {ex.question}')
            lines.append(f'A: {ex.answer}')
            lines.append('')

        lines.append('Now answer the following question about the image above:')
        lines.append(f'Q: {question}')
        lines.append('A:')
        return '\n'.join(lines)

    @classmethod
    def from_dicts(cls, examples: List[dict], **kwargs) -> 'FewShotStrategy':
        exs = [FewShotExample(**e) for e in examples]
        return cls(exs, **kwargs)

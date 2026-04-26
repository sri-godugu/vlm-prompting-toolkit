"""Structured JSON output prompting."""
from __future__ import annotations
import json
import re
from typing import Dict, Optional
from .base import BasePromptStrategy, PromptResult
from pathlib import Path
import numpy as np


class StructuredJSONStrategy(BasePromptStrategy):
    """
    Instructs the model to respond in a specific JSON schema.
    Includes a JSON extractor to parse the response even if the model
    wraps it in markdown code fences.
    """

    name = 'structured_json'

    def __init__(self, schema: Dict,
                  task_description: str = '',
                  system_prompt: Optional[str] = None,
                  strict: bool = False):
        super().__init__(task_description, system_prompt)
        self.schema = schema
        self.strict = strict
        self._schema_str = json.dumps(schema, indent=2)

    def build_prompt(self, question: str, **kwargs) -> str:
        parts = []
        if self.task_description:
            parts.append(self.task_description)
        parts.append(question)
        parts.append(
            f'\nRespond ONLY with valid JSON matching this schema:\n'
            f'```json\n{self._schema_str}\n```\n'
            f'Do not include any text outside the JSON object.'
        )
        return '\n\n'.join(parts)

    @staticmethod
    def extract_json(text: str) -> Optional[dict]:
        """Parse JSON from model response, stripping markdown fences if present."""
        # Try extracting from code fence first
        fence_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text,
                                  re.DOTALL)
        if fence_match:
            try:
                return json.loads(fence_match.group(1))
            except json.JSONDecodeError:
                pass
        # Try raw JSON object
        obj_match = re.search(r'\{.*\}', text, re.DOTALL)
        if obj_match:
            try:
                return json.loads(obj_match.group())
            except json.JSONDecodeError:
                pass
        return None

    def run(self, model, image, question: str, **kwargs) -> PromptResult:
        result = super().run(model, image, question, **kwargs)
        parsed = self.extract_json(result.response)
        result.metadata['parsed_json'] = parsed
        result.metadata['parse_success'] = parsed is not None
        if self.strict and parsed is None:
            result.metadata['parse_error'] = 'JSON extraction failed'
        return result


# ── Predefined schemas for common tasks ───────────────────────────────────

CAPTION_SCHEMA = {
    'caption': 'string — a detailed description of the image',
    'tags': ['list', 'of', 'keywords'],
    'confidence': 'float 0-1',
}

VQA_SCHEMA = {
    'answer': 'string — concise answer to the question',
    'reasoning': 'string — brief justification',
    'confidence': 'float 0-1',
}

SCENE_SCHEMA = {
    'scene_type': 'string — e.g. indoor, outdoor, urban, natural',
    'sub_category': 'string — e.g. kitchen, forest, street',
    'confidence': 'float 0-1',
    'visual_cues': ['list', 'of', 'supporting', 'observations'],
}

OBJECT_SCHEMA = {
    'objects': [
        {'name': 'string', 'count': 'int', 'location': 'string'}
    ],
    'dominant_objects': ['list of top-3 objects'],
    'scene_summary': 'string',
}

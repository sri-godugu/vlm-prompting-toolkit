"""OpenAI GPT-4V / GPT-4o VLM wrapper."""
from __future__ import annotations
import time
from typing import Optional

from .base import BaseVLM, VLMConfig, VLMResponse


class OpenAIVLM(BaseVLM):
    """
    Wraps OpenAI's vision-capable models (gpt-4o, gpt-4-turbo, gpt-4-vision-preview).

    Requires OPENAI_API_KEY environment variable or explicit api_key argument.
    """

    def __init__(self, config: VLMConfig = None, api_key: str = None):
        super().__init__(config or VLMConfig(model_name='gpt-4o'))
        self._client = None
        self._api_key = api_key
        self._init_client()

    def _init_client(self):
        try:
            from openai import OpenAI
            import os
            key = self._api_key or os.environ.get('OPENAI_API_KEY', '')
            self._client = OpenAI(api_key=key, timeout=self.config.timeout)
        except ImportError:
            self._client = None   # lazy init; will fail at call time

    def _call(self, prompt: str, image_b64: str,
               system: Optional[str] = None) -> VLMResponse:
        if self._client is None:
            self._init_client()
        if self._client is None:
            raise ImportError('openai package not installed. Run: pip install openai')

        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({
            'role': 'user',
            'content': [
                {'type': 'image_url',
                 'image_url': {'url': f'data:image/jpeg;base64,{image_b64}',
                               'detail': 'high'}},
                {'type': 'text', 'text': prompt},
            ],
        })

        t0 = time.time()
        resp = self._client.chat.completions.create(
            model=self.config.model_name,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
        )
        latency = (time.time() - t0) * 1000

        choice = resp.choices[0]
        return VLMResponse(
            text=choice.message.content or '',
            model=self.config.model_name,
            latency_ms=latency,
            tokens_in=resp.usage.prompt_tokens,
            tokens_out=resp.usage.completion_tokens,
            raw=resp.model_dump(),
        )

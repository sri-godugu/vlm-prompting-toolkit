"""Anthropic Claude 3/4 VLM wrapper."""
from __future__ import annotations
import time
from typing import Optional

from .base import BaseVLM, VLMConfig, VLMResponse


class AnthropicVLM(BaseVLM):
    """
    Wraps Anthropic's vision-capable Claude models
    (claude-opus-4-7, claude-sonnet-4-6, claude-haiku-4-5).

    Requires ANTHROPIC_API_KEY environment variable or explicit api_key.
    """

    def __init__(self, config: VLMConfig = None, api_key: str = None):
        super().__init__(config or VLMConfig(model_name='claude-sonnet-4-6'))
        self._api_key = api_key
        self._client  = None
        self._init_client()

    def _init_client(self):
        try:
            import anthropic, os
            key = self._api_key or os.environ.get('ANTHROPIC_API_KEY', '')
            self._client = anthropic.Anthropic(api_key=key,
                                                timeout=self.config.timeout)
        except ImportError:
            self._client = None

    def _call(self, prompt: str, image_b64: str,
               system: Optional[str] = None) -> VLMResponse:
        if self._client is None:
            self._init_client()
        if self._client is None:
            raise ImportError('anthropic package not installed. Run: pip install anthropic')

        content = [
            {'type': 'image',
             'source': {'type': 'base64', 'media_type': 'image/jpeg',
                        'data': image_b64}},
            {'type': 'text', 'text': prompt},
        ]

        kwargs = dict(
            model=self.config.model_name,
            max_tokens=self.config.max_tokens,
            messages=[{'role': 'user', 'content': content}],
        )
        if system:
            kwargs['system'] = system

        t0   = time.time()
        resp = self._client.messages.create(**kwargs)
        latency = (time.time() - t0) * 1000

        return VLMResponse(
            text=resp.content[0].text if resp.content else '',
            model=self.config.model_name,
            latency_ms=latency,
            tokens_in=resp.usage.input_tokens,
            tokens_out=resp.usage.output_tokens,
            raw=resp.model_dump(),
        )

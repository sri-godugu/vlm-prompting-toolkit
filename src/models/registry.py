"""VLM model registry — build any supported model by name."""
from __future__ import annotations
from typing import Dict, Type

from .base import BaseVLM, VLMConfig
from .openai_vlm import OpenAIVLM
from .anthropic_vlm import AnthropicVLM
from .llava import LLaVAVLM
from .blip2 import BLIP2VLM


_REGISTRY: Dict[str, Type[BaseVLM]] = {
    # OpenAI
    'gpt-4o':                    OpenAIVLM,
    'gpt-4-turbo':               OpenAIVLM,
    'gpt-4-vision-preview':      OpenAIVLM,
    # Anthropic
    'claude-opus-4-7':           AnthropicVLM,
    'claude-sonnet-4-6':         AnthropicVLM,
    'claude-haiku-4-5':          AnthropicVLM,
    # LLaVA (local)
    'llava-1.5-7b':              LLaVAVLM,
    'llava-1.5-13b':             LLaVAVLM,
    'llava-1.6-mistral-7b':      LLaVAVLM,
    # BLIP-2 (local)
    'blip2-opt-2.7b':            BLIP2VLM,
    'blip2-opt-6.7b':            BLIP2VLM,
    'blip2-flan-t5-xl':          BLIP2VLM,
}

_HF_MODEL_IDS = {
    'llava-1.5-7b':         'llava-hf/llava-1.5-7b-hf',
    'llava-1.5-13b':        'llava-hf/llava-1.5-13b-hf',
    'llava-1.6-mistral-7b': 'llava-hf/llava-v1.6-mistral-7b-hf',
    'blip2-opt-2.7b':       'Salesforce/blip2-opt-2.7b',
    'blip2-opt-6.7b':       'Salesforce/blip2-opt-6.7b',
    'blip2-flan-t5-xl':     'Salesforce/blip2-flan-t5-xl',
}


def build_model(name: str, **kwargs) -> BaseVLM:
    """
    Build and return a VLM by short name.

    Examples:
      build_model('gpt-4o')
      build_model('claude-sonnet-4-6', temperature=0.3)
      build_model('llava-1.5-7b', device='cuda')
    """
    if name not in _REGISTRY:
        raise ValueError(f'Unknown model: {name!r}. '
                         f'Available: {sorted(_REGISTRY)}')

    cls    = _REGISTRY[name]
    hf_id  = _HF_MODEL_IDS.get(name, name)

    # Extract VLMConfig kwargs
    cfg_keys = {'temperature', 'max_tokens', 'top_p', 'timeout',
                 'max_retries', 'retry_delay'}
    cfg_kw  = {k: kwargs.pop(k) for k in list(kwargs) if k in cfg_keys}
    config  = VLMConfig(model_name=hf_id, **cfg_kw)

    return cls(config=config, **kwargs)


def list_models() -> list:
    return sorted(_REGISTRY.keys())

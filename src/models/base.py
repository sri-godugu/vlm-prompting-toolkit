"""Abstract base class for all VLM wrappers."""
from __future__ import annotations
import base64
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union
import numpy as np


@dataclass
class VLMResponse:
    text:       str
    model:      str
    latency_ms: float
    tokens_in:  int  = 0
    tokens_out: int  = 0
    raw:        dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out


@dataclass
class VLMConfig:
    model_name:   str   = 'gpt-4o'
    temperature:  float = 0.0
    max_tokens:   int   = 512
    top_p:        float = 1.0
    timeout:      int   = 60       # seconds
    max_retries:  int   = 3
    retry_delay:  float = 2.0


def encode_image_b64(image_input: Union[str, Path, np.ndarray]) -> str:
    """Return base64-encoded JPEG string from a file path or numpy array."""
    if isinstance(image_input, (str, Path)):
        with open(image_input, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    # numpy array → encode as JPEG bytes
    import cv2
    _, buf = cv2.imencode('.jpg', image_input, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode('utf-8')


class BaseVLM(ABC):
    """Common interface for all VLM backends."""

    def __init__(self, config: VLMConfig = None):
        self.config = config or VLMConfig()

    @abstractmethod
    def _call(self, prompt: str, image_b64: str,
               system: Optional[str] = None) -> VLMResponse:
        """Single API/model call; must be implemented by each backend."""

    def generate(self, prompt: str,
                  image: Union[str, Path, np.ndarray],
                  system: Optional[str] = None) -> VLMResponse:
        """Public entry: encode image, call with retries, return VLMResponse."""
        image_b64 = encode_image_b64(image)
        last_exc  = None
        for attempt in range(self.config.max_retries):
            try:
                return self._call(prompt, image_b64, system)
            except Exception as exc:
                last_exc = exc
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
        raise RuntimeError(f'VLM call failed after {self.config.max_retries} retries: {last_exc}')

    def batch_generate(self, prompts: List[str],
                        images: List[Union[str, Path, np.ndarray]],
                        system: Optional[str] = None) -> List[VLMResponse]:
        return [self.generate(p, img, system) for p, img in zip(prompts, images)]

    @property
    def name(self) -> str:
        return self.config.model_name

"""BLIP-2 local model wrapper (via HuggingFace transformers)."""
from __future__ import annotations
import time
from typing import Optional

from .base import BaseVLM, VLMConfig, VLMResponse


class BLIP2VLM(BaseVLM):
    """
    Wraps Salesforce BLIP-2 models loaded locally via transformers.

    Supported: Salesforce/blip2-opt-2.7b, Salesforce/blip2-opt-6.7b,
               Salesforce/blip2-flan-t5-xl
    Requires: pip install transformers torch accelerate
    """

    def __init__(self, config: VLMConfig = None, device: str = 'cuda'):
        super().__init__(config or VLMConfig(model_name='Salesforce/blip2-opt-2.7b',
                                              temperature=0.0, max_tokens=256))
        self.device     = device
        self._model     = None
        self._processor = None

    def _load(self):
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        import torch
        self._processor = Blip2Processor.from_pretrained(self.config.model_name)
        self._model = Blip2ForConditionalGeneration.from_pretrained(
            self.config.model_name,
            device_map='auto' if self.device == 'cuda' else self.device,
            torch_dtype=torch.float16,
        )

    def _call(self, prompt: str, image_b64: str,
               system: Optional[str] = None) -> VLMResponse:
        import base64, io, torch
        from PIL import Image

        if self._model is None:
            self._load()

        raw_bytes = base64.b64decode(image_b64)
        pil_img   = Image.open(io.BytesIO(raw_bytes)).convert('RGB')

        full_prompt = f'Question: {prompt} Answer:'
        inputs = self._processor(images=pil_img, text=full_prompt,
                                  return_tensors='pt').to(self._model.device,
                                                           torch.float16)

        t0 = time.time()
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_tokens,
                do_sample=False,
            )
        latency = (time.time() - t0) * 1000

        text_out = self._processor.decode(output[0], skip_special_tokens=True)
        text_out = text_out.replace(full_prompt, '').strip()

        return VLMResponse(
            text=text_out,
            model=self.config.model_name,
            latency_ms=latency,
            tokens_in=inputs['input_ids'].shape[1],
            tokens_out=len(output[0]),
        )

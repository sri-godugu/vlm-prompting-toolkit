"""LLaVA local model wrapper (via HuggingFace transformers)."""
from __future__ import annotations
import time
from typing import Optional

from .base import BaseVLM, VLMConfig, VLMResponse


class LLaVAVLM(BaseVLM):
    """
    Wraps LLaVA models loaded locally via transformers.

    Supported: llava-hf/llava-1.5-7b-hf, llava-hf/llava-1.5-13b-hf,
               llava-hf/llava-v1.6-mistral-7b-hf
    Requires: pip install transformers torch accelerate
    """

    def __init__(self, config: VLMConfig = None,
                 device: str = 'cuda', load_in_8bit: bool = False):
        super().__init__(config or VLMConfig(model_name='llava-hf/llava-1.5-7b-hf',
                                              temperature=0.2, max_tokens=512))
        self.device       = device
        self.load_in_8bit = load_in_8bit
        self._model       = None
        self._processor   = None

    def _load(self):
        from transformers import LlavaForConditionalGeneration, AutoProcessor
        import torch
        kwargs = {'device_map': 'auto' if self.device == 'cuda' else self.device}
        if self.load_in_8bit:
            kwargs['load_in_8bit'] = True
        else:
            kwargs['torch_dtype'] = torch.float16

        self._processor = AutoProcessor.from_pretrained(self.config.model_name)
        self._model     = LlavaForConditionalGeneration.from_pretrained(
            self.config.model_name, **kwargs)

    def _call(self, prompt: str, image_b64: str,
               system: Optional[str] = None) -> VLMResponse:
        import base64, io
        import torch
        from PIL import Image

        if self._model is None:
            self._load()

        # Decode base64 → PIL image
        raw_bytes = base64.b64decode(image_b64)
        pil_img   = Image.open(io.BytesIO(raw_bytes)).convert('RGB')

        # LLaVA conversation format
        conversation = [
            {'role': 'user',
             'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]},
        ]
        formatted = self._processor.apply_chat_template(
            conversation, add_generation_prompt=True)
        inputs = self._processor(images=pil_img, text=formatted,
                                  return_tensors='pt').to(self._model.device)

        t0 = time.time()
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_tokens,
                do_sample=self.config.temperature > 0,
                temperature=self.config.temperature if self.config.temperature > 0 else None,
            )
        latency = (time.time() - t0) * 1000

        # Decode only the newly generated tokens
        n_input  = inputs['input_ids'].shape[1]
        gen_ids  = output[0][n_input:]
        text_out = self._processor.decode(gen_ids, skip_special_tokens=True)

        return VLMResponse(
            text=text_out.strip(),
            model=self.config.model_name,
            latency_ms=latency,
            tokens_in=n_input,
            tokens_out=len(gen_ids),
        )

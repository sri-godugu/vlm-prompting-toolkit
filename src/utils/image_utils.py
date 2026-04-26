"""Image loading, resizing, and encoding utilities."""
from __future__ import annotations
import base64
import io
from pathlib import Path
from typing import Tuple, Union

import numpy as np


def load_image_np(path: Union[str, Path], size: Tuple[int,int] = None) -> np.ndarray:
    """Load an image as RGB numpy array, optionally resizing."""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if size:
        img = cv2.resize(img, (size[1], size[0]))
    return img


def image_to_b64(path: Union[str, Path], quality: int = 90,
                  max_side: int = 1024) -> str:
    """Load, optionally downscale, and base64-encode an image as JPEG."""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {path}')

    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))

    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode('utf-8')


def pil_to_b64(pil_img, quality: int = 90) -> str:
    """Convert a PIL Image to base64 JPEG string."""
    buf = io.BytesIO()
    pil_img.convert('RGB').save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def b64_to_pil(b64_str: str):
    """Decode a base64 JPEG string to PIL Image."""
    from PIL import Image
    data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(data)).convert('RGB')


def get_image_size(path: Union[str, Path]) -> Tuple[int, int]:
    """Return (height, width) without loading the full image."""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    return img.shape[0], img.shape[1]

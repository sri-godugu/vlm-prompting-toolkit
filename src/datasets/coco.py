"""COCO captioning & object detection dataset loader."""
from __future__ import annotations
import json
import os
from typing import List, Optional
from .base import BaseDataset
from ..tasks.base import TaskSample


class COCOCaptionDataset(BaseDataset):
    """
    Loads COCO image-caption pairs for captioning evaluation.

    Expected layout:
      <root>/
        images/
          val2017/   (or train2017)
        annotations/
          captions_val2017.json
    """

    name = 'coco_captions'

    def __init__(self, root: str, split: str = 'val2017',
                  max_samples: Optional[int] = None):
        self.root   = root
        self.split  = split
        self.samples: List[TaskSample] = []
        self._load(max_samples)

    def _load(self, max_samples):
        ann_path = os.path.join(self.root, 'annotations',
                                 f'captions_{self.split}.json')
        img_dir  = os.path.join(self.root, 'images', self.split)

        if not os.path.exists(ann_path):
            # Fallback: empty dataset (no data downloaded)
            return

        with open(ann_path) as f:
            data = json.load(f)

        # Build image_id → file_name map
        id2file = {img['id']: img['file_name'] for img in data['images']}

        # Group captions by image_id (take first 5 as pipe-joined reference)
        id2caps = {}
        for ann in data['annotations']:
            iid = ann['image_id']
            id2caps.setdefault(iid, []).append(ann['caption'])

        seen = set()
        for iid, caps in id2caps.items():
            if iid in seen:
                continue
            seen.add(iid)
            img_path = os.path.join(img_dir, id2file[iid])
            if not os.path.exists(img_path):
                continue
            self.samples.append(TaskSample(
                image=img_path,
                question='Describe this image in detail.',
                answer='|'.join(caps[:5]),
                metadata={'image_id': iid},
            ))
            if max_samples and len(self.samples) >= max_samples:
                break

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]


class COCOObjectDataset(BaseDataset):
    """Loads COCO object categories for object reasoning evaluation."""

    name = 'coco_objects'

    def __init__(self, root: str, split: str = 'val2017',
                  max_samples: Optional[int] = None):
        self.root = root
        self.split = split
        self.samples: List[TaskSample] = []
        self._load(max_samples)

    def _load(self, max_samples):
        ann_path = os.path.join(self.root, 'annotations',
                                 f'instances_{self.split}.json')
        img_dir  = os.path.join(self.root, 'images', self.split)
        if not os.path.exists(ann_path):
            return

        with open(ann_path) as f:
            data = json.load(f)

        id2file  = {img['id']: img['file_name'] for img in data['images']}
        id2name  = {cat['id']: cat['name'] for cat in data['categories']}
        id2objs  = {}
        for ann in data['annotations']:
            iid = ann['image_id']
            id2objs.setdefault(iid, set()).add(id2name[ann['category_id']])

        for iid, objs in id2objs.items():
            img_path = os.path.join(img_dir, id2file[iid])
            if not os.path.exists(img_path):
                continue
            self.samples.append(TaskSample(
                image=img_path,
                question='List all the objects you can see in this image.',
                answer='|'.join(sorted(objs)),
                metadata={'image_id': iid},
            ))
            if max_samples and len(self.samples) >= max_samples:
                break

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

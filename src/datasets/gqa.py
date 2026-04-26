"""GQA compositional reasoning dataset loader."""
from __future__ import annotations
import json
import os
from typing import List, Optional
from .base import BaseDataset
from ..tasks.base import TaskSample


class GQADataset(BaseDataset):
    """
    Loads GQA balanced split questions.

    Expected layout:
      <root>/
        questions/val_balanced_questions.json   (or testdev_balanced_questions.json)
        images/                                  (*.jpg)
    """

    name = 'gqa'

    def __init__(self, root: str, split: str = 'val',
                  max_samples: Optional[int] = None):
        self.root = root
        self.split = split
        self.samples: List[TaskSample] = []
        self._load(max_samples)

    def _load(self, max_samples):
        q_file = os.path.join(self.root, 'questions',
                               f'{self.split}_balanced_questions.json')
        if not os.path.exists(q_file):
            return

        with open(q_file) as f:
            data = json.load(f)

        for qid, item in data.items():
            img_path = os.path.join(self.root, 'images', item['imageId'] + '.jpg')
            if not os.path.exists(img_path):
                continue
            self.samples.append(TaskSample(
                image=img_path,
                question=item['question'],
                answer=item.get('answer', ''),
                metadata={
                    'question_id':  qid,
                    'image_id':     item['imageId'],
                    'types':        item.get('types', {}),
                },
            ))
            if max_samples and len(self.samples) >= max_samples:
                break

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

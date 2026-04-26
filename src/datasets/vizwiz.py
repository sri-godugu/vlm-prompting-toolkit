"""VizWiz real-world VQA dataset loader."""
from __future__ import annotations
import json
import os
from typing import List, Optional
from .base import BaseDataset
from ..tasks.base import TaskSample


class VizWizDataset(BaseDataset):
    """
    Loads VizWiz annotations (questions asked by blind/low-vision users).

    Expected layout:
      <root>/
        annotations/val.json
        val/   (images)
    """

    name = 'vizwiz'

    def __init__(self, root: str, split: str = 'val',
                  max_samples: Optional[int] = None):
        self.root  = root
        self.split = split
        self.samples: List[TaskSample] = []
        self._load(max_samples)

    def _load(self, max_samples):
        ann_file = os.path.join(self.root, 'annotations', f'{self.split}.json')
        img_dir  = os.path.join(self.root, self.split)
        if not os.path.exists(ann_file):
            return

        with open(ann_file) as f:
            data = json.load(f)

        # Build question_id → question
        qid2q = {q['question_id']: q for q in data.get('questions', [])}

        for ann in data.get('annotations', []):
            qid = ann['question_id']
            if qid not in qid2q:
                continue
            q        = qid2q[qid]
            img_path = os.path.join(img_dir, q['image'])
            if not os.path.exists(img_path):
                continue
            answers = [a['answer'] for a in ann.get('answers', [])]
            self.samples.append(TaskSample(
                image=img_path,
                question=q['question'],
                answer='|'.join(answers),
                metadata={
                    'question_id':  qid,
                    'answerable':   ann.get('answerable', 1),
                },
            ))
            if max_samples and len(self.samples) >= max_samples:
                break

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

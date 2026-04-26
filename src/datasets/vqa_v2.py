"""VQA v2 dataset loader."""
from __future__ import annotations
import json
import os
from typing import List, Optional
from .base import BaseDataset
from ..tasks.base import TaskSample


class VQAv2Dataset(BaseDataset):
    """
    Loads VQA v2 question-answer pairs.

    Expected layout:
      <root>/
        v2_Questions_Val_mscoco_questions.json
        v2_mscoco_val2014_annotations.json
        images/val2014/
    """

    name = 'vqa_v2'

    def __init__(self, root: str, split: str = 'val',
                  max_samples: Optional[int] = None):
        self.root  = root
        self.split = split
        self.samples: List[TaskSample] = []
        self._load(max_samples)

    def _load(self, max_samples):
        q_file = os.path.join(self.root,
                               f'v2_Questions_Val_mscoco_questions.json'
                               if self.split == 'val'
                               else f'v2_Questions_Train_mscoco_questions.json')
        a_file = os.path.join(self.root,
                               f'v2_mscoco_{self.split}2014_annotations.json')

        if not (os.path.exists(q_file) and os.path.exists(a_file)):
            return

        with open(q_file) as f:
            q_data = json.load(f)
        with open(a_file) as f:
            a_data = json.load(f)

        qid2q = {q['question_id']: q for q in q_data['questions']}
        for ann in a_data['annotations']:
            qid = ann['question_id']
            if qid not in qid2q:
                continue
            q    = qid2q[qid]
            iid  = q['image_id']
            img  = os.path.join(self.root, f'images/{self.split}2014',
                                  f'COCO_{self.split}2014_{iid:012d}.jpg')
            if not os.path.exists(img):
                continue
            answers = [a['answer'] for a in ann.get('answers', [])]
            self.samples.append(TaskSample(
                image=img,
                question=q['question'],
                answer='|'.join(answers),
                metadata={'question_id': qid, 'image_id': iid,
                           'question_type': ann.get('question_type', '')},
            ))
            if max_samples and len(self.samples) >= max_samples:
                break

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

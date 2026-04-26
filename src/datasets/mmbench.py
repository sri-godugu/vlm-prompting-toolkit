"""MMBench / MMMU multimodal reasoning dataset loader."""
from __future__ import annotations
import os
import json
from typing import List, Optional
from .base import BaseDataset
from ..tasks.base import TaskSample


class MMBenchDataset(BaseDataset):
    """
    Loads MMBench TSV or JSON format.

    MMBench provides multiple-choice questions across 20 ability dimensions.
    Expected layout:
      <root>/
        MMBench_DEV_EN.tsv   (or MMBench_TEST_EN.tsv)
        images/              (base64 or extracted)
    """

    name = 'mmbench'

    def __init__(self, root: str, split: str = 'dev',
                  max_samples: Optional[int] = None):
        self.root  = root
        self.split = split
        self.samples: List[TaskSample] = []
        self._load(max_samples)

    def _load(self, max_samples):
        tsv_file = os.path.join(self.root,
                                 f'MMBench_DEV_EN.tsv' if self.split == 'dev'
                                 else 'MMBench_TEST_EN.tsv')
        if not os.path.exists(tsv_file):
            return

        import csv, base64, io
        from PIL import Image as PILImage

        with open(tsv_file, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for i, row in enumerate(reader):
                # Decode base64 image and save temporarily
                img_b64  = row.get('image', '')
                if not img_b64:
                    continue
                img_data = base64.b64decode(img_b64)
                img_path = os.path.join(self.root, 'images', f'{i}.jpg')
                os.makedirs(os.path.dirname(img_path), exist_ok=True)
                with open(img_path, 'wb') as imgf:
                    imgf.write(img_data)

                # Build multiple-choice question
                question = row.get('question', '')
                choices  = [row.get(c, '') for c in ('A', 'B', 'C', 'D') if row.get(c)]
                choice_str = '\n'.join(f'{chr(65+j)}. {c}'
                                        for j, c in enumerate(choices))
                full_q = f'{question}\n\n{choice_str}\n\nAnswer with the letter only.'

                self.samples.append(TaskSample(
                    image=img_path,
                    question=full_q,
                    answer=row.get('answer', ''),
                    metadata={
                        'category': row.get('category', ''),
                        'l2_category': row.get('l2-category', ''),
                        'index': i,
                    },
                ))
                if max_samples and len(self.samples) >= max_samples:
                    break

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]


class MMMUDataset(BaseDataset):
    """
    Loads MMMU (Massive Multidisciplinary Multimodal Understanding) subset.

    Expected layout: HuggingFace datasets format or JSON files per subject.
      <root>/
        <subject>/
          validation.json
          images/
    """

    name = 'mmmu'

    def __init__(self, root: str, subjects: Optional[List[str]] = None,
                  split: str = 'validation', max_samples: Optional[int] = None):
        self.root  = root
        self.split = split
        self.subjects = subjects
        self.samples: List[TaskSample] = []
        self._load(max_samples)

    def _load(self, max_samples):
        if not os.path.isdir(self.root):
            return
        subjects = self.subjects or os.listdir(self.root)
        for subj in subjects:
            subj_dir = os.path.join(self.root, subj)
            json_file = os.path.join(subj_dir, f'{self.split}.json')
            if not os.path.exists(json_file):
                continue
            with open(json_file) as f:
                items = json.load(f)
            for item in items:
                img_path = os.path.join(subj_dir, 'images', item.get('image', ''))
                if not os.path.exists(img_path):
                    continue
                self.samples.append(TaskSample(
                    image=img_path,
                    question=item.get('question', ''),
                    answer=item.get('answer', ''),
                    metadata={'subject': subj, 'options': item.get('options', [])},
                ))
                if max_samples and len(self.samples) >= max_samples:
                    return

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

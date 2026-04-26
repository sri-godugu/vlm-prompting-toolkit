"""Tests for dataset loaders (no actual data required — tests empty-root fallback)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from src.datasets.coco import COCOCaptionDataset, COCOObjectDataset
from src.datasets.vqa_v2 import VQAv2Dataset
from src.datasets.gqa import GQADataset
from src.datasets.vizwiz import VizWizDataset
from src.datasets.mmbench import MMBenchDataset, MMMUDataset
from src.datasets.base import BaseDataset
from src.tasks.base import TaskSample


class TestDatasetFallback:
    """All loaders should return an empty dataset (not crash) on missing data."""

    def test_coco_caption_empty(self):
        ds = COCOCaptionDataset('/nonexistent')
        assert len(ds) == 0

    def test_coco_object_empty(self):
        ds = COCOObjectDataset('/nonexistent')
        assert len(ds) == 0

    def test_vqa_v2_empty(self):
        ds = VQAv2Dataset('/nonexistent')
        assert len(ds) == 0

    def test_gqa_empty(self):
        ds = GQADataset('/nonexistent')
        assert len(ds) == 0

    def test_vizwiz_empty(self):
        ds = VizWizDataset('/nonexistent')
        assert len(ds) == 0

    def test_mmbench_empty(self):
        ds = MMBenchDataset('/nonexistent')
        assert len(ds) == 0

    def test_mmmu_empty(self):
        ds = MMMUDataset('/nonexistent')
        assert len(ds) == 0


class TestBaseDataset:
    """Test subset / sample helpers using a minimal concrete dataset."""

    class _DummyDS(BaseDataset):
        name = 'dummy'
        def __init__(self, n):
            self._n = n
            self._data = [
                TaskSample(image=f'{i}.jpg', question='Q?', answer='A')
                for i in range(n)
            ]
        def __len__(self): return self._n
        def __getitem__(self, idx): return self._data[idx]

    def test_iter(self):
        ds = self._DummyDS(5)
        items = list(ds)
        assert len(items) == 5

    def test_subset(self):
        ds = self._DummyDS(10)
        sub = ds.subset(3)
        assert len(sub) == 3

    def test_sample_deterministic(self):
        ds = self._DummyDS(20)
        s1 = ds.sample(5, seed=42)
        s2 = ds.sample(5, seed=42)
        assert [x.image for x in s1] == [x.image for x in s2]

    def test_sample_capped_at_len(self):
        ds  = self._DummyDS(3)
        sub = ds.sample(100)
        assert len(sub) == 3

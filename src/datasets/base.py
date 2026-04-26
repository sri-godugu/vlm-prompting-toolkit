"""Abstract dataset loader."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Iterator, List, Optional
from ..tasks.base import TaskSample


class BaseDataset(ABC):
    name: str = 'base'

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx: int) -> TaskSample: ...

    def __iter__(self) -> Iterator[TaskSample]:
        for i in range(len(self)):
            yield self[i]

    def sample(self, n: int, seed: int = 0) -> List[TaskSample]:
        import random
        rng   = random.Random(seed)
        idxs  = rng.sample(range(len(self)), min(n, len(self)))
        return [self[i] for i in idxs]

    def subset(self, n: int) -> List[TaskSample]:
        return [self[i] for i in range(min(n, len(self)))]

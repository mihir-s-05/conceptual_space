"""Deterministic token streams over uint16 token files.

Training batches are sampled from a numpy Generator seeded by the data seed, so
every candidate trained with the same data seed sees the same batches in the
same order (paired comparisons). Evaluation uses fixed, non-overlapping windows.
"""

import numpy as np
import torch


class TokenStream:
    def __init__(self, path, context_length: int):
        self.path = path
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T = int(context_length)
        if len(self.data) < self.T + 2:
            raise ValueError(f"{path} has {len(self.data)} tokens; need more than {self.T + 1}")

    def __len__(self) -> int:
        return len(self.data)

    def random_batch(self, batch_size: int, rng: np.random.Generator):
        starts = rng.integers(0, len(self.data) - self.T - 1, size=batch_size)
        x = np.stack([self.data[s : s + self.T] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.T] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    def eval_batches(self, batch_size: int, max_tokens: int):
        """Yield (x, y) over the first max_tokens tokens in fixed windows."""
        n_windows = min((len(self.data) - 1) // self.T, max(1, max_tokens // self.T))
        for first in range(0, n_windows, batch_size):
            idx = range(first, min(first + batch_size, n_windows))
            x = np.stack([self.data[i * self.T : (i + 1) * self.T] for i in idx]).astype(np.int64)
            y = np.stack([self.data[i * self.T + 1 : (i + 1) * self.T + 1] for i in idx]).astype(np.int64)
            yield torch.from_numpy(x), torch.from_numpy(y)

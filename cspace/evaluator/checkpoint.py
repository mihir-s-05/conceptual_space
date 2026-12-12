"""Local restart state, separate from scientific measurements in the archive."""

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


class Restart:
    def __init__(self, path, identity, resume):
        self.path = Path(path)
        self.identity = identity
        self.resume = resume
        if not resume and self.path.exists():
            raise FileExistsError(f"{self.path} already exists. Use --resume or choose a new path.")

    def save(self, model, optimizer, data_rng, device, **progress):
        name, keys, pos, gaussian, cache = np.random.get_state()
        state = dict(identity=self.identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     data_rng=data_rng.bit_generator.state, python_rng=random.getstate(),
                     numpy_rng=(name, keys.tolist(), pos, gaussian, cache), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                     progress=progress)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(state, tmp)
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def restore(self, model, optimizer, data_rng, device):
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["identity"] != self.identity:
            raise ValueError("checkpoint belongs to a different experiment or runtime")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        data_rng.bit_generator.state = state["data_rng"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        return state["progress"]

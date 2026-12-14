import shutil
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


class HashEncoder:
    """Deterministic bag-of-words encoder standing in for a neural model in fast tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace("(", " ").replace(")", " ").replace(".", " ").split():
                out[i, hash(w) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


@pytest.fixture()
def hash_encoder():
    return HashEncoder()


@pytest.fixture()
def tinyrepo(tmp_path: Path) -> Path:
    dst = tmp_path / "tinyrepo"
    shutil.copytree(FIXTURES / "tinyrepo", dst)
    return dst

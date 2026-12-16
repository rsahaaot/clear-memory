"""Sentence embeddings (all-MiniLM-L6-v2, 384-d, L2-normalised float32).

Vectors are stored as little-endian float32 BLOBs of exactly 1536 bytes.
"""
from __future__ import annotations

import threading
from typing import Sequence

import numpy as np

_lock = threading.Lock()
_models: dict[str, object] = {}


class EmbeddingUnavailable(RuntimeError):
    pass


class Embedder:
    def __init__(self, model_name: str, dim: int = 384, batch_size: int = 64):
        self.model_name = model_name
        self.dim = dim
        self.batch_size = batch_size

    def _model(self):
        with _lock:
            m = _models.get(self.model_name)
            if m is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    m = SentenceTransformer(self.model_name, device="cpu")
                except Exception as e:  # pragma: no cover - environment dependent
                    raise EmbeddingUnavailable(str(e)) from e
                _models[self.model_name] = m
            return m

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        v = self._model().encode(list(texts), batch_size=self.batch_size,
                                 normalize_embeddings=True, show_progress_bar=False,
                                 convert_to_numpy=True)
        v = np.asarray(v, dtype=np.float32)
        if v.shape[1] != self.dim:
            raise EmbeddingUnavailable(f"model dim {v.shape[1]} != configured {self.dim}")
        return normalise(v)


def normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (v / n).astype(np.float32)


def to_blob(v: np.ndarray, dim: int = 384) -> bytes:
    v = np.asarray(v, dtype="<f4").reshape(-1)
    if v.shape[0] != dim:
        raise ValueError(f"vector length {v.shape[0]} != {dim}")
    b = v.tobytes()
    assert len(b) == dim * 4
    return b


def from_blob(b: bytes, dim: int = 384) -> np.ndarray:
    if b is None or len(b) != dim * 4:
        raise ValueError("corrupt vector blob")
    return np.frombuffer(b, dtype="<f4")

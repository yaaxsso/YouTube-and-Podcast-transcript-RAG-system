"""Stand-ins for the big models so the app and the team pipeline can be exercised offline.

Only used in tests. Text embeddings are hashed bag-of-words vectors, the reranker counts shared
words, the 'CLIP' model returns deterministic vectors for text and images.
"""
import re
import sys
import types
import zlib

import numpy as np


def _text_vec(text, dim):
    v = np.zeros(dim, dtype=np.float32)
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        v[zlib.crc32(w.encode()) % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeSentenceTransformer:
    def __init__(self, name, *a, **k):
        self.name = name
        self.dim = 512 if "clip" in name.lower() else 384
        self.max_seq_length = 256

    def encode(self, items, batch_size=64, normalize_embeddings=True, show_progress_bar=False, **k):
        out = []
        for it in items:
            if isinstance(it, str):
                out.append(_text_vec(it, self.dim))
            else:                                        # a PIL image
                arr = np.asarray(it.convert("RGB").resize((8, 8)), dtype=np.float32).ravel()
                v = np.resize(arr, self.dim) + 1.0
                out.append(v / np.linalg.norm(v))
        return np.stack(out).astype(np.float32)

    def parameters(self):
        return []

    def get_sentence_embedding_dimension(self):
        return self.dim


class FakeCrossEncoder:
    def __init__(self, name, max_length=512, **k):
        pass

    def predict(self, pairs, batch_size=32, show_progress_bar=False, **k):
        out = []
        for q, t in pairs:
            qs = set(re.findall(r"[a-z]+", q.lower()))
            ts = set(re.findall(r"[a-z]+", t.lower()))
            out.append(len(qs & ts) - 2.0)
        return np.asarray(out, dtype=np.float32)


def install_stubs():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    mod("sentence_transformers", SentenceTransformer=FakeSentenceTransformer, CrossEncoder=FakeCrossEncoder)
    mod("torch", cuda=types.SimpleNamespace(is_available=lambda: False), Tensor=type("Tensor", (), {}),
        __version__="0.0-stub")

    class _Any:
        def __init__(self, *a, **k):
            pass

    if "IPython" not in sys.modules:
        mod("IPython", get_ipython=lambda: None, version_info=(8, 30, 0))
        mod("IPython.display", display=lambda *a, **k: None, Audio=_Any, Video=_Any, YouTubeVideo=_Any, HTML=_Any)
        sys.modules["IPython"].display = sys.modules["IPython.display"]

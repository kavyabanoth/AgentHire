"""Test setup: lets the suite run fast with no GPU, model downloads, or API keys.

Heavy third-party libs (sentence-transformers, langchain-groq, chromadb) are replaced
with tiny stand-ins ONLY if they are not installed. The logic under test -- keyword
matching and the grounding verifier -- is plain Python and runs for real.
"""
import hashlib
import importlib
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _missing(name: str) -> bool:
    try:
        importlib.import_module(name)
        return False
    except Exception:
        return True


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


class FakeEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors."""

    def __init__(self, *args, **kwargs):
        pass

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        v = np.zeros(128)
        for tok in text.lower().replace(",", " ").replace(".", " ").split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 128] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, convert_to_tensor=False):
        if isinstance(texts, str):
            return self._vec(texts)
        return np.stack([self._vec(t) for t in texts])


class _Sim(np.ndarray):
    """Like sentence-transformers' tensor result: float() works on a 1x1 result."""

    def __float__(self):
        return float(np.asarray(self).reshape(-1)[0])


def _cos_sim(a, b):
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    return (a @ b.T).view(_Sim)


if _missing("sentence_transformers"):
    st = _module("sentence_transformers", SentenceTransformer=FakeEmbedder)
    st.util = _module("sentence_transformers.util", cos_sim=_cos_sim)
if _missing("langchain_groq"):
    _module("langchain_groq", ChatGroq=object)
if _missing("dotenv"):
    _module("dotenv", load_dotenv=lambda *a, **k: None)
if _missing("chromadb"):
    chroma = _module("chromadb")
    chroma.utils = _module("chromadb.utils")
    chroma.utils.embedding_functions = _module("chromadb.utils.embedding_functions")

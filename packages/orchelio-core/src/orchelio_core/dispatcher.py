"""Category dispatcher.

Pipeline (as trained):
    FeatureUnion([("text", EmbeddingTransformer(laser)), ("fmt", CodeFormatFeatures())])
      → StandardScaler → LogisticRegression  over CATEGORIES.

Two on-disk forms are read by `load_dispatcher`:
  *.json  the product's form: featurizer settings + scaler mean/scale + LR coef/intercept/classes as
          plain numbers. No pickle, no scikit-learn at runtime; the maths (standardise → linear →
          softmax) is done here with numpy.
  *.pkl   the training form (sklearn Pipeline). Its classes are referenced as
          `dispatcher_featurizers.EmbeddingTransformer` etc.; unpickling remaps them to this module.
          Needs scikit-learn (dev dependency).
`CodeFormatFeatures` must stay feature-for-feature identical to the one used at training time (the
trained coefficients depend on the column order).

Heavy dependencies (laserembeddings → torch) are imported lazily, on first `transform`.
Light backends without torch: "onnx" (a small sentence-transformer on ONNX Runtime; the shipped
classifier is multilingual MiniLM-L12) and "m2v" (model2vec static embeddings, for comparison). The
dispatcher JSON's `embedding.backend` selects the backend.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pickle
import re
from pathlib import Path

import numpy as np

try:  # only the pkl form needs scikit-learn; the JSON form (the product) runs on numpy alone
    from sklearn.base import BaseEstimator, TransformerMixin
except ImportError:  # pragma: no cover - exercised only in a scikit-learn-free environment
    class BaseEstimator:  # type: ignore[no-redef]
        pass

    class TransformerMixin:  # type: ignore[no-redef]
        pass

logger = logging.getLogger(__name__)

CATEGORIES = ("MATH", "CODE", "SCIENCE", "NLP", "GENERAL")

# Embedding cache location. The daemon sets this via configure_cache_dir().
_CACHE_DIR: Path | None = None


def configure_cache_dir(path: Path | str | None) -> None:
    """Where EmbeddingTransformer caches text → vector (None disables caching)."""
    global _CACHE_DIR
    _CACHE_DIR = Path(path) if path is not None else None


# ── text normalisation

def clean_text(text) -> str:
    """Same normalisation as at training time: newlines → spaces, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.replace("\n", " ").split())


# ── code-shape features concatenated to the embedding
# Input is clean_text()'d (newlines collapsed) so no line anchors. Deliberately no benchmark-specific
# shapes (option lists etc.).
_FMT_PATTERNS = [
    ("has_def", re.compile(r"\bdef\s+\w+\s*\(")),
    ("has_class", re.compile(r"\bclass\s+\w+\s*[:(]")),
    ("has_import", re.compile(r"\bimport\s+\w+|\bfrom\s+\w[\w.]*\s+import\b")),
    ("has_doctest", re.compile(r">>>\s*\w")),
    ("has_docstring", re.compile(r'"""|\'\'\'')),
    ("has_code_fence", re.compile(r"```")),
    ("has_return_assert", re.compile(r"\b(?:return|assert|lambda|yield)\b")),
    ("has_type_hint", re.compile(r"->\s*\w|:\s*(?:int|str|float|bool|list|dict|List|Dict|Optional)\b")),
]
_CODE_SYMBOLS = re.compile(r"[(){}\[\]=:;<>+*/%|&^~]")


class CodeFormatFeatures(BaseEstimator, TransformerMixin):
    """text → (n, 10) dense: 8 binary shape flags + code-symbol density + digit density."""

    feature_names_ = [n for n, _ in _FMT_PATTERNS] + ["code_symbol_density", "digit_density"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for t in X:
            t = str(t)
            n = max(len(t), 1)
            flags = [1.0 if p.search(t) else 0.0 for _, p in _FMT_PATTERNS]
            sym = len(_CODE_SYMBOLS.findall(t)) / n
            dig = sum(ch.isdigit() for ch in t) / n
            rows.append(flags + [sym, dig])
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), len(self.feature_names_))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)


class OnnxSentenceEncoder:
    """A sentence-transformers style encoder on ONNX Runtime (no torch).

    Downloads onnx/<file> and tokenizer.json from a Hugging Face repo, tokenises with `tokenizers`, and
    pools last_hidden_state (mean by default, CLS with "#cls"). Spec: "<repo>[@<onnx file>][#cls]".
    Keep this identical to the encoder used at training time (the trained coefficients depend on the
    exact embedding)."""

    def __init__(self, spec: str, max_length: int = 256):
        import onnxruntime as ort  # lazy
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        repo, _, pooling = spec.partition("#")
        repo, _, fname = repo.partition("@")
        self.pooling = (pooling or "mean").strip().lower()
        if self.pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be mean or cls: {spec!r}")
        fname = fname.strip() or "onnx/model.onnx"
        model_path = hf_hub_download(repo, fname)
        with contextlib.suppress(Exception):  # larger exports keep the weights in a sidecar file
            hf_hub_download(repo, fname + "_data")
        self.tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        pad_token = next((t for t in ("[PAD]", "<pad>") if self.tok.token_to_id(t) is not None), None)
        self.tok.enable_truncation(max_length=max_length)
        self.tok.enable_padding(pad_id=self.tok.token_to_id(pad_token) if pad_token else 0,
                                pad_token=pad_token or "[PAD]")
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}
        outs = [o.name for o in self.sess.get_outputs()]
        self.output_name = next((o for o in outs if o in ("last_hidden_state", "token_embeddings")), outs[0])

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), batch_size):
            encs = self.tok.encode_batch(texts[i:i + batch_size])
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds = {"input_ids": np.array([e.ids for e in encs], dtype=np.int64), "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            hidden = self.sess.run([self.output_name], feeds)[0]  # (B, T, H)
            if self.pooling == "cls":
                emb = hidden[:, 0]
            else:
                m = mask[..., None].astype(np.float32)
                emb = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
            chunks.append(np.asarray(emb, dtype=np.float32))
        return np.vstack(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)


class EmbeddingTransformer(BaseEstimator, TransformerMixin):
    """LASER / sentence-transformers as a sklearn transformer (lazy load + per-text cache).
    Attribute names match the training-time class so that its pickle unpickles into this."""

    def __init__(self, backend: str = "laser", model_name: str | None = None,
                 batch_size: int = 64, normalize: bool = True, use_cache: bool = True):
        self.backend = backend
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.use_cache = use_cache
        self._model = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    def fit(self, X, y=None):
        return self

    def _load(self):
        if self._model is not None:
            return self._model
        if self.backend == "laser":
            from laserembeddings import Laser  # lazy: pulls torch
            self._model = Laser()
        elif self.backend == "st":
            from sentence_transformers import SentenceTransformer  # lazy
            self._model = SentenceTransformer(self.model_name, device="cpu")
        elif self.backend == "m2v":
            from model2vec import StaticModel  # lazy: numpy + tokenizers only, no torch
            self._model = StaticModel.from_pretrained(self.model_name)
        elif self.backend == "onnx":
            self._model = OnnxSentenceEncoder(self.model_name)  # onnxruntime + tokenizers, no torch
        else:
            raise ValueError(f"unknown backend {self.backend!r}")
        return self._model

    # ── per-text cache (sha1 → row in a float32 matrix) ──
    def _cache_dir(self) -> Path | None:
        if _CACHE_DIR is None:
            return None
        name = f"{self.backend}"
        if self.model_name:
            short = self.model_name.split("/")[-1]
            safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in short)
            name += f"_{safe}"
        name += "_norm" if self.normalize else "_raw"
        return _CACHE_DIR / name

    @staticmethod
    def _text_hash(t: str) -> str:
        return hashlib.sha1(t.encode("utf-8", "replace")).hexdigest()

    @staticmethod
    def _load_index(d: Path) -> tuple[dict, int]:
        idx_path, meta_path = d / "index.json", d / "meta.json"
        if idx_path.exists() and meta_path.exists():
            with open(idx_path) as f:
                index = json.load(f)
            with open(meta_path) as f:
                dim = int(json.load(f)["dim"])
            return index, dim
        return {}, 0

    def _cached_transform(self, texts: list[str], d: Path) -> np.ndarray:
        d.mkdir(parents=True, exist_ok=True)
        index, dim = self._load_index(d)
        vec_path = d / "vectors.bin"
        hashes = [self._text_hash(t) for t in texts]
        missing_hashes, missing_texts, seen = [], [], set()
        for h, t in zip(hashes, texts, strict=True):
            if h not in index and h not in seen:
                seen.add(h)
                missing_hashes.append(h)
                missing_texts.append(t)
        if missing_texts:
            logger.info("[emb_cache %s] %d cached, embedding %d new texts",
                        d.name, len(texts) - len(missing_texts), len(missing_texts))
            new = self._embed(missing_texts)
            if dim == 0:
                dim = int(new.shape[1])
                with open(d / "meta.json", "w") as f:
                    json.dump({"dim": dim, "backend": self.backend, "model_name": self.model_name}, f)
            elif new.shape[1] != dim:
                raise RuntimeError(f"embedding dim mismatch: cache={dim}, new={new.shape[1]}")
            start = len(index)
            with open(vec_path, "ab") as f:
                f.write(np.ascontiguousarray(new, dtype=np.float32).tobytes())
            for i, h in enumerate(missing_hashes):
                index[h] = start + i
            tmp = d / "index.json.tmp"
            with open(tmp, "w") as f:
                json.dump(index, f)
            os.replace(tmp, d / "index.json")
        n_rows = len(index)
        store = np.memmap(vec_path, dtype=np.float32, mode="r", shape=(n_rows, dim))
        rows = np.array([index[h] for h in hashes], dtype=np.int64)
        return np.asarray(store[rows], dtype=np.float32)

    def _embed(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        step = max(1, int(self.batch_size))
        if self.backend == "laser":
            step = max(step, 256)  # LASER tokenises internally; big batches save time, huge ones eat memory
            out = [model.embed_sentences(texts[i:i + step], lang="en") for i in range(0, len(texts), step)]
            emb = np.vstack(out).astype(np.float32)
        elif self.backend == "m2v":
            emb = np.asarray(model.encode(list(texts), batch_size=max(step, 1024), show_progress_bar=False),
                             dtype=np.float32)
        elif self.backend == "onnx":
            emb = model.encode(list(texts), batch_size=min(step, 64))
        else:
            emb = model.encode(list(texts), batch_size=step, convert_to_numpy=True,
                               normalize_embeddings=False, show_progress_bar=False).astype(np.float32)
        if self.normalize:
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb = emb / norms
        return emb

    def transform(self, X):
        texts = [str(t) for t in X]
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        d = self._cache_dir() if self.use_cache else None
        return self._cached_transform(texts, d) if d is not None else self._embed(texts)


# ── loading the training form (pkl)

_ROUTER_CLASS_MAP = {
    ("dispatcher_featurizers", "EmbeddingTransformer"): EmbeddingTransformer,
    ("dispatcher_featurizers", "CodeFormatFeatures"): CodeFormatFeatures,
}


class _RemappingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        cls = _ROUTER_CLASS_MAP.get((module, name))
        if cls is not None:
            return cls
        return super().find_class(module, name)


def load_pickle_dict(path: Path | str) -> dict:
    """The training pipeline's saved dict ({pipeline, labels, type, featurizer, created, ...}) with classes
    remapped."""
    with open(path, "rb") as f:
        return _RemappingUnpickler(f).load()


# ── the JSON form: featurizer settings + standardisation + linear head, evaluated with numpy

class LinearHead:
    """Standardise → linear → softmax (sigmoid when binary). Numbers come from a fitted sklearn
    StandardScaler + LogisticRegression, exported by `dispatcher_to_json`."""

    def __init__(self, coef, intercept, classes, mean=None, scale=None):
        self.coef = np.asarray(coef, dtype=np.float64)              # (k, d)  or (1, d) when binary
        self.intercept = np.asarray(intercept, dtype=np.float64)    # (k,)
        self.classes = [str(c) for c in classes]
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float64)

    def proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.mean is not None:
            X = (X - self.mean) / self.scale
        z = X @ self.coef.T + self.intercept
        if self.coef.shape[0] == 1:                                 # sklearn binary: sigmoid on one column
            p1 = 1.0 / (1.0 + np.exp(-z[:, 0]))
            return np.stack([1.0 - p1, p1], axis=1)
        z = z - z.max(axis=1, keepdims=True)                        # sklearn multinomial: softmax
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X) -> list[str]:
        return [self.classes[i] for i in np.argmax(self.proba(X), axis=1)]

    def to_json(self) -> dict:
        return {"coef": self.coef.tolist(), "intercept": self.intercept.tolist(), "classes": self.classes,
                "mean": None if self.mean is None else self.mean.tolist(),
                "scale": None if self.scale is None else self.scale.tolist()}

    @classmethod
    def from_json(cls, d: dict) -> LinearHead:
        return cls(d["coef"], d["intercept"], d["classes"], d.get("mean"), d.get("scale"))

    @classmethod
    def from_sklearn(cls, clf, scaler=None) -> LinearHead:
        return cls(clf.coef_, clf.intercept_, clf.classes_,
                   None if scaler is None else scaler.mean_, None if scaler is None else scaler.scale_)


class JsonFeaturizer:
    """The pipeline's feature step rebuilt from settings: [text embedding] + [code-format features]."""

    def __init__(self, embedding: dict | None, format_features: bool):
        self.embedding = None if embedding is None else EmbeddingTransformer(**embedding)
        self.fmt = CodeFormatFeatures() if format_features else None

    def transform(self, texts: list[str]) -> np.ndarray:
        parts = []
        if self.embedding is not None:
            parts.append(np.asarray(self.embedding.transform(texts), dtype=np.float64))
        if self.fmt is not None:
            parts.append(np.asarray(self.fmt.transform(texts), dtype=np.float64))
        if not parts:
            raise ValueError("dispatcher JSON has neither an embedding nor format features")
        return np.hstack(parts) if len(parts) > 1 else parts[0]


_EMBEDDING_PARAMS = ("backend", "model_name", "batch_size", "normalize", "use_cache")


def dispatcher_to_json(data: dict) -> dict:
    """The training pipeline's saved dict → the JSON form. Walks the Pipeline: feat (FeatureUnion of text /
    fmt, or a single transformer) → optional scaler → clf."""
    pipe = data["pipeline"]
    steps = dict(pipe.steps)
    feat = steps["feat"]
    embedding: dict | None = None
    format_features = False
    members = feat.transformer_list if hasattr(feat, "transformer_list") else [("feat", feat)]
    for _, tr in members:
        if isinstance(tr, EmbeddingTransformer):
            embedding = {k: getattr(tr, k) for k in _EMBEDDING_PARAMS}
        elif isinstance(tr, CodeFormatFeatures):
            format_features = True
        else:
            raise TypeError(f"cannot export featurizer {type(tr).__name__}")
    head = LinearHead.from_sklearn(steps["clf"], steps.get("scaler"))
    meta = {k: v for k, v in data.items() if k not in ("pipeline", "labels", "train_meta")}
    return {"format": "dispatcher_json_v1", "labels": [str(x) for x in data.get("labels", head.classes)],
            "embedding": embedding, "format_features": format_features, "head": head.to_json(),
            "meta": _jsonable(meta)}


def _jsonable(x):
    """numpy scalars / arrays and other odd values → plain JSON types (recursively)."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


class Dispatcher:
    """`predict(texts)` → categories, `proba(texts)` → (n, k). Backed by either a sklearn pipeline
    (pkl) or the JSON featurizer + LinearHead."""

    def __init__(self, pipeline=None, labels=None, meta: dict | None = None, *,
                 featurizer: JsonFeaturizer | None = None, head: LinearHead | None = None):
        self.pipeline = pipeline
        self.featurizer = featurizer
        self.head = head
        if labels is None:
            labels = head.classes if head is not None else CATEGORIES
        self.labels = [str(x) for x in labels]
        self.meta = meta or {}

    @classmethod
    def load(cls, path: Path | str) -> Dispatcher:
        path = Path(path)
        if path.suffix == ".json":
            with open(path) as f:
                return cls.from_json(json.load(f))
        data = load_pickle_dict(path)
        pipe = data["pipeline"]
        labels = data.get("labels", getattr(pipe, "classes_", CATEGORIES))
        meta = {k: v for k, v in data.items() if k not in ("pipeline", "labels")}
        return cls(pipe, labels, meta)

    @classmethod
    def from_json(cls, d: dict) -> Dispatcher:
        if d.get("format") != "dispatcher_json_v1":
            raise ValueError(f"unknown dispatcher JSON format {d.get('format')!r}")
        head = LinearHead.from_json(d["head"])
        return cls(None, d.get("labels", head.classes), d.get("meta"),
                   featurizer=JsonFeaturizer(d.get("embedding"), bool(d.get("format_features"))), head=head)

    def predict(self, texts: list[str]) -> list[str]:
        cleaned = [clean_text(t) for t in texts]
        if self.head is not None:
            return self.head.predict(self.featurizer.transform(cleaned))
        return [str(c) for c in self.pipeline.predict(cleaned)]

    def proba(self, texts: list[str]) -> np.ndarray:
        cleaned = [clean_text(t) for t in texts]
        if self.head is not None:
            return self.head.proba(self.featurizer.transform(cleaned))
        return np.asarray(self.pipeline.predict_proba(cleaned))


def load_dispatcher(path: Path | str) -> Dispatcher:
    return Dispatcher.load(path)

"""CPU inference for the pinned U9 multilingual MiniLM (float32, one film at a time)."""
import hashlib
import json
import mmap
import os
import tempfile
import threading
import urllib.request
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import erf, softmax
from tokenizers import Tokenizer

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
HASHES = {
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
}
_lock = threading.Lock()


def asset(name):
    snapshot = Path.home() / ".cache/huggingface/hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    if (snapshot / name).is_file():
        return snapshot / name
    cache = Path(os.getenv("MOVIE_MODEL_CACHE", Path.home() / ".cache/movie-genre")) / REVISION
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    with _lock:
        if path.is_file():
            return path
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
            tmp = Path(temp.name)
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != HASHES[name]:
                raise OSError(f"Invalid MiniLM asset: {name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


@lru_cache(maxsize=1)
def tokenizer():
    t = Tokenizer.from_file(str(asset("tokenizer.json")))
    t.enable_truncation(max_length=128)
    t.no_padding()
    return t


@contextmanager
def weight_map():
    # The 250k-token lookup table stays on disk. Touch only the rows used by the film.
    with asset("model.safetensors").open("rb") as source:
        size = int.from_bytes(source.read(8), "little")
        header = json.loads(source.read(size))
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
            yield {k: np.ndarray(v["shape"], dtype="<f4", buffer=mapping,
                                 offset=8 + size + v["data_offsets"][0])
                   for k, v in header.items() if v.get("dtype") == "F32"}


def encode_one(w, ids):
    def norm(x, key):
        centered = x - x.mean(axis=-1, keepdims=True)
        return centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-12) * w[key + ".weight"] + w[key + ".bias"]

    def linear(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    def heads(x):
        return x.reshape(len(ids), 12, 32).transpose(1, 0, 2)

    x = w["embeddings.word_embeddings.weight"][ids] + w["embeddings.token_type_embeddings.weight"][0]
    x = norm(x + w["embeddings.position_embeddings.weight"][:len(ids)], "embeddings.LayerNorm")
    for i in range(12):
        prefix = f"encoder.layer.{i}."
        q, k, v = (heads(linear(x, prefix + "attention.self." + part)) for part in ("query", "key", "value"))
        attention = softmax((q @ k.transpose(0, 2, 1)) / np.float32(32 ** 0.5), axis=-1)
        context = (attention @ v).transpose(1, 0, 2).reshape(len(ids), 384)
        x = norm(x + linear(context, prefix + "attention.output.dense"), prefix + "attention.output.LayerNorm")
        hidden = linear(x, prefix + "intermediate.dense")
        hidden = 0.5 * hidden * (1.0 + erf(hidden / np.float32(2 ** 0.5)))
        x = norm(x + linear(hidden, prefix + "output.dense"), prefix + "output.LayerNorm")
    pooled = x.mean(axis=0)
    return pooled / np.linalg.norm(pooled)


def encode(texts):
    tok = tokenizer()
    with weight_map() as weights:
        return np.stack([encode_one(weights, tok.encode(text).ids) for text in texts])


if __name__ == "__main__":
    for filename in HASHES:
        print(asset(filename))

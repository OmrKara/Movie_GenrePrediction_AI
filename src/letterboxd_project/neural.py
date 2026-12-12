"""NumPy evaluation of the saved MLPs and both final-report CNNs."""
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit


def dense(x, weights, key):
    return x @ weights[key + ".weight"].T + weights[key + ".bias"]


def convolve(x, weights, key):
    # Input: positions x channels. PyTorch kernels: outputs x channels x width.
    kernel = weights[key + ".weight"]
    pad = kernel.shape[-1] // 2
    windows = sliding_window_view(np.pad(x, ((pad, pad), (0, 0))), kernel.shape[-1], axis=0)
    flat = np.ascontiguousarray(windows).reshape(len(x), -1)
    return np.maximum(flat @ kernel.reshape(len(kernel), -1).T + weights[key + ".bias"], 0)


def cnn_tfidf(row, weights):
    x = row[:, None]
    for key in ("net.0", "net.3"):
        x = convolve(x, weights, key)
        x = x.reshape(len(x) // 2, 2, -1).max(axis=1)
    x = np.maximum(dense(x.T.reshape(-1), weights, "net.7"), 0)
    return dense(x, weights, "net.10")


def cnn_tokens(text, weights, vocab):
    ids = [vocab.get(token, 1) for token in re.findall(r"(?u)\b\w\w+\b", text.lower())[:128]]
    length = len(ids)
    x = weights["embedding.weight"][ids + [0] * (128 - length)]
    pooled = []
    for key in ("convs.0", "convs.1"):
        activation = convolve(x, weights, key)
        activation[length:] = -1e4
        pooled.append(activation.max(axis=0))
    return dense(np.concatenate(pooled), weights, "out")


def predict_neural(kind, path, inputs, vocab=None):
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    if kind == "mlp":
        layers = sorted((int(k.split(".")[1]) for k in weights if k.endswith(".weight")))
        x = inputs
        for layer in layers[:-1]:
            x = np.maximum(dense(x, weights, f"net.{layer}"), 0)
        logits = dense(x, weights, f"net.{layers[-1]}")
    elif kind == "tfidf_cnn":
        logits = [cnn_tfidf(row, weights) for row in inputs]
    elif kind == "token_cnn":
        logits = [cnn_tokens(text, weights, vocab) for text in inputs]
    else:
        raise ValueError(f"Unknown neural model: {kind}")
    return expit(np.asarray(logits))

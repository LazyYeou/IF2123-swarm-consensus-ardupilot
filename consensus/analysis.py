"""Analisis log eksperimen (sama untuk log numerik maupun log ArduPilot SITL/Gazebo)."""
from __future__ import annotations

import json
import os

import numpy as np

from .controller import fit_rate, settle_time


def load_log(path: str):
    raw = np.genfromtxt(path, delimiter=",", names=True)
    with open(os.path.splitext(path)[0] + ".json") as f:
        meta = json.load(f)
    n = meta["n"]
    m = len(raw) // n
    raw = raw[: m * n]
    t = raw["t"].reshape(m, n)[:, 0]
    t = t - t[0]
    P = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).reshape(m, n, 3)
    C = np.stack([raw["cx"], raw["cy"], raw["cz"]], axis=1).reshape(m, n, 3)
    return t, P, C, meta


def delta_series(P: np.ndarray, offsets) -> np.ndarray:
    xi = P - np.asarray(offsets)[None]
    return np.linalg.norm(xi - xi.mean(axis=1, keepdims=True), axis=(1, 2))


def rebound(delta: np.ndarray) -> float:
    """Pantulan terbesar relatif delta(0): ukuran overshoot/osilasi formasi."""
    run_min = np.minimum.accumulate(delta)
    return float(np.max(delta - run_min) / delta[0])


def summarize(path: str, eps: float = 0.05):
    t, P, C, meta = load_log(path)
    d = delta_series(P, meta["offsets"])
    return dict(t=t, delta=d, P=P, C=C, meta=meta,
                rate=fit_rate(t, d, lo=0.3, hi=0.03),
                settle=settle_time(t, d, eps), rebound=rebound(d))

"""Hukum kendali konsensus formasi.

Setiap drone i hanya memakai posisi tetangganya N_i (baris ke-i matriks A):

    xi_i = p_i - r_i                       (posisi dikurangi offset formasi)
    v_i  = -k * sum_{j in N_i} (xi_i - xi_j)

Dalam bentuk matriks untuk seluruh swarm: V = -k * L @ Xi  (Xi berukuran N x 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def hexagon_offsets(n: int, radius: float) -> np.ndarray:
    """Offset formasi poligon beraturan di bidang horizontal (x=utara, y=timur, z=atas)."""
    ang = 2 * np.pi * np.arange(n) / n
    return np.stack([radius * np.cos(ang), radius * np.sin(ang), np.zeros(n)], axis=1)


@dataclass
class LinkEvent:
    t: float          # detik sejak konsensus dimulai
    i: int
    j: int
    up: bool          # False = link putus, True = link pulih


@dataclass
class ConsensusController:
    adjacency: np.ndarray
    offsets: np.ndarray
    k: float
    vmax: float = 5.0
    events: list[LinkEvent] = field(default_factory=list)

    def __post_init__(self):
        self.A = self.adjacency.copy()
        self._pending = sorted(self.events, key=lambda e: e.t)

    def current_laplacian(self) -> np.ndarray:
        return np.diag(self.A.sum(axis=1)) - self.A

    def apply_events(self, t: float) -> list[LinkEvent]:
        fired = []
        while self._pending and self._pending[0].t <= t:
            ev = self._pending.pop(0)
            val = 1.0 if ev.up else 0.0
            self.A[ev.i, ev.j] = self.A[ev.j, ev.i] = val
            fired.append(ev)
        return fired

    def command(self, positions: np.ndarray, t: float) -> np.ndarray:
        self.apply_events(t)
        xi = positions - self.offsets
        L = self.current_laplacian()
        v = -self.k * (L @ xi)
        # batas kecepatan per drone (norma vektor), arah dipertahankan
        speed = np.linalg.norm(v, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.vmax / np.maximum(speed, 1e-9))
        return v * scale


def disagreement(positions: np.ndarray, offsets: np.ndarray) -> float:
    """delta = ||Xi - 1 xi_bar^T||_F : jarak swarm ke subruang konsensus span{1}."""
    xi = positions - offsets
    return float(np.linalg.norm(xi - xi.mean(axis=0, keepdims=True)))


def settle_time(t: np.ndarray, delta: np.ndarray, eps: float = 0.05) -> float:
    """Waktu pertama delta turun di bawah eps*delta(0) dan tidak naik lagi."""
    thr = eps * delta[0]
    above = np.nonzero(delta > thr)[0]
    if len(above) == 0:
        return 0.0
    last = above[-1]
    if last + 1 >= len(t):
        return float("nan")
    return float(t[last + 1])


def fit_rate(t: np.ndarray, delta: np.ndarray, lo: float = 0.5, hi: float = 0.05) -> float:
    """Kemiringan regresi ln(delta) terhadap t di jendela delta0*lo .. delta0*hi.

    Diselesaikan sebagai least squares [t 1] [a b]^T = ln(env).
    env(t) = max_{s >= t} delta(s) adalah selubung atas, supaya osilasi
    (mode teredam-kurang) tidak membuat garis regresi miring palsu.
    """
    delta = np.maximum.accumulate(np.asarray(delta)[::-1])[::-1]
    d0 = delta[0]
    m = (delta <= lo * d0) & (delta >= hi * d0)
    # ambil hanya segmen sebelum pertama kali menembus hi
    if m.sum() < 3:
        return float("nan")
    idx = np.nonzero(m)[0]
    M = np.stack([t[idx], np.ones(len(idx))], axis=1)
    coef, *_ = np.linalg.lstsq(M, np.log(delta[idx]), rcond=None)
    return float(-coef[0])

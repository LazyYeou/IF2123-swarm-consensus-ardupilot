"""Graf komunikasi swarm, matriks Laplacian, dan analisis spektralnya.

Semua besaran aljabar yang dipakai di makalah dihitung di sini:
matriks ketetanggaan A, matriks derajat D, Laplacian L = D - A,
dekomposisi eigen L = Q diag(lambda) Q^T, nilai Fiedler lambda_2,
vektor Fiedler, dan rasio eigen lambda_N / lambda_2.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Topologi
# ---------------------------------------------------------------------------

def edges_path(n: int) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def edges_ring(n: int) -> list[tuple[int, int]]:
    return edges_path(n) + [(n - 1, 0)]


def edges_star(n: int) -> list[tuple[int, int]]:
    return [(0, i) for i in range(1, n)]


def edges_ring_chords(n: int) -> list[tuple[int, int]]:
    """Cincin ditambah tali busur ke drone di seberangnya (i, i + n/2)."""
    e = edges_ring(n)
    e += [(i, i + n // 2) for i in range(n // 2)]
    return e


def edges_two_clusters(n: int) -> list[tuple[int, int]]:
    """Dua klaster segitiga {0,1,2} dan {3,4,5} yang dihubungkan dua jembatan (2-3, 5-0)."""
    assert n == 6, "topologi dua klaster didefinisikan untuk N = 6"
    return [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3), (5, 0)]


def edges_complete(n: int) -> list[tuple[int, int]]:
    return list(itertools.combinations(range(n), 2))


TOPOLOGIES = {
    "path": edges_path,
    "ring": edges_ring,
    "star": edges_star,
    "ring_chords": edges_ring_chords,
    "complete": edges_complete,
    "two_clusters": edges_two_clusters,
}

TOPOLOGY_LABEL = {
    "path": "Lintasan",
    "ring": "Cincin",
    "star": "Bintang",
    "ring_chords": "Cincin + tali busur",
    "complete": "Lengkap",
    "two_clusters": "Dua klaster",
}


def adjacency(n: int, edges) -> np.ndarray:
    a = np.zeros((n, n))
    for i, j in edges:
        if i == j:
            continue
        a[i, j] = a[j, i] = 1.0
    return a


def laplacian(a: np.ndarray) -> np.ndarray:
    return np.diag(a.sum(axis=1)) - a


@dataclass
class Spectrum:
    eigvals: np.ndarray   # terurut naik
    eigvecs: np.ndarray   # kolom = vektor eigen ortonormal
    lambda2: float
    lambdaN: float
    fiedler: np.ndarray

    @property
    def eigenratio(self) -> float:
        return self.lambdaN / self.lambda2 if self.lambda2 > 1e-9 else float("inf")

    @property
    def n_components(self) -> int:
        """Multiplisitas nilai eigen 0 = jumlah komponen terhubung."""
        return int(np.sum(self.eigvals < 1e-9))


def spectrum(L: np.ndarray) -> Spectrum:
    # L simetris -> eigh memberi Q ortogonal (teorema spektral)
    w, q = np.linalg.eigh(L)
    w = np.where(np.abs(w) < 1e-12, 0.0, w)
    return Spectrum(eigvals=w, eigvecs=q, lambda2=float(w[1]),
                    lambdaN=float(w[-1]), fiedler=q[:, 1].copy())


def topology(name: str, n: int):
    e = TOPOLOGIES[name](n)
    a = adjacency(n, e)
    return e, a, laplacian(a)


def random_connected(n: int, p: float, rng: np.random.Generator):
    """Graf acak Erdos-Renyi yang dijamin terhubung (diulang sampai terhubung)."""
    while True:
        e = [(i, j) for i, j in itertools.combinations(range(n), 2) if rng.random() < p]
        a = adjacency(n, e)
        s = spectrum(laplacian(a))
        if s.lambda2 > 1e-6:
            return e, a, laplacian(a)


# ---------------------------------------------------------------------------
# Prediksi waktu konvergensi
# ---------------------------------------------------------------------------

def dominant_rate(k: float, lam: float, tau: float) -> float:
    """Laju peluruhan mode-lambda untuk drone dengan loop kecepatan orde-1.

    Per mode: tau*x'' + x' + k*lam*x = 0  ->  s = (-1 +- sqrt(1 - 4 tau k lam)) / (2 tau)
    Laju peluruhan = -Re(s) terkecil. Untuk tau -> 0 hasilnya k*lam.
    """
    if tau <= 0:
        return k * lam
    disc = 1.0 - 4.0 * tau * k * lam
    if disc >= 0:
        return (1.0 - np.sqrt(disc)) / (2.0 * tau)
    return 1.0 / (2.0 * tau)


def predicted_time(k: float, lam2: float, eps: float = 0.05, tau: float = 0.0) -> float:
    return np.log(1.0 / eps) / dominant_rate(k, lam2, tau)


def critical_gain(lamN: float, tau: float) -> float:
    """Gain terbesar yang membuat semua mode teredam kritis/lebih: 4 tau k lamN <= 1."""
    return 1.0 / (4.0 * tau * lamN)


def stability_gain(tau: float, delay: float) -> float:
    """Batas K* sehingga mode-lambda stabil bila k*lambda < K*.

    Persamaan karakteristik per mode dengan lag tau dan delay d:
        tau s^2 + s + c e^{-s d} = 0,   c = k*lambda.
    Di batas stabil s = j w: tau w = cot(w d) dan c = w / sin(w d).
    Akar w dicari dengan bisection pada (0, pi/(2d)).
    """
    if delay <= 0:
        return float("inf")
    f = lambda w: tau * w - 1.0 / np.tan(w * delay)
    lo, hi = 1e-6, np.pi / (2 * delay) - 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    w = 0.5 * (lo + hi)
    return float(w / np.sin(w * delay))


def mode_rate(c: float, tau: float, delay: float) -> float:
    """Laju peluruhan satu mode (c = k*lambda) untuk drone dengan lag tau dan delay d.

    Delay e^{-sd} diganti aproksimasi Pade orde-2 sehingga persamaan karakteristik
        (tau s^2 + s)(1 + sd/2 + s^2 d^2/12) + c (1 - sd/2 + s^2 d^2/12) = 0
    menjadi polinomial derajat 4. Laju = -max Re(akar). Nilai negatif = mode tak stabil.
    """
    if delay <= 0:
        return dominant_rate(c, 1.0, tau)
    d = delay
    p1 = np.array([tau, 1.0, 0.0])                  # tau s^2 + s
    q = np.array([d * d / 12, d / 2, 1.0])          # 1 + sd/2 + s^2 d^2/12
    r = np.array([d * d / 12, -d / 2, 1.0])         # 1 - sd/2 + s^2 d^2/12
    poly = np.polyadd(np.polymul(p1, q), c * r)
    return float(-np.max(np.roots(poly).real))


def swarm_rate(eigvals, k: float, tau: float, delay: float) -> float:
    """Laju konvergensi swarm = laju mode paling lambat di antara lambda_2..lambda_N."""
    lam = [l for l in eigvals if l > 1e-9]
    return min(mode_rate(k * l, tau, delay) for l in lam)

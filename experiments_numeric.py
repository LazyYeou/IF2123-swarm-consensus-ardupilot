#!/usr/bin/env python3
"""Eksperimen numerik untuk makalah (tanpa ArduPilot): E1-E4.

Hasil: results/numeric/*.csv dan *.json, dipakai make_figures.py.
"""
from __future__ import annotations

import json
import os

import numpy as np

from consensus.analysis import summarize
from consensus.graph import (TOPOLOGIES, dominant_rate, laplacian, stability_gain, swarm_rate,
                             random_connected, spectrum, topology)
from run_swarm import main as run

OUT = "results/numeric"
# tau dan delay diambil dari identifikasi ArduCopter SITL (identify_tau.py)
_ID = "results/tau_sitl.json"
if os.path.exists(_ID):
    _d = json.load(open(_ID))
    TAU, DELAY = _d["tau"], _d["delay"]
else:
    TAU, DELAY = 0.33, 0.57
K = 0.25


def run_case(name, topo, k, duration=60, extra=(), tau=TAU):
    log = f"{OUT}/{name}.csv"
    args = ["--backend", "sim", "--topology", topo, "--k", str(k), "--duration", str(duration),
            "--tau", str(tau), "--delay", str(DELAY), "--log", log, *extra]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        run(args)
    return summarize(log)


def e1_topologies():
    rows = []
    for topo in TOPOLOGIES:
        s = run_case(f"e1_{topo}", topo, K)
        sp = spectrum(topology(topo, 6)[2])
        rows.append(dict(topology=topo, lambda2=sp.lambda2, lambdaN=sp.lambdaN,
                         eigvals=sp.eigvals.tolist(), pred_ideal=K * sp.lambda2,
                         pred_spec=swarm_rate(sp.eigvals, K, TAU, DELAY),
                         rate=s["rate"], settle=s["settle"], rebound=s["rebound"]))
        print("E1", rows[-1])
    return rows


def e2_random(n_graphs=120, seed=11):
    """Graf acak terhubung: laju terukur vs prediksi, untuk tau=0 (ideal) dan tau=TAU."""
    rng = np.random.default_rng(seed)
    import contextlib, io
    from consensus.backends import SimBackend
    from consensus.controller import ConsensusController, hexagon_offsets, fit_rate
    from run_swarm import initial_positions
    rows = []
    off = hexagon_offsets(6, 5.0)
    p0 = initial_positions(6, 7)
    for g in range(n_graphs):
        e, A, L = random_connected(6, rng.uniform(0.25, 0.9), rng)
        sp = spectrum(L)
        k = 0.15  # gain kecil -> saturasi jarang, efek lambda2 terlihat jelas
        for tau in (0.0, TAU):
            veh = SimBackend(p0, tau=tau, cmd_delay=0.0 if tau == 0 else DELAY,
                             gps_sigma=0.0 if tau == 0 else 0.05, seed=g, amax=1e9 if tau == 0 else 2.5)
            ctrl = ConsensusController(A, off, k, vmax=1e9 if tau == 0 else 5.0)
            ts, ds = [], []
            for step in range(1200):
                p = veh.positions()
                xi = p - off
                ts.append(veh.now()); ds.append(np.linalg.norm(xi - xi.mean(0)))
                veh.send_velocity(ctrl.command(p, veh.now()), 0.1)
            # tanpa noise jendela bisa diambil jauh di ekor, saat mode cepat sudah hilang
            r = (fit_rate(np.array(ts), np.array(ds), lo=0.02, hi=1e-4) if tau == 0
                 else fit_rate(np.array(ts), np.array(ds), lo=0.3, hi=0.03))
            rows.append(dict(graph=g, tau=tau, n_edges=len(e), lambda2=sp.lambda2,
                             lambdaN=sp.lambdaN, k=k, pred_ideal=k * sp.lambda2,
                             eigvals=sp.eigvals.tolist(),
                             pred_spec=swarm_rate(sp.eigvals, k, TAU, DELAY) if tau > 0 else k * sp.lambda2,
                             rate=r))
        print("E2", g, round(sp.lambda2, 3), rows[-2]["rate"], rows[-1]["rate"])
    return rows


def e3_gain_sweep():
    """Sapuan gain: nilai k*lambda_N sama untuk cincin dan graf lengkap."""
    kstar = stability_gain(TAU, DELAY)
    rows = []
    for topo in ("ring", "complete"):
        sp = spectrum(topology(topo, 6)[2])
        for kl in np.round(np.arange(0.2, 3.01, 0.2), 2):
            k = float(kl / sp.lambdaN)
            s = run_case(f"e3_{topo}_kl{kl}", topo, k, duration=45)
            rows.append(dict(topology=topo, k=k, k_lambdaN=float(kl), lambda2=sp.lambda2,
                             lambdaN=sp.lambdaN, k_max=kstar / sp.lambdaN, rate=s["rate"],
                             pred_spec=swarm_rate(sp.eigvals, k, TAU, DELAY),
                             settle=s["settle"], rebound=s["rebound"],
                             final_delta=float(s["delta"][-1])))
    print("E3 K* =", kstar)
    return rows


def e4_link_failure():
    """Kepekaan lambda2 terhadap tiap link + skenario link putus di udara."""
    e, A, L = topology("two_clusters", 6)
    sp = spectrum(L)
    f = sp.fiedler
    crit = []
    for (i, j) in e:
        A2 = A.copy(); A2[i, j] = A2[j, i] = 0
        l2 = spectrum(laplacian(A2)).lambda2
        crit.append(dict(edge=f"{i}-{j}", fiedler_diff2=float((f[i] - f[j]) ** 2),
                         lambda2_after=l2, drop=sp.lambda2 - l2))
    scen = {
        "none": [],
        "intra_0-1": ["--fail", "0-1@3"],
        "bridge_2-3": ["--fail", "2-3@3"],
        "both_bridges": ["--fail", "2-3@3", "--fail", "5-0@3"],
    }
    res = {}
    for name, extra in scen.items():
        s = run_case(f"e4_{name}", "two_clusters", K, duration=50, extra=extra)
        res[name] = dict(rate=s["rate"], settle=s["settle"], final_delta=float(s["delta"][-1]))
        print("E4", name, res[name])
    A_b = A.copy(); A_b[2, 3] = A_b[3, 2] = 0
    sp_b = spectrum(laplacian(A_b))
    return dict(fiedler=f.tolist(), lambda2=sp.lambda2, criticality=crit, scenarios=res,
                pred_none=swarm_rate(sp.eigvals, K, TAU, DELAY),
                pred_bridge=swarm_rate(sp_b.eigvals, K, TAU, DELAY), lambda2_bridge=sp_b.lambda2)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    out = dict(tau=TAU, delay=DELAY, kstar=stability_gain(TAU, DELAY), k=K, e1=e1_topologies(), e3=e3_gain_sweep(), e4=e4_link_failure())
    out["e2"] = e2_random()
    with open(f"{OUT}/summary.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("tersimpan:", f"{OUT}/summary.json")

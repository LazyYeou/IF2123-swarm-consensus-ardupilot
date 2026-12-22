#!/usr/bin/env python3
"""Jalankan satu eksperimen konsensus formasi.

Contoh:
  # uji cepat tanpa ArduPilot
  python3 run_swarm.py --backend sim --topology ring --k 0.3 --log logs/sim_ring.csv

  # dengan 6 instans ArduCopter SITL (+ Gazebo) yang sudah jalan
  python3 run_swarm.py --backend mavlink --topology ring --k 0.3 --log logs/sitl_ring.csv

  # link 0-1 dan 3-4 putus di detik ke-5 (graf terpecah)
  python3 run_swarm.py --backend mavlink --topology ring --fail 0-1@5 --fail 3-4@5 ...
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

from consensus.backends import MavlinkBackend, SimBackend
from consensus.controller import ConsensusController, LinkEvent, disagreement, hexagon_offsets
from consensus.graph import spectrum, topology


def initial_positions(n: int, seed: int) -> np.ndarray:
    """Posisi awal acak tapi tetap (seed sama -> semua eksperimen mulai dari titik sama)."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-15, 15, size=(n, 2))
    z = rng.uniform(6, 14, size=(n, 1))
    return np.hstack([xy, z])


def parse_event(s: str, up: bool) -> LinkEvent:
    pair, t = s.split("@")
    i, j = (int(x) for x in pair.split("-"))
    return LinkEvent(float(t), i, j, up)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "mavlink"], default="sim")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--topology", default="ring",
                    choices=["path", "ring", "star", "ring_chords", "complete", "two_clusters"])
    ap.add_argument("--k", type=float, default=0.25, help="gain konsensus [1/s]")
    ap.add_argument("--radius", type=float, default=5.0, help="jari-jari formasi [m]")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--rate", type=float, default=10.0, help="frekuensi kendali [Hz]")
    ap.add_argument("--vmax", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fail", action="append", default=[], help="i-j@t : link putus")
    ap.add_argument("--restore", action="append", default=[], help="i-j@t : link pulih")
    ap.add_argument("--tau", type=float, default=0.5, help="(sim) konstanta waktu loop kecepatan")
    ap.add_argument("--delay", type=float, default=0.5, help="(sim) delay perintah [s]")
    ap.add_argument("--base-port", type=int, default=5760, help="(mavlink) port TCP instans 0")
    ap.add_argument("--skip-prep", action="store_true", help="(mavlink) drone sudah di udara")
    ap.add_argument("--no-land", action="store_true")
    ap.add_argument("--log", required=True)
    a = ap.parse_args(argv)

    edges, A, L = topology(a.topology, a.n)
    sp = spectrum(L)
    offsets = hexagon_offsets(a.n, a.radius)
    p0 = initial_positions(a.n, a.seed)
    events = [parse_event(s, False) for s in a.fail] + [parse_event(s, True) for s in a.restore]

    print(f"Topologi {a.topology}: eigen L = {np.round(sp.eigvals, 4)}")
    print(f"lambda2 = {sp.lambda2:.4f}, lambdaN = {sp.lambdaN:.4f}, k*lambda2 = {a.k * sp.lambda2:.4f}")

    if a.backend == "sim":
        veh = SimBackend(p0, tau=a.tau, cmd_delay=a.delay, seed=a.seed)
    else:
        veh = MavlinkBackend(a.n, base_port=a.base_port, rate_hz=a.rate)
        veh.wait_positions()
        if not a.skip_prep:
            veh.arm_and_takeoff(p0[:, 2])
            print("menuju posisi awal eksperimen ...")
            veh.goto(p0)

    ctrl = ConsensusController(A, offsets, a.k, vmax=a.vmax, events=events)
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    meta = dict(topology=a.topology, n=a.n, k=a.k, edges=edges, offsets=offsets.tolist(),
                eigvals=sp.eigvals.tolist(), lambda2=sp.lambda2, lambdaN=sp.lambdaN,
                rate=a.rate, backend=a.backend, tau_sim=a.tau if a.backend == "sim" else None,
                delay_sim=a.delay if a.backend == "sim" else None,
                events=[e.__dict__ for e in events], p0=p0.tolist())
    with open(os.path.splitext(a.log)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)

    dt = 1.0 / a.rate
    t_start = veh.now()
    with open(a.log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "drone", "x", "y", "z", "vx", "vy", "vz", "cx", "cy", "cz"])
        step = 0
        while True:
            t = veh.now() - t_start
            if t > a.duration:
                break
            p = veh.positions()
            vel = veh.velocities()
            cmd = ctrl.command(p, t)
            for i in range(a.n):
                w.writerow([f"{t:.3f}", i, *np.round(p[i], 4), *np.round(vel[i], 4),
                            *np.round(cmd[i], 4)])
            if step % int(a.rate) == 0:
                print(f"t={t:6.1f}s  delta={disagreement(p, offsets):7.3f} m")
            veh.send_velocity(cmd, dt)
            step += 1

    if a.backend == "mavlink" and not a.no_land:
        veh.land()
    print("selesai, log:", a.log)


if __name__ == "__main__":
    sys.exit(main())

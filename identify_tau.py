#!/usr/bin/env python3
"""Identifikasi konstanta waktu tau dan delay d loop kecepatan GUIDED ArduCopter.

Satu drone diberi perintah step kecepatan, lalu respons v(t) dicocokkan dengan
model orde-1 + delay:  v(t) = V * (1 - exp(-(t - d)/tau)),  t >= d.
Untuk d tetap, ln(1 - v/V) = -(t - d)/tau linier -> diselesaikan dengan least squares,
lalu d dipilih dari grid yang memberi residu terkecil.

  python3 identify_tau.py --backend mavlink --drone 0      # SITL harus sudah jalan
  python3 identify_tau.py --backend sim                    # cek dengan model numerik
"""
import argparse
import json
import time

import numpy as np


def fit_first_order(t, v, V):
    best = None
    for d in np.arange(0.0, 1.5, 0.01):
        m = (t > d) & (v > 0.1 * V) & (v < 0.9 * V)
        if m.sum() < 4:
            continue
        y = np.log(1 - v[m] / V)
        x = t[m] - d
        # model y = -x / tau  (garis lewat titik asal) -> least squares 1 parameter
        slope = float(x @ y / (x @ x))
        res = float(np.sum((y - slope * x) ** 2))
        if best is None or res < best[2]:
            best = (-1.0 / slope, d, res)
    return best[0], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "mavlink"], default="sim")
    ap.add_argument("--n", type=int, default=6, help="(mavlink) jumlah instans yang jalan")
    ap.add_argument("--drone", type=int, default=0)
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--airborne", action="store_true", help="(mavlink) drone sudah di udara")
    ap.add_argument("--out", default="results/tau_ident.json")
    a = ap.parse_args()

    if a.backend == "sim":
        from consensus.backends import SimBackend
        veh = SimBackend(np.zeros((1, 3)), tau=0.5)
        idx, n = 0, 1
    else:
        from consensus.backends import MavlinkBackend
        veh = MavlinkBackend(a.n)
        veh.wait_positions()
        idx, n = a.drone, a.n
        if not a.airborne:
            veh.arm_and_takeoff([10.0 + 2.0 * i for i in range(n)])

    rate = 20.0
    fits, traces = [], []
    for r in range(a.repeats):
        sign = 1 if r % 2 == 0 else -1
        zero = np.zeros((n, 3))
        veh.send_velocity(zero, 3.0)
        cmd = zero.copy()
        cmd[idx, 0] = sign * a.speed
        t0 = veh.now()
        ts, vs = [], []
        while veh.now() - t0 < 5.0:
            veh.send_velocity(cmd, 1.0 / rate)
            ts.append(veh.now() - t0)
            vs.append(sign * veh.velocities()[idx, 0])
        ts, vs = np.array(ts), np.array(vs)
        V = float(np.median(vs[ts > 4.0]))
        tau, d = fit_first_order(ts, vs, V)
        fits.append((tau, d, V))
        traces.append(dict(t=ts.tolist(), v=vs.tolist()))
        print(f"step {r}: tau = {tau:.3f} s, delay = {d:.2f} s, V_ss = {V:.2f} m/s")
    veh.send_velocity(np.zeros((n, 3)), 2.0)
    if a.backend == "mavlink" and not a.airborne:
        veh.land()

    tau = float(np.mean([f[0] for f in fits]))
    d = float(np.mean([f[1] for f in fits]))
    print(f"rata-rata: tau = {tau:.3f} s, delay = {d:.2f} s")
    with open(a.out, "w") as f:
        json.dump(dict(tau=tau, delay=d, fits=fits, traces=traces, cmd=a.speed), f)


if __name__ == "__main__":
    main()

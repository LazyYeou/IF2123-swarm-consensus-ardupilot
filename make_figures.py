#!/usr/bin/env python3
"""Semua gambar dan tabel makalah.

Membaca results/numeric (model numerik), results/sitl (ArduPilot SITL) dan, bila ada,
results/gazebo. Gambar ditulis ke paper/figures, angka tabel ke results/tables.json.
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from consensus.analysis import summarize
from consensus.graph import (TOPOLOGIES, TOPOLOGY_LABEL, laplacian, spectrum,
                             stability_gain, swarm_rate, topology)

FIG = "paper/figures"
os.makedirs(FIG, exist_ok=True)
# palet kategorikal tetap (urutan slot tidak pernah diacak)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARK = ["o", "s", "^", "D", "v", "P"]
TOPO = list(TOPOLOGIES)
COLOR = {t: SERIES[i] for i, t in enumerate(TOPO)}
TEXT2 = "#555555"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
})
COLW = 3.45  # lebar satu kolom IEEE (inci)

num = json.load(open("results/numeric/summary.json"))
TAU, DELAY, K = num["tau"], num["delay"], num["k"]
KSTAR = stability_gain(TAU, DELAY)


def src_dir():
    for d in ("results/gazebo", "results/sitl"):
        if glob.glob(f"{d}/e1_*.csv"):
            return d
    return None


SITL = src_dir()
SITL_LABEL = "Gazebo + ArduPilot" if SITL and "gazebo" in SITL else "ArduPilot SITL"
tables = {"tau": TAU, "delay": DELAY, "kstar": KSTAR, "k": K, "sitl_source": SITL}


def maybe(path):
    return summarize(path) if path and os.path.exists(path) else None


# ---------------------------------------------------------------------------
# Gambar 1: topologi
# ---------------------------------------------------------------------------
def fig_topologies():
    fig, axs = plt.subplots(2, 3, figsize=(COLW, 2.55))
    ang = np.pi / 2 - 2 * np.pi * np.arange(6) / 6
    xy = np.stack([np.cos(ang), np.sin(ang)], 1)
    for ax, t in zip(axs.flat, TOPO):
        e, A, L = topology(t, 6)
        sp = spectrum(L)
        for i, j in e:
            ax.plot(*xy[[i, j]].T, color="#9a9a9a", lw=0.9, zorder=1)
        ax.scatter(*xy.T, s=70, color=COLOR[t], edgecolor="white", linewidth=1.2, zorder=2)
        for i in range(6):
            ax.text(*xy[i], str(i), ha="center", va="center", fontsize=5.5, color="white",
                    zorder=3, fontweight="bold")
        ax.set_title(f"{TOPOLOGY_LABEL[t]}\n$\\lambda_2$={sp.lambda2:.3g}, $\\lambda_N$={sp.lambdaN:.3g}",
                     fontsize=6.5, pad=2)
        ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(pad=0.2, h_pad=0.4)
    fig.savefig(f"{FIG}/topologies.pdf"); plt.close(fig)


# ---------------------------------------------------------------------------
# Gambar 2: delta(t) per topologi
# ---------------------------------------------------------------------------
def fig_delta_topologies():
    fig, axs = plt.subplots(1, 2, figsize=(COLW, 1.75), sharey=True)
    rows = []
    for col, (d, name) in enumerate([("results/numeric", "Model numerik"), (SITL, SITL_LABEL)]):
        ax = axs[col]
        for t in TOPO:
            s = maybe(f"{d}/e1_{t}.csv") if d else None
            if s is None:
                continue
            ax.semilogy(s["t"], s["delta"] / s["delta"][0], color=COLOR[t], lw=1.1,
                        label=TOPOLOGY_LABEL[t])
            if col == 1 or SITL is None:
                pass
        ax.axhline(0.05, color=TEXT2, lw=0.7, ls=":")
        ax.set_title(name); ax.set_xlabel("t (s)"); ax.set_xlim(0, 60); ax.set_ylim(3e-3, 1.5)
    axs[0].set_ylabel(r"$\delta(t)/\delta(0)$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), handlelength=1.4,
               columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{FIG}/delta_topologies.pdf"); plt.close(fig)

    for t in TOPO:
        sp = spectrum(topology(t, 6)[2])
        sn = maybe(f"results/numeric/e1_{t}.csv")
        ss = maybe(f"{SITL}/e1_{t}.csv") if SITL else None
        rows.append(dict(topology=t, label=TOPOLOGY_LABEL[t], eig=sp.eigvals.tolist(),
                         lambda2=sp.lambda2, lambdaN=sp.lambdaN, ideal=K * sp.lambda2,
                         pred=swarm_rate(sp.eigvals, K, TAU, DELAY),
                         num_rate=sn["rate"], num_settle=sn["settle"],
                         sitl_rate=ss["rate"] if ss else None,
                         sitl_settle=ss["settle"] if ss else None))
    tables["e1"] = rows


# ---------------------------------------------------------------------------
# Gambar 3: laju terukur vs prediksi spektral
# ---------------------------------------------------------------------------
def fig_rate_scatter():
    fig, axs = plt.subplots(1, 2, figsize=(COLW, 1.85))
    e2 = num["e2"]
    ideal = [r for r in e2 if r["tau"] == 0]
    real = [r for r in e2 if r["tau"] > 0]
    ax = axs[0]
    x = np.array([r["pred_spec"] for r in ideal]); y = np.array([r["rate"] for r in ideal])
    ax.scatter(x, y, s=9, color=SERIES[0], alpha=0.75, linewidth=0)
    lim = [0, max(x.max(), y.max()) * 1.08]
    ax.plot(lim, lim, color=TEXT2, lw=0.7, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title("Tanpa lag/delay"); ax.set_xlabel(r"prediksi $k\lambda_2$ (1/s)")
    ax.set_ylabel("laju terukur (1/s)")
    tables["e2_ideal_mape"] = float(np.mean(np.abs(y - x) / x))

    ax = axs[1]
    x2 = np.array([r["pred_spec"] for r in real]); y2 = np.array([r["rate"] for r in real])
    ok = ~np.isnan(y2)
    ax.scatter(x2[ok], y2[ok], s=9, color=SERIES[1], alpha=0.75, linewidth=0, label="graf acak (numerik)")
    if SITL:
        for i, t in enumerate(TOPO):
            r = next(r for r in tables["e1"] if r["topology"] == t)
            if r["sitl_rate"] is not None:
                ax.scatter(r["pred"], r["sitl_rate"], s=26, marker=MARK[i], color=COLOR[t],
                           edgecolor="black", linewidth=0.5, zorder=3)
    lim = [0, max(np.nanmax(x2), np.nanmax(y2)) * 1.1]
    ax.plot(lim, lim, color=TEXT2, lw=0.7, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(r"Lag $\tau$ + delay $d$")
    ax.set_xlabel(r"prediksi spektral $\sigma_{\min}$ (1/s)")
    tables["e2_real_mape"] = float(np.mean(np.abs(y2[ok] - x2[ok]) / x2[ok]))
    tables["e2_real_corr"] = float(np.corrcoef(x2[ok], y2[ok])[0, 1])
    tables["e2_n"] = int(len(ideal))
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{FIG}/rate_scatter.pdf"); plt.close(fig)


# ---------------------------------------------------------------------------
# Gambar 4: sapuan gain terhadap k*lambda_N
# ---------------------------------------------------------------------------
def fig_gain_sweep():
    fig, axs = plt.subplots(1, 2, figsize=(COLW, 1.75))
    e3 = num["e3"]
    out = []
    for t, c, m in (("ring", COLOR["ring"], "s"), ("complete", COLOR["complete"], "D")):
        r = [x for x in e3 if x["topology"] == t]
        kl = np.array([x["k_lambdaN"] for x in r])
        settle = np.array([x["settle"] if x["settle"] == x["settle"] else np.nan for x in r])
        reb = np.array([x["rebound"] for x in r])
        axs[0].plot(kl, settle, color=c, lw=1.2, label=f"{TOPOLOGY_LABEL[t]} (numerik)")
        axs[1].plot(kl, reb, color=c, lw=1.2)
        if SITL:
            pts = []
            for f in sorted(glob.glob(f"{SITL}/e3_{t}_kl*.csv")):
                klv = float(f.split("_kl")[1][:-4])
                s = summarize(f)
                pts.append((klv, s["settle"], s["rebound"]))
                out.append(dict(topology=t, k_lambdaN=klv, settle=s["settle"], rebound=s["rebound"],
                                final_delta=float(s["delta"][-1])))
            if pts:
                p = np.array(pts, float)
                axs[0].scatter(p[:, 0], p[:, 1], marker=m, s=20, color=c, edgecolor="black",
                               linewidth=0.5, zorder=3, label=f"{TOPOLOGY_LABEL[t]} (SITL)")
                axs[1].scatter(p[:, 0], p[:, 2], marker=m, s=20, color=c, edgecolor="black",
                               linewidth=0.5, zorder=3)
    for ax in axs:
        ax.axvline(KSTAR, color=TEXT2, lw=0.8, ls="--")
        ax.set_xlabel(r"$k\lambda_N$")
    axs[0].text(KSTAR - 0.06, 44, r"$K^*$", ha="right", va="top", fontsize=7, color=TEXT2)
    axs[0].set_ylabel(r"$T_{5\%}$ (s)"); axs[0].set_ylim(0, 46)
    axs[1].set_ylabel("rebound"); axs[1].set_ylim(bottom=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.2), handlelength=1.4)
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{FIG}/gain_sweep.pdf"); plt.close(fig)
    tables["e3_sitl"] = out


# ---------------------------------------------------------------------------
# Gambar 5: link putus
# ---------------------------------------------------------------------------
SCEN = [("none", "tanpa gangguan"), ("intra_0-1", "putus 0-1 (dalam klaster)"),
        ("bridge_2-3", "putus 2-3 (jembatan)"), ("both_bridges", "putus 2-3 dan 5-0")]


def fig_link_failure():
    d = SITL or "results/numeric"
    fig, ax = plt.subplots(figsize=(COLW, 1.55))
    rows = []
    for i, (s, lab) in enumerate(SCEN):
        f = f"{d}/e4_{s}.csv" if s != "none" else f"{d}/e1_two_clusters.csv"
        if not os.path.exists(f):
            f = f"results/numeric/e4_{s}.csv"
        r = summarize(f)
        ax.semilogy(r["t"], r["delta"] / r["delta"][0], color=SERIES[[0, 2, 1, 4][i]], lw=1.2, label=lab)
        rn = summarize(f"results/numeric/e4_{s}.csv")
        rows.append(dict(scenario=s, label=lab, rate=r["rate"], settle=r["settle"],
                         final=float(r["delta"][-1]), num_rate=rn["rate"], num_settle=rn["settle"]))
    ax.axvline(3, color=TEXT2, lw=0.7, ls=":")
    ax.text(3.6, 1.0, "link putus", fontsize=6.5, color=TEXT2, va="top")
    ax.set_xlabel("t (s)"); ax.set_ylabel(r"$\delta(t)/\delta(0)$"); ax.set_xlim(0, 50)
    ax.set_ylim(3e-3, 1.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.5)
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{FIG}/link_failure.pdf"); plt.close(fig)
    tables["e4"] = dict(rows=rows, criticality=num["e4"]["criticality"], fiedler=num["e4"]["fiedler"],
                        pred_none=num["e4"]["pred_none"], pred_bridge=num["e4"]["pred_bridge"],
                        lambda2_bridge=num["e4"]["lambda2_bridge"])


# ---------------------------------------------------------------------------
# Gambar 6: lintasan horizontal
# ---------------------------------------------------------------------------
def fig_trajectories():
    d = SITL or "results/numeric"
    cases = [(f"{d}/e1_ring.csv", "Cincin: formasi terbentuk"),
             (f"{d}/e4_both_bridges.csv", "Dua jembatan putus: swarm terbelah")]
    fig, axs = plt.subplots(1, 2, figsize=(COLW, 1.9))
    for ax, (f, title) in zip(axs, cases):
        if not os.path.exists(f):
            f = f.replace(d, "results/numeric")
        r = summarize(f)
        P = r["P"]
        for i in range(P.shape[1]):
            ax.plot(P[:, i, 1], P[:, i, 0], color=SERIES[i], lw=0.9)
            ax.scatter(P[0, i, 1], P[0, i, 0], s=12, color=SERIES[i], marker="o",
                       edgecolor="white", linewidth=0.6, zorder=3)
            ax.scatter(P[-1, i, 1], P[-1, i, 0], s=22, color=SERIES[i], marker="X",
                       edgecolor="black", linewidth=0.4, zorder=4)
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("timur (m)"); ax.set_aspect("equal", adjustable="datalim")
    axs[0].set_ylabel("utara (m)")
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{FIG}/trajectories.pdf"); plt.close(fig)


# ---------------------------------------------------------------------------
# Gambar 7: identifikasi tau
# ---------------------------------------------------------------------------
def fig_tau():
    f = "results/tau_sitl.json"
    if not os.path.exists(f):
        return
    d = json.load(open(f))
    fig, ax = plt.subplots(figsize=(COLW, 1.45))
    V = d["cmd"]
    for k, tr in enumerate(d["traces"]):
        ax.plot(tr["t"], np.array(tr["v"]), color=SERIES[0], lw=0.9, alpha=0.6,
                label="ArduCopter SITL" if k == 0 else None)
    t = np.linspace(0, 5, 300)
    model = np.where(t > d["delay"], V * (1 - np.exp(-(t - d["delay"]) / d["tau"])), 0)
    ax.plot(t, model, color=SERIES[1], lw=1.4, ls="--",
            label=rf"model: $\tau$={d['tau']:.2f} s, $d$={d['delay']:.2f} s")
    ax.axhline(V, color=TEXT2, lw=0.6, ls=":")
    ax.set_xlim(0, 3.5); ax.set_xlabel("t (s)"); ax.set_ylabel("v (m/s)")
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{FIG}/tau_ident.pdf"); plt.close(fig)


# ---------------------------------------------------------------------------
# Gambar 8: cuplikan 3D formasi dari log simulasi
# ---------------------------------------------------------------------------
def fig_snapshots():
    d = SITL or "results/numeric"
    r = summarize(f"{d}/e1_ring.csv")
    t, P = r["t"], r["P"]
    e = topology("ring", 6)[0]
    times = [0.0, 4.0, 8.0, t[-1]]
    fig = plt.figure(figsize=(COLW, 3.0))
    for k, tt in enumerate(times):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d")
        i = int(np.argmin(np.abs(t - tt)))
        p = P[i]
        for a, b in e:
            ax.plot(*[[p[a, c], p[b, c]] for c in (1, 0, 2)], color="#9a9a9a", lw=0.7)
        ax.scatter(p[:, 1], p[:, 0], p[:, 2], s=26, c=SERIES, depthshade=False,
                   edgecolor="black", linewidth=0.4)
        for j in range(6):  # bayangan di tanah supaya posisi horizontal terbaca
            ax.plot([p[j, 1]] * 2, [p[j, 0]] * 2, [0, p[j, 2]], color=SERIES[j], lw=0.5, alpha=0.5)
        ax.set_xlim(-16, 16); ax.set_ylim(-16, 16); ax.set_zlim(0, 16)
        ax.set_title(f"t = {t[i]:.0f} s", fontsize=7, pad=-2)
        ax.tick_params(labelsize=5, pad=-2)
        ax.view_init(elev=22, azim=-60)
        ax.set_box_aspect((1, 1, 0.55))
    fig.subplots_adjust(left=0, right=0.97, bottom=0.02, top=0.95, wspace=0.0, hspace=0.12)
    fig.savefig(f"{FIG}/snapshots.pdf"); plt.close(fig)


def optimal_rate(eig):
    ks = np.linspace(0.005, 1.5, 600)
    vals = [swarm_rate(eig, k, TAU, DELAY) for k in ks]
    j = int(np.argmax(vals))
    return float(ks[j]), float(vals[j])


def write_numbers():
    """paper/numbers.tex: semua angka yang dikutip makalah, langsung dari hasil eksperimen."""
    f2 = lambda x, n=3: "n/a" if x is None or x != x else f"{x:.{n}f}"
    L = []
    cmd = lambda name, val: L.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    cmd("TAU", f"{TAU:.2f}"); cmd("DELAY", f"{DELAY:.2f}"); cmd("KSTAR", f"{KSTAR:.2f}")
    cmd("KGAIN", f"{K:.2f}")
    cmd("SIMNAME", SITL_LABEL)
    cmd("EtwoN", str(tables["e2_n"]))
    cmd("EtwoIdealMAPE", f"{100 * tables['e2_ideal_mape']:.1f}")
    cmd("EtwoRealMAPE", f"{100 * tables['e2_real_mape']:.1f}")
    cmd("EtwoCorr", f"{tables['e2_real_corr']:.2f}")
    # tabel E1
    rows = []
    for r in tables["e1"]:
        kopt, sopt = optimal_rate(r["eig"])
        r["k_opt"], r["sigma_opt"] = kopt, sopt
        eig = ", ".join(f"{v:.2g}" for v in r["eig"][1:])
        rows.append(f"{r['label']} & {r['lambda2']:.3f} & {r['lambdaN']:.2f} & {f2(r['pred'])} & "
                    f"{f2(r['num_rate'])} & {f2(r['sitl_rate'])} & {f2(r['sitl_settle'], 1)} & "
                    f"{sopt:.2f} \\\\")
    open("paper/table_e1.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
    # tabel kritikalitas link
    crit = tables["e4"]["criticality"]
    rows = [f"{c['edge']} & {c['fiedler_diff2']:.3f} & {c['lambda2_after']:.3f} & {abs(c['drop']) if abs(c['drop']) < 1e-9 else c['drop']:.3f} \\\\"
            for c in crit if c["edge"] in ("0-1", "0-2", "2-3")]
    open("paper/table_crit.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
    rows = [f"{r['label']} & {f2(r['num_rate'])} & {f2(r['rate'])} & {f2(r['settle'], 1)} & {r['final']:.2f} \\\\"
            for r in tables["e4"]["rows"]]
    open("paper/table_e4.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
    e4 = tables["e4"]
    cmd("PredNone", f"{e4['pred_none']:.3f}"); cmd("PredBridge", f"{e4['pred_bridge']:.3f}")
    cmd("LambdaBridge", f"{e4['lambda2_bridge']:.3f}")
    for r in tables["e1"]:
        tag = r["topology"].replace("_", "")
        cmd(f"Opt{tag}", f"{r['sigma_opt']:.2f}")
        cmd(f"Kopt{tag}", f"{r['k_opt']:.2f}")
        cmd(f"Sitl{tag}", f2(r["sitl_rate"]))
        cmd(f"Pred{tag}", f2(r["pred"]))
        cmd(f"Num{tag}", f2(r["num_rate"]))
        cmd(f"Settle{tag}", f2(r["sitl_settle"], 1))
    for r in tables.get("e3_sitl", []):
        tag = r["topology"] + {0.6: "A", 1.2: "B", 1.8: "C", 2.4: "D"}.get(round(r["k_lambdaN"], 1), "X")
        cmd(f"Gs{tag}", f2(r["settle"], 1)); cmd(f"Gr{tag}", f2(r["rebound"], 2))
        cmd(f"Gf{tag}", f2(r["final_delta"], 2))
    open("paper/numbers.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    fig_topologies()
    fig_delta_topologies()
    fig_rate_scatter()
    fig_gain_sweep()
    fig_link_failure()
    fig_trajectories()
    fig_tau()
    fig_snapshots()
    write_numbers()
    with open("results/tables.json", "w") as fh:
        json.dump(tables, fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in tables.items() if k not in ("e1", "e3_sitl", "e4")}, indent=1,
                     default=float))
    for r in tables["e1"]:
        print(r["topology"], round(r["lambda2"], 3), round(r["pred"], 3), round(r["num_rate"], 3),
              r["sitl_rate"] and round(r["sitl_rate"], 3), r["num_settle"], r["sitl_settle"])

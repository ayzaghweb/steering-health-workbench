"""Manuscript figures and the early-warning table, from the corrected model.
python -m core.figures --res results --out paper/figs"""
import argparse, json, os, shutil
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from .model import make_params, simulate, beta_eff, DEFAULT
from .manoeuvres import MANOEUVRES, step_rate
from . import indices as ix
from .analysis import run

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "lines.linewidth": 1.4,
                     "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
OUT = None


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=160)
    plt.close(fig)


CASES = [("Healthy", []), ("Air 2 %", [("air", 0.02)]), ("Friction x3", [("friction", 3)]),
         ("Backlash 1.5 mm", [("backlash", 1.5e-3)])]


def fig_tf(R):
    """BLA with its noise and nonlinear-distortion levels, from the periodic multisine."""
    b = R["bla"]["curves"]
    fig, ax = plt.subplots(3, 1, figsize=(5.2, 5.8), sharex=True)
    for k, lab in enumerate([c for c, _ in CASES]):
        c = b.get(lab) or b.get(lab.replace("Friction x3", "Friction x3 (outboard)"))
        if c is None:
            continue
        f = np.array(c["f"]); kw = dict(color=C[k], ls=LS[k], label=lab)
        ax[0].loglog(f, c["G"], **kw)
        ax[1].semilogx(f, c["phase"], **kw)
        ax[2].semilogx(f, 20 * np.log10(np.array(c["nl_rel"])), **kw)
        ax[2].semilogx(f, 20 * np.log10(np.array(c["n_rel"])), color=C[k], ls=":", lw=0.8)
    ax[0].set_ylabel(r"$|G_{BLA}|$ (N/rad)"); ax[1].set_ylabel("phase (deg)")
    ax[2].set_ylabel(r"level re $|G_{BLA}|$ (dB)"); ax[2].set_xlabel("frequency (Hz)")
    ax[2].text(0.02, 0.08, "solid: nonlinear distortion      dotted: noise",
               transform=ax[2].transAxes, fontsize=6.5)
    ax[2].set_xticks([0.3, 0.5, 1, 2, 3, 5], ["0.3", "0.5", "1", "2", "3", "5"])
    ax[2].xaxis.set_minor_formatter(NullFormatter())
    ax[0].legend(ncol=2, frameon=False, fontsize=6.5)
    save(fig, "fig01_tf_coherence")


def fig_effort_rate():
    rates = np.arange(100, 1001, 100)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for k, loss in enumerate([0.0, 0.4, 0.6]):
        T = []
        for r in rates:
            v, fn, Tm, _ = step_rate(r)
            T.append(np.max(np.abs(simulate(make_params([("pump", loss)], v=v), fn, Tm)["Tsw"])))
        ax.plot(rates, T, color=C[k], ls=LS[k], marker="o", ms=4, label=f"{int(loss * 100)} % flow loss")
        thr = np.degrees(DEFAULT["Qp"] * (1 - loss) / (DEFAULT["Ap"] * DEFAULT["rp"]))
        if thr < 1000:
            ax.axvline(thr, color=C[k], lw=0.7, ls=":")
    ax.set_xlabel("steering rate (deg/s)"); ax.set_ylabel("peak column torque (N m)"); ax.legend(frameon=False)
    save(fig, "fig03_effort_rate")


def fig_mechanisms():
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 5.0))
    v, fn, T, _ = MANOEUVRES["step600"]
    for k, (lab, f) in enumerate([("healthy", []), ("40 % flow loss", [("pump", 0.4)])]):
        o = simulate(make_params(f, v=v), fn, T)
        ax[0, 0].plot(o["t"], o["epsL"], color=C[k], ls=LS[k], label=lab)
        ax[0, 1].plot(o["t"], o["Tsw"], color=C[k], ls=LS[k], label=lab)
    ax[0, 0].set_title("(a) 600 deg/s step: tie-rod strain"); ax[0, 0].set_ylabel(r"strain ($\mu\varepsilon$)")
    ax[0, 1].set_title("(b) 600 deg/s step: column torque"); ax[0, 1].set_ylabel("torque (N m)")
    for a in ax[0]:
        a.set_xlabel("time (s)"); a.set_xlim(0.3, 2.0); a.legend(frameon=False)
    vw, fw, Tw, _ = MANOEUVRES["weave"]
    for k, (lab, f) in enumerate([("healthy", []), ("kingpin friction x3", [("friction", 3)]),
                                  ("backlash 1.5 mm", [("backlash", 1.5e-3)]), ("rack friction x3", [("rack_friction", 3)])]):
        o = simulate(make_params(f, v=vw), fw, Tw)
        m = o["t"] > 6.0
        ax[1, 0].plot(o["xr"][m] * 1e3, o["FL"][m], color=C[k], ls=LS[k], label=lab, lw=1.1)
    ax[1, 0].set_title("(c) weave: tie-rod force against rack travel"); ax[1, 0].set_xlabel("rack position (mm)")
    ax[1, 0].set_ylabel("tie-rod force (N)"); ax[1, 0].legend(frameon=False, fontsize=6)
    p = np.logspace(np.log10(1.5e5), np.log10(1e7), 200)
    for k, x0 in enumerate([0.0, 0.005, 0.01, 0.03]):
        ax[1, 1].loglog(p / 1e5, [beta_eff(pp, x0, 1500e6, 1.013e5, 0.3e5) / 1e6 for pp in p], color=C[k], ls=LS[k],
                        label=f"air {100 * x0:.1f} %")
    ax[1, 1].set_title("(d) effective bulk modulus, absolute pressure"); ax[1, 1].set_xlabel("absolute pressure (bar)")
    ax[1, 1].set_ylabel(r"$\beta_e$ (MPa)"); ax[1, 1].legend(frameon=False)
    fig.tight_layout(); save(fig, "fig04_mechanisms")


def fig_separability(R):
    det = R["population"]["detection"]
    det = sorted(det, key=lambda r: r["dprime"])
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.8))
    y = np.arange(len(det))
    ax[0].barh(y, [r["dprime"] for r in det], color=C[0], height=0.55)
    ax[0].set_yticks(y, [f"{r['fault']} ({r['index']})" for r in det]); ax[0].axvline(3, color="#8a8984", lw=0.8, ls="--")
    for yy, r in zip(y, det):
        ax[0].text(r["dprime"] + 0.15, yy, f"{r['dprime']:.1f}", va="center", fontsize=6.5, color="#52514e")
    ax[0].set_xlabel("deflection coefficient d'"); ax[0].set_title("(a) separability, best single index")
    d = np.linspace(1, 10, 200)
    ax[1].plot(d, stats.norm.cdf(d / np.sqrt(2)), color=C[0], label="AUC (binormal)")
    ax[1].plot(d, stats.norm.cdf(d - stats.norm.ppf(0.99)), color=C[1], ls="--", label="Pd at Pfa = 1 %")
    ax[1].plot(d, stats.norm.cdf(d - stats.norm.ppf(0.95)), color=C[2], ls="-.", label="Pd at Pfa = 5 %")
    for r in det:
        ax[1].plot(r["dprime"], r["pd1"], "o", ms=4, color=C[1])
    ax[1].set_xlabel("d'"); ax[1].set_ylabel("probability"); ax[1].set_ylim(0.5, 1.01)
    ax[1].legend(frameon=False); ax[1].set_title("(b) AUC saturates, Pd does not (dots: empirical Pd at 1 %)")
    fig.tight_layout(); save(fig, "fig05_separability")


AXES = {
    "air":           ("Entrained air (%)", [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], lambda s: s / 100),
    "pump":          ("Pump flow loss (%)", [0, 10, 20, 30, 40, 45, 50, 55, 60, 70, 80], lambda s: s / 100),
    "leak":          ("Internal leakage (x nominal)", [1, 2, 4, 6, 8, 10, 15, 20, 30, 50], lambda s: s),
    "friction":      ("Kingpin friction (x nominal)", [1, 1.1, 1.25, 1.5, 2, 2.5, 3, 4, 5], lambda s: s),
    "rack_friction": ("Rack friction (x nominal)", [1, 1.1, 1.25, 1.5, 2, 2.5, 3, 4, 5], lambda s: s),
    "backlash":      ("Tie-rod free play (mm)", [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], lambda s: s / 1000),
}
FEAT = ["AR", "H", "phi", "S", "ERoc", "ERss"]


def drift_and_warning(R):
    hs = {r["index"]: r for r in R["population"]["healthy"]}
    d0 = make_params()
    w0 = run("weave", d0); s0 = run("step600", d0)
    bT = (ix.peak_torque(w0, 4.0), ix.peak_torque(s0))
    x_nom = ix.index_vector(w0, s0, d0, *bT)
    sd = np.array([max(hs[f]["sd"], 1e-6) for f in FEAT])
    z1 = stats.norm.ppf(0.99)
    curves, warn = {}, []
    for ax_name, (lab, grid, conv) in AXES.items():
        Z, X = [], []
        for s in grid:
            d = make_params([(ax_name, conv(s))])
            x = ix.index_vector(run("weave", d), run("step600", d), d, *bT)
            X.append(x.tolist()); Z.append(((x - x_nom) / sd).tolist())
        Z = np.array(Z); X = np.array(X)
        curves[ax_name] = dict(label=lab, grid=grid, z=Z.tolist(), x=X.tolist())
        # alert: first level where any index departs from nominal by more than z(1 %) healthy sd
        dep = np.abs(Z).max(1)
        alert = next((g for g, v in zip(grid, dep) if v > z1), None)
        which = FEAT[int(np.argmax(np.abs(Z[next(i for i, v in enumerate(dep) if v > z1)])))] if alert is not None else None
        lim = next((g for g, xr in zip(grid, X) if max(xr[4], xr[5]) >= 1.5), None)
        warn.append(dict(fault=lab, alert=alert, index=which, limit=lim,
                         ratio=(lim / alert if (alert and lim and alert > 0) else None)))
    return curves, warn


def fig_drift(curves):
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.4))
    for ax, (name, c) in zip(axs.ravel(), curves.items()):
        Z = np.array(c["z"])
        for j, f in enumerate(FEAT):
            ax.plot(c["grid"], Z[:, j], color=C[j], ls=LS[j], label=f, lw=1.1)
        ax.axhspan(-stats.norm.ppf(0.99), stats.norm.ppf(0.99), color="#f0efec", zorder=0)
        ax.set_xlabel(c["label"]); ax.set_ylabel("change / healthy sd")
        ax.set_yscale("symlog", linthresh=3)
    axs[0, 0].legend(frameon=False, ncol=2, fontsize=6)
    fig.tight_layout(); save(fig, "fig07_drift")


def fig_warning(curves, warn):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, name in zip(axs, ["air", "pump"]):
        c = curves[name]; X = np.array(c["x"])
        ax.plot(c["grid"], X[:, 5], color=C[0], marker="o", ms=3.5, label="ER$_{ss}$ (600 deg/s step)")
        ax.plot(c["grid"], X[:, 4], color=C[1], ls="--", marker="s", ms=3.5, label="ER$_{oc}$ (weave)")
        ax.axhline(1.5, color="#8a8984", lw=0.8)
        ax.text(c["grid"][-1], 1.53, "functional limit", ha="right", fontsize=6.5, color="#52514e")
        w = next(x for x in warn if x["fault"] == c["label"])
        if w["alert"] is not None:
            ax.axvline(w["alert"], color=C[2], lw=0.9, ls=":")
            ax.text(w["alert"], ax.get_ylim()[1] * 0.95, f" alert ({w['index']})", fontsize=6.5, color="#52514e", va="top")
        ax.set_xlabel(c["label"]); ax.set_ylabel("effort ratio")
    axs[0].legend(frameon=False, loc="center right")
    fig.tight_layout(); save(fig, "fig06_warning")


def fig_eigen(R):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ops = {}
    for o in R["eigen"]["ops"]:
        hyd = [m for m in o["modes"] if 5 < m["fn"] < 150]
        ops.setdefault(o["op"], []).append((100 * o["air"], hyd[0]["fn"] if hyd else np.nan))
    for k, (lab, pts) in enumerate(ops.items()):
        a, f = zip(*pts); ax.plot(a, f, color=C[k], ls=LS[k], marker="o", ms=4, label="coupled, " + lab)
    pa = [(100 * p["air"], p["fn"]) for p in R["eigen"]["paper"]]
    a, f = zip(*pa); ax.plot(a, f, color="#8a8984", ls=":", marker="x", ms=4, label="single-mass estimate (k$_h$/625 kg)")
    ax.set_xlabel("entrained air at atmosphere (%)"); ax.set_ylabel("compliance mode (Hz)"); ax.set_ylim(0, 55)
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, "fig09_eigen")


def fig_coh_amp(R):
    """Distortion level against amplitude: backlash falls once the rack leaves the
    free play, friction does not."""
    rows = R["bla"]["rows"]
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    cases = list(dict.fromkeys(r["case"] for r in rows))
    dead = 0
    for k, c in enumerate(cases):
        pts = [(r["amp"], r["nl_db"]) for r in rows if r["case"] == c and r["nl_db"] is not None]
        if pts:
            a, g = zip(*pts)
            ax.plot(a, g, color=C[k % len(C)], ls=LS[k % len(LS)], marker="o", ms=4, label=c)
        for x_ in [r["amp"] for r in rows if r["case"] == c and r["nl_db"] is None]:
            ax.plot([x_], [3.0 - 1.1 * dead], marker="x", color=C[k % len(C)], ms=6, mew=1.4)
            dead += 1
    ax.set_xscale("log"); ax.set_xticks([3, 10, 30], ["3", "10", "30"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("multisine amplitude (deg)"); ax.set_ylabel(r"distortion level re $|G_{BLA}|$ (dB)")
    if dead:
        ax.annotate("rack never leaves the free play", xy=(3, 3.0 - 0.55 * (dead - 1)), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=6.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.28))
    save(fig, "fig11_coherence_amplitude")


def fig_rig_placeholder():
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.02, 0.02), 0.96, 0.96, fill=False, ec="#8a8984", lw=1, ls="--", transform=ax.transAxes))
    ax.text(0.5, 0.5, "Insert the six installation photographs (a)-(f)\nof the original Fig. 8 here\n(file: figs/fig08_rig.jpg)",
            ha="center", va="center", fontsize=10, color="#52514e", transform=ax.transAxes)
    save(fig, "fig08_rig_placeholder")


def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); ap.add_argument("--out", default="paper/figs")
    a = ap.parse_args(); OUT = a.out; os.makedirs(OUT, exist_ok=True)
    path = os.path.join(a.res, "results.json"); R = json.load(open(path))
    fig_tf(R); print("tf")
    shutil.copy(os.path.join(a.res, "figs", "fig_transient.pdf"), os.path.join(OUT, "fig02_transient.pdf"))
    shutil.copy(os.path.join(a.res, "figs", "fig_mkp.pdf"), os.path.join(OUT, "fig10_mkp.pdf"))
    fig_effort_rate(); print("rate")
    fig_mechanisms(); print("mech")
    fig_separability(R)
    curves, warn = drift_and_warning(R); print("drift")
    R["warning"] = warn; R["drift"] = curves
    json.dump(R, open(path, "w"), indent=1, default=float)
    fig_drift(curves); fig_warning(curves, warn); fig_eigen(R); fig_coh_amp(R); fig_rig_placeholder()
    print(json.dumps(warn, indent=1))


if __name__ == "__main__":
    main()

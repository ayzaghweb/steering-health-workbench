"""Second-round analyses requested by the reviewers (R1-3, R1-6a/b, R1-11, R1-14, R2-3).
python -m core.extra --res results      (merges into results/results.json, writes figures)"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
from scipy import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import make_params, simulate, DEFAULT, FAULTS
from .manoeuvres import MANOEUVRES, step_rate
from . import indices as ix
from .chain import noise_budget, bridge_k, full_scale_ue
from .analysis import modes_at, SENS_PARAMS, unit_params, run

FIG = None


# ------------------------------------------------ R2-3: kingpin moment per manoeuvre
def mkp_study():
    rows = []
    names = ["straight", "weave", "step150", "step600", "lane_change", "parking"]
    fig, axs = plt.subplots(3, 2, figsize=(9, 7.5))
    for ax, name in zip(axs.ravel(), names):
        o = run(name, make_params())
        rows.append(dict(manoeuvre=MANOEUVRES[name][3], peak=float(np.max(np.abs(o["Mkp"]))),
                         mean=float(np.mean(np.abs(o["Mkp"]))), rms=float(np.sqrt(np.mean(o["Mkp"]**2)))))
        ax.plot(o["t"], o["Mkp"], lw=1)
        ax.set_title(MANOEUVRES[name][3], fontsize=8); ax.grid(alpha=.3)
        ax.set_ylabel("M_kp (N m)", fontsize=8); ax.tick_params(labelsize=7)
    for a in axs[-1]:
        a.set_xlabel("time (s)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_mkp.png"), dpi=130); fig.savefig(os.path.join(FIG, "fig_mkp.pdf")); plt.close(fig)
    return rows


# ------------------------------------------------ step transient: what follows the onset of the ramp, and what follows the stop
T_ON = 0.5          # s: onset of the ramp in every step steer (manoeuvres.ramp_step)
WIN = 0.1           # s: window after the onset and after the stop in which maxima are counted


def _extrema(t, y, t0, t1, prom):
    """Local maxima (+1) and minima (-1) of y between t0 and t1 whose prominence exceeds prom,
    in time order: (time, value, sign)."""
    m = (t >= t0) & (t <= t1)
    tt, yy = t[m], y[m]
    pk, _ = signal.find_peaks(yy, prominence=prom)
    tr, _ = signal.find_peaks(-yy, prominence=prom)
    return sorted([(float(tt[i]), float(yy[i]), 1) for i in pk] + [(float(tt[i]), float(yy[i]), -1) for i in tr])


def transient_figure(recs, paths=()):
    """Column torque and load pressure in the 600 deg/s step, air-free and with 2 % air, against
    time from the onset of the ramp. recs: {label: simulate() output}; the figure is saved to
    every path in paths."""
    style = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
             "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "lines.linewidth": 1.4,
             "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e",
             "savefig.bbox": "tight", "pdf.fonttype": 42}
    look = {"Healthy": ("#2a78d6", "-", "air-free"), "Air 2 %": ("#eb6834", "--", "2 % air")}
    t_end = 1e3 * 90.0 / 600
    with plt.rc_context(style):
        fig, axs = plt.subplots(2, 1, figsize=(5.4, 4.3), sharex=True)
        for ax, key, sc, ylab in ((axs[0], "Tsw", 1.0, "column torque (N m)"), (axs[1], "pL", 1e5, "load pressure (bar)")):
            ax.axvspan(0.0, t_end, color="#f0efea", lw=0, zorder=0)
            for lab, o in recs.items():
                c, ls, name = look[lab]
                ax.plot(1e3 * (o["t"] - T_ON), o[key] / sc, color=c, ls=ls, label=name)
            ax.set_ylabel(ylab)
            ax.set_xlim(-25, 325); ax.margins(y=0.06)
        top = axs[0].get_ylim()[1]
        axs[0].text(t_end / 2, top, "ramp at 600 deg/s", ha="center", va="top", fontsize=8, color="#52514e")
        axs[0].text(t_end + 6, top, "wheel held at 90 deg", ha="left", va="top", fontsize=8, color="#52514e")
        axs[0].legend(frameon=False, loc="center right")
        axs[1].set_xlabel("time from the onset of the ramp (ms)")
        fig.align_ylabels(axs)
        for p in paths:
            fig.savefig(p, dpi=200)
    return fig


def transient_study():
    """Column torque in a 90 deg step at 15 m/s. The onset of the ramp is a step in steering
    rate: torque and load pressure answer with a decaying oscillation at the frequency of the
    sliding compliance mode, and none follows when the wheel stops. Per case: the peak and when
    it occurs, the torque at the end of the ramp, the first peak-to-trough swing, the spacing
    of the successive maxima during the ramp, the decay of the swings per cycle (first swing
    left out, needs five swings) with the damping ratio it corresponds to, and the number of
    maxima in the 100 ms after the onset and after the stop. An extremum counts when its
    prominence exceeds 1 % of the record peak."""
    rows = []
    recs = {}
    for lab, f in [("Healthy", []), ("Air 2 %", [("air", 0.02)])]:
        for rate in [150, 300, 600]:
            v, fn, T, _ = step_rate(rate)
            o = simulate(make_params(f, v=v), fn, T)
            t, y = o["t"], o["Tsw"]
            t_end = T_ON + 90.0 / rate
            i_pk = int(np.argmax(np.abs(y)))
            Tpk = float(abs(y[i_pk]))
            prom = 0.01 * Tpk
            on = _extrema(t, y, T_ON, t_end - 0.002, prom)
            off = _extrema(t, y, t_end + 0.002, t_end + WIN, prom)
            on_p = _extrema(t, o["pL"], T_ON, t_end - 0.002, 0.01 * np.max(np.abs(o["pL"])))
            t_max = [e[0] for e in on if e[2] > 0]
            sw = [abs(on[i + 1][1] - on[i][1]) for i in range(len(on) - 1)]
            ratios = [sw[k + 2] / sw[k] for k in range(1, len(sw) - 2)]
            decay = float(np.exp(np.mean(np.log(ratios)))) if len(sw) >= 5 else None
            rows.append(dict(
                case=lab, rate=rate, Tpk=Tpk, t_pk_ms=float(1e3 * (t[i_pk] - T_ON)),
                T_end=float(y[np.searchsorted(t, t_end)]), T_final=float(y[-1]),
                first_swing=float(sw[0]) if sw else None,
                spacing_ms=[float(1e3 * q) for q in np.diff(t_max)],
                decay=decay,
                zeta_decay=float(-np.log(decay) / np.hypot(2 * np.pi, np.log(decay))) if decay else None,
                n_max_on=int(sum(1 for e in on if e[2] > 0 and e[0] <= T_ON + WIN)),
                n_max_off=int(sum(1 for e in off if e[2] > 0)),
                pL_first_swing_bar=float(abs(on_p[1][1] - on_p[0][1]) / 1e5) if len(on_p) > 1 else None))
            if rate == 600:
                recs[lab] = o
    plt.close(transient_figure(recs, [os.path.join(FIG, "fig_transient.png"), os.path.join(FIG, "fig_transient.pdf")]))
    return rows


# ------------------------------------------------ the step effort ratio against the bandwidth of the column-torque channel
def erss_bandwidth():
    """E_R,ss is a ratio of peak column torques in the 600 deg/s step, and those peaks arrive
    within 20 ms of the onset of the ramp. The ratio is recomputed with the torque channel
    low-pass filtered (fourth-order Butterworth, causal), the healthy reference filtered alike."""
    v, fn, T, _ = MANOEUVRES["step600"]
    cases = [("Healthy", []), ("Air 0.5 %", [("air", 0.005)]), ("Air 2 %", [("air", 0.02)]),
             ("Pump flow -40 %", [("pump", 0.4)]), ("Pump flow -60 %", [("pump", 0.6)]), ("Leakage x8", [("leak", 8.0)]),
             ("Kingpin friction x2", [("friction", 2.0)]), ("Rack friction x2", [("rack_friction", 2.0)]),
             ("Backlash 1.0 mm", [("backlash", 1.0e-3)])]
    bands = [None, 100.0, 50.0, 20.0]
    peaks = {}
    for lab, f in cases:
        y = simulate(make_params(f, v=v), fn, T)["Tsw"]
        peaks[lab] = [float(np.max(np.abs(y if B is None else
                                          signal.sosfilt(signal.butter(4, B, fs=2000, output="sos"), y)))) for B in bands]
    return dict(bands=bands, rows=[dict(case=lab, peak=peaks[lab],
                                        ERss=[p / h for p, h in zip(peaks[lab], peaks["Healthy"])]) for lab, _ in cases])


# ------------------------------------------------ R1-6b: coherence against measurement noise
def coherence_noise():
    """Noise robustness of the BLA split: added white noise on the force channel must
    raise the estimated noise level and leave the distortion estimate alone."""
    from .bla import bla
    rows = []
    for lab, f in [("Healthy", []), ("Backlash 1.5 mm", [("backlash", 1.5e-3)]),
                   ("Friction x3 (outboard)", [("friction", 3)])]:
        for sd in [1.0, 10.0, 30.0, 100.0]:
            b = bla(f, 10.0, M=4, P=6, noise_N=sd)
            rows.append(dict(case=lab, noise_N=sd,
                             noise_ue=sd / (DEFAULT["E"] * DEFAULT["A_tie"]) * 1e6,
                             nl_db=b["nl_db"], noise_db=b["noise_db"]))
            print("  ", lab, sd, b["nl_db"], b["noise_db"], flush=True)
    return rows


# ------------------------------------------------ R1-6a / R1-14: chain details
def enbw_butter(n, fc):
    return fc * (np.pi / (2 * n)) / np.sin(np.pi / (2 * n))


def chain_extra():
    k = bridge_k("full_axial")
    out = dict(enbw_factor_n4=float(enbw_butter(4, 1.0)))
    out["B_cases"] = []
    for lab, B in [("analysis filter, 4th-order Butterworth, fc = 97.5 Hz", enbw_butter(4, 97.5)),
                   ("anti-alias only, 4th-order Butterworth, fc = 200 Hz", enbw_butter(4, 200.0))]:
        nb = noise_budget(k=k, B=B, Ga=5000, bits=16)
        out["B_cases"].append(dict(case=lab, B=float(B), analog_ue=nb["analog_ue"], total_ue=nb["total_ue"]))
    # noise-free resolution and effective resolution of the chain itself
    Ga, span = 5000.0, 20.0
    fs_ue = 2 * full_scale_ue(k=k, Ga=Ga, span=span)       # peak-to-peak span in microstrain
    res = []
    for bits in [12, 14, 16, 18, 20, 24]:
        nb = noise_budget(k=k, Ga=Ga, span=span, bits=bits, B=enbw_butter(4, 97.5))
        s = nb["total_ue"]
        res.append(dict(bits=bits, total_ue=s, enob_chain=float(np.log2(fs_ue / (s * np.sqrt(12)))),
                        noise_free_bits=float(np.log2(fs_ue / (6.6 * s))), p2p_ue=6.6 * s))
    out["resolution"] = res
    # quantisation of a signal that spans few codes: straight running (0.7 ue peak)
    rng = np.random.default_rng(3)
    o = run("straight", make_params())
    eps = o["epsL"]
    S = k * 5.0 * 2.0 * 1e-6
    an = noise_budget(k=k, Ga=Ga, bits=64, B=enbw_butter(4, 97.5))["analog_ue"]
    fc = []
    for bits in [10, 12, 14, 16, 18]:
        q_ue = span / 2**bits / (S * Ga)
        for dither in (False, True):
            x = eps + (rng.normal(0, an, eps.size) if dither else 0.0)
            e = np.round(x / q_ue) * q_ue - x
            fc.append(dict(bits=bits, with_analog_noise=dither, codes_spanned=float(np.ptp(eps) / q_ue),
                           q_ue=float(q_ue), measured_ue=float(np.std(e)), model_ue=float(q_ue / np.sqrt(12))))
    out["few_codes"] = fc
    return out


# ------------------------------------------------ R1-11: sensitivity of fn and d'
def sens_fn():
    rows = []
    for p in ["nominal"] + SENS_PARAMS + ["V0", "beta_oil"]:
        for fac in ([1.0] if p == "nominal" else [0.8, 1.2]):
            r = dict(param=p, factor=fac)
            for x0 in (0.0, 0.02):
                base = dict(DEFAULT)
                if p != "nominal":
                    base[p] *= fac
                d = make_params([("air", x0)], base=base, v=25.0, Fc_r=0.0, Mc_kp=0.0)
                m, _ = modes_at(d, 0.0, d_sim=make_params([("air", x0)], base=base, v=25.0))
                hyd = [q for q in m if 5 < q["fn"] < 150]
                r[f"fn_{int(x0 * 1000)}"] = hyd[0]["fn"] if hyd else None
            rows.append(r)
    return rows


DFAULTS = {"Air 0.5 %": [("air", 0.005)], "Pump 40 % loss": [("pump", 0.4)], "Leak x8": [("leak", 8.0)],
           "Friction x2": [("friction", 2.0)], "Backlash 1.0 mm": [("backlash", 1.0e-3)],
           "Asymmetry 10 %": [("asymmetry", 0.10)]}


def _unit2(args):
    seed, faults, pert, base_T = args
    rng = np.random.default_rng(seed)
    d = unit_params(rng)
    for k, f in pert.items():
        d[k] *= f
    for name, sev in faults:
        FAULTS[name](d, sev)
    w = simulate(dict(d, v=25.0), MANOEUVRES["weave"][1], MANOEUVRES["weave"][2])
    s = simulate(dict(d, v=15.0), MANOEUVRES["step600"][1], MANOEUVRES["step600"][2])
    for o in (w, s):
        o["Tsw"] = o["Tsw"] + rng.normal(0, 0.05, o["Tsw"].size)
        o["pL"] = o["pL"] + rng.normal(0, 1e4, o["pL"].size)
    return ix.index_vector(w, s, d, *base_T)


def sens_dprime(nh=60, nf=30):
    cases = [("nominal", 1.0)] + [(p, f) for p in SENS_PARAMS for f in (0.8, 1.2)]
    rows = []
    with Pool() as pool:
        for p, fac in cases:
            pert = {} if p == "nominal" else {p: fac}
            base = dict(DEFAULT); base.update({k: base[k] * v for k, v in pert.items()})
            w = run("weave", make_params(base=base)); s = run("step600", make_params(base=base))
            bT = (ix.peak_torque(w, 4.0), ix.peak_torque(s))
            H = np.array(pool.map(_unit2, [(50000 + i, [], pert, bT) for i in range(nh)]))
            mu0, sd0 = H.mean(0), H.std(0, ddof=1)
            r = dict(param=p, factor=fac)
            for k, (lab, f) in enumerate(DFAULTS.items()):
                X = np.array(pool.map(_unit2, [(60000 + 1000 * k + i, f, pert, bT) for i in range(nf)]))
                best = 0.0
                for j in range(X.shape[1]):
                    if sd0[j] > 0:
                        best = max(best, abs(X[:, j].mean() - mu0[j]) / np.sqrt((sd0[j]**2 + X[:, j].var(ddof=1)) / 2))
                r[lab] = float(best)
            rows.append(r)
    return rows


def lhs_signs(n=120):
    rng = np.random.default_rng(11)
    P = SENS_PARAMS
    U = (rng.permuted(np.tile(np.arange(n), (len(P), 1)), axis=1).T + rng.random((n, len(P)))) / n
    facs = 0.8 + 0.4 * U
    faults = {"Air 2.0 %": [("air", 0.02)], "Leak x8": [("leak", 8)], "Backlash 1.5 mm": [("backlash", 1.5e-3)],
              "Friction x3 (outboard)": [("friction", 3)], "Rack friction x3": [("rack_friction", 3)],
              "Pump 60 % loss": [("pump", 0.6)]}
    keys = ["dAR", "dH", "dphi", "ERss"]
    vals = {f: {k: [] for k in keys} for f in faults}
    fn2 = []
    for i in range(n):
        base = dict(DEFAULT)
        for j, p in enumerate(P):
            base[p] *= facs[i, j]
        d = make_params(base=base)
        w = run("weave", d); s = run("step600", d)
        bT = (ix.peak_torque(w, 4.0), ix.peak_torque(s))
        h = ix.index_vector(w, s, d, *bT)
        for lab, f in faults.items():
            dd = make_params(f, base=base)
            x = ix.index_vector(run("weave", dd), run("step600", dd), dd, *bT)
            for k, v in zip(keys, [100 * (x[0] / h[0] - 1), 100 * (x[1] / h[1] - 1), x[2] - h[2], x[5] - 1]):
                vals[lab][k].append(float(v))
        if i < 15:
            dl = make_params([("air", 0.02)], base=base, v=25.0, Fc_r=0.0, Mc_kp=0.0)
            m, _ = modes_at(dl, 0.0, d_sim=make_params([("air", 0.02)], base=base, v=25.0))
            hyd = [q for q in m if 5 < q["fn"] < 150]
            if hyd:
                fn2.append(hyd[0]["fn"])
    rows = []
    for lab in faults:
        for k in keys:
            a = np.array(vals[lab][k])
            med = float(np.median(a))
            rows.append(dict(fault=lab, index=k, median=med, p5=float(np.percentile(a, 5)),
                             p95=float(np.percentile(a, 95)), same_sign=float(100 * np.mean(np.sign(a) == np.sign(med)))))
    return dict(n=n, rows=rows, fn_air2=dict(min=float(min(fn2)), max=float(max(fn2)), n=len(fn2)))


def main():
    global FIG
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results")
    a = ap.parse_args()
    FIG = os.path.join(a.res, "figs"); os.makedirs(FIG, exist_ok=True)
    path = os.path.join(a.res, "results.json")
    R = json.load(open(path))
    t = time.time()
    for k, f in [("mkp", mkp_study), ("transient", transient_study), ("erss_bandwidth", erss_bandwidth),
                 ("coherence_noise", coherence_noise),
                 ("chain_extra", chain_extra), ("sens_fn", sens_fn), ("lhs", lhs_signs), ("sens_dprime", sens_dprime)]:
        R[k] = f(); print(k, f"{time.time() - t:.1f}s", flush=True); t = time.time()
        json.dump(R, open(path, "w"), indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()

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
from .manoeuvres import MANOEUVRES, step_rate, log_sweep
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


# ------------------------------------------------ R1-3: which mode drives the step transient?
def transient_study():
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for k, (lab, f) in enumerate([("Healthy", []), ("Air 2 %", [("air", 0.02)])]):
        for rate in [150, 300, 600]:
            v, fn, T, _ = step_rate(rate)
            o = simulate(make_params(f, v=v), fn, T)
            t_end = 0.5 + 90.0 / rate
            b_, a_ = signal.butter(4, 8.0, "highpass", fs=2000)
            hp = signal.filtfilt(b_, a_, o["Tsw"])
            m = (o["t"] > t_end - 0.2) & (o["t"] < t_end + 1.0)
            y = hp[m] * np.hanning(m.sum())
            fr = np.fft.rfftfreq(8192, 1 / 2000)
            P = np.abs(np.fft.rfft(y, 8192))**2
            band = (fr > 8) & (fr < 150)
            fpk = float(fr[band][np.argmax(P[band])])
            rows.append(dict(case=lab, rate=rate, f_peak=fpk, Tpk=float(np.max(np.abs(o["Tsw"]))),
                             osc_rms=float(np.std(hp[m]))))
            if rate == 600:
                f_, t_, S = signal.spectrogram(o["Tsw"] - np.mean(o["Tsw"]), fs=2000, nperseg=256, noverlap=224)
                axs[k].pcolormesh(t_, f_, 10 * np.log10(S + 1e-12), shading="auto", cmap="viridis")
                axs[k].set_ylim(0, 120); axs[k].set_title(f"{lab}, 600 deg/s step", fontsize=9)
                axs[k].set_xlabel("time (s)")
    axs[0].set_ylabel("frequency (Hz)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_stft.png"), dpi=130); fig.savefig(os.path.join(FIG, "fig_stft.pdf")); plt.close(fig)
    return rows


# ------------------------------------------------ R1-6b: coherence against measurement noise
def coherence_noise():
    rng = np.random.default_rng(7)
    fn = log_sweep(10.0, 0.2, 5.0, 60.0)
    rows = []
    for lab, f in [("Healthy", []), ("Backlash 1.5 mm", [("backlash", 1.5e-3)]),
                   ("Friction x3 (outboard)", [("friction", 3)])]:
        o = simulate(make_params(f, v=25.0), fn, 61.0)
        x = signal.decimate(o["dsw"], 10)
        y0 = signal.decimate(0.5 * (o["FL"] + o["FR"]), 10)
        for sd in [1.0, 10.0, 30.0, 100.0]:
            y = y0 + rng.normal(0, sd, y0.size)
            f_, C = signal.coherence(x, y, fs=200, nperseg=4000)
            _, Pxx = signal.welch(x, fs=200, nperseg=4000)
            band = (f_ >= 0.2) & (f_ <= 5.0)
            exc = band & (Pxx > Pxx[band].max() * 1e-3)
            rows.append(dict(case=lab, noise_N=sd, noise_ue=sd / (DEFAULT["E"] * DEFAULT["A_tie"]) * 1e6,
                             gate=float(100 * np.mean(C[exc] > 0.9)), median_g2=float(np.median(C[exc]))))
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


def lhs_signs(n=40):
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
    for k, f in [("mkp", mkp_study), ("transient", transient_study), ("coherence_noise", coherence_noise),
                 ("chain_extra", chain_extra), ("sens_fn", sens_fn), ("lhs", lhs_signs), ("sens_dprime", sens_dprime)]:
        R[k] = f(); print(k, f"{time.time() - t:.1f}s", flush=True); t = time.time()
        json.dump(R, open(path, "w"), indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()

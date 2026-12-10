"""Recomputes every result of the manuscript with the corrected model.
python -m core.analysis --out results        (about 5-10 min with numba)"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
from scipy import signal, stats, linalg

from .model import (make_params, simulate as _simulate_single, rhs, to_array, DEFAULT, NS, PARAMS)
from .manoeuvres import MANOEUVRES, step_rate, D
from . import indices as ix
from .chain import noise_budget, bits_required, full_scale_ue, bridge_k

AIR = [0.0, 0.005, 0.01, 0.02, 0.03]
RNG_SEED = 20261124


def simulate(d, dsw_fn, T, **kw):
    """Plant model used by every analysis in this file: the single-pressure model of the paper,
    unless the environment variable STEERING_HYD names one of the two-pressure closures of
    core/twochamber.py. Only `python -m core.twochamber` sets it, to repeat the detection
    study with each closure. It is read here and not passed as an argument so that the worker
    processes of the pool see it on every platform."""
    key = os.environ.get("STEERING_HYD", "")
    if not key:
        return _simulate_single(d, dsw_fn, T, **kw)
    from .twochamber import simulate_closure
    return simulate_closure(d, dsw_fn, T, key, **kw)


def run(name, d):
    v, fn, T, _ = MANOEUVRES[name]
    return simulate(dict(d, v=v), fn, T)


# ---------------------------------------------------------------- baselines
def baselines():
    rows = []
    d = make_params()
    for name in ["straight", "weave", "step150", "step600", "lane_change", "parking"]:
        o = run(name, d)
        rows.append(dict(manoeuvre=MANOEUVRES[name][3], v=MANOEUVRES[name][0],
                         Fmax=float(np.max(np.abs(o["FL"]))), eps=float(np.max(np.abs(o["epsL"]))),
                         Tmax=float(np.max(np.abs(o["Tsw"]))), pmax=float(np.max(np.abs(o["pL"])) / 1e5)))
    return rows


# ------------------------------------------------- C6: does strain see hydraulics?
def observability():
    out = []
    for name in ["weave", "step150", "step600", "lane_change", "parking"]:
        row = dict(manoeuvre=name)
        for lab, f in [("healthy", []), ("pump40", [("pump", 0.4)]), ("pump60", [("pump", 0.6)]),
                       ("air2", [("air", 0.02)]), ("leak8", [("leak", 8)])]:
            o = run(name, make_params(f))
            row[lab + "_F"] = float(np.max(np.abs(o["FL"])))
            row[lab + "_T"] = float(np.max(np.abs(o["Tsw"])))
            row[lab + "_rmsF"] = float(np.sqrt(np.mean(o["FL"]**2)))
        out.append(row)
    return out


# -------------------------------------------------------------- pump x rate
def pump_rate_table():
    rates = [100, 200, 400, 600, 900]
    rows = []
    for loss in [0.0, 0.4, 0.6]:
        r = dict(loss=loss, T=[], starved=[], F=[])
        for rate in rates:
            v, fn, T, _ = step_rate(rate)
            o = simulate(make_params([("pump", loss)], v=v), fn, T)
            r["T"].append(float(np.max(np.abs(o["Tsw"]))))
            r["starved"].append(float(100 * np.mean(o["starved"][o["t"] > 0.5])))
            r["F"].append(float(np.max(np.abs(o["FL"]))))
        rows.append(r)
    thr = [float(np.degrees(DEFAULT["Qp"] * (1 - l) / (DEFAULT["Ap"] * DEFAULT["rp"]))) for l in [0, 0.4, 0.6]]
    return dict(rates=rates, rows=rows, threshold_dps=thr)


def air_rate_sweep():
    rates = [100, 150, 200, 300, 400, 600, 900]
    res = {}
    for x0 in [0.0, 0.02]:
        res[f"{x0:.3f}"] = []
        for rate in rates:
            v, fn, T, _ = step_rate(rate)
            o = simulate(make_params([("air", x0)], v=v), fn, T)
            res[f"{x0:.3f}"].append(float(np.max(np.abs(o["Tsw"]))))
    return dict(rates=rates, peak_T=res)


# ------------------------------------------------------------- eigenvalues
STATE_NAMES = ["xr", "vr", "pL", "dL", "wL", "dR", "wR", "MsL", "MsR", "vy", "r"]
SCALE = np.array([1e-3, 1e-2, 1e5, 1e-2, 1e-1, 1e-2, 1e-1, 10, 10, 0.1, 0.1])


def jacobian(z, dsw, P):
    f0 = np.zeros(NS)
    rhs(z, dsw, P, f0)
    J = np.zeros((NS, NS))
    for j in range(NS):
        h = 1e-6 * max(abs(z[j]), SCALE[j])
        zp = z.copy(); zp[j] += h
        fp = np.zeros(NS); rhs(zp, dsw, P, fp)
        zm = z.copy(); zm[j] -= h
        fm = np.zeros(NS); rhs(zm, dsw, P, fm)
        J[:, j] = (fp - fm) / (2 * h)
    return J


def modes_at(d, dsw_deg, d_sim=None):
    dt = 5e-5; T = 4.0
    n = int(T / dt)
    th = np.arange(2 * n + 1) * dt / 2
    dsw = dsw_deg * D * np.clip(th / 1.0, 0, 1)
    P = to_array(d_sim if d_sim is not None else d)      # settle WITH friction
    # simple explicit integration to steady state to obtain the full state vector
    z = np.zeros(NS); k1 = np.zeros(NS); k2 = np.zeros(NS); k3 = np.zeros(NS); k4 = np.zeros(NS)
    for i in range(n):
        u0, u1, u2 = dsw[2 * i], dsw[2 * i + 1], dsw[2 * i + 2]
        rhs(z, u0, P, k1); rhs(z + dt / 2 * k1, u1, P, k2); rhs(z + dt / 2 * k2, u1, P, k3)
        rhs(z + dt * k3, u2, P, k4); z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    # refine to the exact static equilibrium (all rates zero) before linearising
    from scipy.optimize import fsolve
    P = to_array(d)                                       # linearise frictionless (sliding)
    u = dsw[-1]
    def res(zz):
        f = np.zeros(NS); rhs(zz, u, P, f); return f / np.array([1e-2, 1, 1e7, 1e-1, 10, 1e-1, 10, 1e3, 1e3, 1, 1])
    z, info, ier, msg = fsolve(res, z, full_output=True, xtol=1e-12)
    J = jacobian(z, u, P)
    lam, V = linalg.eig(J)
    out = []
    for k in range(NS):
        l = lam[k]
        if l.imag < 1e-6:
            continue
        part = np.abs(V[:, k]) / SCALE
        part = part / part.sum()
        dom = [STATE_NAMES[i] for i in np.argsort(part)[::-1][:2]]
        out.append(dict(fn=float(abs(l) / 2 / np.pi), zeta=float(-l.real / abs(l)),
                        dominant=dom, p_share=float(part[2] + part[0] + part[1])))
    return sorted(out, key=lambda m: m["fn"]), dict(pL_bar=float(z[2] / 1e5), xr_mm=float(z[0] * 1e3))


def eigen_table():
    ops = [("on-centre, 25 m/s", 25.0, 0.0), ("cornering, 15 m/s, 90 deg", 15.0, 90.0),
           ("parking hold, 200 deg", 0.0, 200.0)]
    res = []
    for lab, v, ang in ops:
        for x0 in AIR:
            d = make_params([("air", x0)], v=v, Fc_r=0.0, Mc_kp=0.0)
            m, eq = modes_at(d, ang, d_sim=make_params([("air", x0)], v=v))
            hyd = max(m, key=lambda q: q["p_share"]) if m else None
            res.append(dict(op=lab, air=x0, modes=m, eq=eq, hydraulic=hyd))
    # paper's estimate for comparison (5 bar, me = 625 kg)
    from .model import beta_eff
    paper = []
    for x0 in AIR:
        kh = beta_eff(5e5, x0, 1500e6, 1.013e5, 0.3e5) * 1e-6 / 2e-4
        paper.append(dict(air=x0, kh=kh, fn=float(np.sqrt(kh / 625) / 2 / np.pi)))
    return dict(ops=res, paper=paper)


# ----------------------------------------------------- transfer function / coherence
def coherence_study():
    """Single-sweep Welch estimate, retained only to reproduce two statements of the paper:
    the degenerate case of Sec. 5.2 (with a sweep each frequency sits in one segment, so the
    coherence of a strongly nonlinear unit tends to 1/segments) and the weave bin count of
    Sec. 7.3. The estimator behind the reported results is core.bla."""
    rows = []
    cases = [("Healthy", []), ("Air 2 %", [("air", 0.02)]), ("Friction x3 (outboard)", [("friction", 3)]),
             ("Rack friction x3", [("rack_friction", 3)]), ("Backlash 1.5 mm", [("backlash", 1.5e-3)]),
             ("Friction x3 + backlash", [("friction", 3), ("backlash", 1.5e-3)])]
    rng = np.random.default_rng(RNG_SEED)
    fsa = 200.0
    for amp in [3.0, 10.0, 30.0]:
        from .manoeuvres import log_sweep
        fn = log_sweep(amp, 0.2, 5.0, 60.0)
        for lab, f in cases:
            o = simulate(make_params(f, v=25.0), fn, 61.0)
            x = signal.decimate(o["dsw"], 10)
            y = signal.decimate(0.5 * (o["FL"] + o["FR"]), 10)
            y = y + rng.normal(0, 1.0, y.size)          # ~0.03 microstrain chain noise ~ 1 N
            nper = int(20 * fsa)
            f_, C = signal.coherence(x, y, fs=fsa, nperseg=nper)
            _, Pxx = signal.welch(x, fs=fsa, nperseg=nper)
            _, Pxy = signal.csd(x, y, fs=fsa, nperseg=nper)
            H = Pxy / Pxx
            band = (f_ >= 0.2) & (f_ <= 5.0)
            exc = band & (Pxx > Pxx[band].max() * 1e-3)
            i05 = np.argmin(abs(f_ - 0.5))
            rows.append(dict(case=lab, amp=amp, H_05=float(abs(H[i05])), ph_05=float(np.degrees(np.angle(H[i05]))),
                             g2_05=float(C[i05]), gate=float(100 * np.mean(C[exc] > 0.9)),
                             median_g2=float(np.median(C[exc])), n_bins=int(exc.sum())))
    # weave-only gate (single frequency)
    weave = []
    for lab, f in cases[:1] + cases[4:5]:
        o = run("weave", make_params(f))
        x = signal.decimate(o["dsw"], 10); y = signal.decimate(0.5 * (o["FL"] + o["FR"]), 10)
        y = y + rng.normal(0, 1.0, y.size)
        f_, C = signal.coherence(x, y, fs=fsa, nperseg=len(x) // 2)
        _, Pxx = signal.welch(x, fs=fsa, nperseg=len(x) // 2)
        band = (f_ >= 0.2) & (f_ <= 5.0)
        exc = band & (Pxx > Pxx[band].max() * 1e-3)
        weave.append(dict(case=lab, bins_band=int(band.sum()), bins_excited=int(exc.sum()),
                          gate_all_bins=float(100 * np.mean(C[band] > 0.9))))
    return dict(sweep=rows, weave=weave)


# ------------------------------------------------------------- populations
SPREAD = dict(Mc_kp=0.075, Fc_r=0.10, Qp=0.03, CL=0.20, Kv=0.05, k_scrub=0.10, M_scrub=0.05,
              Iw=0.05, t_trail=0.05)


def unit_params(rng):
    d = dict(DEFAULT)
    for k, s in SPREAD.items():
        d[k] = d[k] * max(0.2, 1 + s * rng.standard_normal())
    d["x0"] = rng.uniform(0, 0.001)
    a = 0.02 * rng.standard_normal()
    d["asymL"], d["asymR"] = 1 + a / 2, 1 - a / 2
    d["b_lash"] = rng.uniform(0, 0.05e-3)
    return d


CLASSES = {
    "Healthy":       [],
    "Pump":          [("pump", (0.40, 0.70))],
    "Air":           [("air", (0.005, 0.02))],
    "Leak":          [("leak", (5.0, 15.0))],
    "Friction":      [("friction", (2.0, 4.0))],
    "Rack friction": [("rack_friction", (2.0, 4.0))],
    "Backlash":      [("backlash", (1.0e-3, 2.0e-3))],
    "Asymmetry":     [("asymmetry", (0.10, 0.20))],
}
COMBINED = {
    "Friction + Backlash": [("friction", (2.0, 4.0)), ("backlash", (1.0e-3, 2.0e-3))],
    "Air + Pump":          [("air", (0.005, 0.02)), ("pump", (0.4, 0.7))],
    "Leak + Air":          [("leak", (5.0, 15.0)), ("air", (0.005, 0.02))],
}
DETECT = {   # milder fixed levels for detection (Table 11 analogue)
    "Air 0.5 %": [("air", 0.005)], "Air 2.0 %": [("air", 0.02)], "Pump 60 % loss": [("pump", 0.6)],
    "Pump 40 % loss": [("pump", 0.4)], "Leak x8": [("leak", 8.0)], "Friction x2": [("friction", 2.0)],
    "Rack friction x2": [("rack_friction", 2.0)], "Backlash 1.0 mm": [("backlash", 1.0e-3)],
    "Asymmetry 10 %": [("asymmetry", 0.10)],
}


def _unit(args):
    seed, faults, base = args
    from .model import FAULTS
    rng = np.random.default_rng(seed)
    d = unit_params(rng)
    for name, sev in faults:
        s = rng.uniform(*sev) if isinstance(sev, tuple) else sev
        FAULTS[name](d, s)
    w = simulate(dict(d, v=25.0), MANOEUVRES["weave"][1], MANOEUVRES["weave"][2])
    s_ = simulate(dict(d, v=15.0), MANOEUVRES["step600"][1], MANOEUVRES["step600"][2])
    # sensor noise: torque 0.05 N m, pressure 0.1 bar, strain 0.03 microstrain (negligible)
    for o in (w, s_):
        o["Tsw"] = o["Tsw"] + rng.normal(0, 0.05, o["Tsw"].size)
        o["pL"] = o["pL"] + rng.normal(0, 1e4, o["pL"].size)
    return ix.index_vector(w, s_, d, base[0], base[1])


def population(spec, n, seed0, base, pool):
    return np.array(pool.map(_unit, [(seed0 + i, spec, base) for i in range(n)]))


def detection_and_identification(n_healthy=400, n_fault=200, n_det=200):
    d = make_params()
    w = run("weave", d); s_ = run("step600", d)
    base = (ix.peak_torque(w, 4.0), ix.peak_torque(s_))
    with Pool() as pool:
        Hh = population([], n_healthy, 1000, base, pool)
        cls = {c: population(f, n_fault, 10000 * (k + 1), base, pool) for k, (c, f) in enumerate(CLASSES.items()) if c != "Healthy"}
        cls["Healthy"] = Hh[:n_fault]
        comb = {c: population(f, 100, 500000 + 10000 * k, base, pool) for k, (c, f) in enumerate(COMBINED.items())}
        det = {c: population(f, n_det, 900000 + 10000 * k, base, pool) for k, (c, f) in enumerate(DETECT.items())}
    F = ix.FEATURES
    mu0, sd0 = Hh.mean(0), Hh.std(0, ddof=1)
    healthy_stats = [dict(index=F[j], mean=float(mu0[j]), sd=float(sd0[j]),
                          thr_lo=float(mu0[j] - 3 * sd0[j]), thr_hi=float(mu0[j] + 3 * sd0[j]),
                          fa_count=int(np.sum(np.abs(Hh[:, j] - mu0[j]) > 3 * sd0[j])), n=int(len(Hh)))
                     for j in range(len(F))]
    # normality
    for r, j in zip(healthy_stats, range(len(F))):
        r["shapiro_p"] = float(stats.shapiro(Hh[:, j])[1]) if np.std(Hh[:, j]) > 0 else None

    # detection: best single index + Mahalanobis GLRT; thresholds from healthy only
    S0 = np.cov(Hh.T) + np.diag((sd0 * 1e-3)**2)
    S0i = np.linalg.inv(S0)
    cond0 = float(np.linalg.cond(S0))
    def maha(X):
        Z = X - mu0
        return np.sqrt(np.einsum("ni,ij,nj->n", Z, S0i, Z))
    lam0 = maha(Hh)
    det_rows = []
    for c, X in det.items():
        best = None
        for j in range(len(F)):
            if sd0[j] == 0:
                continue
            m1, s1 = X[:, j].mean(), X[:, j].std(ddof=1)
            dp = abs(m1 - mu0[j]) / np.sqrt((sd0[j]**2 + s1**2) / 2)
            if best is None or dp > best[1]:
                best = (j, dp)
        j, dp = best
        sgn = np.sign(X[:, j].mean() - mu0[j])
        h0, h1 = sgn * Hh[:, j], sgn * X[:, j]
        pd = {a: float(np.mean(h1 > np.quantile(h0, 1 - a))) for a in (0.01, 0.05)}
        auc = float(np.mean(h1[:, None] > h0[None, :]) + 0.5 * np.mean(h1[:, None] == h0[None, :]))
        lam1 = maha(X)
        pdg = {a: float(np.mean(lam1 > np.quantile(lam0, 1 - a))) for a in (0.01, 0.05)}
        det_rows.append(dict(fault=c, index=F[j], dprime=float(dp), auc_emp=auc, cond=cond0,
                             auc_binormal=float(stats.norm.cdf(dp / np.sqrt(2))),
                             pd1=pd[0.01], pd5=pd[0.05], pd1_glrt=pdg[0.01], pd5_glrt=pdg[0.05]))

    # identification: nearest class mean, pooled within-class covariance (LDA), 50/50 split
    names = list(CLASSES)
    rng = np.random.default_rng(RNG_SEED)
    tr, te = {}, {}
    for c in names:
        X = cls[c]; idx = rng.permutation(len(X)); h = len(X) // 2
        tr[c], te[c] = X[idx[:h]], X[idx[h:]]
    scale = np.concatenate([tr[c] for c in names]).std(0); scale[scale == 0] = 1
    M = np.array([tr[c].mean(0) / scale for c in names])
    Sw = sum(np.cov((tr[c] / scale).T) * (len(tr[c]) - 1) for c in names) / (sum(len(tr[c]) for c in names) - len(names))
    Swi = np.linalg.pinv(Sw + 1e-6 * np.eye(len(F)))
    def classify(X):
        Z = X / scale
        D2 = np.einsum("nki,ij,nkj->nk", Z[:, None, :] - M[None], Swi, Z[:, None, :] - M[None])
        return D2.argmin(1)
    conf = np.zeros((len(names), len(names)), int)
    for i, c in enumerate(names):
        conf[i] = np.bincount(classify(te[c]), minlength=len(names))
    acc = float(np.trace(conf) / conf.sum())
    comb_res = {c: {names[j]: int(k) for j, k in enumerate(np.bincount(classify(X), minlength=len(names))) if k}
                for c, X in comb.items()}
    # signature matrix: class means relative to healthy
    sig = []
    for c in names:
        m = cls[c].mean(0)
        sig.append(dict(fault=c, dAR=float(100 * (m[0] / mu0[0] - 1)), dH=float(100 * (m[1] / mu0[1] - 1)),
                        dphi=float(m[2] - mu0[2]), S=float(m[3]), ERoc=float(m[4]), ERss=float(m[5])))
    classifier = dict(labels=names, scale=scale.tolist(), means=M.tolist(), Swi=Swi.tolist(),
                      mu0=mu0.tolist(), S0i=S0i.tolist(), lam0_q99=float(np.quantile(lam0, 0.99)),
                      lam0_q95=float(np.quantile(lam0, 0.95)), features=F)
    return dict(base=base, healthy=healthy_stats, detection=det_rows, labels=names, classifier=classifier,
                confusion=conf.tolist(), accuracy=acc, combined=comb_res, signature=sig,
                n=dict(healthy=n_healthy, fault=n_fault, det=n_det))


# --------------------------------------------------------------- signature (nominal)
def signature_nominal():
    d = make_params()
    w = run("weave", d); s_ = run("step600", d)
    base = (ix.peak_torque(w, 4.0), ix.peak_torque(s_))
    rows = []
    h = ix.index_vector(w, s_, d, *base)
    for lab, f in [("Healthy", []), ("Pump 40 % loss", [("pump", 0.4)]), ("Pump 60 % loss", [("pump", 0.6)]),
                   ("Air 0.5 %", [("air", 0.005)]), ("Air 2.0 %", [("air", 0.02)]), ("Leak x8", [("leak", 8)]),
                   ("Backlash 1.5 mm", [("backlash", 1.5e-3)]), ("Friction x3 (outboard)", [("friction", 3)]),
                   ("Rack friction x3", [("rack_friction", 3)]), ("Asymmetry 15 %", [("asymmetry", 0.15)])]:
        dd = make_params(f)
        st = run("step600", dd)
        x = ix.index_vector(run("weave", dd), st, dd, *base)
        rows.append(dict(fault=lab, dAR=100 * (x[0] / h[0] - 1), dH=100 * (x[1] / h[1] - 1), dphi=x[2] - h[2],
                         S=x[3], ERoc=x[4], ERss=x[5],
                         starved=100 * ix.starved_fraction(st)))
    return rows


# --------------------------------------------------------------- sensitivity
SENS_PARAMS = ["Kv", "pmax", "Iw", "k_link", "c_link", "cw", "m_r", "k_scrub", "t_trail",
               "Fc_r", "Mc_kp", "pm", "Cf"]


def sensitivity():
    """one-at-a-time +/-20 %: does each signature keep its sign?"""
    nom = signature_nominal()
    keys = ["dAR", "dH", "dphi", "ERss"]
    flips, rows = [], []
    for p in SENS_PARAMS:
        for fac in (0.8, 1.2):
            tested = kept = 0
            weakest = None
            base = dict(DEFAULT); base[p] *= fac
            d = make_params(base=base)
            w = run("weave", d); s_ = run("step600", d)
            b = (ix.peak_torque(w, 4.0), ix.peak_torque(s_))
            h = ix.index_vector(w, s_, d, *b)
            for lab, f in [("Air 2.0 %", [("air", 0.02)]), ("Backlash 1.5 mm", [("backlash", 1.5e-3)]),
                           ("Friction x3 (outboard)", [("friction", 3)]), ("Rack friction x3", [("rack_friction", 3)]),
                           ("Pump 60 % loss", [("pump", 0.6)]), ("Leak x8", [("leak", 8)])]:
                dd = make_params(f, base=base)
                x = ix.index_vector(run("weave", dd), run("step600", dd), dd, *b)
                vals = dict(dAR=100 * (x[0] / h[0] - 1), dH=100 * (x[1] / h[1] - 1), dphi=x[2] - h[2], ERss=x[5] - 1)
                ref = next(r for r in nom if r["fault"] == lab)
                refv = dict(dAR=ref["dAR"], dH=ref["dH"], dphi=ref["dphi"], ERss=ref["ERss"] - 1)
                for k in keys:
                    if abs(refv[k]) > (5 if k != "dphi" else 2):
                        tested += 1
                        if np.sign(vals[k]) != np.sign(refv[k]):
                            flips.append(dict(param=p, factor=fac, fault=lab, index=k, nominal=refv[k], perturbed=vals[k]))
                        else:
                            kept += 1
                        r = vals[k] / refv[k]
                        if weakest is None or r < weakest["ratio"]:
                            weakest = dict(fault=lab, index=k, nominal=float(refv[k]), perturbed=float(vals[k]), ratio=float(r))
            rows.append(dict(param=p, factor=fac, tested=tested, kept=kept, weakest=weakest))
    return dict(params=SENS_PARAMS, flips=flips, rows=rows)


# ------------------------------------------------------------------ chain
def chain_results(peaks):
    out = {}
    rows = []
    for name in ["quarter", "half_poisson", "half_opposed", "full_axial"]:
        k = bridge_k(name)
        nb = noise_budget(k=k)
        rows.append(dict(bridge=name, k=k, S=nb["S_uV_per_ue"], floor=nb["analog_ue"],
                         snr={m: float(20 * np.log10(p / np.sqrt(2) / nb["analog_ue"])) for m, p in peaks.items()}))
    out["bridges"] = rows
    out["budget_full"] = noise_budget(k=bridge_k("full_axial"))
    bits = []
    for Ga in [500, 1000, 2000, 5000, 7500]:
        fs = full_scale_ue(k=bridge_k("full_axial"), Ga=Ga)
        b1, fl = bits_required(k=bridge_k("full_axial"), Ga=Ga, ratio=1.0)
        b3, _ = bits_required(k=bridge_k("full_axial"), Ga=Ga, ratio=1 / 3)
        bits.append(dict(Ga=Ga, full_scale_ue=fs, bits_equal=b1, bits_third=b3))
    out["bits"] = bits
    out["max_strain"] = max(peaks.values())
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    R = {}
    t = time.time()
    def step(k, f, *args):
        nonlocal t
        R[k] = f(*args); print(f"{k}: {time.time() - t:.1f}s", flush=True); t = time.time()
    step("baselines", baselines)
    peaks = {r["manoeuvre"]: r["eps"] for r in R["baselines"]}
    step("chain", chain_results, peaks)
    step("observability", observability)
    step("pump_rate", pump_rate_table)
    step("air_rate", air_rate_sweep)
    step("eigen", eigen_table)
    step("coherence", coherence_study)
    step("signature_nominal", signature_nominal)
    if a.quick:
        step("population", detection_and_identification, 60, 40, 40)
    else:
        step("population", detection_and_identification)
    step("sensitivity", sensitivity)
    R["params"] = [dict(name=p[0], value=p[1], unit=p[2], src=p[3], desc=p[4]) for p in PARAMS]
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    print("done ->", a.out)


if __name__ == "__main__":
    main()

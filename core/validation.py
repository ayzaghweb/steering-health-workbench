"""Rig validation tools.

Nothing in this module produces data. It fits model parameters to MEASURED
records and compares the model with MEASURED records. Results are written to
results/validation.json and paper/tables/validation.tex only by the command
line entry point, and only from files the user supplies; each file is recorded
with its SHA-256 hash so the provenance of every number can be checked.

Records are CSV with a header row. Columns (units):
    t        s        time
    dsw_deg  deg      steering-wheel (pinion) angle
    Tsw      N m      torsion-bar torque (column torque sensor)
    pL_bar   bar      load pressure p1 - p2 (two transducers, or one differential)
optional:
    xr_mm    mm       rack displacement (LVDT / draw-wire); estimated from
                      dsw and Tsw if absent
    FL, FR   N        tie-rod forces (calibrated strain-gauge bridges)
    v_mps    m/s      vehicle speed (0 on the stand)

Three procedures (see the measurement sheet):
  V1  quasi-static valve characteristic: slow ramp (<= 5 deg/s) at standstill
      -> pmax_eff, phi_f                                      fit_valve()
  V2  dynamic pressure response: sinusoids 0.5-3 Hz or a log sweep
      -> Kv (and pmax, phi_f refined jointly)                 fit_dynamic()
  V3  model against measurement on the paper's manoeuvres (parking sweep,
      weave, step): NRMSE, peak error and correlation per channel  compare()
  V4  reduced pump flow by drive frequency: step steers at several rates for
      each flow setting; measured peak column torque against the model run
      with the measured input and the measured flow ratio       pump_test()

Command line (real files only):
    python -m core.validation --valve V1.csv --dynamic V2.csv \
        --compare parking=V3_parking.csv --compare step600=V3_s600.csv \
        --flow 1.0=V4_100_a.csv,V4_100_b.csv --flow 0.6=V4_060_a.csv,V4_060_b.csv
    python -m core.validation --selftest      # synthetic check, writes nothing
"""
import argparse, hashlib, json, os, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

from .model import DEFAULT, make_params, simulate, beta_eff, chamber_pressures, njit
from .manoeuvres import MANOEUVRES

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED = ["t", "dsw_deg", "Tsw", "pL_bar"]


# ------------------------------------------------------------------ input
def read_record(text, name="record"):
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    head = [h.strip() for h in lines[0].split(",")]
    miss = [c for c in REQUIRED if c not in head]
    if miss:
        raise ValueError(f"{name}: missing columns " + ", ".join(miss))
    data = np.genfromtxt(lines[1:], delimiter=",", dtype=float)
    if data.ndim != 2 or data.shape[0] < 50:
        raise ValueError(f"{name}: fewer than 50 rows")
    ok = np.all(np.isfinite(data[:, [head.index(c) for c in REQUIRED]]), axis=1)
    data = data[ok]
    r = {h: data[:, i] for i, h in enumerate(head)}
    r["t"] = r["t"] - r["t"][0]
    dt = np.diff(r["t"])
    if np.any(dt <= 0):
        raise ValueError(f"{name}: time is not strictly increasing")
    r["fs"] = 1.0 / np.median(dt)
    r["dsw"] = np.radians(r["dsw_deg"])
    r["pL"] = r["pL_bar"] * 1e5
    r["has_xr"] = "xr_mm" in r
    r["has_F"] = "FL" in r and "FR" in r
    r["v"] = float(np.median(r["v_mps"])) if "v_mps" in r else None
    r["name"] = name
    r["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    r["n"] = len(r["t"])
    return r


def _lp(x, fs, fc):
    if fc >= 0.45 * fs:
        return x
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x)


def twist(r, d):
    """torsion-bar twist from the torque sensor (inside the stop)."""
    return r["Tsw"] / d["ktb"]


def rack(r, d, fc=20.0):
    """rack displacement and velocity; measured if available, else kinematic."""
    if r["has_xr"]:
        xr = r["xr_mm"] / 1000
    else:
        xr = (r["dsw"] - twist(r, d)) * d["rp"]
    xs = _lp(xr, r["fs"], fc)
    return xr, np.gradient(xs, r["t"])


def _se(J, resid, npar):
    """parameter standard errors, inflated for serially correlated residuals
    (effective sample size from the lag-1 autocorrelation)."""
    n = len(resid)
    r0 = resid - resid.mean()
    rho = float(np.sum(r0[1:] * r0[:-1]) / np.sum(r0**2)) if np.sum(r0**2) > 0 else 0.0
    rho = min(max(rho, 0.0), 0.999)
    neff = max(n * (1 - rho) / (1 + rho), npar + 1)
    s2 = np.sum(resid**2) / max(n - npar, 1)
    try:
        cov = np.linalg.pinv(J.T @ J) * s2 * (n / neff)
        return np.sqrt(np.abs(np.diag(cov))), neff
    except np.linalg.LinAlgError:
        return np.full(npar, np.nan), neff


def _valve(phi, pmax, phi_f):
    u = np.clip(phi / phi_f, -1, 1)
    return pmax * u * np.abs(u)


# ------------------------------------------------------------------ V1
def fit_valve(r, d=DEFAULT, fc=5.0):
    """Quasi-static valve law pL = pmax_eff * u|u|, u = clip(phi/phi_f).
    pmax_eff = pmax * Kv/(Kv+CL) (leakage), corrected after V2."""
    phi = _lp(twist(r, d), r["fs"], fc)
    p = _lp(r["pL"], r["fs"], fc)
    sat = np.mean(np.abs(phi) > 0.9 * d["phi_f"])
    def res(th):
        return (_valve(phi, th[0] * 1e5, th[1]) - p) / 1e5
    x0 = [max(np.max(np.abs(p)) / 1e5, 5.0), d["phi_f"]]
    sol = least_squares(res, x0, bounds=([1, 0.005], [300, 0.5]))
    se, neff = _se(sol.jac, sol.fun, 2)
    sat = np.mean(np.abs(phi) > 0.9 * sol.x[1])
    resid = sol.fun * 1e5
    R2 = 1 - np.sum(resid**2) / np.sum((p - p.mean())**2)
    out = dict(pmax_eff=sol.x[0] * 1e5, pmax_eff_se=se[0] * 1e5, phi_f=sol.x[1], phi_f_se=se[1],
               gain=sol.x[0] * 1e5 / sol.x[1]**2, rms_bar=float(np.sqrt(np.mean(resid**2)) / 1e5),
               R2=float(R2), n=int(len(p)), n_eff=float(neff), saturated_fraction=float(sat))
    out["identifiable"] = bool(sat > 0.05)
    if not out["identifiable"]:
        out["note"] = ("twist never reached the full-opening region; only the gain pmax/phi_f^2 "
                       "is identified. Steer further (against the stop) to identify pmax and phi_f.")
    out["curve"] = dict(phi=phi[::max(1, len(phi) // 600)].tolist(), p=p[::max(1, len(p) // 600)].tolist())
    return out


# ------------------------------------------------------------------ V2
@njit(cache=True)
def _pressure_ode(t, phi, vr, xr, pL0, pmax, phi_f, Kv, Qp, CL, Ap, V0, beta_oil, patm,
                  x0, pm, pt, pfloor, p_rev, nsub):
    n = t.shape[0]
    out = np.empty(n)
    pL = pL0
    out[0] = pL
    for i in range(n - 1):
        h = (t[i + 1] - t[i]) / nsub
        for k in range(nsub):
            a = k / nsub
            ph = phi[i] + a * (phi[i + 1] - phi[i])
            v = vr[i] + a * (vr[i + 1] - vr[i])
            x = xr[i] + a * (xr[i + 1] - xr[i])
            u = ph / phi_f
            if u > 1.0:
                u = 1.0
            elif u < -1.0:
                u = -1.0
            pcmd = pmax * u * abs(u)
            Q = Kv * (pcmd - pL)
            if Q > Qp:
                Q = Qp
            elif Q < -Qp:
                Q = -Qp
            p1, p2 = chamber_pressures(pL, pm, pt)
            b1 = beta_eff(p1, x0, beta_oil, patm, pfloor)
            b2 = beta_eff(p2, x0, beta_oil, patm, pfloor)
            dp = (b1 / (V0 + Ap * x) + b2 / (V0 - Ap * x)) * (Q - Ap * v - CL * pL)
            if pcmd >= 0.0:
                if pL < -p_rev and dp < 0.0:
                    dp = 0.0
            else:
                if pL > p_rev and dp > 0.0:
                    dp = 0.0
            pL += h * dp
        out[i + 1] = pL
    return out


def pressure_response(r, d, pmax, phi_f, Kv, nsub=8):
    phi = twist(r, d)
    xr, vr = rack(r, d)
    return _pressure_ode(r["t"], phi, vr, xr, r["pL"][0], pmax, phi_f, Kv, d["Qp"], d["CL"], d["Ap"],
                         d["V0"], d["beta_oil"], d["patm"], d["x0"], d["pm"], d["pt"], d["pfloor"],
                         d["p_rev"], nsub)


def fit_dynamic(r, d=DEFAULT, valve=None, joint=True):
    """Fit Kv (and, if joint, pmax and phi_f) to the measured load pressure by
    integrating the pressure equation driven by the measured twist and rack motion."""
    pm0 = valve["pmax_eff"] * (1 + d["CL"] / d["Kv"]) if valve else d["pmax"]
    pf0 = valve["phi_f"] if valve and valve.get("identifiable") else d["phi_f"]
    names = ["Kv", "pmax", "phi_f"] if joint else ["Kv"]
    x0 = [np.log10(d["Kv"]), pm0 / 1e5, pf0][:len(names)]
    lo = [-13, 1, 0.005][:len(names)]; hi = [-9, 300, 0.5][:len(names)]
    x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    def model(th):
        Kv = 10**th[0]
        pmax = th[1] * 1e5 if joint else pm0
        phi_f = th[2] if joint else pf0
        return pressure_response(r, d, pmax, phi_f, Kv)
    def res(th):
        return (model(th) - r["pL"]) / 1e5
    sol = least_squares(res, x0, bounds=(lo, hi), x_scale="jac")
    se, neff = _se(sol.jac, sol.fun, len(x0))
    pfit = model(sol.x)
    e = pfit - r["pL"]
    out = dict(Kv=10**sol.x[0], Kv_se=10**sol.x[0] * np.log(10) * se[0],
               rms_bar=float(np.sqrt(np.mean(e**2)) / 1e5),
               nrmse=float(np.sqrt(np.mean(e**2)) / np.ptp(r["pL"])), n=int(r["n"]), n_eff=float(neff), joint=joint)
    if joint:
        out.update(pmax=sol.x[1] * 1e5, pmax_se=se[1] * 1e5, phi_f=sol.x[2], phi_f_se=se[2])
    else:
        out.update(pmax=pm0, phi_f=pf0)
    k = max(1, r["n"] // 1500)
    out["trace"] = dict(t=r["t"][::k].tolist(), meas=(r["pL"][::k] / 1e5).tolist(),
                        model=(pfit[::k] / 1e5).tolist())
    return out


# ------------------------------------------------------------------ V3
CHANNELS = [("Tsw", "column torque", "N m", 1.0), ("pL", "load pressure", "bar", 1e-5),
            ("FL", "tie-rod force L", "N", 1.0), ("FR", "tie-rod force R", "N", 1.0)]


def compare(r, v=None, d=None, manoeuvre=None):
    """Drive the full model with the measured steering angle and compare channels."""
    if v is None:
        v = r["v"] if r["v"] is not None else (MANOEUVRES[manoeuvre][0] if manoeuvre in MANOEUVRES else 0.0)
    d = make_params(v=v, base=d)
    tr, dr = r["t"], r["dsw"]
    o = simulate(d, lambda t: np.interp(t, tr, dr), float(tr[-1]))
    rows, traces = [], {}
    for k, lab, unit, sc in CHANNELS:
        if k not in r:
            continue
        m = np.interp(o["t"], tr, r[k]) * sc
        s = o[k] * sc
        e = s - m
        rng = np.ptp(m)
        pk_m, pk_s = np.max(np.abs(m)), np.max(np.abs(s))
        rows.append(dict(channel=k, label=lab, unit=unit, nrmse=float(np.sqrt(np.mean(e**2)) / rng) if rng else None,
                         rms=float(np.sqrt(np.mean(e**2))), peak_meas=float(pk_m), peak_model=float(pk_s),
                         peak_err=float(100 * (pk_s / pk_m - 1)) if pk_m else None,
                         corr=float(np.corrcoef(m, s)[0, 1]) if np.std(m) > 0 and np.std(s) > 0 else None))
        kk = max(1, len(m) // 1500)
        traces[k] = dict(t=o["t"][::kk].tolist(), meas=m[::kk].tolist(), model=s[::kk].tolist())
    return dict(v=v, manoeuvre=manoeuvre, rows=rows, traces=traces, n=int(r["n"]))


# ------------------------------------------------------------------ V4
STAND_RATES = (100, 200, 400, 600, 900)          # deg/s, step 90 deg at v = 0
FLOWS = (1.0, 0.6, 0.4)                           # fraction of nominal pump flow


def stand_predictions(d=None, rates=STAND_RATES, flows=FLOWS):
    """Model prediction of peak column torque on the stand (v = 0) for each
    step rate and flow fraction. Printed on the measurement sheet BEFORE any
    measurement; recomputed with identified parameters after V1/V2."""
    from .manoeuvres import step_rate
    base = make_params(v=0.0, base=d)
    out = {}
    for fr in flows:
        row = []
        for rate in rates:
            v, fn, T, _ = step_rate(rate)
            o = simulate(make_params(base=base, v=0.0, Qp=base["Qp"] * fr), fn, T)
            row.append(float(np.max(np.abs(o["Tsw"]))))
        out[fr] = row
    return dict(rates=list(rates), flows=list(flows), Tpk=out)


DRIVE_RATE = 240.0                                # deg/s: column drive, 40 rev/min timed at the positioner output


def drive_envelope(drive_dps=DRIVE_RATE, d=None):
    """What the platform's drives can and cannot do, from the model alone:
    (1) the peak steering rate each input demands, against the column drive speed
        (multisine: largest over the four phase realisations used in core.bla);
    (2) peak load pressure and hydraulic power at full pump flow on the stand (v = 0);
    (3) the flow fraction below which the drive speed itself meets the starvation threshold."""
    from .manoeuvres import MANOEUVRES
    from .bla import multisine
    D = 180 / np.pi
    rates = {}
    for name, (v, f, T, desc) in MANOEUVRES.items():
        t = np.linspace(0, T, int(T * 20000))
        rates[name] = float(np.max(np.abs(np.gradient(np.array(f(t)) * D, t))))
    t = np.linspace(0, 10, 200000)
    for a in (3.0, 10.0, 30.0):
        pk = [np.max(np.abs(np.gradient(np.array(multisine(a, seed=101 * m)[0](t)) * D, t))) for m in range(4)]
        rates[f"multisine {a:g} deg"] = float(max(pk))
    base = make_params(v=0.0, base=d)
    power = {}
    for name in ("weave", "step150", "parking"):
        _, f, T, _ = MANOEUVRES[name]
        o = simulate(base, f, T)
        pk = float(np.max(np.abs(o["pL"])))
        power[name] = dict(pL_bar=pk / 1e5, hyd_W=pk * base["Qp"])
    thr = float(np.degrees(base["Qp"] / (base["Ap"] * base["rp"])))
    return dict(drive_dps=float(drive_dps), rates=rates,
                reachable={k: bool(v <= drive_dps) for k, v in rates.items()},
                power=power, starvation_threshold_dps=thr, flow_fraction_at_drive=float(drive_dps / thr))


def step_rate_of(r, fc=20.0):
    """measured steering rate of a step: median of |d dsw/dt| while moving [deg/s]"""
    w = np.degrees(np.gradient(_lp(r["dsw"], r["fs"], fc), r["t"]))
    a = np.abs(w)
    mv = a[a > 0.5 * a.max()]
    return float(np.median(mv)) if len(mv) else float(a.max())


def pump_test(groups, d=None):
    """groups: {flow_fraction: [records]}. For each record the full model is
    driven by the measured angle at v = 0 with Qp scaled by the flow fraction
    (measured on the bench, V4a). Returns one row per record."""
    base = make_params(v=0.0, base=d)
    rows = []
    for fr, recs in sorted(groups.items(), reverse=True):
        dd = make_params(base=base, v=0.0, Qp=base["Qp"] * fr)
        for r in recs:
            tr, dr = r["t"], r["dsw"]
            o = simulate(dd, lambda t: np.interp(t, tr, dr), float(tr[-1]))
            tm, ts = float(np.max(np.abs(r["Tsw"]))), float(np.max(np.abs(o["Tsw"])))
            rows.append(dict(flow=float(fr), file=r["name"], rate=step_rate_of(r), Tpk_meas=tm, Tpk_model=ts,
                             err=float(100 * (ts / tm - 1)) if tm else None,
                             pLpk_meas=float(np.max(np.abs(r["pL"])) / 1e5),
                             pLpk_model=float(np.max(np.abs(o["pL"])) / 1e5)))
    rows.sort(key=lambda x: (-x["flow"], x["rate"]))
    return dict(rows=rows, threshold_deg_s={str(fr): float(np.degrees(base["Qp"] * fr / (base["Ap"] * base["rp"])))
                                           for fr in groups})


# ------------------------------------------------------------------ output
def provenance(r):
    return dict(file=r["name"], sha256=r["sha256"], rows=int(r["n"]), fs_hz=float(r["fs"]))


def strip(o):
    return {k: v for k, v in o.items() if k not in ("curve", "trace", "traces")}


def _pm(x, se, f):
    return (f % x) + ("" if not np.isfinite(se) else " $\\pm$ " + (f % se))


def write_tex(V, path):
    """LaTeX subsection generated from measured results only."""
    L = [r"% generated by core/validation.py from measured records; do not edit by hand",
         r"\subsection{Comparison with measurements on the platform}\label{sec:validation}",
         r"\begin{revblock}"]
    files = ", ".join(f"\\texttt{{{p['file'].replace('_', r'\_')}}} ({p['rows']} samples, {p['fs_hz']:.0f}\\,Hz)"
                      for p in V["provenance"])
    L.append(r"The installation of Fig.~\ref{fig:rig} was used to measure the valve characteristic, the dynamic "
             r"pressure response and the tie-rod forces on the manoeuvres used in the paper (Sec.~\ref{sec:indices}). "
             f"Records: {files}. Table~\\ref{{tab:validation}} lists the identified parameters and the "
             r"agreement between model and measurement.")
    L += [r"\begin{table}[t]\centering\small", r"\caption{Parameters identified on the platform and model--measurement agreement.}\label{tab:validation}",
          r"\begin{tabular}{llll}\toprule", r"Quantity & Assumed & Identified & Note\\\midrule"]
    if "valve" in V:
        a = V["valve"]
        L.append(f"$p_{{max}}K_v/(K_v+C_L)$ [bar] & {DEFAULT['pmax']*DEFAULT['Kv']/(DEFAULT['Kv']+DEFAULT['CL'])/1e5:.1f} & "
                 f"{_pm(a['pmax_eff']/1e5, a['pmax_eff_se']/1e5, '%.1f')} & V1, $R^2$={a['R2']:.3f}\\\\")
        L.append(f"$\\phi_f$ [rad] & {DEFAULT['phi_f']:.3f} & {a['phi_f']:.3f} $\\pm$ {a['phi_f_se']:.3f} & "
                 f"{'V1' if a['identifiable'] else 'not identifiable (no saturation)'}\\\\")
    if "dynamic" in V:
        b = V["dynamic"]
        L.append(f"$K_v$ [m$^3$/(s\\,Pa)] & {DEFAULT['Kv']:.2e} & {b['Kv']:.2e} $\\pm$ {b['Kv_se']:.1e} & V2, "
                 f"rms {b['rms_bar']:.2f}\\,bar\\\\")
        if b.get("joint"):
            L.append(f"$p_{{max}}$ [bar] & {DEFAULT['pmax']/1e5:.1f} & {b['pmax']/1e5:.1f} $\\pm$ {b['pmax_se']/1e5:.1f} & V2 joint\\\\")
    L.append(r"\midrule Manoeuvre / channel & NRMSE & peak error & correlation\\\midrule")
    for name, c in V.get("compare", {}).items():
        for row in c["rows"]:
            nr = f"{100*row['nrmse']:.1f}\\,\\%" if row["nrmse"] is not None else "--"
            pe = f"{row['peak_err']:+.1f}\\,\\%" if row["peak_err"] is not None else "--"
            co = f"{row['corr']:.3f}" if row["corr"] is not None else "--"
            L.append(f"{name.replace('_', ' ')}: {row['label']} & {nr} & {pe} & {co}\\\\")
    if "pump" in V:
        L.append(r"\midrule Flow / step rate & measured $T_{pk}$ & model $T_{pk}$ & error\\\midrule")
        for row in V["pump"]["rows"]:
            e = f"{row['err']:+.1f}\\,\\%" if row["err"] is not None else "--"
            L.append(f"{100*row['flow']:.0f}\\,\\% flow, {row['rate']:.0f}\\,deg/s & {row['Tpk_meas']:.1f}\\,N\\,m & "
                     f"{row['Tpk_model']:.1f}\\,N\\,m & {e}\\\\")
    L += [r"\bottomrule\end{tabular}",
          r"\par\footnotesize Uncertainties are one standard error with the residual degrees of freedom reduced for serial correlation.",
          r"\end{table}", r"\end{revblock}", ""]
    with open(path, "w") as f:
        f.write("\n".join(L))


def run(valve=None, dynamic=None, compares=(), out_json=None, out_tex=None, flows=()):
    V, prov = {}, []
    d = dict(DEFAULT)
    if valve:
        r = read_record(open(valve).read(), os.path.basename(valve)); prov.append(provenance(r))
        V["valve"] = fit_valve(r, d)
    if dynamic:
        r = read_record(open(dynamic).read(), os.path.basename(dynamic)); prov.append(provenance(r))
        V["dynamic"] = fit_dynamic(r, d, V.get("valve"))
        d.update(Kv=V["dynamic"]["Kv"], pmax=V["dynamic"]["pmax"], phi_f=V["dynamic"]["phi_f"])
    for spec in compares:
        name, path = spec.split("=", 1)
        r = read_record(open(path).read(), os.path.basename(path)); prov.append(provenance(r))
        V.setdefault("compare", {})[name] = compare(r, d=d, manoeuvre=name)
    groups = {}
    for spec in flows:
        fr, paths = spec.split("=", 1)
        for path in paths.split(","):
            r = read_record(open(path).read(), os.path.basename(path)); prov.append(provenance(r))
            groups.setdefault(float(fr), []).append(r)
    if groups:
        V["pump"] = pump_test(groups, d)
    V["provenance"] = prov
    V["identified_params"] = {k: d[k] for k in ("pmax", "Kv", "phi_f")}
    if out_json:
        with open(out_json, "w") as f:
            json.dump({k: (strip(v) if isinstance(v, dict) and k in ("valve", "dynamic") else v)
                       for k, v in V.items()}, f, indent=1, default=float)
    if out_tex and prov:
        write_tex(V, out_tex)
    return V


# ------------------------------------------------------------------ self test
def _synthetic_csv(d, fn, T, noise_bar=0.2, noise_T=0.05, seed=1):
    """model-generated record with sensor noise; used ONLY by selftest()."""
    rng = np.random.default_rng(seed)
    o = simulate(d, fn, T)
    lines = ["t,dsw_deg,Tsw,pL_bar,xr_mm,FL,FR"]
    for i in range(0, len(o["t"]), 2):
        lines.append(f"{o['t'][i]:.5f},{np.degrees(o['dsw'][i]):.5f},{o['Tsw'][i] + noise_T*rng.standard_normal():.5f},"
                     f"{o['pL'][i]/1e5 + noise_bar*rng.standard_normal():.5f},{o['xr'][i]*1000:.5f},"
                     f"{o['FL'][i]:.3f},{o['FR'][i]:.3f}")
    return "\n".join(lines)


def selftest():
    """Recover known parameters from model-generated records. Writes nothing."""
    from .manoeuvres import sine, log_sweep
    true = make_params(pmax=75e5, Kv=1.0e-11, phi_f=0.065)
    v1 = read_record(_synthetic_csv(true, sine(250, 0.02, taper=0), 40.0), "synthetic_V1")
    a = fit_valve(v1)
    v2 = read_record(_synthetic_csv(make_params(base=true, v=0.0), log_sweep(60, 0.3, 3.0, 20.0), 21.0), "synthetic_V2")
    b = fit_dynamic(v2, DEFAULT, a)
    pe_true = 75e5 * 1.0e-11 / (1.0e-11 + DEFAULT["CL"])
    print(f"V1 pmax_eff {a['pmax_eff']/1e5:.2f} bar (true {pe_true/1e5:.2f}), phi_f {a['phi_f']:.4f} (true 0.065), "
          f"R2 {a['R2']:.4f}, identifiable {a['identifiable']}")
    print(f"V2 Kv {b['Kv']:.3e} (true 1.000e-11), pmax {b['pmax']/1e5:.2f} (true 75), phi_f {b['phi_f']:.4f}, "
          f"rms {b['rms_bar']:.3f} bar")
    v3 = read_record(_synthetic_csv(make_params(base=true, v=0.0), MANOEUVRES["parking"][1], 4.0), "synthetic_V3")
    c0 = compare(v3, d=DEFAULT, manoeuvre="parking")
    c1 = compare(v3, d=make_params(pmax=b["pmax"], Kv=b["Kv"], phi_f=b["phi_f"]), manoeuvre="parking")
    for lab, c in (("nominal params", c0), ("identified params", c1)):
        print(lab, ", ".join(f"{r_['channel']}: NRMSE {100*r_['nrmse']:.1f}% peak {r_['peak_err']:+.1f}%" for r_ in c["rows"]))
    from .manoeuvres import step_rate
    groups = {}
    for fr in (1.0, 0.4):
        for rate in (200, 600, 900):
            v, fn, T, _ = step_rate(rate)
            groups.setdefault(fr, []).append(read_record(_synthetic_csv(make_params(base=true, v=0.0, Qp=true["Qp"] * fr), fn, T),
                                                         f"synthetic_V4_{fr}_{rate}"))
    p = pump_test(groups, make_params(pmax=b["pmax"], Kv=b["Kv"], phi_f=b["phi_f"]))
    print("V4", "; ".join(f"{r_['flow']:.0%} {r_['rate']:.0f} deg/s: {r_['Tpk_meas']:.1f}/{r_['Tpk_model']:.1f} N m" for r_ in p["rows"]))
    return a, b, c0, c1, p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valve"); ap.add_argument("--dynamic")
    ap.add_argument("--compare", action="append", default=[], help="name=file.csv, name in " + ", ".join(MANOEUVRES))
    ap.add_argument("--flow", action="append", default=[], help="fraction=a.csv,b.csv,...  (V4, flow fraction from the bench)")
    ap.add_argument("--predict", action="store_true", help="print the stand predictions for V4 (nominal parameters)")
    ap.add_argument("--envelope", action="store_true", help="print what the column drive and the pump motor can reach")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-tex", action="store_true", help="do not write paper/tables/validation.tex")
    A = ap.parse_args()
    if A.selftest:
        selftest(); sys.exit()
    if A.predict:
        P = stand_predictions()
        print("peak column torque on the stand (N m), v = 0, step 90 deg")
        print("flow   " + "  ".join(f"{r:>6d}" for r in P["rates"]))
        for fr in P["flows"]:
            print(f"{fr:4.0%}  " + "  ".join(f"{x:6.1f}" for x in P["Tpk"][fr]))
        sys.exit()
    if A.envelope:
        E = drive_envelope()
        print(f"column drive: {E['drive_dps']:.0f} deg/s")
        for k, v in E["rates"].items():
            print(f"  {k:20s} peak rate {v:7.1f} deg/s   {'reached' if E['reachable'][k] else 'not reached'}")
        print("stand (v = 0), full pump flow:")
        for k, v in E["power"].items():
            print(f"  {k:20s} peak pL {v['pL_bar']:5.1f} bar   hydraulic power {v['hyd_W']:5.0f} W")
        print(f"starvation threshold {E['starvation_threshold_dps']:.0f} deg/s at nominal flow; the drive speed "
              f"meets it only below {100 * E['flow_fraction_at_drive']:.0f} % of nominal flow")
        sys.exit()
    if not (A.valve or A.dynamic or A.compare or A.flow):
        ap.error("give at least one measured record")
    V = run(A.valve, A.dynamic, A.compare, os.path.join(HERE, "results", "validation.json"),
            None if A.no_tex else os.path.join(HERE, "paper", "tables", "validation.tex"), A.flow)
    print(json.dumps(V["identified_params"], indent=1))

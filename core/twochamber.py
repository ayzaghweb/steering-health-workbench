"""Check of the single-pressure reduction (Appendix D): the same plant with BOTH
chamber pressures kept as independent states, under different closures of what the
reduction leaves open.

Subtracting the two continuity equations of Eq. (D.1) gives the load-pressure
equation exactly. What does not follow from them is the distribution of pressure
between the chambers: the symmetric valve law fixes the difference of the two
chamber flows and nothing holds their common mode, so p1 + p2 moves whenever
beta1/V1 differs from beta2/V2. The single-pressure model assigns the chamber
pressures by a splitting rule and uses them only to evaluate beta1 and beta2.

Here p1 and p2 are integrated separately (twelve states) and beta is evaluated at
each chamber's own pressure. Three closures of the common mode are compared with
the single-pressure model:

  none   Eq. (D.1) as written. Nothing anchors the pressures; with air-free oil
         the low side goes below zero absolute in the fast manoeuvres.
  both   an anchoring flow Qa = Ka*(pbar(pL) - (p1 + p2)/2) enters BOTH chambers,
         as the circulation of an open-centre valve feeds both;
  low    the same flow enters the LOW-pressure chamber only, as an open return
         path acts on the low side.

pbar(pL) is the mean pressure of the splitting rule. Ka is given as a multiple of
Qp/(pm - pt), the conductance at which the nominal pump flow passes at the
circulation pressure drop; 1 and 10 are run. When the low side is held at the
return pressure the coefficient of the load-pressure equation tends to
2*beta_h/V_h under "both" and to beta_h/V_h under "low", against
beta_h/V_h + beta_l/V_l in the single-pressure model, so the two closures bracket
it from either side. Mechanics, valve law and road load are identical to
core/model.py (the right-hand side below is generated from the same expressions).

Besides waveforms and indices, the compliance mode of every model is computed at
the operating points of Table 7 and late in the ramp of the 600 deg/s step, and
the detection and identification study of core/analysis.py is repeated with every
closure. That study selects the plant model through the environment variable
STEERING_HYD, which this module sets.

    python -m core.twochamber results            (about 16 min: the detection study with five closures)
    python -m core.twochamber results --quick    (waveforms, indices, tie-rod test and modes only: seconds)
"""
import json, os, sys
import numpy as np
from .model import njit, beta_eff, deadband, make_params, to_array, simulate, DEFAULT

# key: (label, multiple of the nominal anchoring conductance, mode)
CLOSURES = {
    "d1":     ("none (Eq. D.1)", 0.0, 0),
    "both1":  ("both chambers", 1.0, 0),
    "both10": ("both chambers", 10.0, 0),
    "low1":   ("low side", 1.0, 1),
    "low10":  ("low side", 10.0, 1),
}
MANS = ("weave", "step150", "step600", "lane_change", "parking")

@njit(cache=True)
def rhs2(z, dsw, P, Ka, mode, out):
    xr, vr, p1, dL, wL, dR, wR, MsL, MsR, vy, r = (z[0], z[1], z[2], z[3], z[4],
                                                   z[5], z[6], z[7], z[8], z[9], z[10])
    p2 = z[11]
    pL = p1 - p2
    rp = P[0]; La = P[1]; ktb = P[2]; phi_f = P[3]; pmax = P[4]; Kv = P[5]
    Qp = P[6]; CL = P[7]; Ap = P[8]; V0 = P[9]; beta_oil = P[10]; patm = P[11]
    x0 = P[12]; pm = P[13]; pt = P[14]; pfloor = P[15]; m_r = P[16]; cv = P[17]
    Fc_r = P[18]; v_eps = P[19]; Iw = P[20]; cw = P[21]; Mc_kp = P[22]; w_eps = P[23]
    k_link = P[24]; c_link = P[25]; b_lash = P[26]; k_scrub = P[27]; M_scrub = P[28]
    Kj = P[29]; v = P[30]; m = P[31]; a = P[32]; b = P[33]; Iz = P[34]; Cf = P[35]
    Cr = P[36]; mu = P[37]; t_trail = P[38]; asymL = P[39]; asymR = P[40]
    p_rev = P[41]; phi_stop = P[42]; k_stop = P[43]

    # valve
    phi = dsw - xr / rp
    u = phi / phi_f
    if u > 1.0:
        u = 1.0
    elif u < -1.0:
        u = -1.0
    pcmd = pmax * u * abs(u)
    Qv = Kv * (pcmd - pL)
    starved = 0.0
    QL = Qv
    if Qv > Qp:
        QL = Qp; starved = 1.0
    elif Qv < -Qp:
        QL = -Qp; starved = 1.0

    # both chamber pressures are states; beta at each chamber's own absolute pressure
    b1 = beta_eff(p1, x0, beta_oil, patm, pfloor)
    b2 = beta_eff(p2, x0, beta_oil, patm, pfloor)
    V1 = V0 + Ap * xr
    V2 = V0 - Ap * xr
    net = QL - Ap * vr - CL * pL
    # closure of the common mode, which the symmetric valve law leaves open:
    # an anchoring flow towards the mean pressure that the splitting rule prescribes
    s = abs(pL)
    if s < 2.0 * (pm - pt):
        pbar = pm
    else:
        pbar = pt + 0.5 * s
    Qa = Ka * (pbar - 0.5 * (p1 + p2))
    Q1 = 0.0
    Q2 = 0.0
    if mode == 0:                 # the circulation feeds both chambers alike
        Q1 = Qa
        Q2 = Qa
    elif pL >= 0.0:               # the return path acts on the low-pressure chamber only
        Q2 = Qa
    else:
        Q1 = Qa
    dp1 = (b1 / V1) * (net + Q1)
    dp2 = (b2 / V2) * (-net + Q2)
    dpL = dp1 - dp2
    # same bound on the opposing load pressure as in the single-pressure model
    hold = False
    if pcmd >= 0.0:
        if pL < -p_rev and dpL < 0.0:
            hold = True
    else:
        if pL > p_rev and dpL > 0.0:
            hold = True
    if hold:
        mean = 0.5 * (dp1 + dp2)
        dp1 = mean
        dp2 = mean

    # tie-rod links with free play
    h = 0.5 * b_lash
    eL = deadband(xr - La * dL, h)
    eR = deadband(xr - La * dR, h)
    FL = k_link * eL
    FR = k_link * eR
    if eL != 0.0:
        FL += c_link * (vr - La * wL)
    if eR != 0.0:
        FR += c_link * (vr - La * wR)

    # road load
    if v < 0.5:
        dMsL = k_scrub * asymL * wL * (1.0 - np.sign(wL) * MsL / (M_scrub * asymL))
        dMsR = k_scrub * asymR * wR * (1.0 - np.sign(wR) * MsR / (M_scrub * asymR))
        ML = MsL
        MR = MsR
        dvy = 0.0
        dr = 0.0
        ay = 0.0
    else:
        dMsL = -MsL * 50.0
        dMsR = -MsR * 50.0
        g = 9.81
        L = a + b
        Fzf = m * g * b / L
        Fzr = m * g * a / L
        df = 0.5 * (dL + dR)
        af = df - (vy + a * r) / v
        ar = -(vy - b * r) / v
        Fyf = mu * Fzf * np.tanh(Cf * af / (mu * Fzf))
        Fyr = mu * Fzr * np.tanh(Cr * ar / (mu * Fzr))
        ML = 0.5 * t_trail * Fyf * asymL
        MR = 0.5 * t_trail * Fyf * asymR
        dvy = (Fyf + Fyr) / m - v * r
        dr = (a * Fyf - b * Fyr) / Iz
        ay = (Fyf + Fyr) / m
    ML += Kj * dL * asymL
    MR += Kj * dR * asymR

    dwL = (La * FL - ML - Mc_kp * np.tanh(wL / w_eps) - cw * wL) / Iw
    dwR = (La * FR - MR - Mc_kp * np.tanh(wR / w_eps) - cw * wR) / Iw

    Tsw = ktb * phi
    if phi > phi_stop:
        Tsw += k_stop * (phi - phi_stop)
    elif phi < -phi_stop:
        Tsw += k_stop * (phi + phi_stop)
    dvr = (Tsw / rp + Ap * pL - FL - FR - Fc_r * np.tanh(vr / v_eps) - cv * vr) / m_r

    out[0] = vr; out[1] = dvr; out[2] = dp1; out[3] = wL; out[4] = dwL
    out[5] = wR; out[6] = dwR; out[7] = dMsL; out[8] = dMsR; out[9] = dvy; out[10] = dr; out[11] = dp2
    return Tsw, FL, FR, starved, ay, ML


@njit(cache=True)
def integrate2(P, Ka, mode, dsw_half, dt, decim, z0):
    n = (dsw_half.shape[0] - 1) // 2
    nout = n // decim + 1
    Y = np.zeros((nout, 15))
    z = z0.copy()
    k1 = np.zeros(12); k2 = np.zeros(12); k3 = np.zeros(12); k4 = np.zeros(12)
    tmp = np.zeros(12)
    j = 0
    for i in range(n + 1):
        Tsw, FL, FR, st, ay, ML = rhs2(z, dsw_half[2 * i], P, Ka, mode, k1)
        if i % decim == 0 and j < nout:
            Y[j, 0] = i * dt; Y[j, 1] = dsw_half[2 * i]; Y[j, 2] = z[0]; Y[j, 3] = z[1]
            Y[j, 4] = z[2] - z[11]; Y[j, 5] = Tsw; Y[j, 6] = FL; Y[j, 7] = FR; Y[j, 8] = st
            Y[j, 9] = z[3]; Y[j, 10] = z[5]; Y[j, 11] = ay; Y[j, 12] = ML
            Y[j, 13] = z[2]; Y[j, 14] = z[11]
            j += 1
        if i == n:
            break
        for q in range(12):
            tmp[q] = z[q] + 0.5 * dt * k1[q]
        rhs2(tmp, dsw_half[2 * i + 1], P, Ka, mode, k2)
        for q in range(12):
            tmp[q] = z[q] + 0.5 * dt * k2[q]
        rhs2(tmp, dsw_half[2 * i + 1], P, Ka, mode, k3)
        for q in range(12):
            tmp[q] = z[q] + dt * k3[q]
        rhs2(tmp, dsw_half[2 * i + 2], P, Ka, mode, k4)
        for q in range(12):
            z[q] += dt / 6.0 * (k1[q] + 2 * k2[q] + 2 * k3[q] + k4[q])
    return Y


def ka_nominal():
    """Anchoring conductance scale: the nominal pump flow at the circulation pressure drop.
    A property of the valve, so it is taken from the nominal parameters and does not change
    with a pump fault or with the unit-to-unit spread of the pump flow."""
    return DEFAULT["Qp"] / (DEFAULT["pm"] - DEFAULT["pt"])


def simulate2(d, dsw_fn, T, Ka, mode=0, dt=5e-5, fs_out=2000.0):
    n = int(round(T / dt))
    t_half = np.arange(2 * n + 1) * (dt / 2)
    dsw_half = np.asarray(dsw_fn(t_half), dtype=np.float64)
    decim = int(round(1.0 / (fs_out * dt)))
    z0 = np.zeros(12)
    z0[2] = d["pm"]; z0[11] = d["pm"]
    Y = integrate2(to_array(d), float(Ka), int(mode), dsw_half, dt, decim, z0)
    keys = ["t", "dsw", "xr", "vr", "pL", "Tsw", "FL", "FR", "starved", "dL", "dR", "ay", "Mkp", "p1", "p2"]
    out = {k: Y[:, i] for i, k in enumerate(keys)}
    out["epsL"] = out["FL"] / (d["E"] * d["A_tie"]) * 1e6
    out["epsR"] = out["FR"] / (d["E"] * d["A_tie"]) * 1e6
    out["Frack_assist"] = d["Ap"] * out["pL"]
    return out


def simulate_closure(d, dsw_fn, T, key, **kw):
    """The two-pressure model under the closure named by key (see CLOSURES)."""
    _, mult, mode = CLOSURES[key]
    return simulate2(d, dsw_fn, T, mult * ka_nominal(), mode, **kw)


def _sim(name, faults, key):
    from .manoeuvres import MANOEUVRES
    v, fn, T, _ = MANOEUVRES[name]
    d = make_params(list(faults), v=v)
    return (simulate(d, fn, T) if key is None else simulate_closure(d, fn, T, key)), d


def compare(faults=()):
    """Single-pressure model against each closure: change of the record peak and largest
    instantaneous deviation of load pressure, column torque and tie-rod force, both as a
    percentage of the single-pressure record peak, and the lowest chamber pressure reached."""
    rows = []
    for name in MANS:
        o, d = _sim(name, faults, None)
        for key, (lab, mult, mode) in CLOSURES.items():
            o2, _ = _sim(name, faults, key)
            def dev(k):
                return float(100 * np.max(np.abs(o2[k] - o[k])) / max(np.max(np.abs(o[k])), 1e-12))
            def dpk(k):
                a, b = np.max(np.abs(o[k])), np.max(np.abs(o2[k]))
                return float(100 * (b - a) / a)
            rows.append(dict(manoeuvre=name, closure=key, label=lab, ka_mult=mult,
                             dpL_pct=dev("pL"), dT_pct=dev("Tsw"), dF_pct=dev("FL"),
                             peakp_pct=dpk("pL"), peakT_pct=dpk("Tsw"), peakF_pct=dpk("FL"),
                             pmin_bar=float(min(o2["p1"].min(), o2["p2"].min()) / 1e5)))
    return rows


def indices_compare(faults=()):
    """The six indices from the single-pressure model and from each closure, each against the
    healthy baseline of its own model."""
    from .indices import index_vector, peak_torque, FEATURES
    out = {}
    for key in [None] + list(CLOSURES):
        w0, _ = _sim("weave", (), key); s0, _ = _sim("step600", (), key)
        w, d = _sim("weave", faults, key); s, _ = _sim("step600", faults, key)
        out["single" if key is None else key] = dict(zip(
            FEATURES, [float(x) for x in index_vector(w, s, d, peak_torque(w0, 4.0), peak_torque(s0))]))
    return out


HYD_FAULTS = [("pump 40 %", (("pump", 0.4),)), ("pump 60 %", (("pump", 0.6),)),
              ("air 2 %", (("air", 0.02),)), ("leak x8", (("leak", 8),))]


def tie_rod_test():
    """The test of Table 9 with every model: largest change of the peak tie-rod force under the
    hydraulic faults, against the healthy unit of the same model, over the five manoeuvres."""
    rows = []
    for key in [None] + list(CLOSURES):
        worst = (0.0, "", "")
        per = {}
        for name in MANS:
            oh, _ = _sim(name, (), key)
            Fh = np.max(np.abs(oh["FL"]))
            for lab, f in HYD_FAULTS:
                o, _ = _sim(name, f, key)
                c = float(100 * (np.max(np.abs(o["FL"])) / Fh - 1))
                per[name + " / " + lab] = c
                if abs(c) > abs(worst[0]):
                    worst = (c, name, lab)
        rows.append(dict(model="single" if key is None else key, worst_pct=worst[0], manoeuvre=worst[1],
                         fault=worst[2], changes=per))
    return rows


def detection(key=None):
    """The detection and identification study of core/analysis.py with the plant model named
    by key (None: single-pressure). Same seeds, populations and thresholds procedure."""
    from . import analysis
    if key is None:
        os.environ.pop("STEERING_HYD", None)
    else:
        os.environ["STEERING_HYD"] = key
    try:
        P = analysis.detection_and_identification()
    finally:
        os.environ.pop("STEERING_HYD", None)
    return dict(model="single" if key is None else key, accuracy=P["accuracy"],
                detection=[dict(fault=r["fault"], index=r["index"], dprime=r["dprime"], pd1=r["pd1"],
                                pd1_glrt=r["pd1_glrt"]) for r in P["detection"]],
                signature=P["signature"], confusion=P["confusion"], labels=P["labels"])


def jacobian2(z, dsw, P, Ka, mode):
    """Central-difference Jacobian of the twelve-state right-hand side, with the steps of
    analysis.jacobian."""
    from .analysis import SCALE
    sc = np.append(SCALE, 1e5)
    J = np.zeros((12, 12)); fp = np.zeros(12); fm = np.zeros(12)
    for j in range(12):
        h = 1e-6 * max(abs(z[j]), sc[j])
        zp = z.copy(); zp[j] += h; rhs2(zp, dsw, P, Ka, mode, fp)
        zm = z.copy(); zm[j] -= h; rhs2(zm, dsw, P, Ka, mode, fm)
        J[:, j] = (fp - fm) / (2 * h)
    return J


def _least_damped(lam, lo=5.0, hi=150.0):
    """Least-damped oscillatory pair between lo and hi Hz, the wheel-on-link mode (81.6 to
    82.2 Hz) left out: (frequency in Hz, damping ratio), or None."""
    best = None
    for l in lam:
        if l.imag > 1e-6:
            f = abs(l) / 2 / np.pi
            if lo < f < hi and not 81.0 < f < 83.0:
                zt = -l.real / abs(l)
                if best is None or zt < best[1]:
                    best = (float(f), float(zt))
    return best


def _state2_at(d, dsw_fn, t_end, Ka, mode, dt=5e-5):
    """State of the two-pressure model at t_end, with the model's own RK4 step."""
    P = to_array(d)
    n = int(round(t_end / dt))
    u = np.asarray(dsw_fn(np.arange(2 * n + 1) * dt / 2), dtype=np.float64)
    z = np.zeros(12); z[2] = d["pm"]; z[11] = d["pm"]
    k1 = np.zeros(12); k2 = np.zeros(12); k3 = np.zeros(12); k4 = np.zeros(12)
    for i in range(n):
        rhs2(z, u[2 * i], P, Ka, mode, k1); rhs2(z + dt / 2 * k1, u[2 * i + 1], P, Ka, mode, k2)
        rhs2(z + dt / 2 * k2, u[2 * i + 1], P, Ka, mode, k3); rhs2(z + dt * k3, u[2 * i + 2], P, Ka, mode, k4)
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z, float(u[-1]), P


RAMP_T = 0.62      # s: 120 ms after the onset of the 600 deg/s ramp, which runs from 0.50 to 0.65 s


def modes():
    """Compliance mode of every model: (a) at the three operating points of Table 7, sliding
    friction, at the equilibrium of the single-pressure model, which is an equilibrium of every
    closure once its chamber pressures are split by the rule; (b) late in the ramp of the
    600 deg/s step, the complete model with its friction slopes, each model linearised at the
    state it has itself reached at RAMP_T."""
    from scipy import linalg
    from .analysis import jacobian
    from .friction_modes import equilibrium, state_at, OPS
    from .manoeuvres import MANOEUVRES
    rows = []
    for lab, v, ang in OPS:
        for x0 in (0.0, 0.02):
            z, u, d_full, d_slide = equilibrium(x0, v, ang)
            Ps = to_array(d_slide)
            pL = z[2]; s = abs(pL)
            pbar = d_slide["pm"] if s < 2.0 * (d_slide["pm"] - d_slide["pt"]) else d_slide["pt"] + 0.5 * s
            z12 = np.append(z, pbar - 0.5 * pL); z12[2] = pbar + 0.5 * pL
            row = dict(point=lab, air=x0, friction="sliding", pL_bar=float(pL / 1e5),
                       single=_least_damped(linalg.eigvals(jacobian(z, u, Ps))))
            for key, (_, mult, mode) in CLOSURES.items():
                row[key] = _least_damped(linalg.eigvals(jacobian2(z12, u, Ps, mult * ka_nominal(), mode)))
            rows.append(row)
    v, fn, T, _ = MANOEUVRES["step600"]
    for x0 in (0.0, 0.02):
        d = make_params([("air", x0)], v=v)
        z, u, P = state_at(d, fn, RAMP_T)
        row = dict(point="600 deg/s ramp, %.0f ms after its onset" % (1e3 * (RAMP_T - 0.5)), air=x0, friction="complete",
                   pL_bar=float(z[2] / 1e5),
                   single=_least_damped(linalg.eigvals(jacobian(z, u, P))))
        for key, (_, mult, mode) in CLOSURES.items():
            Ka = mult * ka_nominal()
            z2, u2, P2 = _state2_at(d, fn, RAMP_T, Ka, mode)
            row[key] = _least_damped(linalg.eigvals(jacobian2(z2, u2, P2, Ka, mode)))
        rows.append(row)
    return rows


def study(quick=False):
    conds = [("Healthy", ()), ("Air 2 %", (("air", 0.02),))]
    icond = [("Healthy", ()), ("Air 0.5 %", (("air", 0.005),)), ("Air 2 %", (("air", 0.02),)),
             ("Pump flow -40 %", (("pump", 0.4),)), ("Leakage x8", (("leak", 8),))]
    out = dict(ka_nominal=ka_nominal(),
               closures=[dict(key=k, label=v[0], ka_mult=v[1]) for k, v in CLOSURES.items()],
               compare=[dict(case=lab, **r) for lab, f in conds for r in compare(f)],
               indices=[dict(case=lab, **indices_compare(f)) for lab, f in icond],
               tie_rod=tie_rod_test(), modes=modes())
    if not quick:
        # the single-pressure study itself is the "population" entry written by core.analysis
        out["detection"] = [detection(k) for k in CLOSURES]
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--res"]
    quick = "--quick" in args
    args = [a for a in args if a != "--quick"]
    res = args[0] if args else "results"
    p = os.path.join(res, "results.json")
    R = json.load(open(p)) if os.path.exists(p) else {}
    new = study(quick=quick)
    if quick and "detection" in R.get("twochamber", {}):
        new["detection"] = R["twochamber"]["detection"]        # keep the stored detection study
    R["twochamber"] = new
    json.dump(R, open(p, "w"), indent=1)
    for r in new["tie_rod"]:
        print(r["model"], "largest change of peak tie-rod force: %+.2f %% (%s, %s)" % (r["worst_pct"], r["manoeuvre"], r["fault"]))
    for r in new.get("detection", []):
        print(r["model"], "accuracy %.1f %%" % (100 * r["accuracy"]))

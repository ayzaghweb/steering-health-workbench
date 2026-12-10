"""Check of the single-pressure reduction (Appendix D): the same plant with BOTH
chamber pressures kept as independent states.

Subtracting the two continuity equations gives the load-pressure equation exactly,
but the coefficient (beta1/V1 + beta2/V2) needs each chamber's absolute pressure,
and the reduced model assigns those by a splitting rule about the circulation
pressure. That rule does not follow from the continuity equations: the sum p1 + p2
moves whenever beta1/V1 differs from beta2/V2. Here p1 and p2 are integrated
separately and the splitting rule is replaced by a common-mode flow

    Qc = Kc * (pbar(pL) - (p1 + p2)/2),

the make-up flow of the open-centre circulation into both chambers. Kc = 0 is the
pair of continuity equations as written (no anchoring of the mean); the nominal
Kc = Qp/(pm - pt) is the conductance at which the full pump flow passes the centre
orifices at the circulation pressure drop; Kc -> infinity recovers the mean pressure
of the reduced model. Mechanics, valve law and road load are identical to
core/model.py (the code below is generated from the same expressions).

    python -m core.twochamber results
"""
import json, os, sys
import numpy as np
from .model import njit, beta_eff, deadband, make_params, to_array, simulate, DEFAULT

@njit(cache=True)
def rhs2(z, dsw, P, Kc, out):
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
    # common-mode make-up flow of the open-centre circulation: it pulls the mean
    # chamber pressure towards the level the reduced model assumes, with conductance Kc
    s = abs(pL)
    if s < 2.0 * (pm - pt):
        pbar = pm
    else:
        pbar = pt + 0.5 * s
    Qc = Kc * (pbar - 0.5 * (p1 + p2))
    net = QL - Ap * vr - CL * pL
    dp1 = (b1 / V1) * (net + Qc)
    dp2 = (b2 / V2) * (-net + Qc)
    dpL = dp1 - dp2
    clamp = False
    if pcmd >= 0.0:
        if pL < -p_rev and dpL < 0.0:
            clamp = True
    else:
        if pL > p_rev and dpL > 0.0:
            clamp = True
    if clamp:
        mean = 0.5 * (dp1 + dp2)
        dp1 = mean
        dp2 = mean
    if p1 <= pfloor and dp1 < 0.0:
        dp1 = 0.0
    if p2 <= pfloor and dp2 < 0.0:
        dp2 = 0.0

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
def integrate2(P, Kc, dsw_half, dt, decim, z0):
    n = (dsw_half.shape[0] - 1) // 2
    nout = n // decim + 1
    Y = np.zeros((nout, 15))
    z = z0.copy()
    k1 = np.zeros(12); k2 = np.zeros(12); k3 = np.zeros(12); k4 = np.zeros(12)
    tmp = np.zeros(12)
    j = 0
    for i in range(n + 1):
        Tsw, FL, FR, st, ay, ML = rhs2(z, dsw_half[2 * i], P, Kc, k1)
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
        rhs2(tmp, dsw_half[2 * i + 1], P, Kc, k2)
        for q in range(12):
            tmp[q] = z[q] + 0.5 * dt * k2[q]
        rhs2(tmp, dsw_half[2 * i + 1], P, Kc, k3)
        for q in range(12):
            tmp[q] = z[q] + dt * k3[q]
        rhs2(tmp, dsw_half[2 * i + 2], P, Kc, k4)
        for q in range(12):
            z[q] += dt / 6.0 * (k1[q] + 2 * k2[q] + 2 * k3[q] + k4[q])
    return Y


def kc_nominal(d):
    return d["Qp"] / (d["pm"] - d["pt"])


def simulate2(d, dsw_fn, T, Kc, dt=5e-5, fs_out=2000.0):
    n = int(round(T / dt))
    t_half = np.arange(2 * n + 1) * (dt / 2)
    dsw_half = np.asarray(dsw_fn(t_half), dtype=np.float64)
    decim = int(round(1.0 / (fs_out * dt)))
    z0 = np.zeros(12)
    z0[2] = d["pm"]; z0[11] = d["pm"]
    Y = integrate2(to_array(d), float(Kc), dsw_half, dt, decim, z0)
    keys = ["t", "dsw", "xr", "vr", "pL", "Tsw", "FL", "FR", "starved", "dL", "dR", "ay", "Mkp", "p1", "p2"]
    return {k: Y[:, i] for i, k in enumerate(keys)}


def compare(faults=(), manoeuvres=("weave", "step150", "step600", "lane_change", "parking"), kc_mult=(0.0, 1.0, 10.0)):
    """Reduced model against the two-pressure model: worst deviation of load pressure,
    column torque and tie-rod force over each record, as a percentage of the record's peak,
    and the largest departure of the mean chamber pressure from the splitting rule."""
    from .manoeuvres import MANOEUVRES
    rows = []
    for name in manoeuvres:
        v, fn, T, _ = MANOEUVRES[name]
        d = make_params(list(faults), v=v)
        o = simulate(d, fn, T)
        for km in kc_mult:
            o2 = simulate2(d, fn, T, km * kc_nominal(d))
            def dev(k):
                return float(100 * np.max(np.abs(o2[k] - o[k])) / max(np.max(np.abs(o[k])), 1e-12))
            def dpk(k):
                a, b = np.max(np.abs(o[k])), np.max(np.abs(o2[k]))
                return float(100 * (b - a) / a)
            s = np.abs(o2["pL"])
            pbar = np.where(s < 2 * (d["pm"] - d["pt"]), d["pm"], d["pt"] + 0.5 * s)
            rows.append(dict(manoeuvre=name, kc_mult=km,
                             dpL_pct=dev("pL"), dT_pct=dev("Tsw"), dF_pct=dev("FL"),
                             peakT_pct=dpk("Tsw"), peakF_pct=dpk("FL"), peakp_pct=dpk("pL"),
                             mean_dev_bar=float(np.max(np.abs(0.5 * (o2["p1"] + o2["p2"]) - pbar)) / 1e5),
                             pmin_bar=float(min(o2["p1"].min(), o2["p2"].min()) / 1e5)))
    return rows


def indices_compare(faults=(), kc_mult=1.0):
    """The six indices from the reduced and from the two-pressure model (healthy baselines of each)."""
    from .manoeuvres import MANOEUVRES
    from .indices import index_vector, peak_torque, FEATURES
    out = {}
    for tag, sim in (("reduced", None), ("two-pressure", kc_mult)):
        def run(name, f):
            v, fn, T, _ = MANOEUVRES[name]
            d = make_params(list(f), v=v)
            o = simulate(d, fn, T) if sim is None else simulate2(d, fn, T, sim * kc_nominal(d))
            return o, d
        w0, _ = run("weave", ()); s0, _ = run("step600", ())
        w, d = run("weave", faults); s, _ = run("step600", faults)
        out[tag] = dict(zip(FEATURES, [float(x) for x in index_vector(w, s, d, peak_torque(w0, 4.0), peak_torque(s0))]))
    return out


def study():
    cases = [("Healthy", ()), ("Air 2 %", (("air", 0.02),)), ("Pump flow -40 %", (("pump", 0.4),)), ("Leakage x30", (("leak", 30),))]
    return dict(kc_nominal=kc_nominal(DEFAULT),
                compare=[dict(case=lab, **r) for lab, f in cases[:2] for r in compare(f)],
                indices=[dict(case=lab, **indices_compare(f)) for lab, f in cases])


if __name__ == "__main__":
    res = [a for a in sys.argv[1:] if a != "--res"]
    res = res[0] if res else "results"
    p = os.path.join(res, "results.json")
    R = json.load(open(p)) if os.path.exists(p) else {}
    R["twochamber"] = study()
    json.dump(R, open(p, "w"), indent=1)
    for r in R["twochamber"]["compare"]:
        print(r)
    for r in R["twochamber"]["indices"]:
        print(r)

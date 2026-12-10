"""Compliance mode under the two friction treatments.

Table 7 linearises the model with sliding friction: the Coulomb terms
Fc*tanh(v/v_eps) are given zero slope. At a stationary operating point the
regularised terms have slope Fc/v_eps instead (80 kN s/m at the rack and
1500 N m s/rad at each kingpin with the parameters of Table D.1, 40 and 10
times the viscous coefficients), and with that slope retained the compliance
mode is no longer oscillatory.

Both linearisations are taken at the same point: at zero velocity tanh(0) = 0,
so the static equilibrium of the frictionless model is also an equilibrium of
the complete model. Three things are computed:

  1. eigenvalues at rest with the friction slopes retained, against the
     sliding-friction values of Table 7;
  2. eigenvalues at the same point with the friction slopes set to their value at
     a sliding speed v*, (Fc/v_eps)*sech^2(v*/v_eps);
  3. a perturbation test on the nonlinear model: a 0.2 deg step in steering
     angle superposed on a steady ramp (sliding) and on a held wheel (at rest);
     the load-pressure difference response is fitted with a damped sinusoid
     and set against the eigenvalues of the complete model, friction slopes
     included, linearised at the very state at which the step is applied.

    python -m core.friction_modes results
"""
import json, os, sys, warnings
import numpy as np
from scipy import linalg
from scipy.optimize import fsolve, curve_fit

from .model import make_params, to_array, rhs, simulate, NS
from .analysis import jacobian, AIR

D = np.pi / 180
OPS = [("on-centre, 25 m/s", 25.0, 0.0), ("cornering, 15 m/s, 90 deg", 15.0, 90.0),
       ("parking hold, 200 deg", 0.0, 200.0)]
SPEEDS = [0.0, 2e-3, 5e-3, 7.5e-3, 10e-3, 15e-3, 20e-3, 40e-3]     # rack sliding speed, m/s
_RES_SCALE = np.array([1e-2, 1, 1e7, 1e-1, 10, 1e-1, 10, 1e3, 1e3, 1, 1])


def equilibrium(x0, v, dsw_deg):
    """Static equilibrium exactly as in analysis.modes_at: settle the complete model,
    then refine on the frictionless one. Velocities are zero, so the point is an
    equilibrium of both."""
    d_full = make_params([("air", x0)], v=v)
    d_slide = make_params([("air", x0)], v=v, Fc_r=0.0, Mc_kp=0.0)
    dt = 5e-5; n = int(4.0 / dt)
    th = np.arange(2 * n + 1) * dt / 2
    dsw = dsw_deg * D * np.clip(th / 1.0, 0, 1)
    P = to_array(d_full)
    z = np.zeros(NS); k1 = np.zeros(NS); k2 = np.zeros(NS); k3 = np.zeros(NS); k4 = np.zeros(NS)
    for i in range(n):
        u0, u1, u2 = dsw[2 * i], dsw[2 * i + 1], dsw[2 * i + 2]
        rhs(z, u0, P, k1); rhs(z + dt / 2 * k1, u1, P, k2); rhs(z + dt / 2 * k2, u1, P, k3)
        rhs(z + dt * k3, u2, P, k4); z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    Ps = to_array(d_slide); u = dsw[-1]
    def res(zz):
        f = np.zeros(NS); rhs(zz, u, Ps, f); return f / _RES_SCALE
    z = fsolve(res, z, xtol=1e-12)
    return z, u, d_full, d_slide


def _split(lam):
    osc = sorted((float(abs(l) / 2 / np.pi), float(-l.real / abs(l))) for l in lam if l.imag > 1e-6)
    real = sorted(float(-l.real) for l in lam if abs(l.imag) <= 1e-6)
    return osc, real


def _band(osc, lo=5.0, hi=150.0):
    return [m for m in osc if lo < m[0] < hi]


def at_rest():
    rows = []
    for lab, v, ang in OPS:
        for x0 in AIR:
            z, u, d_full, d_slide = equilibrium(x0, v, ang)
            osc_s, _ = _split(linalg.eigvals(jacobian(z, u, to_array(d_slide))))
            osc_f, real_f = _split(linalg.eigvals(jacobian(z, u, to_array(d_full))))
            s = _band(osc_s)[0]
            f = _band(osc_f)
            # non-oscillatory poles of the complete model inside the band of interest (0.5-150 Hz)
            poles = [r / 2 / np.pi for r in real_f if 0.5 * 2 * np.pi < r < 150 * 2 * np.pi]
            rows.append(dict(op=lab, air=x0, fn_slide=s[0], zeta_slide=s[1],
                             osc_full=f, real_poles_hz=poles, pL_bar=float(z[2] / 1e5)))
    return rows


def against_speed():
    """Eigenvalues at the same equilibrium with the friction slopes set to their value at a
    sliding speed v*: (Fc/v_eps)*sech^2(v*/v_eps) at the rack and the same form at the kingpins,
    whose speed is v*/La. Everything else stays at the equilibrium."""
    rows = []
    for lab, v, ang in OPS[:2]:
        for x0 in (0.0, 0.02):
            z, u, d_full, _ = equilibrium(x0, v, ang)
            for vs in SPEEDS:
                sr = float(1 / np.cosh(vs / d_full["v_eps"])**2)
                sk = float(1 / np.cosh(vs / d_full["La"] / d_full["w_eps"])**2)
                d = dict(d_full); d["Fc_r"] = d_full["Fc_r"] * sr; d["Mc_kp"] = d_full["Mc_kp"] * sk
                osc, _ = _split(linalg.eigvals(jacobian(z, u, to_array(d))))
                b = [m for m in _band(osc) if abs(m[0] - 81.6) > 0.5]      # leave out the wheel-on-link mode
                m = min(b, key=lambda q: q[0]) if b else None
                rows.append(dict(op=lab, air=x0, v_mm=1e3 * vs, wheel_dps=float(vs / d_full["rp"] / D),
                                 slope_frac=sr, slope_frac_kp=sk,
                                 fn=m[0] if m else None, zeta=m[1] if m else None))
    return rows


def state_at(d, dsw_fn, t_end, dt=5e-5):
    """Full state vector of the nonlinear model at t_end, with the model's own RK4 step."""
    P = to_array(d)
    n = int(round(t_end / dt))
    th = np.arange(2 * n + 1) * dt / 2
    u = np.asarray(dsw_fn(th), dtype=np.float64)
    z = np.zeros(NS); k1 = np.zeros(NS); k2 = np.zeros(NS); k3 = np.zeros(NS); k4 = np.zeros(NS)
    for i in range(n):
        rhs(z, u[2 * i], P, k1); rhs(z + dt / 2 * k1, u[2 * i + 1], P, k2); rhs(z + dt / 2 * k2, u[2 * i + 1], P, k3)
        rhs(z + dt * k3, u[2 * i + 2], P, k4); z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z, float(u[-1]), P


def perturbation(x0, rate, v=15.0, t1=0.8, amp=0.2):
    """Small step on a ramp of the given rate (0 = held wheel). Returns the damped-sinusoid fit
    of the load-pressure difference response over the 150 ms after the step, and the compliance
    mode of the complete model (friction slopes included) linearised at the state at which the
    step is applied: no approximation of the friction is made in that linearisation."""
    d = make_params([("air", x0)], v=v)
    base = lambda t: rate * D * np.clip(t - 0.5, 0, None)
    a = simulate(d, base, 1.2)
    b = simulate(d, lambda t: base(t) + amp * D * (t >= t1), 1.2)
    m = (a["t"] >= t1) & (a["t"] < t1 + 0.15)
    t = a["t"][m] - t1; y = (b["pL"] - a["pL"])[m] / 1e5
    def mdl(t, A, s, w, ph, B, tau, C):
        return A * np.exp(-np.abs(s) * t) * np.cos(w * t + ph) + B * np.exp(-t / max(abs(tau), 1e-4)) + C
    best = None
    for f_try in (10, 20, 30, 45, 60):          # several starting frequencies, best residual kept
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # a start that does not converge is simply not kept
                p, _ = curve_fit(mdl, t, y, p0=[y.max() - y[-1], 60, 2 * np.pi * f_try, 0, 0, 0.02, y[-1]], maxfev=20000)
        except Exception:
            continue
        r = float(np.sqrt(np.mean((mdl(t, *p) - y)**2)))
        if best is None or r < best[1]:
            best = (p, r)
    p, r = best
    s, w = abs(p[1]), abs(p[2])
    wn = np.hypot(s, w)
    zeta = float(s / wn)
    z, u, P = state_at(d, base, t1)
    osc, _ = _split(linalg.eigvals(jacobian(z, u, P)))
    cand = [q for q in _band(osc) if abs(q[0] - 81.6) > 0.5]       # leave out the wheel-on-link mode
    lin = min(cand, key=lambda q: q[0]) if cand else None
    return dict(air=x0, rate=rate, v_mm=float(1e3 * np.mean(a["vr"][m])), pL_bar=float(np.mean(a["pL"][m]) / 1e5),
                oscillatory=bool(zeta < 0.95), fn=float(wn / 2 / np.pi), zeta=zeta,
                resid_pct=float(100 * r / (np.max(np.abs(y)) + 1e-12)),
                v0_mm=float(1e3 * z[1]), pL0_bar=float(z[2] / 1e5),
                fn_lin=lin[0] if lin else None, zeta_lin=lin[1] if lin else None)


def study():
    return dict(rest=at_rest(), speed=against_speed(),
                perturbation=[perturbation(x0, rate) for x0 in (0.0, 0.02) for rate in (0, 150, 300)])


if __name__ == "__main__":
    res = [a for a in sys.argv[1:] if a != "--res"]
    res = res[0] if res else "results"
    p = os.path.join(res, "results.json")
    R = json.load(open(p)) if os.path.exists(p) else {}
    R["friction_modes"] = study()
    json.dump(R, open(p, "w"), indent=1)
    for k in ("rest", "speed", "perturbation"):
        for r in R["friction_modes"][k]:
            print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})

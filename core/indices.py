"""Health indices (Appendix B, with definitions made explicit)."""
import numpy as np

T_FLOOR = 0.3          # N m, torque floor for AR
F_T = 0.5              # Hz, weave frequency


def _cycles(o, f=F_T, t_start=4.0):
    t = o["t"]
    n = int((t[-1] - t_start) * f)
    t_end = t_start + n / f
    return (t >= t_start) & (t < t_end), n


def assist_ratio(o, d):
    """AR = median( Ap|p| / (|Tsw|/rp) ): assist force over driver force (dimensionless)."""
    sel, _ = _cycles(o)
    m = sel & (np.abs(o["Tsw"]) > T_FLOOR)
    return float(np.median(d["Ap"] * np.abs(o["pL"][m]) / (np.abs(o["Tsw"][m]) / d["rp"])))


def hysteresis(o):
    """H = closed-loop integral of tie-rod force over rack displacement, per cycle,
    mean of left and right [J]."""
    sel, n = _cycles(o)
    x = o["xr"][sel]
    H = []
    for k in ("FL", "FR"):
        F = o[k][sel]
        H.append(abs(np.sum(0.5 * (F[1:] + F[:-1]) * np.diff(x))) / max(n, 1))
    return float(np.mean(H))


def phase(o, f=F_T):
    """Phase of tie-rod force (mean L/R) behind steering angle at f, by
    single-bin projection over an integer number of cycles [deg]."""
    sel, _ = _cycles(o, f)
    t = o["t"][sel]
    e = np.exp(-2j * np.pi * f * t)
    F = 0.5 * (o["FL"][sel] + o["FR"][sel])
    ang = np.angle(np.sum(F * e)) - np.angle(np.sum(o["dsw"][sel] * e))
    return float(-np.degrees((ang + np.pi) % (2 * np.pi) - np.pi))


def asymmetry(o):
    sel, _ = _cycles(o)
    a, b = np.max(np.abs(o["FL"][sel])), np.max(np.abs(o["FR"][sel]))
    return float(2 * abs(a - b) / (a + b))


def peak_torque(o, t_start=0.0):
    m = o["t"] >= t_start
    return float(np.max(np.abs(o["Tsw"][m])))


def starved_fraction(o, t0=0.5, t1=1.65):
    """MODEL-SIDE diagnostic only, not a feature: the fraction of the step for which the
    valve demands more flow than the pump delivers. It is read from the solver state and
    cannot be formed from measured channels without Kv and Qp, the very parameters a pump
    fault changes, so it is excluded from the feature vector (Sec. 6.1)."""
    m = (o["t"] >= t0) & (o["t"] <= t1)
    return float(np.mean(o["starved"][m]))


FEATURES = ["AR", "H", "phi", "S", "ERoc", "ERss"]


def index_vector(weave, step, d, base_Toc, base_Tss):
    return np.array([assist_ratio(weave, d), hysteresis(weave), phase(weave),
                     asymmetry(weave), peak_torque(weave, 4.0) / base_Toc,
                     peak_torque(step) / base_Tss])


def rack_from_column(o, d, ktb_scale=1.0, twist=True):
    """Rack displacement reconstructed from channels the chain already has: the pinion
    angle is the column angle less the torsion-bar twist, and the twist is column torque
    over the torsion-bar rate (valid below the stop), so x_r = r_p (delta_sw - T_sw/k_tb).
    ktb_scale puts an error on the assumed rate; twist=False ignores the twist."""
    th = o["Tsw"] / (ktb_scale * d["ktb"]) if twist else 0.0
    return d["rp"] * (o["dsw"] - th)


def rack_reconstruction():
    """H with the rack displacement reconstructed instead of taken from the model state."""
    from .model import make_params, simulate
    from .manoeuvres import MANOEUVRES
    v, fn, T, _ = MANOEUVRES["weave"]
    rows = []
    for lab, f in [("Healthy", []), ("Kingpin friction x3", [("friction", 3)]), ("Backlash 1.5 mm", [("backlash", 1.5e-3)]),
                   ("Air 2 %", [("air", 0.02)]), ("Rack friction x3", [("rack_friction", 3)])]:
        d = make_params(f, v=v)
        o = simulate(d, fn, T)
        H0 = hysteresis(o)
        def Hx(**kw):
            q = dict(o); q["xr"] = rack_from_column(o, d, **kw)
            return 100 * (hysteresis(q) / H0 - 1)
        sel, _n = _cycles(o)
        rows.append(dict(case=lab, H=H0, rec_pct=float(Hx()), ktb5_pct=float(Hx(ktb_scale=1.05)),
                         notwist_pct=float(Hx(twist=False)),
                         twist_deg=float(np.degrees(np.max(np.abs(o["Tsw"][sel])) / d["ktb"]))))
    return rows


if __name__ == "__main__":
    import json, os, sys
    res = [a for a in sys.argv[1:] if a != "--res"]
    res = res[0] if res else "results"
    p = os.path.join(res, "results.json")
    R = json.load(open(p)) if os.path.exists(p) else {}
    R["rack_reconstruction"] = rack_reconstruction()
    json.dump(R, open(p, "w"), indent=1)
    for r in R["rack_reconstruction"]:
        print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})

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

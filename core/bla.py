"""Best Linear Approximation from a periodic odd multisine (robust method).

The submitted analysis estimated coherence from a single log sweep split into
Welch segments. With a sweep, each frequency is present in one segment only, so
the estimate degenerates: for a strongly nonlinear unit it tends to 1/(number of
segments) rather than to a measure of linearity. Here the excitation is a
periodic random-phase multisine, repeated over P periods and M phase
realisations, which is what the classical estimators assume.

With that excitation the robust method of Pintelon and Schoukens separates the
two reasons an FRF estimate scatters:

    variance over periods within one realisation -> measurement noise
    variance over realisations of the period-averaged FRF -> noise + nonlinear
    distortion, so the difference is the nonlinear distortion alone.

Backlash is a nonlinearity, not a noise source, so the distortion term is the
quantity that should flag it. Coherence over the periods of one realisation stays
near one for a nonlinear but noise-free unit; pooled over realisations it falls,
but it cannot say whether noise or distortion is the cause.

Outputs per case: |G_BLA|, the noise and distortion levels relative to |G_BLA|,
the number of excited lines, the number of averages and the achieved crest
factor.
"""
import numpy as np
from scipy import signal

from .model import make_params, simulate

F0 = 0.1              # Hz, multisine period 10 s
K_LO, K_HI = 2, 50    # excited harmonics: 0.2 Hz to 5.0 Hz
FS_OUT = 2000.0
DEC = 10              # analysis rate 200 Hz


def multisine(amp_deg, seed, f0=F0, k_lo=K_LO, k_hi=K_HI, odd=True):
    """Random-phase multisine of unit odd harmonics, scaled to amp_deg peak.
    Returns (function of t in rad, excited harmonic numbers, crest factor)."""
    ks = np.arange(k_lo, k_hi + 1)
    if odd:
        ks = ks[ks % 2 == 1]          # odd lines only: even-order distortion lands on empty lines
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi, ks.size)
    t = np.arange(0, 1 / f0, 1 / FS_OUT)
    w = np.sum(np.cos(2 * np.pi * np.outer(ks * f0, t) + ph[:, None]), axis=0)
    crest = float(np.max(np.abs(w)) / np.sqrt(np.mean(w**2)))
    g = np.radians(amp_deg) / np.max(np.abs(w))

    def fn(tt):
        tt = np.atleast_1d(tt)
        return g * np.sum(np.cos(2 * np.pi * np.outer(ks * f0, tt) + ph[:, None]), axis=0)
    return fn, ks, crest


def _periods(d, fn, P, f0=F0, noise_N=1.0, seed=0):
    """Simulate P+1 periods, drop the first (transient), return per-period DFTs."""
    T0 = 1 / f0
    o = simulate(d, fn, (P + 1) * T0)
    rng = np.random.default_rng(seed + 7919)
    x = signal.decimate(o["dsw"], DEC)
    y = signal.decimate(0.5 * (o["FL"] + o["FR"]), DEC)
    y = y + rng.normal(0, noise_N, y.size)
    n = int(round(FS_OUT / DEC * T0))
    start = n                                   # drop the first period
    X = np.array([np.fft.rfft(x[start + p * n:start + (p + 1) * n]) for p in range(P)])
    Y = np.array([np.fft.rfft(y[start + p * n:start + (p + 1) * n]) for p in range(P)])
    return X, Y, n


def bla(faults, amp_deg, M=4, P=6, seed0=0, v=25.0, base=None, noise_N=1.0):
    """Robust-method BLA over M realisations of P periods each."""
    Gm, Vn_m, crests = [], [], []
    for m in range(M):
        fn, ks, crest = multisine(amp_deg, seed=seed0 + 101 * m)
        crests.append(crest)
        X, Y, n = _periods(make_params(faults, base=base, v=v), fn, P, noise_N=noise_N, seed=seed0 + 101 * m)
        Xm = X.mean(0)                                   # input is periodic: identical every period
        Gp = Y[:, ks] / Xm[ks]                           # per-period FRF at the excited lines
        Gm.append(Gp.mean(0))
        Vn_m.append(np.var(Gp, axis=0, ddof=1) / P)      # noise variance on the period average
    Gm = np.array(Gm); Vn_m = np.array(Vn_m)
    G = Gm.mean(0)
    var_tot = np.sum(np.abs(Gm - G)**2, axis=0) / (M * (M - 1))   # noise + distortion, on the mean
    var_n = Vn_m.mean(0) / M                                       # noise alone, on the mean
    var_nl = np.maximum(var_tot - var_n, 0.0)
    f = ks * F0
    # levels referred to one realisation, relative to |G|
    with np.errstate(divide="ignore", invalid="ignore"):
        nl_rel = np.sqrt(M * var_nl) / np.abs(G)
        n_rel = np.sqrt(M * var_n) / np.abs(G)
    db = lambda v: float(20 * np.log10(v)) if np.isfinite(v) and v > 0 else None
    return dict(f=f.tolist(), G=np.abs(G).tolist(), phase=np.degrees(np.angle(G)).tolist(),
                nl_rel=nl_rel.tolist(), n_rel=n_rel.tolist(),
                nl_db=db(np.median(nl_rel)), noise_db=db(np.median(n_rel)),
                Gmed=float(np.median(np.abs(G))),
                lines=int(ks.size), M=M, P=P, crest=float(np.mean(crests)))


def coherence_over_periods(faults, amp_deg, M=4, P=6, seed0=0, v=25.0):
    """Classical coherence with M*P genuine averages at every excited line."""
    Xs, Ys = [], []
    for m in range(M):
        fn, ks, _ = multisine(amp_deg, seed=seed0 + 101 * m)
        X, Y, _ = _periods(make_params(faults, v=v), fn, P, seed=seed0 + 101 * m)
        Xs.append(X[:, ks]); Ys.append(Y[:, ks])
    X = np.concatenate(Xs); Y = np.concatenate(Ys)
    Sxy = np.mean(np.conj(X) * Y, axis=0)
    Sxx = np.mean(np.abs(X)**2, axis=0); Syy = np.mean(np.abs(Y)**2, axis=0)
    g2 = np.abs(Sxy)**2 / (Sxx * Syy)
    return float(np.median(g2)), int(X.shape[0])


CASES = [("Healthy", []), ("Air 2 %", [("air", 0.02)]), ("Friction x3 (outboard)", [("friction", 3)]),
         ("Rack friction x3", [("rack_friction", 3)]), ("Backlash 1.5 mm", [("backlash", 1.5e-3)]),
         ("Friction x3 + backlash", [("friction", 3), ("backlash", 1.5e-3)])]
AMPS = [3.0, 10.0, 30.0]


RESP_FLOOR = 0.05       # below this fraction of the healthy BLA there is no linear response to describe


def study(amps=None, cases=None):
    rows, curves = [], {}
    for amp in (amps or AMPS):
        ref = bla([], amp)["Gmed"]
        for lab, f in (cases or CASES):
            b = bla(f, amp)
            g2, nav = coherence_over_periods(f, amp)
            i05 = int(np.argmin(np.abs(np.array(b["f"]) - 0.5)))
            resp = b["Gmed"] / ref
            dead = resp < RESP_FLOOR
            rows.append(dict(case=lab, amp=amp, H_05=b["G"][i05], ph_05=b["phase"][i05], resp=resp,
                             nl_db=None if dead else b["nl_db"], noise_db=None if dead else b["noise_db"],
                             g2_periods=g2, n_avg=nav, lines=b["lines"], M=b["M"], P=b["P"],
                             crest=b["crest"], no_response=bool(dead)))
            if amp == 10.0:
                curves[lab] = b
            nl = "n/a" if dead else f"{b['nl_db']:6.1f} dB"
            print(f"  {lab[:24]:26s} amp={amp:4.0f}  |G|/healthy={resp:5.2f}  NL={nl:>10s}  "
                  f"noise={(b['noise_db'] if b['noise_db'] is not None else float('nan')):6.1f} dB  g2={g2:.4f}",
                  flush=True)
    return dict(rows=rows, curves=curves, resp_floor=RESP_FLOOR)


if __name__ == "__main__":
    import json, os, sys, time
    t = time.time()
    args = [a for a in sys.argv[1:] if a != "--res"]          # "--res results" or just "results"
    res = args[0] if args else "results"
    out = study()
    path = os.path.join(res, "results.json")
    R = json.load(open(path))
    R["bla"] = out
    json.dump(R, open(path, "w"), indent=1, default=float)
    print(f"done in {time.time() - t:.0f}s")

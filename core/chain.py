"""Measurement chain: bridge, noise budget, quantisation (corrected definitions)."""
import numpy as np

kB = 1.380649e-23

# k = Vout / (Vex * G * eps_axial) for an AXIAL member, with bending rejection
BRIDGES = {
    "quarter":            dict(k=0.25, bending=False, label="quarter, 1 axial gauge"),
    "half_poisson":       dict(k=None, bending=False, label="half, axial + Poisson same side"),
    "half_opposed":       dict(k=0.50, bending=True,  label="half, 2 axial gauges at 180 deg"),
    "full_axial":         dict(k=None, bending=True,  label="full, 2 axial + 2 Poisson at 180 deg"),
}


def bridge_k(name, nu=0.3):
    if name == "half_poisson":
        return (1 + nu) / 4
    if name == "full_axial":
        return (1 + nu) / 2
    return BRIDGES[name]["k"]


def noise_budget(k=0.65, Vex=5.0, G=2.0, R=350.0, T=293.0, B=100.0, en=8e-9, i_n=0.4e-12,
                 fc=10.0, flo=0.1, Ga=5000.0, span=20.0, bits=18, R_th=None):
    """Input-referred noise. Returns voltages [V rms] and strains [microstrain rms].
    R_th: bridge Thevenin resistance (R for equal arms)."""
    S = k * Vex * G * 1e-6                     # V per microstrain
    R_th = R if R_th is None else R_th
    q = span / 2**bits
    terms_V2 = {
        "bridge Johnson": 4 * kB * T * R_th * B,
        "amp voltage (white)": en**2 * B,
        "amp voltage (1/f)": en**2 * fc * np.log(B / flo),   # integrated to the measurement bandwidth, not to fc
        "amp current": (i_n * R_th)**2 * B,
        "ADC quantisation": (q**2 / 12) / Ga**2,
    }
    tot = sum(terms_V2.values())
    rows = [dict(source=n, nV=np.sqrt(v) * 1e9, ue=np.sqrt(v) / S, power_pct=100 * v / tot)
            for n, v in terms_V2.items()]
    return dict(S_uV_per_ue=S * 1e6, rows=rows, total_nV=np.sqrt(tot) * 1e9,
                total_ue=np.sqrt(tot) / S, analog_ue=np.sqrt(tot - terms_V2["ADC quantisation"]) / S)


def bits_required(k=0.65, Ga=5000.0, span=20.0, ratio=1/3, **kw):
    nb = noise_budget(k=k, Ga=Ga, span=span, bits=64, **kw)
    S = nb["S_uV_per_ue"] * 1e-6
    q_max = ratio * nb["analog_ue"] * S * Ga * np.sqrt(12)
    return int(np.ceil(np.log2(span / q_max))), nb["analog_ue"]


def full_scale_ue(k=0.65, Ga=5000.0, span=20.0, Vex=5.0, G=2.0):
    return (span / 2) / (k * Vex * G * 1e-6 * Ga)


def snr_vs_bandwidth(bands=(100.0, 50.0, 20.0, 10.0, 5.0), **kw):
    """SNR gain from narrowing the measurement bandwidth, for an unchanged signal.
    White noise scales with B, flicker noise with ln(B/f_lo), so the gain is smaller
    than the 10*log10(B0/B) of a white-noise floor."""
    ref = noise_budget(B=bands[0], **kw)["analog_ue"]
    rows = []
    for B in bands:
        nb = noise_budget(B=B, **kw)
        fl = next(r["power_pct"] for r in nb["rows"] if r["source"] == "amp voltage (1/f)")
        rows.append(dict(B=B, analog_ue=nb["analog_ue"], gain_dB=float(20 * np.log10(ref / nb["analog_ue"])),
                         white_only_dB=float(10 * np.log10(bands[0] / B)), flicker_pct=float(fl)))
    return rows


if __name__ == "__main__":
    import json, os, sys
    res = [a for a in sys.argv[1:] if a != "--res"]
    res = res[0] if res else "results"
    p = os.path.join(res, "results.json")
    R = json.load(open(p)) if os.path.exists(p) else {}
    R["snr_bandwidth"] = snr_vs_bandwidth()
    json.dump(R, open(p, "w"), indent=1)
    for r in R["snr_bandwidth"]:
        print({a: round(b, 4) for a, b in r.items()})

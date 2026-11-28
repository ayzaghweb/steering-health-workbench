"""Prescribed steering-wheel-angle manoeuvres (robot input). Angles in rad."""
import numpy as np

D = np.pi / 180


def ramp_step(amp_deg, rate_dps, t0=0.5):
    dur = amp_deg / rate_dps
    def f(t):
        return amp_deg * D * np.clip((t - t0) / dur, 0, 1)
    return f


def sine(amp_deg, f_hz, t0=0.0, taper=1.0):
    def f(t):
        w = np.clip((t - t0) / taper, 0, 1) if taper > 0 else 1.0
        return amp_deg * D * w * np.sin(2 * np.pi * f_hz * np.maximum(t - t0, 0))
    return f


def log_sweep(amp_deg, f0, f1, T, t0=0.5):
    k = np.log(f1 / f0) / T
    def f(t):
        tt = np.clip(t - t0, 0, T)
        ph = 2 * np.pi * f0 * (np.exp(k * tt) - 1) / k
        w = np.clip((t - t0) / 1.0, 0, 1) * np.clip((T + t0 - t) / 1.0, 0, 1)
        return amp_deg * D * w * np.sin(ph)
    return f


def lane_change(amp_deg, T=2.5, t0=0.5):
    def f(t):
        tau = np.clip((t - t0) / T, 0, 1)
        return amp_deg * D * np.sin(2 * np.pi * tau) * (tau > 0) * (tau < 1)
    return f


MANOEUVRES = {
    # name: (speed m/s, input function, duration s, description)
    "straight":      (25.0, sine(1.0, 0.2), 10.0, "straight running, 1 deg corrections at 0.2 Hz"),
    "weave":         (25.0, sine(15.0, 0.5, taper=2.0), 8.0, "on-centre weave, 15 deg at 0.5 Hz"),
    "step150":       (15.0, ramp_step(90, 150), 3.0, "step steer 90 deg at 150 deg/s"),
    "step600":       (15.0, ramp_step(90, 600), 3.0, "step steer 90 deg at 600 deg/s"),
    "lane_change":   (20.0, lane_change(70), 4.0, "double lane change, 70 deg"),
    "parking":       (0.0, sine(400.0, 0.25, taper=0.0), 4.0, "parking sweep +/-400 deg at 0.25 Hz"),
    "sweep":         (25.0, log_sweep(10.0, 0.2, 5.0, 60.0), 61.0, "log sweep 0.2-5 Hz, 10 deg, 60 s"),
}


def step_rate(rate_dps, amp=90.0, v=15.0):
    return (v, ramp_step(amp, rate_dps), amp / rate_dps + 2.0, f"step steer {amp:.0f} deg at {rate_dps:.0f} deg/s")

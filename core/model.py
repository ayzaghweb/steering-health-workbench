"""
Corrected plant model for hydraulic rack-and-pinion power steering.

Changes against the submitted manuscript (Eqs 1-3):
  * two-chamber hydraulics reduced to one load-pressure state with the
    effective bulk modulus evaluated at each chamber's ABSOLUTE pressure;
  * column inertia is not lumped on the rack (steering-wheel angle is the
    prescribed input, so the driver supplies the column inertia torque);
  * each wheel is a separate inertia joined to the rack by a stiff tie-rod
    link that contains the backlash deadband;
  * tie-rod force is the link force, so it is an output of the dynamics;
  * the road load depends on the trajectory: elasto-plastic scrub torque at
    standstill, single-track lateral dynamics with aligning moment at speed;
  * rack friction (inboard) and kingpin/strut-bearing friction (outboard)
    are separate faults.
Integration: fixed-step RK4, 20 kHz, outputs decimated to 2 kHz.
"""
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:          # server fallback: pure python, slower
    HAVE_NUMBA = False
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

# --------------------------------------------------------------------------
# Parameters.  src: meas. = measured or taken from vehicle/component data,
#               typ.  = value typical of the vehicle class (a
# B-segment hydraulic gear; must be reviewed / measured).
# --------------------------------------------------------------------------
PARAMS = [
    # name,      value,      unit,          src,  description
    ("rp",        7.5e-3,    "m",           "meas.", "pinion radius"),
    ("La",        0.145,     "m",           "meas.", "steering arm length"),
    ("ktb",       115.0,     "N m/rad",     "meas.", "torsion bar rate"),
    ("phi_f",     0.070,     "rad",         "meas.", "valve full-opening twist"),
    ("pmax",      90e5,      "Pa",          "meas.", "max commanded assist pressure (relief; 90 bar is the rating catalogued for the ZF/Saginaw vane pump of the 6K before 06/1999)"),
    ("Kv",        1.5e-11,   "m3/(s Pa)",   "typ.", "valve flow-pressure coefficient"),
    ("Qp",        8.0/60e3,  "m3/s",        "typ.", "pump flow, healthy (class-typical; the parts catalogues give the pressure rating but no flow figure, so this awaits the V4 stand test)"),
    ("CL",        8e-13,     "m3/(s Pa)",   "meas.", "cross-port leakage"),
    ("Ap",        1.0e-3,    "m2",          "meas.", "piston effective area"),
    ("V0",        4.0e-4,    "m3",          "meas.", "volume per chamber at centre"),
    ("beta_oil",  1500e6,    "Pa",          "meas.", "bulk modulus, air-free oil"),
    ("patm",      1.013e5,   "Pa",          "meas.", "atmospheric pressure"),
    ("x0",        0.0,       "-",           "typ.", "entrained air fraction at atmosphere"),
    ("pm",        5.0e5,     "Pa abs",      "typ.", "chamber pressure at centre (open-centre circulation)"),
    ("pt",        1.5e5,     "Pa abs",      "typ.", "return-line pressure"),
    ("pfloor",    0.3e5,     "Pa abs",      "typ.", "lower bound on chamber pressure"),
    ("m_r",       6.0,       "kg",          "typ.", "rack + piston + reflected pinion mass"),
    ("cv",        2000.0,    "N s/m",       "meas.", "rack viscous damping"),
    ("Fc_r",      400.0,     "N",           "typ.", "rack (seal) Coulomb friction"),
    ("v_eps",     5e-3,      "m/s",         "typ.", "rack friction regularisation velocity"),
    ("Iw",        0.8,       "kg m2",       "typ.", "wheel+knuckle inertia about kingpin"),
    ("cw",        150.0,     "N m s/rad",   "typ.", "steer damping about the kingpin (tyre yaw damping + joints)"),
    ("Mc_kp",     15.0,      "N m",         "typ.", "kingpin / strut-bearing Coulomb friction per wheel"),
    ("w_eps",     0.01,      "rad/s",       "typ.", "kingpin friction regularisation"),
    ("k_link",    1.0e7,     "N/m",         "typ.", "tie-rod + joints axial stiffness"),
    ("c_link",    2000.0,    "N s/m",       "typ.", "tie-rod joint damping"),
    ("b_lash",    0.0,       "m",           "typ.", "total free play per tie-rod joint"),
    ("k_scrub",   3000.0,    "N m/rad",     "typ.", "tyre torsional stiffness at standstill"),
    ("M_scrub",   317.0,     "N m",         "meas.", "saturated scrub torque per wheel (Mkp)"),
    ("Kj",        150.0,     "N m/rad",     "typ.", "geometric (jacking) centring moment per wheel"),
    ("v",         0.0,       "m/s",         "typ.", "vehicle speed (set by manoeuvre)"),
    ("m",         1040.0,    "kg",          "typ.", "vehicle mass (960 kg kerb + driver)"),
    ("a",         0.98,      "m",           "typ.", "CG to front axle"),
    ("b",         1.46,      "m",           "typ.", "CG to rear axle (wheelbase 2.44 m)"),
    ("Iz",        1500.0,    "kg m2",       "typ.", "yaw inertia"),
    ("Cf",        80e3,      "N/rad",       "typ.", "front axle cornering stiffness"),
    ("Cr",        90e3,      "N/rad",       "typ.", "rear axle cornering stiffness"),
    ("mu",        0.9,       "-",           "typ.", "friction coefficient"),
    ("t_trail",   0.05,      "m",           "typ.", "pneumatic + caster trail"),
    ("asymL",     1.0,       "-",           "typ.", "left wheel load multiplier"),
    ("asymR",     1.0,       "-",           "typ.", "right wheel load multiplier"),
    ("p_rev",     3.0e5,     "Pa",          "typ.", "max opposing load pressure when the rack outruns the pump (anti-cavitation / return path)"),
    ("phi_stop",  0.12,      "rad",         "typ.", "torsion-bar travel to mechanical stop (fail-safe)"),
    ("k_stop",    5000.0,    "N m/rad",     "typ.", "stiffness of the torsion-bar stop"),
    ("E",         210e9,     "Pa",          "meas.", "tie-rod modulus"),
    ("A_tie",     154e-6,    "m2",          "meas.", "tie-rod section"),
]
NAMES = [p[0] for p in PARAMS]
IDX = {n: i for i, n in enumerate(NAMES)}
DEFAULT = {p[0]: p[1] for p in PARAMS}
for _n, _i in IDX.items():
    globals()["I_" + _n] = _i

NS = 11          # states: xr vr pL dL wL dR wR MsL MsR vy r
NO = 13          # outputs: t dsw xr vr pL Tsw FL FR starved dL dR ay Mkp(left load moment)


def to_array(d):
    return np.array([d[n] for n in NAMES], dtype=np.float64)


# --------------------------------------------------------------------------
@njit(cache=True)
def beta_eff(p, x0, beta_oil, patm, pfloor):
    p = max(p, pfloor)
    if x0 <= 0.0:
        return beta_oil
    r = x0 * patm / p
    xp = r / ((1.0 - x0) + r)
    return 1.0 / ((1.0 - xp) / beta_oil + xp / p)


@njit(cache=True)
def chamber_pressures(pL, pm, pt):
    s = abs(pL)
    if s < 2.0 * (pm - pt):
        hi, lo = pm + 0.5 * s, pm - 0.5 * s
    else:
        hi, lo = pt + s, pt
    if pL >= 0.0:
        return hi, lo
    return lo, hi


@njit(cache=True)
def deadband(e, h):
    if e > h:
        return e - h
    if e < -h:
        return e + h
    return 0.0


@njit(cache=True)
def rhs(z, dsw, P, out):
    xr, vr, pL, dL, wL, dR, wR, MsL, MsR, vy, r = (z[0], z[1], z[2], z[3], z[4],
                                                   z[5], z[6], z[7], z[8], z[9], z[10])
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

    # two-chamber compliance at absolute pressure
    p1, p2 = chamber_pressures(pL, pm, pt)
    b1 = beta_eff(p1, x0, beta_oil, patm, pfloor)
    b2 = beta_eff(p2, x0, beta_oil, patm, pfloor)
    V1 = V0 + Ap * xr
    V2 = V0 - Ap * xr
    dpL = (b1 / V1 + b2 / V2) * (QL - Ap * vr - CL * pL)
    # the filling chamber cannot fall below tank: opposing load pressure is bounded
    if pcmd >= 0.0:
        if pL < -p_rev and dpL < 0.0:
            dpL = 0.0
    else:
        if pL > p_rev and dpL > 0.0:
            dpL = 0.0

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

    out[0] = vr; out[1] = dvr; out[2] = dpL; out[3] = wL; out[4] = dwL
    out[5] = wR; out[6] = dwR; out[7] = dMsL; out[8] = dMsR; out[9] = dvy; out[10] = dr
    return Tsw, FL, FR, starved, ay, ML


@njit(cache=True)
def integrate(P, dsw_half, dt, decim, z0):
    """dsw_half: steering-wheel angle sampled every dt/2 (len = 2n+1)."""
    n = (dsw_half.shape[0] - 1) // 2
    nout = n // decim + 1
    Y = np.zeros((nout, 13))
    z = z0.copy()
    k1 = np.zeros(11); k2 = np.zeros(11); k3 = np.zeros(11); k4 = np.zeros(11)
    tmp = np.zeros(11)
    j = 0
    for i in range(n + 1):
        Tsw, FL, FR, st, ay, ML = rhs(z, dsw_half[2 * i], P, k1)
        if i % decim == 0 and j < nout:
            Y[j, 0] = i * dt; Y[j, 1] = dsw_half[2 * i]; Y[j, 2] = z[0]; Y[j, 3] = z[1]
            Y[j, 4] = z[2]; Y[j, 5] = Tsw; Y[j, 6] = FL; Y[j, 7] = FR; Y[j, 8] = st
            Y[j, 9] = z[3]; Y[j, 10] = z[5]; Y[j, 11] = ay; Y[j, 12] = ML
            j += 1
        if i == n:
            break
        for q in range(11):
            tmp[q] = z[q] + 0.5 * dt * k1[q]
        rhs(tmp, dsw_half[2 * i + 1], P, k2)
        for q in range(11):
            tmp[q] = z[q] + 0.5 * dt * k2[q]
        rhs(tmp, dsw_half[2 * i + 1], P, k3)
        for q in range(11):
            tmp[q] = z[q] + dt * k3[q]
        rhs(tmp, dsw_half[2 * i + 2], P, k4)
        for q in range(11):
            z[q] += dt / 6.0 * (k1[q] + 2 * k2[q] + 2 * k3[q] + k4[q])
    return Y


# --------------------------------------------------------------------------
# Faults
# --------------------------------------------------------------------------
FAULTS = {
    "healthy":        lambda d, s: None,
    "pump":           lambda d, s: d.__setitem__("Qp", d["Qp"] * (1 - s)),        # s = flow loss fraction
    "air":            lambda d, s: d.__setitem__("x0", s),                         # s = air fraction
    "leak":           lambda d, s: d.__setitem__("CL", d["CL"] * s),               # s = leakage multiplier
    "backlash":       lambda d, s: d.__setitem__("b_lash", s),                     # s = free play [m]
    "friction":       lambda d, s: d.__setitem__("Mc_kp", d["Mc_kp"] * s),         # outboard friction x s
    "rack_friction":  lambda d, s: d.__setitem__("Fc_r", d["Fc_r"] * s),           # inboard friction x s
    "asymmetry":      lambda d, s: (d.__setitem__("asymL", 1 + s / 2), d.__setitem__("asymR", 1 - s / 2)),
}


def make_params(faults=(), base=None, **over):
    d = dict(DEFAULT if base is None else base)
    d.update(over)
    for name, sev in faults:
        FAULTS[name](d, sev)
    return d


def simulate(d, dsw_fn, T, dt=5e-5, fs_out=2000.0):
    n = int(round(T / dt))
    t_half = np.arange(2 * n + 1) * (dt / 2)
    dsw_half = np.asarray(dsw_fn(t_half), dtype=np.float64)
    decim = int(round(1.0 / (fs_out * dt)))
    z0 = np.zeros(NS)
    z0[2] = 0.0
    Y = integrate(to_array(d), dsw_half, dt, decim, z0)
    keys = ["t", "dsw", "xr", "vr", "pL", "Tsw", "FL", "FR", "starved", "dL", "dR", "ay", "Mkp"]
    out = {k: Y[:, i] for i, k in enumerate(keys)}
    out["epsL"] = out["FL"] / (d["E"] * d["A_tie"]) * 1e6     # microstrain
    out["epsR"] = out["FR"] / (d["E"] * d["A_tie"]) * 1e6
    out["Frack_assist"] = d["Ap"] * out["pL"]
    return out

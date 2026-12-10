"""LaTeX tables for the revised manuscript, generated from results.json.
Each entry: title (shown on the site), html rows, tex (booktabs)."""


def _tex(caption, label, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    out = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def _e(x):
    return str(x).replace("\\", "").replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("^", r"\textasciicircum{}")


def _mk(title, caption, label, header, rows, note="", align=None):
    esc = [[_e(c) for c in r] for r in rows]
    return dict(title=title, header=header, rows=rows, note=note,
                tex=_tex(_e(caption), label, [_e(h) for h in header], esc, align))


SHORT = [("straight", "straight"), ("on-centre", "weave"), ("step steer 90 deg at 150", "step 150"),
         ("step steer 90 deg at 600", "step 600"), ("double lane", "lane change"), ("parking", "parking")]


def _pm(x):
    """Signed percentage to one decimal, with no signed zero."""
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}"


def short(m):
    for a, b in SHORT:
        if m.startswith(a):
            return b
    return m


def all_tables(R):
    T = {}
    T["baseline"] = _mk(
        "Baseline characterisation",
        "Baseline characterisation across manoeuvres (left tie rod).", "tab:baseline",
        ["Manoeuvre", "v (m/s)", "F_max (N)", "eps_max (ue)", "T_max (N m)", "p_max (bar)"],
        [[r["manoeuvre"], f"{r['v']:.0f}", f"{r['Fmax']:.0f}", f"{r['eps']:.1f}", f"{r['Tmax']:.1f}",
          f"{r['pmax']:.1f}"] for r in R["baselines"]])

    ch = R["chain"]
    T["bridges"] = _mk(
        "Bridge configurations and achievable SNR",
        "Bridge sensitivity, analogue noise floor (100 Hz, 8 nV/sqrt(Hz)) and SNR per manoeuvre, taken as the rms of the peak signal, peak/sqrt(2), over the floor. "
        "k = Vout/(Vex G eps_axial) for an axial member.", "tab:bridges",
        ["Bridge", "k", "S (uV/ue)", "floor (ue rms)"] + [short(m) + " SNR (dB)" for m in ch["bridges"][0]["snr"]],
        [[{"quarter": "quarter", "half_poisson": "half, Poisson", "half_opposed": "half, opposed", "full_axial": "full, opposed axial"}.get(b["bridge"], b["bridge"].replace("_", " ")), f"{b['k']:.3f}", f"{b['S']:.2f}", f"{b['floor']:.4f}"] +
         [f"{v:.1f}" for v in b["snr"].values()] for b in ch["bridges"]],
        note="Only the opposed half bridge and the full bridge reject bending; the axial+Poisson half bridge and "
             "the quarter bridge do not.")
    T["budget"] = _mk(
        "Input-referred noise budget, full bridge",
        "Input-referred noise budget, full bridge (k = 0.65), 100 Hz, Ga = 5000, 18-bit ideal quantiser over 20 V.",
        "tab:budget", ["Source", "nV rms", "ue rms", "power %"],
        [[r["source"], f"{r['nV']:.2f}", f"{r['ue']:.5f}", f"{r['power_pct']:.2f}"] for r in ch["budget_full"]["rows"]])
    T["bits"] = _mk(
        "Bits required against conditioning gain",
        "Resolution of the ideal quantiser, in whole bits, at which quantisation noise is no larger than the analogue "
        "floor, or than one third of it; full bridge, 20 V span. Max signal in this study: %.0f ue." % ch["max_strain"], "tab:bits",
        ["Ga", "full scale (ue)", "bits, q-noise at most the floor", "bits, q-noise at most floor/3"],
        [[f"{b['Ga']:.0f}", f"{b['full_scale_ue']:.0f}", b["bits_equal"], b["bits_third"]] for b in ch["bits"]],
        note="Ideal-quantiser bits: the ENOB required of a real converter, not its nominal resolution.")

    e = R["eigen"]
    rows = []
    paper = {p["air"]: p for p in e["paper"]}
    rest = {(r["op"], r["air"]): r for r in R.get("friction_modes", {}).get("rest", [])}
    for o in e["ops"]:
        hyd = [m for m in o["modes"] if 5 < m["fn"] < 150]
        h = hyd[0] if hyd else None
        fr = rest.get((o["op"], o["air"]))
        if fr is None:
            at_rest = "-"
        elif fr["osc_full"]:
            at_rest = "; ".join(f"{f:.1f} ({z:.2f})" for f, z in fr["osc_full"])
        else:
            at_rest = "none"
        rows.append([o["op"], f"{100 * o['air']:.1f}", f"{paper[o['air']]['fn']:.2f}",
                     f"{h['fn']:.1f}" if h else "-", f"{h['zeta']:.3f}" if h else "-",
                     "/".join(h["dominant"]) if h else "-", at_rest, f"{o['eq']['pL_bar']:.1f}"])
    T["eigen"] = _mk(
        "Compliance mode from the linearised coupled model",
        "Hydraulic compliance mode: single-mass estimate (kh/me, me = 625 kg) against the eigenvalues of the "
        "linearised coupled model (rack, two-chamber hydraulics, torsion bar, wheels, links, load) under the two "
        "friction treatments, at the same equilibrium.", "tab:eigen",
        ["Operating point", "air %", "fn single-mass (Hz)", "fn coupled, sliding (Hz)", "zeta", "dominant states",
         "modes at rest, fn in Hz (zeta)", "p_L (bar)"], rows,
        note="Sliding: Coulomb terms with zero slope, valid while the rack moves faster than about three times the "
             "regularisation velocity (Table F.6). At rest: slopes Fc/v_eps retained (80 kN s/m at the rack, "
             "1500 N m s/rad per kingpin); 'none' means every pole between 5 and 150 Hz is real. "
             "The mode is identified by its eigenvector.")

    if "friction_modes" in R:
        fm = R["friction_modes"]
        T["eigen_speed"] = _mk(
            "Compliance mode against sliding speed",
            "Eigenvalues of the complete model with the friction slopes evaluated at a sliding speed (rack speed v*, "
            "the equivalent steering-wheel rate, and the fraction of the rest slope that remains at the rack): lowest "
            "oscillatory mode between 5 and 150 Hz, the wheel-on-link mode at 81.6 Hz left out.",
            "tab:eigspeed",
            ["Operating point", "air %", "v* (mm/s)", "wheel rate (deg/s)", "slope fraction", "fn (Hz)", "zeta"],
            [[r["op"], f"{100 * r['air']:.0f}", f"{r['v_mm']:.1f}", f"{r['wheel_dps']:.0f}", f"{r['slope_frac']:.3f}",
              f"{r['fn']:.1f}" if r["fn"] else "none", f"{r['zeta']:.3f}" if r["fn"] else "-"] for r in fm["speed"]],
            note="Slope fraction is sech^2(v*/v_eps) at the rack; the kingpin slope falls faster. From 15 mm/s the entry is "
                 "the compliance mode of the sliding regime (last row of each block, equal to Table 7); at lower speeds it "
                 "is whichever pair the friction slope leaves in the band. 'none': no such pair.")
        T["eigen_pert"] = _mk(
            "Perturbation test on the nonlinear model",
            "Load-pressure response of the nonlinear model to a 0.2 deg step in steering angle, superposed on a held "
            "wheel and on a steady ramp at 15 m/s: damped-sinusoid fit over the 150 ms after the step, against the "
            "eigenvalues of the complete model linearised at the state at which the step is applied.", "tab:eigpert",
            ["air %", "ramp rate (deg/s)", "rack speed (mm/s)", "p_L at the step (bar)", "response",
             "fn fitted (Hz)", "zeta fitted", "fn linearised (Hz)", "zeta linearised", "fit residual (% of peak)"],
            [[f"{100 * r['air']:.0f}", f"{r['rate']:.0f}", f"{r['v0_mm']:.1f}", f"{r['pL0_bar']:.1f}",
              "oscillatory" if r["oscillatory"] else "non-oscillatory",
              f"{r['fn']:.1f}" if r["oscillatory"] else "-", f"{r['zeta']:.2f}" if r["oscillatory"] else "-",
              f"{r['fn_lin']:.1f}" if r.get("fn_lin") else "none", f"{r['zeta_lin']:.2f}" if r.get("fn_lin") else "-",
              f"{r['resid_pct']:.1f}"] for r in fm["perturbation"]],
            note="Linearised: the complete model, friction slopes included, at the state of the unperturbed run at the "
                 "instant of the step; 'none' means no oscillatory pair between 5 and 150 Hz other than the wheel-on-link "
                 "mode. The load pressure keeps rising during the fitted window.")

    if "twochamber" in R:
        tc = R["twochamber"]
        man = {"weave": "weave", "step150": "step 150", "step600": "step 600", "lane_change": "lane change", "parking": "parking"}
        clo = {c["key"]: (c["label"].split(" (")[0].replace("both chambers", "both").replace("low side", "low"),
                          f"{c['ka_mult']:.0f}") for c in tc["closures"]}
        cnote = ("Closures of the common mode: none, Eq. (D.1) as written; both, the anchoring flow enters both chambers; "
                 "low, it enters the low-pressure chamber only. Ka in units of Qp/(pm-pt) = %.1f x 10^-10 m3/(s Pa)."
                 % (tc["ka_nominal"] * 1e10))
        for key, case, what in (("twochamber", "Healthy", "air-free oil"), ("twochamber_air", "Air 2 %", "2 % entrained air")):
            T[key] = _mk(
                "Single-pressure model against two-pressure models, " + what,
                "Single-pressure model against the two-pressure model under each closure, " + what + ": change of the record "
                "peak and largest instantaneous deviation of load pressure, column torque and tie-rod force, both as a "
                "percentage of the single-pressure record peak, and the lowest chamber pressure reached.",
                "tab:" + key,
                ["Manoeuvre", "closure", "Ka", "peak p_L %", "peak torque %", "peak force %",
                 "max dev p_L %", "max dev torque %", "max dev force %", "lowest chamber pressure (bar abs)"],
                [[man[r["manoeuvre"]], clo[r["closure"]][0], clo[r["closure"]][1],
                  _pm(r["peakp_pct"]), _pm(r["peakT_pct"]), _pm(r["peakF_pct"]),
                  f"{r['dpL_pct']:.1f}", f"{r['dT_pct']:.1f}", f"{r['dF_pct']:.1f}", f"{r['pmin_bar']:.2f}"]
                 for r in tc["compare"] if r["case"] == case],
                note=cnote)
        models = [("single", "single-pressure", "")] + [(c["key"],) + clo[c["key"]] for c in tc["closures"]]
        T["twochamber_idx"] = _mk(
            "Indices from the single-pressure and the two-pressure models",
            "The six indices from the single-pressure model and from the two-pressure model under each closure, each "
            "against the healthy baseline of its own model.",
            "tab:twochamberidx",
            ["Condition", "Model", "Ka", "AR", "H (J)", "phi (deg)", "S", "ER_oc", "ER_ss"],
            [[r["case"] if k == "single" else "", lab, mult,
              f"{r[k]['AR']:.3f}", f"{r[k]['H']:.3f}", f"{r[k]['phi']:.2f}", f"{r[k]['S']:.3f}",
              f"{r[k]['ERoc']:.3f}", f"{r[k]['ERss']:.3f}"] for r in tc["indices"] for k, lab, mult in models],
            note=cnote)
        if "detection" in tc:
            det = {"single": dict(accuracy=R["population"]["accuracy"], detection=R["population"]["detection"])}
            det.update({q["model"]: q for q in tc["detection"]})
            tie = {q["model"]: q for q in tc["tie_rod"]}
            cols = [k for k, _, _ in models]
            head = ["single-pressure" if k == "single" else ("none" if lab == "none" else f"{lab}, Ka = {mult}")
                    for k, lab, mult in models]
            body = [["8-class identification accuracy (%)"] + [f"{100 * det[k]['accuracy']:.1f}" for k in cols],
                    ["Largest change of peak tie-rod force, hydraulic faults (%)"] + [_pm(tie[k]["worst_pct"]) for k in cols]]
            for i, r0 in enumerate(det["single"]["detection"]):
                body.append([r0["fault"]]
                            + [f"{det[k]['detection'][i]['pd1']:.2f} / {det[k]['detection'][i]['pd1_glrt']:.2f}" for k in cols])
            T["twochamber_det"] = _mk(
                "Detection and identification repeated with the two-pressure models",
                "Detection and identification study repeated with the two-pressure model under each closure (same seeds, "
                "populations and procedure; thresholds from the healthy population of each model): identification "
                "accuracy, the tie-rod test of Table 9, and, for each fault level of Table 13, the detection probability "
                "at 1 % false alarms as best single index / Mahalanobis statistic on all six indices.",
                "tab:twochamberdet", ["Quantity"] + head, body, note=cnote)
        if "modes" in tc:
            def _fz(q):
                return "none" if q is None else f"{q[0]:.1f} ({q[1]:.3f})"
            mhead = ["single-pressure" if k == "single" else ("none" if lab == "none" else f"{lab}, Ka = {mult}")
                     for k, lab, mult in models]
            T["twochamber_modes"] = _mk(
                "Compliance mode under each closure",
                "Compliance mode of the single-pressure model and of the two-pressure model under each closure: frequency "
                "in Hz, with the damping ratio in brackets. First six rows: the operating points of Table 7, sliding "
                "friction. Last two rows: the complete model, friction slopes included, linearised at the state that each "
                "model has itself reached 120 ms after the onset of the 600 deg/s ramp, four fifths of the way through it.",
                "tab:twochambermodes", ["Operating point", "air %", "p_L (bar)"] + mhead,
                [[r["point"], f"{100 * r['air']:.0f}", f"{r['pL_bar']:.1f}"] + [_fz(r[k]) for k, _, _ in models]
                 for r in tc["modes"]],
                note=cnote + " Where two oscillatory pairs lie between 5 and 150 Hz the less damped one is given; the "
                             "wheel-on-link mode at 81.6 Hz is left out.")

    if "snr_bandwidth" in R:
        T["snr_bw"] = _mk(
            "SNR gain from a narrower measurement bandwidth",
            "Analogue noise floor and SNR gain against measurement bandwidth for an unchanged signal, full bridge, "
            "with the flicker term of Eq. (9) included, against the gain a white floor would give.", "tab:snrbw",
            ["B (Hz)", "floor (ue rms)", "SNR gain (dB)", "white-noise gain (dB)", "flicker share of noise power (%)"],
            [[f"{r['B']:.0f}", f"{r['analog_ue']:.5f}", f"{r['gain_dB']:.2f}", f"{r['white_only_dB']:.2f}",
              f"{r['flicker_pct']:.0f}"] for r in R["snr_bandwidth"]])

    b = R["bla"]
    T["coherence"] = _mk(
        "Best linear approximation from a periodic multisine",
        "Odd random-phase multisine, 0.2-5.0 Hz on a 0.1 Hz grid, M = 4 phase realisations of P = 6 periods "
        "each, so the coherence column carries M*P = 24 genuine averages at every excited line. |G|/healthy "
        "is the median BLA magnitude relative to the healthy unit at the same amplitude. NL and noise are "
        "the median nonlinear-distortion and noise levels relative to |G|, referred to one realisation. "
        "n/a marks a unit whose rack never leaves the free play, so there is no linear response to describe.",
        "tab:coh",
        ["Case", "amp (deg)", "|G| / healthy", "NL (dB)", "noise (dB)", "coherence", "averages"],
        [[r["case"], f"{r['amp']:.0f}", f"{r['resp']:.2f}",
          "n/a" if r["nl_db"] is None else f"{r['nl_db']:+.1f}",
          "n/a" if r["noise_db"] is None else f"{r['noise_db']:+.1f}",
          f"{r['g2_periods']:.3f}", r["n_avg"]] for r in b["rows"]],
        note="The scatter of the frequency response is dominated by nonlinear distortion, not by noise, in "
             "every case including the healthy unit. Coherence, computed over all M*P periods, responds to "
             "the sum of the two and cannot attribute it.")

    T["signature"] = _mk(
        "Signature matrix, nominal unit",
        "Index changes relative to the healthy unit. ER_oc on the weave, ER_ss on the 600 deg/s step. "
        "The last column is the modelled starved fraction of the step, reported for interpretation only: "
        "it is read from the solver state, not from the measured channels, and is not a feature.", "tab:sig",
        ["Fault", "dAR %", "dH %", "dphi (deg)", "S", "ER_oc", "ER_ss", "starved % (model)"],
        [[r["fault"], f"{r['dAR']:+.1f}", f"{r['dH']:+.1f}", f"{r['dphi']:+.2f}", f"{r['S']:.3f}",
          f"{r['ERoc']:.2f}", f"{r['ERss']:.2f}", f"{r['starved']:.1f}"] for r in R["signature_nominal"]])

    P = R["population"]
    T["healthy"] = _mk(
        "Healthy population statistics",
        "Healthy population (N = %d units with unit-to-unit spread), 3-sigma limits and observed exceedances." % P["n"]["healthy"],
        "tab:healthy", ["Index", "mean", "sd", "lower 3sd", "upper 3sd", "exceedances", "Shapiro p"],
        [[r["index"], f"{r['mean']:.4g}", f"{r['sd']:.3g}",
          "0 (one-sided)" if r["index"] == "S" else f"{r['thr_lo']:.4g}", f"{r['thr_hi']:.4g}",
          f"{r['fa_count']} / {r['n']}", f"{r['shapiro_p']:.3f}" if r["shapiro_p"] is not None else "-"]
         for r in P["healthy"]],
        note="Zero exceedances out of N bound the false-alarm rate below 1-0.05^(1/N) at 95 % confidence. "
             "S = 2|FL-FR|/(FL+FR) is non-negative by construction, so mu-3sigma falls below the attainable "
             "range and only the upper limit is used; the exceedance count for S is likewise one-sided.")
    T["detection"] = _mk(
        "Separability and detection at fixed false-alarm rate",
        "Best single index per fault, d' with pooled variance, empirical and binormal AUC, and empirical Pd "
        "at Pfa = 1 % and 5 % (threshold from the healthy population only), plus the Mahalanobis GLRT.",
        "tab:det", ["Fault", "index", "d'", "AUC emp", "AUC binormal", "Pd@1%", "Pd@5%", "GLRT Pd@1%"],
        [[r["fault"], r["index"], f"{r['dprime']:.2f}", f"{r['auc_emp']:.3f}", f"{r['auc_binormal']:.3f}",
          f"{r['pd1']:.2f}", f"{r['pd5']:.2f}", f"{r['pd1_glrt']:.2f}"] for r in P["detection"]])
    labs = P["labels"]
    T["confusion"] = _mk(
        "Fault identification, held-out units",
        "Confusion matrix on held-out simulated units (nearest class mean, pooled within-class covariance); "
        "accuracy %.1f %%. Rows are counts out of 100 held-out units per class." % (100 * P["accuracy"]), "tab:conf",
        ["True / Est."] + labs, [[labs[i]] + row for i, row in enumerate(P["confusion"])])
    T["combined"] = _mk(
        "Combined faults seen by a single-fault classifier",
        "Labels assigned to units with two simultaneous faults.", "tab:comb",
        ["True condition", "assigned labels (count)"],
        [[k, ", ".join(f"{a}: {b}" for a, b in v.items())] for k, v in P["combined"].items()])

    if "combined_classes" in R:
        cc = R["combined_classes"]; L = cc["labels"]
        T["combined_classes"] = _mk(
            "Identification with combined-fault classes",
            "Confusion matrix on held-out units when the three combined faults are added as classes (%d units per class, "
            "half for training); accuracy %.1f %% overall, %.1f %% on single faults, %.1f %% on combined faults."
            % (cc["n"], 100 * cc["accuracy"], 100 * cc["accuracy_single"], 100 * cc["accuracy_combined"]),
            "tab:confcomb", ["True / Est."] + L, [[L[i]] + row for i, row in enumerate(cc["confusion"])])
    pr = R["pump_rate"]
    T["pump"] = _mk(
        "Peak column torque against steering rate and pump flow loss",
        "Peak column torque (N m) and pump-starved time (%%) for 90 deg step steers at 15 m/s. Starvation "
        "thresholds Qp/(Ap rp): %s deg/s." % ", ".join(f"{x:.0f}" for x in pr["threshold_dps"]), "tab:pump",
        ["flow loss %"] + [f"{r} deg/s" for r in pr["rates"]],
        [[f"{100 * r['loss']:.0f}"] + [f"{t:.1f} ({s:.0f})" for t, s in zip(r["T"], r["starved"])] for r in pr["rows"]])
    ob = R["observability"]
    T["observability"] = _mk(
        "Does tie-rod force observe hydraulic degradation? (replaces the C6 test of Sec. 7.5)",
        "Peak tie-rod force (N) with a trajectory-dependent road load.", "tab:obs",
        ["Manoeuvre", "healthy", "pump 40 %", "pump 60 %", "air 2 %", "leak x8"],
        [[r["manoeuvre"], f"{r['healthy_F']:.0f}", f"{r['pump40_F']:.0f}", f"{r['pump60_F']:.0f}",
          f"{r['air2_F']:.0f}", f"{r['leak8_F']:.0f}"] for r in ob])
    s = R["sensitivity"]
    _ix = {"dAR": "AR change (%)", "dH": "H change (%)", "dphi": "phase change (deg)", "ERss": "step effort ratio - 1"}
    if s.get("rows"):
        T["sensitivity"] = _mk(
            "Sign robustness of the signatures (new)",
            "One-at-a-time +/-20 %% perturbation of %d model parameters: signature entries above 5 %% (2 deg for phase) "
            "that keep their sign, and the entry that shrinks most." % len(s["params"]),
            "tab:sens", ["parameter", "factor", "sign kept", "weakest entry", "index", "nominal", "perturbed", "retained"],
            [[r["param"], f"{r['factor']:.1f}", f"{r['kept']}/{r['tested']}", r["weakest"]["fault"], _ix[r["weakest"]["index"]],
              f"{r['weakest']['nominal']:.2f}", f"{r['weakest']['perturbed']:.2f}", f"{100 * r['weakest']['ratio']:.0f} %"]
             for r in s["rows"]])
    else:
        T["sensitivity"] = _mk(
            "Sign robustness of the signatures (new)",
            "One-at-a-time +/-20 %% perturbation of %d model parameters; signature entries that change sign." % len(s["params"]),
            "tab:sens", ["parameter", "factor", "fault", "index", "nominal", "perturbed"],
            [[f["param"], f["factor"], f["fault"], f["index"], f"{f['nominal']:.2f}", f"{f['perturbed']:.2f}"]
             for f in s["flips"]] or [["none", "", "", "", "", ""]])
    if "transient" in R:
        T["transient"] = _mk(
            "Column torque in a 90 deg step: the onset oscillation",
            "Column torque in a 90 deg step at 15 m/s. Peak: the record peak, and the time after the onset of the ramp "
            "at which it occurs. Ramp end: the torque at the end of the ramp. The oscillation that follows the onset is "
            "described by its first peak-to-trough swing, the spacing of its successive maxima and the decay of its "
            "swings per cycle, with the damping ratio that the decay corresponds to in brackets. Maxima on / off: the "
            "number of maxima in the 100 ms after the onset and in the 100 ms after the stop.",
            "tab:transient",
            ["Condition", "rate (deg/s)", "peak (N m)", "at (ms)", "ramp end (N m)", "first swing (N m)",
             "spacing (ms)", "decay (zeta)", "maxima on / off"],
            [[r["case"], r["rate"], f"{r['Tpk']:.2f}", f"{r['t_pk_ms']:.1f}", f"{r['T_end']:.2f}",
              f"{r['first_swing']:.2f}" if r["first_swing"] else "-",
              ", ".join(f"{q:.1f}" for q in r["spacing_ms"][:3]) or "-",
              f"{r['decay']:.2f} ({r['zeta_decay']:.2f})" if r["decay"] else "-",
              f"{r['n_max_on']} / {r['n_max_off']}"] for r in R["transient"]],
            note="An extremum counts when its prominence exceeds 1 % of the record peak. Decay: geometric mean of the "
                 "ratio of each swing to the swing one cycle earlier, the first swing left out; given where five swings "
                 "are found. The oscillation belongs to the sliding regime: no maximum follows the stop in any case.")
        if "erss_bandwidth" in R:
            eb = R["erss_bandwidth"]
            T["erss_bw"] = _mk(
                "Step effort ratio against the bandwidth of the column-torque channel",
                "Step effort ratio ER_ss against the bandwidth of the column-torque channel: peak torque of the 600 deg/s "
                "step after a causal fourth-order Butterworth low-pass filter, divided by that of the healthy unit "
                "filtered alike. First row: the healthy peak itself.", "tab:erssbw",
                ["Condition"] + ["unfiltered" if B is None else f"{B:.0f} Hz" for B in eb["bands"]],
                [["Healthy, peak torque (N m)"] + [f"{x:.2f}" for x in eb["rows"][0]["peak"]]]
                + [[r["case"]] + [f"{x:.3f}" for x in r["ERss"]] for r in eb["rows"][1:]])
        T["mkp"] = _mk(
            "Kingpin load moment along each manoeuvre (R2-3)",
            "Load moment per wheel about the kingpin (aligning, scrub and geometric), left wheel.", "tab:mkp",
            ["Manoeuvre", "peak (N m)", "mean |M| (N m)", "rms (N m)"],
            [[r["manoeuvre"], f"{r['peak']:.1f}", f"{r['mean']:.1f}", f"{r['rms']:.1f}"] for r in R["mkp"]])
        T["coh_noise"] = _mk(
            "Noise robustness of the distortion estimate",
            "White noise added to the tie-rod force channel at the 10 deg multisine. The estimated noise "
            "level follows the added noise; the distortion estimate is unchanged until the noise reaches it.",
            "tab:cohnoise", ["Case", "added noise (N)", "added noise (ue)", "NL (dB)", "noise (dB)"],
            [[r["case"], f"{r['noise_N']:.0f}", f"{r['noise_ue']:.3f}",
              "n/a" if r["nl_db"] is None else f"{r['nl_db']:+.1f}",
              "n/a" if r["noise_db"] is None else f"{r['noise_db']:+.1f}"]
             for r in R["coherence_noise"]])
        ce = R["chain_extra"]
        T["enbw"] = _mk(
            "Effective noise bandwidth (R1-14)",
            "Noise floor for the effective noise bandwidth of the filter that sets it (full bridge, Ga = 5000, 16-bit ideal quantiser). "
            "ENBW of a 4th-order Butterworth = %.3f fc." % ce["enbw_factor_n4"], "tab:enbw",
            ["Filter", "ENBW (Hz)", "analogue floor (ue rms)", "total (ue rms)"],
            [[r["case"], f"{r['B']:.1f}", f"{r['analog_ue']:.4f}", f"{r['total_ue']:.4f}"] for r in ce["B_cases"]])
        T["resolution"] = _mk(
            "Nominal bits, effective resolution and noise-free resolution of the chain (R1-6a)",
            "Effective resolution of the complete chain against the resolution of an ideal quantiser. "
            "Full bridge, Ga = 5000, 20 V span, B = 100 Hz. Chain ENOB = log2(span/(sigma sqrt 12)); "
            "noise-free bits = log2(span/(6.6 sigma)).", "tab:res",
            ["ideal quantiser bits", "total noise (ue rms)", "chain ENOB", "noise-free bits", "p-p noise (ue)"],
            [[r["bits"], f"{r['total_ue']:.4f}", f"{r['enob_chain']:.2f}", f"{r['noise_free_bits']:.2f}", f"{r['p2p_ue']:.3f}"]
             for r in ce["resolution"]])
        T["fewcodes"] = _mk(
            "Quantisation error when the signal spans few codes (R1-6a)",
            "Straight running (0.7 ue peak), full bridge, Ga = 5000: measured quantisation error against q/sqrt(12), "
            "without and with the analogue noise acting as dither.", "tab:fewcodes",
            ["bits", "analogue noise", "codes spanned", "measured (ue rms)", "q/sqrt(12) (ue rms)"],
            [[r["bits"], "yes" if r["with_analog_noise"] else "no", f"{r['codes_spanned']:.1f}", f"{r['measured_ue']:.5f}",
              f"{r['model_ue']:.5f}"] for r in ce["few_codes"]])
        T["sens_fn"] = _mk(
            "Sensitivity of the compliance mode to model parameters (R1-11)",
            "On-centre coupled compliance mode, one parameter at a time at 0.8 and 1.2 of nominal.", "tab:sensfn",
            ["parameter", "factor", "fn, air-free (Hz)", "fn, 2 % air (Hz)"],
            [[r["param"], r["factor"], f"{r['fn_0']:.1f}", f"{r['fn_20']:.1f}"] for r in R["sens_fn"]])
        sd = R.get("sens_dprime")
        fl = [k for k in sd[0] if k not in ("param", "factor")] if sd else []
        if sd: T["sens_dprime"] = _mk(
            "Sensitivity of separability d' to model parameters (R1-11)",
            "Best single-index d' (60 healthy, 30 faulty units per case), one parameter at a time at 0.8 and 1.2 of nominal.",
            "tab:sensd", ["parameter", "factor"] + fl,
            [[r["param"], r["factor"]] + [f"{r[k]:.2f}" for k in fl] for r in sd],
            note="Pump 40 % loss is separable only through ER_ss and stays below d' = 1.3 under every variation.")
        L = R.get("lhs")
        if L: T["lhs"] = _mk(
            "Global sensitivity of the signatures (R1-11)",
            "Latin-hypercube sample of %d parameter sets, all 13 varied parameters jointly within +/-20 %%: median, 5-95 %% "
            "range and share of samples with the sign of the median. Coupled mode at 2 %% air: %.1f-%.1f Hz."
            % (L["n"], L["fn_air2"]["min"], L["fn_air2"]["max"]), "tab:lhs",
            ["fault", "index", "median", "5 %", "95 %", "same sign %"],
            [[r["fault"], r["index"], f"{r['median']:.2f}", f"{r['p5']:.2f}", f"{r['p95']:.2f}", f"{r['same_sign']:.0f}"]
             for r in L["rows"]])
    if "warning" in R:
        T["warning"] = _mk(
            "Warning margin: alert level against functional limit",
            "Alert: first severity at which an index leaves the healthy band (one-sided 1 %% of the healthy spread). "
            "Functional limit: first severity at which driver effort (ER_oc or ER_ss) reaches 1.5.", "tab:warn",
            ["Degradation", "alert at", "alert index", "functional limit", "margin (x)"],
            [[w["fault"], w["alert"], w["index"], w["limit"] if w["limit"] is not None else "not reached",
              f"{w['ratio']:.1f}" if w["ratio"] else "> scanned range"] for w in R["warning"]])
    T["params"] = _mk(
        "Model parameters",
        "Provenance: measured or taken from the vehicle and component data (meas.), or a value typical of the vehicle class (typ.).",
        "tab:params", ["Symbol", "Value", "Unit", "Source", "Quantity"],
        [[p["name"], f"{p['value']:.4g}", p["unit"], p["src"], p["desc"]] for p in R["params"]],
        align="lllll")
    return T

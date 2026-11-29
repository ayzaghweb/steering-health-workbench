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


def short(m):
    for a, b in SHORT:
        if m.startswith(a):
            return b
    return m


def all_tables(R):
    T = {}
    T["baseline"] = _mk(
        "Baseline characterisation",
        "Baseline characterisation across manoeuvres, corrected model (left tie rod).", "tab:baseline",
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
        "Input-referred noise budget, full bridge (k = 0.65), 100 Hz, Ga = 5000, 18-bit converter over 20 V.",
        "tab:budget", ["Source", "nV rms", "ue rms", "power %"],
        [[r["source"], f"{r['nV']:.2f}", f"{r['ue']:.5f}", f"{r['power_pct']:.2f}"] for r in ch["budget_full"]["rows"]])
    T["bits"] = _mk(
        "Bits required against conditioning gain",
        "Converter resolution at which quantisation noise equals (or is one third of) the analogue floor, "
        "full bridge, 20 V span. Max signal in this study: %.0f ue." % ch["max_strain"], "tab:bits",
        ["Ga", "full scale (ue)", "bits, q-noise = floor", "bits, q-noise = floor/3"],
        [[f"{b['Ga']:.0f}", f"{b['full_scale_ue']:.0f}", b["bits_equal"], b["bits_third"]] for b in ch["bits"]],
        note="Bits are ENOB, not nominal resolution.")

    e = R["eigen"]
    rows = []
    paper = {p["air"]: p for p in e["paper"]}
    for o in e["ops"]:
        hyd = [m for m in o["modes"] if 5 < m["fn"] < 150]
        h = hyd[0] if hyd else None
        rows.append([o["op"], f"{100 * o['air']:.1f}", f"{paper[o['air']]['fn']:.2f}",
                     f"{h['fn']:.1f}" if h else "-", f"{h['zeta']:.3f}" if h else "-",
                     "/".join(h["dominant"]) if h else "-", f"{o['eq']['pL_bar']:.1f}"])
    T["eigen"] = _mk(
        "Compliance mode from the linearised coupled model",
        "Hydraulic compliance mode: paper estimate (kh/me, me = 625 kg) against the eigenvalues of the "
        "linearised coupled model (rack, two-chamber hydraulics, torsion bar, wheels, links, load).", "tab:eigen",
        ["Operating point", "air %", "fn single-mass (Hz)", "fn coupled (Hz)", "zeta", "dominant states", "p_L (bar)"], rows,
        note="Linearised with sliding friction (zero slope); the mode is identified by its eigenvector.")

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
             "every case including the healthy unit, so coherence stays high while the distortion level "
             "varies over 18 dB. Coherence alone cannot separate the two.")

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
            "Column-torque transient after a 90 deg step (R1-3)",
            "Peak column torque and rms of its content above 8 Hz after a 90 deg step at 15 m/s.",
            "tab:transient", ["Condition", "rate (deg/s)", "peak torque (N m)", "oscillation rms above 8 Hz (N m)"],
            [[r["case"], r["rate"], f"{r['Tpk']:.1f}", f"{r['osc_rms']:.2f}"] for r in R["transient"]],
            note="No resonant ringing appears: the compliance mode is well damped (zeta 0.16-0.58); the residual content above 8 Hz follows the input ramp.")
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
            "Noise floor for the effective noise bandwidth of the filter that sets it (full bridge, Ga = 5000, 16 bit). "
            "ENBW of a 4th-order Butterworth = %.3f fc." % ce["enbw_factor_n4"], "tab:enbw",
            ["Filter", "ENBW (Hz)", "analogue floor (ue rms)", "total (ue rms)"],
            [[r["case"], f"{r['B']:.1f}", f"{r['analog_ue']:.4f}", f"{r['total_ue']:.4f}"] for r in ce["B_cases"]])
        T["resolution"] = _mk(
            "Nominal bits, effective resolution and noise-free resolution of the chain (R1-6a)",
            "Full bridge, Ga = 5000, 20 V span, B = 100 Hz. Chain ENOB = log2(span/(sigma sqrt 12)); "
            "noise-free bits = log2(span/(6.6 sigma)).", "tab:res",
            ["converter bits", "total noise (ue rms)", "chain ENOB", "noise-free bits", "p-p noise (ue)"],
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
            note="Pump 40 % is detected through the starvation fraction, which is zero for almost every healthy unit; "
                 "d' is ill-conditioned there and Pd is the meaningful figure.")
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

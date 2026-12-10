"""Steering health monitoring workbench (Flask).
Runs the corrected plant model, the measurement chain and the diagnosis.
Passenger entry point: passenger_wsgi.py -> application."""
import base64, io, json, os, time
import numpy as np
from flask import Flask, render_template, request, Response, abort, send_from_directory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.model import make_params, simulate, PARAMS, DEFAULT, HAVE_NUMBA
from core.manoeuvres import MANOEUVRES
from core import indices as ix
from core.chain import noise_budget, bits_required, full_scale_ue, bridge_k, BRIDGES
from core import latex

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


def load_results():
    p = os.path.join(HERE, "results", "results.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


RESULTS = load_results()

FAULT_UI = [  # key, label, unit, default severity, conversion to model units
    ("pump", "Pump flow loss", "%", 40, lambda s: s / 100),
    ("air", "Entrained air", "%", 1.0, lambda s: s / 100),
    ("leak", "Internal leakage", "x nominal", 8, lambda s: s),
    ("backlash", "Tie-rod joint free play", "mm", 1.5, lambda s: s / 1000),
    ("friction", "Kingpin / strut-bearing friction", "x nominal", 3, lambda s: s),
    ("rack_friction", "Rack (seal) friction", "x nominal", 3, lambda s: s),
    ("asymmetry", "Left/right load split", "%", 15, lambda s: s / 100),
]


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


@app.context_processor
def inject():
    return dict(have_numba=HAVE_NUMBA, have_results=RESULTS is not None)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/params")
def params():
    return render_template("params.html", params=PARAMS)


# ------------------------------------------------------------------ simulate
def parse_faults(form):
    faults, desc = [], []
    for key, label, unit, dflt, conv in FAULT_UI:
        if form.get("on_" + key):
            s = float(form.get("sev_" + key, dflt))
            faults.append((key, conv(s)))
            desc.append(f"{label} {s:g} {unit}")
    return faults, desc


@app.route("/simulate", methods=["GET", "POST"])
def simulate_page():
    ctx = dict(manoeuvres=MANOEUVRES, faults=FAULT_UI, form=request.form, result=None)
    if request.method == "POST":
        name = request.form.get("manoeuvre", "step600")
        if name not in MANOEUVRES or name == "sweep":
            abort(400)
        v, fn, T, label = MANOEUVRES[name]
        faults, desc = parse_faults(request.form)
        over = {}
        for p in PARAMS:
            val = request.form.get("p_" + p[0], "").strip()
            if val:
                over[p[0]] = float(val)
        t0 = time.time()
        d0 = make_params([], v=v, **over)
        d1 = make_params(faults, v=v, **over)
        h = simulate(d0, fn, T)
        f = simulate(d1, fn, T)
        el = time.time() - t0
        fig, ax = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
        for o, lab, st in [(h, "healthy", "-"), (f, "with faults" if faults else "same", "--")]:
            ax[0].plot(o["t"], np.degrees(o["dsw"]), st, label=lab)
            ax[1].plot(o["t"], o["Tsw"], st)
            ax[2].plot(o["t"], o["epsL"], st, label="left " + lab)
            ax[2].plot(o["t"], o["epsR"], st, alpha=.5)
            ax[3].plot(o["t"], o["pL"] / 1e5, st)
            ax[4].plot(o["t"], o["starved"], st)
        for a_, yl in zip(ax, ["steering angle (deg)", "column torque (N m)", "tie-rod strain (µε)",
                                "load pressure (bar)", "pump-starved"]):
            a_.set_ylabel(yl); a_.grid(alpha=.3)
        ax[0].legend(fontsize=8); ax[-1].set_xlabel("time (s)")
        fig.suptitle(label + (": " + ", ".join(desc) if desc else ""), fontsize=10)
        png = fig_png(fig)
        summ = []
        for k, lab, fmt in [("FL", "peak tie-rod force L (N)", "{:.0f}"), ("FR", "peak tie-rod force R (N)", "{:.0f}"),
                            ("Tsw", "peak column torque (N m)", "{:.2f}"), ("pL", "peak load pressure (bar)", "{:.1f}")]:
            a, b = np.max(np.abs(h[k])), np.max(np.abs(f[k]))
            if k == "pL":
                a, b = a / 1e5, b / 1e5
            summ.append((lab, fmt.format(a), fmt.format(b), f"{100 * (b / a - 1):+.1f} %" if a else "–"))
        summ.append(("pump-starved time (%)", f"{100 * h['starved'].mean():.1f}", f"{100 * f['starved'].mean():.1f}", ""))
        idx = None
        if name == "weave":
            idx = []
            for lab, fn_ in [("AR", lambda o, d: ix.assist_ratio(o, d)), ("H (J)", lambda o, d: ix.hysteresis(o)),
                             ("φ (deg)", lambda o, d: ix.phase(o)), ("S", lambda o, d: ix.asymmetry(o))]:
                idx.append((lab, f"{fn_(h, d0):.4g}", f"{fn_(f, d1):.4g}"))
        ctx["result"] = dict(png=png, summary=summ, indices=idx, elapsed=el, label=label, desc=desc)
    return render_template("simulate.html", **ctx)


# ------------------------------------------------------------------ chain
@app.route("/chain", methods=["GET", "POST"])
def chain_page():
    f = request.form
    bridge = f.get("bridge", "full_axial")
    Vex = float(f.get("Vex", 5)); Ga = float(f.get("Ga", 5000)); span = float(f.get("span", 20))
    bits = int(f.get("bits", 18)); B = float(f.get("B", 100)); en = float(f.get("en", 8)) * 1e-9
    k = bridge_k(bridge)
    nb = noise_budget(k=k, Vex=Vex, Ga=Ga, span=span, bits=bits, B=B, en=en)
    b1, _ = bits_required(k=k, Ga=Ga, span=span, ratio=1.0, Vex=Vex, B=B, en=en)
    b3, _ = bits_required(k=k, Ga=Ga, span=span, ratio=1 / 3, Vex=Vex, B=B, en=en)
    fs = full_scale_ue(k=k, Ga=Ga, span=span, Vex=Vex)
    peaks = {}
    if RESULTS:
        peaks = {r["manoeuvre"]: r["eps"] for r in RESULTS["baselines"]}
    snr = [(m, p, 20 * np.log10(p / np.sqrt(2) / nb["analog_ue"]), 100 * p / fs) for m, p in peaks.items()]
    return render_template("chain.html", bridges=BRIDGES, bridge=bridge, k=k, nb=nb, b1=b1, b3=b3, fs=fs,
                           snr=snr, v=dict(Vex=Vex, Ga=Ga, span=span, bits=bits, B=B, en=en * 1e9),
                           selfheat=Vex**2 / (4 * 350) * 1e3)


# ------------------------------------------------------------------ results
@app.route("/results")
def results_page():
    if not RESULTS:
        return render_template("results.html", R=None)
    return render_template("results.html", R=RESULTS, tables=latex.all_tables(RESULTS))


@app.route("/results/latex/<name>")
def results_latex(name):
    if not RESULTS:
        abort(404)
    t = latex.all_tables(RESULTS)
    if name == "all":
        body = "\n\n".join(v["tex"] for v in t.values())
    elif name in t:
        body = t[name]["tex"]
    else:
        abort(404)
    return Response(body, mimetype="text/plain",
                    headers={"Content-Disposition": f"attachment; filename={name}.tex"})


@app.route("/results/fig/<name>")
def results_fig(name):
    from flask import send_from_directory
    if name not in ("fig_mkp.png", "fig_transient.png", "fig_mkp.pdf", "fig_transient.pdf"):
        abort(404)
    return send_from_directory(os.path.join(HERE, "results", "figs"), name)


@app.route("/results/json")
def results_json():
    if not RESULTS:
        abort(404)
    return Response(json.dumps(RESULTS, indent=1), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=results.json"})


# ------------------------------------------------------------------ rig data
REQUIRED = ["t", "dsw_deg", "Tsw", "FL", "FR", "pL_bar"]


def read_csv(fs):
    txt = fs.read().decode("utf-8", errors="replace").splitlines()
    head = [h.strip() for h in txt[0].split(",")]
    miss = [c for c in REQUIRED if c not in head]
    if miss:
        raise ValueError("missing columns: " + ", ".join(miss))
    data = np.genfromtxt(txt[1:], delimiter=",")
    o = {h: data[:, i] for i, h in enumerate(head)}
    o["dsw"] = np.radians(o["dsw_deg"]); o["pL"] = o["pL_bar"] * 1e5
    if "xr_mm" in o:
        o["xr"] = o["xr_mm"] / 1000
    else:  # estimate rack travel from pinion angle (torsion-bar twist is small)
        d = DEFAULT
        o["xr"] = (o["dsw"] - o["Tsw"] / d["ktb"]) * d["rp"]
    o["starved"] = np.zeros_like(o["t"])
    if "starved" in head:
        o["starved"] = data[:, head.index("starved")]
    o["t"] = o["t"] - o["t"][0]
    return o


@app.route("/rig", methods=["GET", "POST"])
def rig_page():
    ctx = dict(result=None, error=None, required=REQUIRED)
    if request.method == "POST":
        try:
            if not RESULTS:
                raise ValueError("reference results are not available on the server")
            w = read_csv(request.files["weave"])
            s = read_csv(request.files["step"])
            C = RESULTS["population"]["classifier"]
            base = RESULTS["population"]["base"]
            if request.form.get("own_base"):
                base = [float(request.form["base_oc"]), float(request.form["base_ss"])]
            x = ix.index_vector(w, s, DEFAULT, base[0], base[1])
            mu0, S0i = np.array(C["mu0"]), np.array(C["S0i"])
            lam = float(np.sqrt((x - mu0) @ S0i @ (x - mu0)))
            K = RESULTS.get("classifier11", C)   # 11 classes incl. combined faults
            Z = x / np.array(K["scale"])
            M = np.array(K["means"]); Swi = np.array(K["Swi"])
            d2 = np.array([(Z - m) @ Swi @ (Z - m) for m in M])
            order = np.argsort(d2)
            ctx["result"] = dict(
                x=list(zip(C["features"], x, mu0)), lam=lam, q95=C["lam0_q95"], q99=C["lam0_q99"],
                alarm=lam > C["lam0_q99"],
                ranking=[(K["labels"][i], float(d2[i])) for i in order[:4]], nclass=len(K["labels"]))
        except Exception as e:  # report the problem to the user
            ctx["error"] = str(e)
    return render_template("rig.html", **ctx)


@app.route("/rig/template.csv")
def rig_template():
    v, fn, T, _ = MANOEUVRES["weave"]
    o = simulate(make_params(v=v), fn, T)
    lines = ["t,dsw_deg,Tsw,FL,FR,pL_bar,xr_mm"]
    for i in range(0, len(o["t"]), 4):
        lines.append(f"{o['t'][i]:.4f},{np.degrees(o['dsw'][i]):.4f},{o['Tsw'][i]:.4f},{o['FL'][i]:.2f},"
                     f"{o['FR'][i]:.2f},{o['pL'][i] / 1e5:.4f},{o['xr'][i] * 1000:.4f}")
    return Response("\n".join(lines), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=weave_template.csv"})


# ------------------------------------------------------------------ validation
from core import validation as val


def _plot_xy(series, xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for x, y, st, lab in series:
        ax.plot(x, y, st, lw=1.2 if st == "-" else 1.0, label=lab, ms=2)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    return fig_png(fig)


@app.route("/validation", methods=["GET", "POST"])
def validation_page():
    ctx = dict(error=None, res=None, kind=None, manoeuvres=MANOEUVRES, form=request.form)
    if request.method == "POST":
        kind = request.form.get("kind")
        ctx["kind"] = kind
        try:
            f = request.files.get("rec")
            if not f or not f.filename:
                raise ValueError("choose a CSV file")
            r = val.read_record(f.read().decode("utf-8", errors="replace"), f.filename)
            if r["t"][-1] > 120:
                raise ValueError("record longer than 120 s; trim it or run core/validation.py locally")
            extra = [val.read_record(g.read().decode("utf-8", errors="replace"), g.filename)
                     for g in request.files.getlist("rec")[1:] if g and g.filename]
            d = dict(DEFAULT)
            for k in ("pmax", "Kv", "phi_f"):
                v_ = request.form.get("p_" + k, "").strip()
                if v_:
                    d[k] = float(v_) * (1e5 if k == "pmax" else 1)
            if kind == "valve":
                a = val.fit_valve(r, d)
                phi = np.array(a["curve"]["phi"]); p = np.array(a["curve"]["p"])
                ph = np.linspace(phi.min(), phi.max(), 300)
                png = _plot_xy([(np.degrees(phi), p / 1e5, ".", "measured (filtered)"),
                                (np.degrees(ph), val._valve(ph, a["pmax_eff"], a["phi_f"]) / 1e5, "-", "fitted valve law")],
                               "torsion-bar twist (deg)", "load pressure (bar)", "V1 valve characteristic")
                ctx["res"] = dict(png=png, fit=val.strip(a), prov=val.provenance(r))
            elif kind == "dynamic":
                b = val.fit_dynamic(r, d, None, joint=bool(request.form.get("joint")))
                tr = b["trace"]
                png = _plot_xy([(tr["t"], tr["meas"], "-", "measured"), (tr["t"], tr["model"], "--", "pressure model, fitted")],
                               "time (s)", "load pressure (bar)", "V2 dynamic pressure response")
                ctx["res"] = dict(png=png, fit=val.strip(b), prov=val.provenance(r))
            elif kind == "compare":
                m = request.form.get("manoeuvre") or None
                v_ = request.form.get("speed", "").strip()
                c = val.compare(r, v=float(v_) if v_ else None, d=d, manoeuvre=m)
                pngs = []
                for row in c["rows"]:
                    tr = c["traces"][row["channel"]]
                    pngs.append(_plot_xy([(tr["t"], tr["meas"], "-", "measured"), (tr["t"], tr["model"], "--", "model")],
                                         "time (s)", f"{row['label']} ({row['unit']})", row["label"]))
                ctx["res"] = dict(pngs=pngs, rows=c["rows"], v=c["v"], prov=val.provenance(r))
            elif kind == "pump":
                fr = float(request.form.get("flow", "1") or 1)
                if not 0.05 <= fr <= 1.5:
                    raise ValueError("flow fraction must be between 0.05 and 1.5")
                recs = [r] + extra
                if len(recs) > 8:
                    raise ValueError("at most 8 step records per submission")
                p = val.pump_test({fr: recs}, d)
                rows = p["rows"]
                P = _stand_pred()
                fig, ax = plt.subplots(figsize=(8, 3.6))
                for f_, st in zip(P["flows"], ("-", "--", ":")):
                    ax.plot(P["rates"], P["Tpk"][f_], st, color="0.55", label=f"prediction {f_:.0%} flow (nominal)")
                ax.plot([x["rate"] for x in rows], [x["Tpk_meas"] for x in rows], "o", label=f"measured, {fr:.0%} flow")
                ax.plot([x["rate"] for x in rows], [x["Tpk_model"] for x in rows], "x", ms=8, label="model, measured input")
                ax.set_xlabel("step rate (deg/s)"); ax.set_ylabel("peak column torque (N m)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
                ax.set_title("V4 reduced pump flow", fontsize=10)
                ctx["res"] = dict(png=fig_png(fig), pump=rows, thr=p["threshold_deg_s"][str(fr)], prov=val.provenance(r))
            else:
                abort(400)
            ctx["res"]["json"] = json.dumps(dict(kind=kind, provenance=ctx["res"]["prov"],
                                                 result=ctx["res"].get("fit", ctx["res"].get("rows", ctx["res"].get("pump")))), indent=1, default=float)
        except Exception as e:
            ctx["error"] = str(e)
    return render_template("validation.html", **ctx)


_PRED = {}


def _stand_pred():
    if "p" not in _PRED:
        _PRED["p"] = val.stand_predictions()
    return _PRED["p"]


@app.route("/validation/sheet")
def validation_sheet():
    return render_template("sheet.html", d=DEFAULT, pred=_stand_pred())


@app.route("/validation/example/<kind>.csv")
def validation_example(kind):
    """column layout only: header and units, no numbers"""
    heads = {"V1": "t,dsw_deg,Tsw,pL_bar,xr_mm", "V2": "t,dsw_deg,Tsw,pL_bar,xr_mm",
             "V3": "t,dsw_deg,Tsw,pL_bar,xr_mm,FL,FR,v_mps", "V4": "t,dsw_deg,Tsw,pL_bar,xr_mm,FL,FR"}
    if kind not in heads:
        abort(404)
    body = "# units: s, deg, N m, bar, mm, N, N, m/s  (lines starting with # are ignored)\n" + heads[kind] + "\n"
    return Response(body, mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename={kind}_layout.csv"})


# ------------------------------------------------------------------ code release
DOWNLOADS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloads")


@app.route("/code")
def code_page():
    f = os.path.join(DOWNLOADS, "steering_code.zip")
    info = None
    if os.path.exists(f):
        import hashlib, datetime
        info = dict(size=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
                    date=datetime.date.fromtimestamp(os.path.getmtime(f)).isoformat())
    return render_template("code.html", info=info)


@app.route("/code/steering_code.zip")
def code_download():
    return send_from_directory(DOWNLOADS, "steering_code.zip", as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, port=5055)

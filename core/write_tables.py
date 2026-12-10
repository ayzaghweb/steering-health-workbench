"""Write every revised table as a standalone LaTeX file for the manuscript."""
import json, os, sys
from .latex import all_tables, _e


import re

# typeset the plain-text labels of captions and header rows (the web tables keep them)
_SUB = [
    (r"eps\_axial", r"$\varepsilon_{ax}$"), (r"eps\_max", r"$\varepsilon_{\max}$"),
    (r"F\_max", r"$F_{\max}$"), (r"T\_max", r"$T_{\max}$"), (r"p\_max", r"$p_{\max}$"), (r"p\_L", r"$p_L$"),
    (r"ER\_oc", r"$E_{R,oc}$"), (r"ER\_ss", r"$E_{R,ss}$"),
    (r"gamma\textasciicircum{}2", r"$\gamma^2$"), (r"q/sqrt(12)", r"$q/\sqrt{12}$"),
    (r"nV/sqrt(Hz)", r"nV/$\sqrt{\mathrm{Hz}}$"), (r"sigma sqrt 12", r"$\sigma\sqrt{12}$"), (r"6.6 sigma", r"$6.6\sigma$"),
    (r"log2(", r"$\log_2$("), (r"uV/ue", r"$\mu$V/\ue"), (r"Vout/(Vex G ", r"$V_{out}/(V_{ex}G$ "),
    (r"Qp/(Ap rp)", r"$Q_p/(A_pr_p)$"), (r"kh/me, me = 625 kg", r"$k_h/m_e$, $m_e=625$\,kg"),
    (r"fn paper", r"$f_n$ paper"), (r"fn coupled", r"$f_n$ coupled"), (r"& zeta &", r"& $\zeta$ &"),
    (r"dAR \%", r"$\Delta A_R$ \%"), (r"dH \%", r"$\Delta H$ \%"), (r"dphi (deg)", r"$\Delta\phi$ (deg)"),
    (r"& sigma \%", r"& $\sigma$ \%"), (r"sigma = pump", r"$\sigma$ = pump"), (r"|H| (N/rad)", r"$|H|$ (N/rad)"),
    (r"\%\%", r"\%"),
    (r"modes at rest, fn in Hz (zeta)", r"modes at rest, $f_n$ in Hz ($\zeta$)"),
    (r"fn coupled, sliding", r"$f_n$ coupled, sliding"), (r"& fn (Hz)", r"& $f_n$ (Hz)"), (r"& zeta \\", r"& $\zeta$ \\"),
    (r"v* (mm/s)", r"$v^*$ (mm/s)"), (r"rack speed v*", r"rack speed $v^*$"),
    (r"Qp/(pm-pt)", r"$Q_p/(p_m-p_t)$"), (r"x 10\textasciicircum{}-10", r"$\times10^{-10}$"), (r"m3/(s Pa)", r"m$^3$/(s\,Pa)"),
    (r"& Ka &", r"& $K_a$ &"), (r"Ka = ", r"$K_a$ = "),
    (r"fn fitted", r"$f_n$ fitted"), (r"zeta fitted", r"$\zeta$ fitted"),
    (r"fn linearised", r"$f_n$ linearised"), (r"zeta linearised", r"$\zeta$ linearised"),
    (r"Table 9", r"Table~\ref{tab:obs}"), (r"Table 13", r"Table~\ref{tab:det}"), (r"(bar abs)", r"(bar, absolute)"),
    (r"Table 7", r"Table~\ref{tab:eigen}"), (r"decay (zeta)", r"decay ($\zeta$)"),
    (r"& AR &", r"& $A_R$ &"), (r"& H (J)", r"& $H$ (J)"), (r"phi (deg)", r"$\phi$ (deg)"), (r"& S &", r"& $S$ &"),
    (r"B (Hz) &", r"$B$ (Hz) &"), (r"Eq. (9)", r"Eq.~\eqref{eq:noise}"),
    (r"peak/sqrt(2)", r"$\hat{x}/\sqrt{2}$"),
    (r"+/-", r"$\pm$"),
]


# footnotes are plain text in the code; these few carry symbols worth typesetting
_NOTE_SUB = [
    ("S = 2|FL-FR|/(FL+FR)", r"$S=2|F_L-F_R|/(F_L+F_R)$"),
    ("mu-3sigma", r"$\mu-3\sigma$"),
    ("count for S is", r"count for $S$ is"),
    (r"ER\_ss", r"$E_{R,ss}$"),
    ("M*P", "$MP$"),
    (r"Fc/v\_eps", r"$F_c/v_\varepsilon$"), (r"sech\textasciicircum{}2(v*/v\_eps)", r"$\mathrm{sech}^2(v^*/v_\varepsilon)$"),
    ("Qp/(pm-pt)", "$Q_p/(p_m-p_t)$"), (r"x 10\textasciicircum{}-10", r"$\times10^{-10}$"), ("m3/(s Pa)", r"m$^3$/(s\,Pa)"),
    ("Ka in units", "$K_a$ in units"), ("Eq. (D.1)", r"Eq.~\eqref{eq:d1}"),
    ("equal to Table 7", r"equal to Table~\ref{tab:eigen}"),
    ("zeta ", r"$\zeta$ "),
    ("Table F.6", r"Table~\ref{tab:eigspeed}"), ("(Table 7)", r"(Table~\ref{tab:eigen})"),
]


def _typeset_note(note):
    for a, b in _NOTE_SUB:
        note = note.replace(a, b)
    return note


def _typeset(line):
    for a, b in _SUB:
        line = line.replace(a, b)
    line = re.sub(r"\bGa\b", r"$G_a$", line)
    line = re.sub(r"(?<![\\A-Za-z])ue\b", r"\\ue{}", line)
    return line


def typeset(tex):
    out = []
    for ln in tex.split("\n"):
        if ln.startswith("\\caption") or (ln.endswith("\\\\") and "&" in ln and not out[-1:] == [] and out[-1].startswith("\\toprule")):
            ln = _typeset(ln)
        out.append(ln)
    return "\n".join(out)


def main(res="results/results.json", out="paper/tables"):
    os.makedirs(out, exist_ok=True)
    for k, t in all_tables(json.load(open(res))).items():
        tex = typeset(t["tex"]).replace(r"\begin{table}[t]", r"\begin{table}[htbp]")
        tex = tex.replace(r"\begin{tabular}", "\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}")
        tex = tex.replace(r"\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
        if t.get("note"):
            tex = tex.replace(r"\end{table}", "\\par\\smallskip{\\footnotesize " + _typeset_note(_e(t["note"])) + "}\n\\end{table}")
        open(os.path.join(out, k + ".tex"), "w").write(tex)


if __name__ == "__main__":
    main(*sys.argv[1:])

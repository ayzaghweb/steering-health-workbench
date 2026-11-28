"""Fig. 1: the measurement-to-decision chain with the key result of each stage."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984"
FILL_M, FILL_D = "#e8f0fb", "#fdeee6"          # measurement / decision stages
ACC_M, ACC_D = "#2a78d6", "#eb6834"

ROW1 = [  # title, detail, result, section
    ("Tie-rod strain", "axial load + bending\n0.7 to 92 µε", "", "Sec. 3"),
    ("Full bridge", "4 gauges, opposed\nk = 0.65, 6.5 µV/µε", "rejects bending", "Sec. 4.1"),
    ("Amplifier", "8 nV/√Hz, ENBW 100 Hz", "floor 0.015 µε\n94 % of noise power", "Sec. 4.2"),
    ("Anti-alias + ADC", "Butterworth n = 4, 200 Hz\nfs = 2 kHz, Ga = 5000", "≥ 14 effective bits", "Sec. 4.3"),
]
ROW2 = [
    ("Filtering", "zero-phase offline\ncausal online, 6.3 ms delay", "decimate to 200 Hz", "Sec. 5.1"),
    ("Spectral estimation", "log sweep 0.2–5 Hz, 60 s\nWelch, Hann, 20 s segments", "83 excited bins", "Sec. 5.2"),
    ("H₁ and coherence", "angle → tie-rod force", "linearity indicator", "Sec. 5.3"),
    ("Indices", "$A_R$, $H$, $\\phi$, $S$, $E_R$, $\\sigma$\n(+ column torque, pressure)", "", "Sec. 6.1"),
    ("Detection, ID", "Neyman–Pearson\nMahalanobis", "95.1 % held-out", "Sec. 6.3"),
]


def box(ax, x, y, w, h, title, detail, result, sec, fill, acc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc=fill, ec=acc, lw=1.0))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.50, detail, ha="center", va="center", fontsize=6.3, color=MUTED, linespacing=1.25)
    if result:
        ax.text(x + w / 2, y + 0.03, result, ha="center", va="bottom", fontsize=6.4, color=acc,
                fontweight="bold", linespacing=1.15)
    ax.text(x + w - 0.006, y + h + 0.012, sec, ha="right", va="bottom", fontsize=5.6, color=LINE)


def arrow(ax, p, q, color=LINE, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1.0, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def main(out="paper/figs/fig00_chain"):
    fig = plt.figure(figsize=(7.2, 3.35))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    h, gap = 0.30, 0.025
    y1, y2 = 0.62, 0.13
    w1 = (0.96 - gap * (len(ROW1) - 1)) / len(ROW1)
    w2 = (0.96 - gap * (len(ROW2) - 1)) / len(ROW2)
    ax.text(0.02, 0.965, "Measurement chain", fontsize=7.5, color=ACC_M, fontweight="bold", va="top")
    ax.text(0.02, 0.575, "Signal processing and decision", fontsize=7.5, color=ACC_D, fontweight="bold", va="top")
    xs1 = [0.02 + i * (w1 + gap) for i in range(len(ROW1))]
    xs2 = [0.02 + i * (w2 + gap) for i in range(len(ROW2))]
    for x, r in zip(xs1, ROW1):
        box(ax, x, y1, w1, h, *r, FILL_M, ACC_M)
    for x, r in zip(xs2, ROW2):
        box(ax, x, y2, w2, h, *r, FILL_D, ACC_D)
    for i in range(len(ROW1) - 1):
        arrow(ax, (xs1[i] + w1, y1 + h / 2), (xs1[i + 1], y1 + h / 2))
    for i in range(len(ROW2) - 1):
        arrow(ax, (xs2[i] + w2, y2 + h / 2), (xs2[i + 1], y2 + h / 2))
    # wrap from ADC (end of row 1) to filtering (start of row 2)
    xa = xs1[-1] + w1 / 2
    ax.plot([xa, xa], [y1, 0.47], color=LINE, lw=1.0)
    ax.plot([xa, xs2[0] + w2 / 2], [0.47, 0.47], color=LINE, lw=1.0)
    arrow(ax, (xs2[0] + w2 / 2, 0.47), (xs2[0] + w2 / 2, y2 + h + 0.003))
    ax.text(0.5, 0.035, "Bound found along the chain: tie-rod strain observes the road and the outboard mechanism, "
            "not the assist or the rack (Sec. 7.5)", ha="center", va="center", fontsize=6.6, color=MUTED, style="italic")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=180)


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Column-width vector figures for the IEEE version of the report.

Reads the project's result files and writes PDF figures sized for an IEEE
two-column page (column width 3.5 in), with Times-like text that matches the body.

Run from the repository root:  python report_ieee/make_figures.py
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
ap.add_argument("--assets", default=os.path.join(HERE, "..", "assets"))
ap.add_argument("--out", default=os.path.join(HERE, "figures"))
args = ap.parse_args()
RES, ASSETS, OUT = args.results, args.assets, args.out
os.makedirs(OUT, exist_ok=True)

# a TrueType Times-like font: Liberation Serif on Linux, Times New Roman on Windows
_available = {f.name for f in font_manager.fontManager.ttflist}
SERIF = [f for f in ("Liberation Serif", "Times New Roman", "DejaVu Serif") if f in _available] or ["serif"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "custom", "mathtext.rm": SERIF[0],
    "mathtext.it": SERIF[0] + ":italic", "mathtext.bf": SERIF[0] + ":bold",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "savefig.pad_inches": 0.02,
})
TEXT, TEXT2, GRID, MUTED = "#191919", "#666666", "#e3e3e3", "#9a9a9a"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
W = 3.45  # inches


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- odds move by absence gap
m = pd.read_csv(os.path.join(RES, "news_odds_move.csv"))
m = m[m["variant"] == "ais_llm"].reset_index(drop=True)
labels = {"Home side missing 1.5+ more": "Home misses\n1.5+ more",
          "Home side 0.5-1.5 more": "Home misses\n0.5\u20131.5 more",
          "About equal": "About\nequal",
          "Away side 0.5-1.5 more": "Away misses\n0.5\u20131.5 more",
          "Away side missing 1.5+ more": "Away misses\n1.5+ more"}
fig, ax = plt.subplots(figsize=(W, 2.05))
style(ax)
x = np.arange(len(m))
ax.axhline(0, color=TEXT2, linewidth=0.6)
ax.vlines(x, m["ci_low"], m["ci_high"], color=BLUE, linewidth=1.4)
ax.plot(x, m["home_win_prob_move_pp"], "o", color=BLUE, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8)
for xi, v in zip(x, m["home_win_prob_move_pp"]):
    ax.annotate(f"{v:+.1f}".replace("-", "\u2212"), (xi, v), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=7, color=TEXT)
ax.set_xticks(x, [f"{labels[g]}\n$n$ = {n}" for g, n in zip(m["gap"], m["n"])], fontsize=6.5)
ax.tick_params(axis="x", length=0, pad=3)
ax.set_ylabel("Change in home-win\nprobability (points)", color=TEXT)
ax.set_xlim(-0.5, len(m) - 0.4)
ax.set_yticks([-2, -1, 0, 1], ["\u22122", "\u22121", "0", "+1"])
ax.set_ylim(-2.3, 1.1)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_odds_move.pdf"))
plt.close(fig)

# ---------------------------------------------------------------- SHAP waterfall for one match
ex = pd.read_csv(os.path.join(RES, "shap_example.csv"))
names = {"Baseline (average match)": "Baseline (average match)", "Elo ratings": "Elo ratings",
         "Dixon-Coles model": "Dixon\u2013Coles model", "Home team form": "Tottenham form",
         "Away team form": "Arsenal form", "Team news (absences)": "Team news (absences)", "Forecast": "Forecast"}
steps = ex["step"].tolist()
vals = ex["logodds"].to_numpy()
lab, start, width, col = [], [], [], []
run = 0.0
for s, v in zip(steps, vals):
    if s.startswith("Baseline"):
        lab.append(names[s]); start.append(0); width.append(v); col.append(MUTED); run = v
    elif s == "Forecast":
        lab.append(names[s]); start.append(0); width.append(v); col.append("#4a4a4a")
    else:
        lab.append(names[s]); start.append(run); width.append(v); col.append(BLUE if v > 0 else RED); run += v
assert abs(run - vals[-1]) < 1e-3, (run, vals[-1])
fig, ax = plt.subplots(figsize=(W, 1.95))
style(ax, grid_axis="x")
y = np.arange(len(lab))[::-1]
ax.barh(y, width, left=start, color=col, height=0.62, edgecolor="white", linewidth=0.8)
for yi, s0, w in zip(y, start, width):
    end = s0 + w
    xpos = min(s0, end) if w < 0 else max(s0, end)
    ax.annotate(f"{w:+.2f}".replace("-", "\u2212"), (xpos, yi), xytext=(-3 if w < 0 else 3, 0),
                textcoords="offset points", va="center", ha="right" if w < 0 else "left", fontsize=6.8, color=TEXT)
ax.axvline(0, color=TEXT2, linewidth=0.6)
ax.set_yticks(y, lab)
for t in ax.get_yticklabels():
    if t.get_text().startswith("Team news"):
        t.set_fontweight("bold")
ax.tick_params(axis="y", length=0)
ax.set_xlim(-1.75, 0.75)
ax.set_xlabel("Home-vs-away log-odds (left: towards an Arsenal win)", color=TEXT)
xt = ax.get_xticks()
ax.set_xticks(xt, [f"{t:+.1f}".replace("-", "\u2212") if abs(t) > 1e-9 else "0" for t in xt])
ax.set_xlim(-1.75, 0.75)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_shap_example.pdf"))
plt.close(fig)

print("done")

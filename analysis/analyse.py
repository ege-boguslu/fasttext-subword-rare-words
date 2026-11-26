"""From raw evaluation results to the numbers, figures and tables in the thesis.

Usage (from the repository root):
  python analysis/analyse.py results/results_bal.csv

Writes:
  results/summary_bal.csv        mean and std over seeds per configuration and metric
  figures/fig_rw_freq.pdf        Fig. 1: RW Spearman by frequency of the rarer word
  figures/fig_ngram_len.pdf      Fig. 2: effect of the character n-gram length
  figures/tab_main.tex, tab_full.tex, tab_nbr.tex   LaTeX table rows (Tables I-III)
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/results_bal.csv"
os.makedirs("figures", exist_ok=True)

# ---------- 1. mean / std over seeds ----------
df = pd.read_csv(RAW)
df["config"] = df.model.str.replace(r"_s\d+$", "", regex=True)  # sg_3_6_s1 -> sg_3_6
g = (df.groupby(["config", "task", "subset"])
       .agg(mean=("value", "mean"), std=("value", "std"), n=("n", "first"))
       .reset_index())
g.to_csv("results/summary_bal.csv", index=False)
print(f"{df.model.nunique()} models, {g.config.nunique()} configurations -> results/summary_bal.csv")


def val(c, t, s, k="mean"):
    return float(g[(g.config == c) & (g.task == t) & (g.subset == s)][k].iloc[0])


# ---------- 2. figures ----------
plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888", "axes.linewidth": 0.6, "xtick.color": "#444", "ytick.color": "#444",
    "axes.labelcolor": "#222", "legend.frameon": False, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "pdf.fonttype": 42})
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # colour-blind checked
MARKERS = ["o", "s", "^", "D", "v", "P"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1.5)), (0, (3, 1, 1, 1))]

# Fig. 1
bins = ["OOV", "freq 5-49", "freq 50-499", "freq 500-4999"]
series = [("sg_word", "Word only"), ("sg_2_2", "Char 2–2"), ("sg_3_6", "Char 3–6"),
          ("sg_4_8", "Char 4–8"), ("bpe8000", "BPE 8k"), ("morf", "Morfessor")]
fig, ax = plt.subplots(figsize=(3.45, 2.25))
x = np.arange(len(bins))
for i, (cfg, name) in enumerate(series):
    m = np.array([val(cfg, "RW", b) for b in bins])
    s = np.array([val(cfg, "RW", b, "std") for b in bins])
    ok = ~np.isnan(m)  # word-only model has no OOV vectors
    ax.errorbar(x[ok] + (i - 2.5) * 0.035, m[ok], yerr=s[ok], color=COLORS[i], marker=MARKERS[i], ms=4,
                lw=1.4, ls=STYLES[i], capsize=1.5, elinewidth=0.7, label=name, mec="white", mew=0.5)
ax.set_xticks(x, ["OOV\n(<5)", "5–49", "50–499", "500–4,999"])
ax.set_xlabel("Corpus frequency of the rarer word in a pair")
ax.set_ylabel("Spearman correlation")
ax.set_ylim(0.15, 0.6)
ax.grid(axis="y")
ax.legend(ncol=3, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1.22), handlelength=2.4, columnspacing=1)
fig.tight_layout()
fig.savefig("figures/fig_rw_freq.pdf", bbox_inches="tight")

# Fig. 2
cfgs = ["sg_2_2", "sg_3_3", "sg_4_4", "sg_5_5", "sg_6_6", "sg_word"]
measures = [("analogy", "semantic", "Semantic analogies"), ("analogy", "syntactic", "Syntactic analogies"),
            ("RW", "in-vocab", "RW (in-vocabulary)"), ("Card-660", "in-vocab", "Card-660 (in-vocabulary)")]
fig, ax = plt.subplots(figsize=(3.45, 2.2))
x = np.arange(len(cfgs))
for i, (t, s, name) in enumerate(measures):
    m = np.array([val(c, t, s) for c in cfgs])
    sd = np.array([val(c, t, s, "std") for c in cfgs])
    ax.errorbar(x[:5], m[:5], yerr=sd[:5], color=COLORS[i], marker=MARKERS[i], ms=4, lw=1.4, ls=STYLES[i],
                capsize=1.5, elinewidth=0.7, mec="white", mew=0.5, label=name)
    ax.errorbar([x[5]], [m[5]], yerr=[sd[5]], color=COLORS[i], marker=MARKERS[i], ms=4.5, ls="none",
                capsize=1.5, mec="white", mew=0.5)
ax.axvline(4.5, color="#bbb", lw=0.6, ls=":")
ax.set_xticks(x, ["2", "3", "4", "5", "6", "word\nonly"])
ax.set_xlabel("Character n-gram length n (minn = maxn = n)")
ax.set_ylabel("Accuracy / Spearman correlation")
ax.set_ylim(0.05, 0.75)
ax.grid(axis="y")
ax.legend(ncol=2, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1.2), handlelength=2.4)
fig.tight_layout()
fig.savefig("figures/fig_ngram_len.pdf", bbox_inches="tight")
print("figures -> figures/fig_rw_freq.pdf, figures/fig_ngram_len.pdf")

# ---------- 3. LaTeX tables ----------
NAMES = {"sg_word": "Word only (no subwords)", "sg_1_3": "Char 1--3", "sg_2_2": "Char 2--2", "sg_2_4": "Char 2--4",
         "sg_2_7": "Char 2--7", "sg_3_3": "Char 3--3", "sg_3_6": "Char 3--6 (default)", "sg_4_4": "Char 4--4",
         "sg_4_8": "Char 4--8", "sg_5_5": "Char 5--5", "sg_6_6": "Char 6--6", "bpe1000": "BPE 1k",
         "bpe8000": "BPE 8k", "bpe32000": "BPE 32k", "morf": "Morfessor", "bpe8000_nomark": "BPE 8k, no markers",
         "morf_nomark": "Morfessor, no markers", "bpe8000_add36": "BPE 8k + char 3--6",
         "morf_add36": "Morfessor + char 3--6"}
COLS = [("RW", "all", False), ("RW", "OOV", False), ("RW", "freq 5-49", False), ("Card-660", "all", False),
        ("Card-660", "in-vocab", False), ("analogy", "semantic", True), ("analogy", "syntactic", True)]


def cell(c, t, s, pct, bold):
    m, sd = val(c, t, s), val(c, t, s, "std")
    if np.isnan(m):
        return "--"
    txt = (f"{100 * m:.1f}\\,{{\\scriptsize$\\pm${100 * sd:.1f}}}" if pct else
           f"{m:.3f}\\,{{\\scriptsize$\\pm${sd:.3f}}}".replace("0.", ".", 1).replace("$\\pm$0.", "$\\pm$."))
    return f"\\textbf{{{txt}}}" if bold else txt


def table(rows, rules_before, path):
    best = {}
    for t, s, pct in COLS:  # bold every value tied with the best after rounding
        r = {c: (round(100 * val(c, t, s), 1) if pct else round(val(c, t, s), 3))
             for c in rows if not np.isnan(val(c, t, s))}
        best[(t, s)] = {c for c, v in r.items() if v == max(r.values())}
    lines = []
    for c in rows:
        if c in rules_before:
            lines.append("\\midrule")
        lines.append(NAMES[c] + " & " + " & ".join(cell(c, t, s, p, c in best[(t, s)]) for t, s, p in COLS) + " \\\\")
    open(path, "w").write("\n".join(lines) + "\n")


main = ["sg_word", "sg_2_2", "sg_3_6", "sg_4_4", "sg_4_8", "sg_6_6", "bpe1000", "bpe8000", "bpe32000", "morf",
        "morf_nomark", "bpe8000_add36", "morf_add36"]
full = ["sg_word", "sg_1_3", "sg_2_2", "sg_2_4", "sg_2_7", "sg_3_3", "sg_3_6", "sg_4_4", "sg_4_8", "sg_5_5",
        "sg_6_6", "bpe1000", "bpe8000", "bpe32000", "morf", "bpe8000_nomark", "morf_nomark", "bpe8000_add36",
        "morf_add36"]
table(main, {"sg_2_2", "bpe1000", "bpe8000_add36"}, "figures/tab_main.tex")
table(full, {"sg_1_3", "bpe1000", "bpe8000_add36"}, "figures/tab_full.tex")
with open("figures/tab_nbr.tex", "w") as f:
    for c in full:
        f.write(f"{NAMES[c]} & {val(c, 'neighbours', 'median neighbour freq'):.0f}\\,{{\\scriptsize$\\pm$"
                f"{val(c, 'neighbours', 'median neighbour freq', 'std'):.0f}}} & "
                f"{100 * val(c, 'neighbours', 'share neighbours freq<100'):.1f} \\\\\n")
print("tables -> figures/tab_main.tex, tab_full.tex, tab_nbr.tex")

# Figures for the Tri-ViBED-Net manuscript.
# Every number below is copied from research_v2 (SUMMARY.md, fusion_*.json); the run folder is noted per value.
# Re-generate after new runs by editing the dictionaries only.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2a78d6"      # proposed model
GREY = "#9a9994"      # other configurations
INK = "#0b0b0b"
INK2 = "#52514e"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})

# (label, accuracy mean, std, is_proposed)
# Upper rows: 3 partitions x 5 folds (runs 20261125_224056_p0_fusion, 20261125_224439_p0_gated).
# Rows marked with a dagger: first partition only (runs 20261020_210806_yawdd_subject_deep, 20261022_200414_uta_calib_deep).
YAWDD = [
    ("Tri-ViBED-Net (anchored)", 0.9077, 0.0207, True),
    ("Physiological expert (HGB)", 0.9091, 0.0205, False),
    ("Early fusion (HGB)", 0.9089, 0.0228, False),
    ("Gated, feature level", 0.8928, 0.0229, False),
    ("Gated, logit level", 0.8780, 0.0202, False),
    ("Appearance expert (LR)", 0.3941, 0.0249, False),
    ("Physiological LSTM + stats\u2020", 0.8999, 0.0105, False),
    ("Three-stream concat.\u2020", 0.6246, 0.0590, False),
    ("Appearance LSTM\u2020", 0.3641, 0.0402, False),
]
UTA = [
    ("Tri-ViBED-Net (anchored)", 0.5533, 0.0665, True),
    ("Physiological expert (HGB)", 0.5682, 0.0716, False),
    ("Early fusion (HGB)", 0.5629, 0.0622, False),
    ("Gated, feature level", 0.4531, 0.0555, False),
    ("Gated, logit level", 0.4409, 0.0525, False),
    ("Appearance expert (LR)", 0.4661, 0.0497, False),
    ("Physiological LSTM + stats\u2020", 0.5519, 0.0788, False),
    ("Three-stream concat.\u2020", 0.4331, 0.0712, False),
    ("Appearance LSTM\u2020", 0.3950, 0.0342, False),
]
MAJ = {"YawDD": 0.4943, "UTA-RLDD": 0.344}


def panel(ax, rows, title, majority, show_labels):
    n = len(rows)
    for i, (lab, m, s, prop) in enumerate(rows):
        y = n - 1 - i
        if m is None:
            ax.text(0.02, y, "pending", va="center", fontsize=7, color=INK2, style="italic")
            continue
        ax.barh(y, m, height=0.6, color=BLUE if prop else GREY, xerr=s,
                error_kw=dict(ecolor=INK2, lw=0.8, capsize=2), zorder=2)
        ax.text(m + s + 0.015, y, f"{m:.3f}", va="center", fontsize=7, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=3)
    ax.axvline(majority, color=INK2, lw=0.9, ls="--", zorder=1)
    ax.text(majority, -1.0, " majority class", fontsize=6.5, color=INK2, va="center")
    ax.set_ylim(-1.35, n - 0.45)
    if show_labels:
        ax.set_yticks(range(n))
        ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Accuracy on unseen subjects")
    ax.set_title(title, fontsize=8.5, loc="left", color=INK, fontweight="bold")
    ax.grid(axis="x", color="#e4e3df", lw=0.6, zorder=0)
    ax.tick_params(axis="y", length=0)


fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.1), sharey=True)
panel(axes[0], YAWDD, "YawDD (yawning)", MAJ["YawDD"], True)
panel(axes[1], UTA, "UTA-RLDD (drowsiness, calibrated)", MAJ["UTA-RLDD"], False)
fig.tight_layout()
fig.savefig("Fig2.pdf")
fig.savefig("Fig2.eps")
print("ok")


# ---------------------------------------------------------------------------
# Fig. 5: robustness to simulated degradations (macro-F1).
# Source: research_v2/runs/20261123_115118_robust_report (log.txt, H2 tables).
# Level 0 = clean. YawDD: mean over 5 folds x 3 seeds on 1,471 paired windows; DAiSEE: 972 test clips.
LEVELS = [0, 1, 2, 3]
KINDS = [("noise", "Dark + noise"), ("compress", "Compression"), ("blur", "Motion blur"), ("drop", "Frame dropping")]
YAW_R = {
    "Physiological expert (HGB)": {"clean": .910, "noise": [.895, .813, .304], "compress": [.902, .812, .498], "blur": [.902, .878, .761], "drop": [.909, .911, .898]},
    "Physiological LSTM + stats": {"clean": .898, "noise": [.887, .818, .316], "compress": [.884, .797, .466], "blur": [.896, .871, .751], "drop": [.898, .891, .889]},
    "Gated, 4 paths": {"clean": .889, "noise": [.891, .818, .326], "compress": [.880, .787, .473], "blur": [.890, .859, .747], "drop": [.895, .884, .883]},
    "Appearance LSTM": {"clean": .305, "noise": [.246, .236, .219], "compress": [.302, .304, .292], "blur": [.302, .319, .312], "drop": [.304, .305, .304]},
}
DAI_R = {
    "Logistic regression, stats-80": {"clean": .224, "noise": [.174, .203, .225], "compress": [.243, .259, .244], "blur": [.264, .235, .271], "drop": [.222, .229, .229]},
    "DaiseeNet (fine-tuned face)": {"clean": .276, "noise": [.256, .211, .160], "compress": [.296, .301, .230], "blur": [.285, .311, .302], "drop": [.285, .282, .283]},
}
SERIES_STYLE = {  # fixed categorical order, validated with dataviz/scripts/validate_palette.js (light)
    "Physiological expert (HGB)": ("#2a78d6", "o"),
    "Physiological LSTM + stats": ("#eb6834", "s"),
    "Gated, 4 paths": ("#1baf7a", "^"),
    "Appearance LSTM": ("#6250d6", "D"),
    "Logistic regression, stats-80": ("#2a78d6", "o"),
    "DaiseeNet (fine-tuned face)": ("#eb6834", "s"),
}

fig, axes = plt.subplots(2, 4, figsize=(6.85, 3.9), sharex=True)
for r, (data, ylim, rowname) in enumerate([(YAW_R, (0.15, 0.97), "YawDD"), (DAI_R, (0.12, 0.40), "DAiSEE")]):
    for c, (k, title) in enumerate(KINDS):
        ax = axes[r, c]
        for name, d in data.items():
            col, mk = SERIES_STYLE[name]
            ax.plot(LEVELS, [d["clean"]] + d[k], color=col, marker=mk, ms=4, lw=1.6, label=name, zorder=3)
        ax.set_ylim(*ylim)
        ax.set_xticks(LEVELS)
        ax.set_xticklabels(["clean", "1", "2", "3"])
        ax.grid(axis="y", color="#e4e3df", lw=0.6, zorder=0)
        if r == 0:
            ax.set_title(title, fontsize=8, color=INK)
        if c == 0:
            ax.set_ylabel(f"{rowname}\nmacro-F1")
        if r == 1:
            ax.set_xlabel("Degradation level")
    h, l = axes[r, 0].get_legend_handles_labels()
    axes[r, 3].legend(h, l, fontsize=6, frameon=False, loc="center" if r == 0 else "upper center")
fig.tight_layout()
fig.savefig("Fig5.pdf")
fig.savefig("Fig5.eps")
print("fig5 ok")


# ---------------------------------------------------------------------------
# Fig. 6 - critical-difference diagram (Friedman + Nemenyi), clip-level macro-F1, 15 blocks.
# Average ranks and CD from run 20261125_231949_p0_stats/stats.json.
CD = 1.9469
RANKS = {
    "YawDD": {"Tri-ViBED-Net": 2.3333, "Physiological expert": 1.9333, "Early fusion": 2.1333,
              "Appearance expert": 6.0, "Gated, feature level": 3.8, "Gated, logit level": 4.8},
    "UTA-RLDD": {"Tri-ViBED-Net": 2.3333, "Physiological expert": 2.1333, "Early fusion": 2.1333,
                 "Appearance expert": 4.7333, "Gated, feature level": 4.8667, "Gated, logit level": 4.8},
}


def cliques(items):
    """Maximal groups of consecutive models whose rank range is below CD."""
    out = []
    for i in range(len(items)):
        j = i
        while j + 1 < len(items) and items[j + 1][1] - items[i][1] < CD:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in out):
            out.append((i, j))
    return out


def cd_panel(ax, ranks, title):
    items = sorted(ranks.items(), key=lambda kv: kv[1])
    k = len(items)
    ax.set_xlim(-1.6, k + 2.6)
    ax.set_ylim(1.5, 3.75)
    ax.axis("off")
    ax.hlines(3.0, 1, k, color=INK2, lw=0.9)
    for t in range(1, k + 1):
        ax.vlines(t, 3.0, 3.1, color=INK2, lw=0.9)
        ax.text(t, 3.18, str(t), ha="center", va="bottom", fontsize=7, color=INK2)
    # CD bar
    ax.hlines(3.47, 1, 1 + CD, color=INK, lw=1.2)
    ax.vlines([1, 1 + CD], 3.43, 3.51, color=INK, lw=1.2)
    ax.text(1 + CD / 2, 3.53, f"CD = {CD:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    half = (k + 1) // 2
    for idx, (name, r) in enumerate(items):
        left = idx < half
        yy = 2.55 - 0.42 * (idx if left else k - 1 - idx)
        col = BLUE if name == "Tri-ViBED-Net" else INK
        ax.vlines(r, yy, 3.0, color=col, lw=0.8)
        xe = 0.7 if left else k + 0.3
        ax.hlines(yy, min(r, xe), max(r, xe), color=col, lw=0.8)
        ax.text(xe + (-0.04 if left else 0.04), yy, f"{name} ({r:.2f})", ha="right" if left else "left",
                va="center", fontsize=6.8, color=col, fontweight="bold" if col == BLUE else "normal")
    for n, (a, b) in enumerate(cliques(items)):
        y = 2.85 - 0.11 * n
        ax.hlines(y, items[a][1] - 0.05, items[b][1] + 0.05, color=INK, lw=2.4)
    ax.set_title(title, fontsize=8.5, loc="left", color=INK, fontweight="bold")


fig, axes = plt.subplots(2, 1, figsize=(6.85, 3.5))
cd_panel(axes[0], RANKS["YawDD"], "YawDD")
cd_panel(axes[1], RANKS["UTA-RLDD"], "UTA-RLDD (calibrated)")
fig.subplots_adjust(left=0.01, right=0.99, hspace=0.25, top=0.93, bottom=0.01)
fig.savefig("Fig6.pdf")
fig.savefig("Fig6.eps")
print("fig6 ok")

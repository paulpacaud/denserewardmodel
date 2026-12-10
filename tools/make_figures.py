"""Draw the survey figures that depend on which models the post covers.

Run from the repo root:
    uv run --with matplotlib python tools/make_figures.py

All numbers come from the RoboProgress paper (arXiv:2612.10013, Table 2).
The post covers exactly ten reward models; every chart is restricted to them.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "img"
FONT_DIR = Path("/home/ppacaud/PersonalProjects/projectwebpages/roboprogress/resources/fonts")

BLUE = "#2b6cd4"
RED = "#d64b3c"
GREY = "#9aa3ad"
DARK = "#1f2933"
MUTED = "#6b7682"
AMBER = "#e0a43a"
SLATE = "#4a5562"
DPI = 200

for f in FONT_DIR.glob("FreeSans*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "FreeSans",
    "font.size": 13,
    "axes.edgecolor": "#c9d0d6",
    "axes.labelcolor": DARK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": DARK,
})

# name, training videos (0 = zero-shot), VOC on RBM-EVAL-OOD, VOC* / tau_a on RoboProgBench-OOD
TABLE = [
    ("TOPReward", 0, 0.58, 0.13, 0.34),
    ("GVL", 0, 0.82, 0.43, 0.42),
    ("RoboReward-8B", 45e3, 0.90, 0.29, 0.47),
    ("Robo-Dopamine 2.0-8B", 100e3, 0.79, 0.42, 0.66),
    ("Robometer-4B", 1e6, 0.95, 0.31, 0.67),
    ("RynnValue-8B", 1.6e6, 0.82, 0.33, 0.54),
    ("RoboProgress-4B", 80e3, 0.96, 0.58, 0.81),
]


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)
    print("wrote", name)


def fig_timeline():
    # (decimal year of first preprint, name, family)
    items = [
        (2023.45, "LIV", "e"), (2023.8, "RoboCLIP", "e"),
        (2024.78, "GVL", "z"), (2025.4, "ReWiND", "t"),
        (2026.02, "RoboReward", "t"), (2026.12, "TOPReward", "z"), (2026.2, "Robometer", "t"),
        (2026.6, "RynnValue", "t"), (2026.64, "Robo-Dopamine 2.0", "t"),
        (2026.93, "RoboProgress", "o"),
    ]
    color = {"e": "#b8c0c8", "z": AMBER, "t": SLATE, "o": BLUE}
    side = [1, 1, 1, -1, -1, 1, -1, 1, -1, 1]
    level = [1.0, 1.9, 1.0, 1.0, 1.0, 1.0, 2.0, 1.9, 3.0, 1.0]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.axhline(0, color="#c9d0d6", lw=2, zorder=0)
    for (t, name, k), s, lv in zip(items, side, level):
        y = s * lv
        ax.plot([t, t], [0, y * 0.82], color="#d5dbe0", lw=1, zorder=1)
        ax.scatter([t], [0], s=130 if k == "o" else 70, color=color[k], zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.text(t, y, name, ha="center", va="center", fontsize=14 if k == "o" else 12.5,
                fontweight="bold" if k == "o" else "normal", color=MUTED if k == "e" else color[k])
    for yr in (2023, 2024, 2025, 2026, 2027):
        ax.plot([yr, yr], [-3.3, 3.2], color="#eef1f4", lw=1, zorder=0)
    for yr in (2023, 2024, 2025, 2026):
        ax.text(yr + 0.5, 3.2, str(yr), fontsize=12, color=MUTED, ha="center", va="center")
    ax.set_xlim(2022.95, 2027.2)
    ax.set_ylim(-3.6, 3.5)
    ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=color[k], markersize=9, label=lab)
               for k, lab in [("e", "embedding similarity"), ("z", "zero-shot VLM"),
                              ("t", "trained progress model"), ("o", "RoboProgress")]]
    ax.legend(handles=handles, frameon=False, loc="lower left", fontsize=11.5, bbox_to_anchor=(0, 0.0))
    save(fig, "02_timeline.png")


def fig_voc_trap():
    rows = sorted(TABLE, key=lambda r: r[3])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (name, _, voc, voc_star, _) in enumerate(rows):
        ours = name.startswith("RoboProgress")
        ax.plot([voc_star, voc], [i, i], color="#b9cdf0" if ours else "#dde2e7", lw=6,
                solid_capstyle="round", zorder=1)
        ax.scatter([voc], [i], s=90, color="#8fb0ea" if ours else GREY, zorder=2, edgecolor="white")
        ax.scatter([voc_star], [i], s=110, color=BLUE if ours else RED, zorder=3, edgecolor="white")
        ax.text(voc + 0.018, i, f"{voc:.2f}", va="center", fontsize=11, color=MUTED)
        ax.text(voc_star - 0.018, i, f"{voc_star:.2f}", va="center", ha="right", fontsize=11,
                color=BLUE if ours else RED, fontweight="bold")
        ax.text(-0.02, i, name, ha="right", va="center", fontsize=12.5,
                fontweight="bold" if ours else "normal", color=BLUE if ours else DARK)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("correlation between predicted and true progress")
    ax.scatter([], [], s=90, color=GREY, label="VOC on successful videos (RBM-EVAL-OOD)")
    ax.scatter([], [], s=110, color=RED, label="VOC* with failures, drops count (RoboProgBench-OOD)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=12)
    save(fig, "03_voc_trap.png")


def fig_scale():
    fig, ax = plt.subplots(figsize=(10, 5.0))
    offsets = {"RoboReward-8B": (1.12, 0.0, "left"), "Robo-Dopamine 2.0-8B": (1.12, 0.0, "left"),
               "Robometer-4B": (0.88, 0.0, "right"), "RynnValue-8B": (0.88, 0.0, "right"),
               "RoboProgress-4B": (1.14, 0.0, "left")}
    for name, videos, _, _, tau in TABLE:
        if not videos:
            continue
        ours = name.startswith("RoboProgress")
        ax.scatter(videos, tau, s=260 if ours else 130, color=BLUE if ours else SLATE,
                   edgecolor="white", zorder=3)
        dx, dy, ha = offsets[name]
        ax.text(videos * dx, tau + dy, name, va="center", ha=ha, fontsize=14 if ours else 12.5,
                color=BLUE if ours else DARK, fontweight="bold" if ours else "normal")
    for name, tau in [("GVL (zero-shot)", 0.42), ("TOPReward (zero-shot)", 0.34)]:
        ax.axhline(tau, color=AMBER, lw=1.4, ls=(0, (4, 4)), zorder=1)
        ax.text(4.2e6, tau + 0.012, name, ha="right", va="bottom", fontsize=11.5, color="#b07a1a")
    ax.set_xscale("log")
    ax.set_xlim(2.5e4, 4.5e6)
    ax.set_ylim(0.25, 0.9)
    ax.set_xticks([3e4, 1e5, 3e5, 1e6, 3e6])
    ax.set_xticklabels(["30k", "100k", "300k", "1M", "3M"])
    ax.minorticks_off()
    ax.set_xlabel("training videos (log scale)")
    ax.set_ylabel("Kendall's τ on unseen trajectories\n(RoboProgBench-OOD)")
    ax.grid(axis="y", color="#eef1f4")
    save(fig, "04_scale.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_timeline()
    fig_voc_trap()
    fig_scale()

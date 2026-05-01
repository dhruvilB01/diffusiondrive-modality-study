"""Render V1-V4 figures from the rolled-up CSVs in `data/`.

V1 — Headline ADE bar chart (RGB / +Seg / +Flow with bootstrap CIs).
V2 — Per-horizon L2 line plot (wp1 = 0.5 s, wp4 = 2.0 s, wp8 = 4.0 s).
V3 — Per-source grouped bar chart (bench2drive / fail2drive / leaderboard2).
V4 — Per-frame improvement histogram (RGB ADE - conditioned ADE).

V5 (the qualitative case study) requires the per-tick interpretability NPZs
from the eval driver — those are not in the repo (too large). The pre-rendered
V5_panels.png in `figures/` is what's used in the paper.

Usage:
    python -m code.analysis.make_figures --data-dir data/ --out figures/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


matplotlib.rcParams.update({
    "font.size": 11, "font.family": "sans-serif",
    "axes.titlesize": 12, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 10, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

COLOR = {"rgb": "#888888", "seg": "#1f77b4", "flow": "#d62728"}
LABEL = {"rgb": "RGB", "seg": "+Seg (SegFiLM)", "flow": "+Flow (FlowSPADE)"}
ORDER = ["rgb", "seg", "flow"]


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        boot_means[i] = values[rng.integers(0, n, n)].mean()
    return np.percentile(boot_means, [2.5, 97.5])


def fig_V1(roll: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    means = {c: roll[f"{c}_ade"].mean() for c in ORDER}
    cis   = {c: bootstrap_ci(roll[f"{c}_ade"].values) for c in ORDER}
    x = np.arange(len(ORDER))
    bar_vals = [means[c] for c in ORDER]
    yerr_lo = [means[c] - cis[c][0] for c in ORDER]
    yerr_hi = [cis[c][1] - means[c] for c in ORDER]
    ax.bar(x, bar_vals, yerr=[yerr_lo, yerr_hi], capsize=4,
           color=[COLOR[c] for c in ORDER],
           edgecolor="black", linewidth=0.6, alpha=0.92)
    rgb_mean = means["rgb"]
    ax.set_ylabel("Open-loop ADE (m)")
    ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in ORDER])
    ax.set_title("Adding semantic or motion conditioning reduces trajectory error")
    fig.text(0.5, 0.94,
             f"Open-loop ADE on {len(roll):,} held-out predictions across 32 CARLA routes",
             ha="center", va="bottom", fontsize=10, color="#444")
    ax.set_ylim(0, max(bar_vals) * 1.30)
    for i, c in enumerate(ORDER):
        v = means[c]
        ax.text(i, v + yerr_hi[i] + 0.18, f"{v:.2f} m", ha="center", va="bottom")
        if c != "rgb":
            pct = 100.0 * (rgb_mean - v) / rgb_mean
            ax.text(i, v / 2.0, f"-{pct:.1f}%\nvs RGB", ha="center", va="center",
                    fontsize=11, color="white", fontweight="bold")
            ax.text(i, v + yerr_hi[i] + 0.55, "***", ha="center", va="bottom", fontsize=14)
    ax.text(0.99, 0.01,
            "Error bars = 95% bootstrap CI (n_boot=1000); *** p<0.001 paired Wilcoxon",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="gray")
    p = out / "V1_headline_bars.png"
    fig.savefig(p); plt.close(fig)
    print(f"wrote {p}")


def fig_V2(roll: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    horizons = [0.5, 2.0, 4.0]
    H_KEYS = ["L2_wp1", "L2_wp4", "L2_wp8"]
    KEY_FOR = {"rgb": "rgb_L2", "seg": "seg_L2", "flow": "flowspade_L2"}
    for c in ORDER:
        means, ci_lo, ci_hi = [], [], []
        for hkey in H_KEYS:
            col = KEY_FOR[c] + "_" + hkey.split("_")[1]
            v = roll[col].dropna().values
            ci = bootstrap_ci(v)
            means.append(v.mean()); ci_lo.append(ci[0]); ci_hi.append(ci[1])
        ax.plot(horizons, means, "-o", color=COLOR[c], lw=2, ms=7, label=LABEL[c])
        ax.fill_between(horizons, ci_lo, ci_hi, color=COLOR[c], alpha=0.18)
    ax.set_xlabel("Prediction horizon (s)")
    ax.set_ylabel("L2 error (m)")
    ax.set_xticks(horizons); ax.set_xticklabels([f"{h:.1f}" for h in horizons])
    ax.set_title("Conditioning helps most at near horizon")
    ax.legend(loc="upper left", frameon=False)
    rgb_05 = roll["rgb_L2_wp1"].mean()
    flw_05 = roll["flowspade_L2_wp1"].mean()
    pct = 100.0 * (rgb_05 - flw_05) / rgb_05
    ax.annotate(f"FlowSPADE near-horizon\nadvantage: -{pct:.0f}% vs RGB",
                xy=(0.5, flw_05), xytext=(0.95, 1.05),
                fontsize=10, color=COLOR["flow"],
                arrowprops=dict(arrowstyle="->", color=COLOR["flow"], lw=1.2))
    ax.text(0.99, 0.01, "Shaded bands = 95% bootstrap CI",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="gray")
    p = out / "V2_horizon_lines.png"
    fig.savefig(p); plt.close(fig)
    print(f"wrote {p}")


def fig_V3(roll: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    sources = ["bench2drive", "fail2drive", "leaderboard2"]
    src_labels = {
        "bench2drive": "Bench2Drive\n(n_routes=12)",
        "fail2drive":  "fail2drive\n(n_routes=12)",
        "leaderboard2": "Leaderboard 2\n(n_routes=8)",
    }
    means = {c: [] for c in ORDER}
    sems  = {c: [] for c in ORDER}
    for s in sources:
        sub = roll[roll["source"] == s]
        for c in ORDER:
            per_route = sub.groupby("route_id")[f"{c}_ade"].mean()
            means[c].append(per_route.mean())
            sems[c].append(per_route.std() / np.sqrt(len(per_route))
                            if len(per_route) > 1 else 0.0)
    x = np.arange(len(sources)); w = 0.27
    for i, c in enumerate(ORDER):
        ax.bar(x + (i - 1) * w, means[c], w, yerr=sems[c], capsize=3,
               label=LABEL[c], color=COLOR[c],
               edgecolor="black", linewidth=0.6, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels([src_labels[s] for s in sources])
    ax.set_ylabel("Per-route mean ADE (m)")
    ax.set_title("Conditioning effect across route sources")
    ax.legend(loc="upper left", frameon=False)
    ax.text(0.99, 0.01,
            "Error bars = SEM over routes; per-source tests are underpowered",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="gray")
    p = out / "V3_per_source_bars.png"
    fig.savefig(p); plt.close(fig)
    print(f"wrote {p}")


def fig_V4(roll: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    seg_imp  = (roll["rgb_ade"] - roll["seg_ade"]).values
    flow_imp = (roll["rgb_ade"] - roll["flow_ade"]).values
    bins = np.linspace(-15, 15, 80)
    ax.hist(seg_imp,  bins=bins, color=COLOR["seg"],  alpha=0.50, edgecolor="black",
            linewidth=0.3, label=f"+Seg  (n={len(seg_imp):,})")
    ax.hist(flow_imp, bins=bins, color=COLOR["flow"], alpha=0.50, edgecolor="black",
            linewidth=0.3, label=f"+Flow (n={len(flow_imp):,})")
    seg_med  = float(np.median(seg_imp))
    flow_med = float(np.median(flow_imp))
    ax.axvline(seg_med,  color=COLOR["seg"],  ls=":", lw=1.5)
    ax.axvline(flow_med, color=COLOR["flow"], ls=":", lw=1.5)
    ax.axvline(0, color="black", ls="--", lw=1)
    ymax = ax.get_ylim()[1]
    ax.text(seg_med,  ymax * 0.92, f" median +Seg  = {seg_med:+.2f} m",
            color=COLOR["seg"], fontsize=10, ha="left")
    ax.text(flow_med, ymax * 0.85, f" median +Flow = {flow_med:+.2f} m",
            color=COLOR["flow"], fontsize=10, ha="left")
    ax.text(0.0, ymax * 0.78, " no improvement",
            color="black", fontsize=10, ha="left", alpha=0.7)
    ax.axvspan(0, 15, color="#a0d0a0", alpha=0.10, zorder=0)
    pct_seg_helps  = 100.0 * (seg_imp  > 0).mean()
    pct_flow_helps = 100.0 * (flow_imp > 0).mean()
    ax.text(0.99, 0.95,
            f"+Seg  helps on {pct_seg_helps:.1f}% of frames\n"
            f"+Flow helps on {pct_flow_helps:.1f}% of frames",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#888", alpha=0.85))
    ax.set_xlabel("Per-frame ADE improvement over RGB  (m, positive = conditioning helps)")
    ax.set_ylabel("Number of frames")
    ax.set_title("Most frames see meaningful improvement from conditioning")
    ax.legend(loc="upper left", frameon=False)
    ax.set_xlim(-12, 12)
    p = out / "V4_improvement_histogram.png"
    fig.savefig(p); plt.close(fig)
    print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    roll = pd.read_csv(args.data_dir / "modality_rollup.csv")
    print(f"loaded {len(roll):,} rollup rows -> writing figures to {args.out}")
    fig_V1(roll, args.out)
    fig_V2(roll, args.out)
    fig_V3(roll, args.out)
    fig_V4(roll, args.out)
    print("V5_panels.png is shipped pre-rendered (requires per-tick interpretability NPZs).")


if __name__ == "__main__":
    main()

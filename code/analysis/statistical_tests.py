"""Paired Wilcoxon tests + Cohen's d for the three pairwise comparisons.

Reproduces the headline statistical claims in the paper. Reads the rolled-up
CSV in `data/modality_rollup.csv` (one row per held-out frame, columns
rgb_ade, seg_ade, flow_ade) and prints / writes:

  Seg vs RGB     mean diff, percent improvement, Cohen's d, Wilcoxon p
  Flow vs RGB    "
  Flow vs Seg    "

Plus per-horizon (wp1 = 0.5 s, wp4 = 2.0 s, wp8 = 4.0 s) and a sensitivity
re-run with seg = mean(SegFiLM, SegSPADE).

Usage:
    python -m code.analysis.statistical_tests --data-dir data/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def cohens_d(x: pd.Series, y: pd.Series) -> float:
    d = x.values - y.values
    if len(d) < 2:
        return float("nan")
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(d.mean() / sd)


def wilcoxon_safe(x, y, sample_n: int | None = 20_000, seed: int = 0):
    """Paired Wilcoxon. SciPy refuses huge n; subsample if requested."""
    if sample_n is not None and len(x) > sample_n:
        idx = np.random.RandomState(seed).choice(len(x), sample_n, replace=False)
        x_s, y_s = x.values[idx], y.values[idx]
    else:
        x_s, y_s = x.values, y.values
    diff = x_s - y_s
    if (diff != 0).sum() < 1:
        return float("nan"), 1.0
    W, p = stats.wilcoxon(x_s, y_s, zero_method="wilcox")
    return float(W), float(p)


def run_pair(name: str, x: pd.Series, y: pd.Series, n: int) -> dict:
    """One paired test row. Mean diff and Cohen's d on FULL n; W on subsample."""
    W, p = wilcoxon_safe(x, y, sample_n=20_000)
    diff_full = x.values - y.values
    mean_diff = float(diff_full.mean())
    pct = 100.0 * mean_diff / float(y.mean()) if abs(y.mean()) > 1e-9 else float("nan")
    return {
        "comparison": name,
        "n": int(n),
        "mean_diff_m": round(mean_diff, 4),
        "mean_diff_pct": round(pct, 2),
        "cohens_d": round(cohens_d(x, y), 3),
        "wilcoxon_W": round(W, 4) if W == W else "",
        "p_value": round(p, 6) if p == p else "",
        "significant_at_001": (p < 0.001) if p == p else False,
    }


def modality_tests(roll: pd.DataFrame, seg_col: str = "seg_ade") -> list[dict]:
    n = len(roll)
    return [
        run_pair("Seg_minus_RGB",  roll[seg_col],     roll["rgb_ade"], n),
        run_pair("Flow_minus_RGB", roll["flow_ade"],  roll["rgb_ade"], n),
        run_pair("Flow_minus_Seg", roll["flow_ade"],  roll[seg_col],   n),
    ]


def per_horizon_tests(roll: pd.DataFrame) -> list[dict]:
    horizon_map = {"wp1": 0.5, "wp4": 2.0, "wp8": 4.0}
    rows = []
    for h_col, h_s in horizon_map.items():
        sub_rgb = roll[f"rgb_L2_{h_col}"]
        sub_seg = roll[f"seg_L2_{h_col}"]
        sub_flw = roll[f"flowspade_L2_{h_col}"]
        valid = sub_rgb.notna() & sub_seg.notna() & sub_flw.notna()
        sr, ss, sf = sub_rgb[valid], sub_seg[valid], sub_flw[valid]
        n = int(valid.sum())
        for name, x, y in [("Seg_minus_RGB", ss, sr),
                            ("Flow_minus_RGB", sf, sr),
                            ("Flow_minus_Seg", sf, ss)]:
            r = run_pair(name, x, y, n)
            r["horizon_s"] = h_s
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()

    roll = pd.read_csv(args.data_dir / "modality_rollup.csv")
    print(f"loaded {len(roll):,} per-frame rollup rows")

    print("\n[per-frame tests, default seg = SegFiLM]")
    rows = modality_tests(roll, seg_col="seg_ade")
    for r in rows:
        print(f"  {r['comparison']:22s}  diff={r['mean_diff_m']:+.3f} m "
              f"({r['mean_diff_pct']:+.2f}%)  d={r['cohens_d']:+.3f}  "
              f"p={r['p_value']}  sig01={r['significant_at_001']}")

    print("\n[per-horizon tests]")
    rows_h = per_horizon_tests(roll)
    for r in rows_h:
        print(f"  h={r['horizon_s']}s  {r['comparison']:22s}  "
              f"diff={r['mean_diff_m']:+.3f}  d={r['cohens_d']:+.3f}  "
              f"p={r['p_value']}")

    print("\n[sensitivity: seg = mean(SegFiLM, SegSPADE)]")
    rows_s = modality_tests(roll, seg_col="seg_mean_ade")
    for r in rows_s:
        print(f"  {r['comparison']:22s}  diff={r['mean_diff_m']:+.3f} "
              f"({r['mean_diff_pct']:+.2f}%)  d={r['cohens_d']:+.3f}")

    print("\n[headline means]")
    print(f"  RGB        ADE = {roll['rgb_ade'].mean():.4f} m")
    print(f"  +Seg       ADE = {roll['seg_ade'].mean():.4f} m")
    print(f"  +Flow      ADE = {roll['flow_ade'].mean():.4f} m")


if __name__ == "__main__":
    main()

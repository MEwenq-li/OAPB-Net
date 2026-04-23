import argparse
import csv
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot minimal OAPB-Net evaluation figures.")
    parser.add_argument("--eval-dir", required=True, help="Directory containing pos_errs.csv and per_satellite_residuals.csv")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def read_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_position_cdf(pos_rows, out_dir):
    vals = np.sort(np.array([float(r["err_3d_m"]) for r in pos_rows], dtype=np.float64))
    cdf = np.arange(1, len(vals) + 1) / len(vals)
    fig, ax = plt.subplots(figsize=(5.8, 4.4), constrained_layout=True)
    ax.plot(vals, cdf, lw=2.2, color="#7c3aed")
    ax.set_xlabel("3D positioning error (m)")
    ax.set_ylabel("CDF")
    ax.grid(alpha=0.25)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"position_error_cdf.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_position_boxplot(pos_rows, out_dir):
    groups = ["klt1", "klt2"]
    data = []
    labels = []
    for group in groups:
        vals = np.array([float(r["err_3d_m"]) for r in pos_rows if r.get("group") == group], dtype=np.float64)
        if vals.size:
            data.append(vals)
            labels.append(group.upper())
    fig, ax = plt.subplots(figsize=(5.5, 4.4), constrained_layout=True)
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True)
    for patch, color in zip(bp["boxes"], ["#60a5fa", "#a78bfa"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylabel("3D positioning error (m)")
    ax.grid(axis="y", alpha=0.25)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"position_error_boxplot.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pseudorange_boxplot(sat_rows, out_dir):
    raw = np.array([abs(float(r["gt_postfit_m"])) for r in sat_rows], dtype=np.float64)
    corr = np.array([abs(float(r["gt_postfit_m"]) - float(r["bias"])) for r in sat_rows], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(5.8, 4.4), constrained_layout=True)
    bp = ax.boxplot([raw, corr], tick_labels=["Raw", "OAPB-Net"], patch_artist=True, showfliers=True)
    for patch, color in zip(bp["boxes"], ["#9ca3af", "#f59e0b"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_ylabel("Absolute pseudorange residual (m)")
    ax.grid(axis="y", alpha=0.25)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"pseudorange_residual_boxplot.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary(pos_rows, sat_rows, out_dir):
    err3d = np.array([float(r["err_3d_m"]) for r in pos_rows], dtype=np.float64)
    gt = np.array([float(r["gt_postfit_m"]) for r in sat_rows], dtype=np.float64)
    corr = gt - np.array([float(r["bias"]) for r in sat_rows], dtype=np.float64)
    rows = [
        {
            "metric": "3d_position",
            "max_m": float(err3d.max()),
            "mean_m": float(err3d.mean()),
            "rmse_m": float(math.sqrt(np.mean(err3d**2))),
        },
        {
            "metric": "raw_pseudorange_residual",
            "max_abs_m": float(np.abs(gt).max()),
            "mean_abs_m": float(np.abs(gt).mean()),
            "rmse_m": float(math.sqrt(np.mean(gt**2))),
        },
        {
            "metric": "corrected_pseudorange_residual",
            "max_abs_m": float(np.abs(corr).max()),
            "mean_abs_m": float(np.abs(corr).mean()),
            "rmse_m": float(math.sqrt(np.mean(corr**2))),
        },
    ]
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    out_dir = args.output_dir or os.path.join(args.eval_dir, "figures")
    ensure_dir(out_dir)
    pos_rows = read_rows(os.path.join(args.eval_dir, "pos_errs.csv"))
    sat_rows = read_rows(os.path.join(args.eval_dir, "per_satellite_residuals.csv"))

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    plot_position_cdf(pos_rows, out_dir)
    plot_position_boxplot(pos_rows, out_dir)
    plot_pseudorange_boxplot(sat_rows, out_dir)
    write_summary(pos_rows, sat_rows, out_dir)
    print(f"saved plots to {out_dir}")


if __name__ == "__main__":
    main()

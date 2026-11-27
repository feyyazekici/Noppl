# -*- coding: utf-8 -*-
"""
Generate Publication-Grade 300-DPI 3-Panel Figure from Measured 5600X JSON Benchmarks:
  (a) Speed-Fidelity Pareto Frontier (Controlled 640x480: FPS vs Hole-ROI PSNR)
  (b) Component Ablation Ladder (Shadow-ROI PSNR vs Temporal Flicker E_warp)
  (c) Real-World US Retail CCTV (E43A, 640x360): Masked Flicker E_warp^hole vs End-to-End FPS
"""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABL_JSON = os.path.join(REPO_ROOT, "benchmarks", "results_5600x.json")
CCTV_JSON = os.path.join(REPO_ROOT, "benchmarks", "cctv_baselines_5600x.json")
OUT_PNG = os.path.join(REPO_ROOT, "assets", "noppl_benchmark_figure.png")


def main() -> None:
    with open(ABL_JSON, encoding="utf-8") as f:
        abl = json.load(f)["ablation"]
    with open(CCTV_JSON, encoding="utf-8") as f:
        cctv = json.load(f)["results"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): Speed-Fidelity Pareto Frontier (640x480)
    ax0 = axes[0]
    short_names = [
        "Telea (2004)",
        "Navier-Stokes",
        "MI-GAN ONNX",
        "Noppl Mem",
        "Noppl +Affine",
        "Noppl +Shadow",
        "Noppl Full",
    ]
    colors_a = ["#64748b", "#94a3b8", "#e69f00", "#56b4e9", "#0072b2", "#009e73", "#d55e00"]
    markers_a = ["s", "D", "^", "o", "o", "o", "*"]
    sizes_a = [65, 65, 85, 65, 65, 75, 190]

    offsets = [
        (10, -4),   # Telea
        (10, 8),    # NS
        (8, 7),     # MI-GAN
        (-68, -4),  # Noppl Mem
        (8, -14),   # +Affine
        (-4, 18),   # +Shadow
        (-86, -12), # Noppl Full
    ]

    for row, lbl, col, mk, sz, off in zip(abl, short_names, colors_a, markers_a, sizes_a, offsets):
        ax0.scatter(row["fps"], row["hole_roi_psnr_db"], color=col, marker=mk, s=sz, zorder=4, edgecolors="#0f172a", linewidths=0.7)
        use_arrow = abs(off[0]) > 25 or abs(off[1]) > 14
        ax0.annotate(
            lbl,
            (row["fps"], row["hole_roi_psnr_db"]),
            xytext=off,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if lbl == "Noppl Full" else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.7) if use_arrow else None,
        )

    ax0.axvline(20.0, color="#16a34a", linestyle="--", linewidth=1.0, alpha=0.75)
    ax0.text(19.0, 30.5, "Real-Time\nThreshold\n(20 FPS)", color="#15803d", fontsize=7.8, ha="right", va="center")
    ax0.set_xscale("log")
    ax0.set_xlim(1.3, 68.0)
    ax0.set_xticks([2, 5, 10, 20, 40])
    ax0.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    y_min = min(r["hole_roi_psnr_db"] for r in abl) - 3.5
    y_max = max(r["hole_roi_psnr_db"] for r in abl) + 4.5
    ax0.set_ylim(y_min, y_max)
    ax0.set_xlabel("End-to-End CPU Throughput (FPS, log scale)")
    ax0.set_ylabel("Masked Person-ROI PSNR (dB) ↑")
    ax0.set_title("(a) Speed–Fidelity Pareto Frontier (5600X CPU)")
    ax0.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Ablation Ladder (Shadow-ROI PSNR vs E_warp)
    ax1 = axes[1]
    x = np.arange(len(abl))
    sh_vals = [r["shadow_roi_psnr_db"] for r in abl]
    ew_vals = [r["e_warp_x1e3"] for r in abl]
    bar_cols = ["#94a3b8", "#cbd5e1", "#e69f00", "#56b4e9", "#0072b2", "#009e73", "#d55e00"]
    bars = ax1.bar(x, sh_vals, width=0.58, color=bar_cols, edgecolor="#1e293b", linewidth=0.6, alpha=0.92, label="Shadow-ROI PSNR (dB) ↑")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=24, ha="right", fontsize=8.0)
    ax1.set_ylabel("Shadow-ROI PSNR (dB) ↑", color="#0f172a")
    ax1.set_ylim(0, max(sh_vals) * 1.18)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    for b, v in zip(bars, sh_vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color="#0f172a")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, ew_vals, color="#dc2626", marker="o", linewidth=1.8, markersize=5, label=r"$E_{\mathrm{warp}}\times 10^3$ ↓")
    ax1_r.set_ylabel(r"Temporal Flicker $E_{\mathrm{warp}}\times 10^3$ ↓", color="#b91c1c")
    ax1_r.set_ylim(0, max(ew_vals) * 1.32)
    ax1_r.spines["top"].set_visible(False)
    ax1.spines["top"].set_visible(False)
    ax1.set_title("(b) Component Ablation: Shadow & Stability")

    # Panel (c): Real-World US Retail CCTV (E43A, 640x360)
    ax2 = axes[2]
    cctv_labels = ["Telea\n(2004)", "Navier-Stokes\n(2001)", "MI-GAN\n(ICCV '23)", "Noppl\n(Ours)"]
    cx = np.arange(len(cctv))
    hole_ew = [r["hole_e_warp_x1e3"] for r in cctv]
    cctv_fps = [r["e2e_fps"] for r in cctv]
    c_cols = ["#64748b", "#94a3b8", "#e69f00", "#009e73"]

    bars2 = ax2.bar(cx, hole_ew, width=0.52, color=c_cols, edgecolor="#1e293b", linewidth=0.6, alpha=0.92)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cctv_labels, fontsize=8.5)
    ax2.set_ylabel(r"Masked-Region Flicker $E_{\mathrm{warp}}^{\mathrm{hole}}\times 10^3$ ↓")
    ax2.set_ylim(0, max(hole_ew) * 1.25)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)

    for b, v, fps_v in zip(bars2, hole_ew, cctv_fps):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v + max(hole_ew) * 0.03,
            f"{v:.2f}\n({fps_v:.1f} FPS)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if fps_v > 10 and v == min(hole_ew) else "normal",
            color="#0f172a",
        )
    ax2.set_title("(c) Real CCTV (E43A): Flicker vs CPU FPS")

    plt.tight_layout(pad=1.3)
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()

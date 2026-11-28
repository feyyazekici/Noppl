# -*- coding: utf-8 -*-
"""
Generate 300-DPI 3-Panel Publication Figure from Measured 5600X Benchmarks:
  (a) Real-Video Ground-Truth Evaluation (ICAR-CNR SBI Dataset, 5 Sequences): Occluded-ROI GT PSNR vs CPU FPS
  (b) Real-Video Occlusion Clearance Recall (%) & Residual Foreground Leakage (%) per SBI Sequence
  (c) Controlled Synthetic Unit Ablation (640x480): Module PSNR Progression (+/- SD)
"""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SBI_JSON = os.path.join(REPO_ROOT, "benchmarks", "sbi_real_gt_5600x.json")
ABL_JSON = os.path.join(REPO_ROOT, "benchmarks", "results_5600x.json")
OUT_PNG = os.path.join(REPO_ROOT, "assets", "noppl_benchmark_figure.png")


def main() -> None:
    with open(SBI_JSON, encoding="utf-8") as f:
        sbi = json.load(f)
    with open(ABL_JSON, encoding="utf-8") as f:
        abl = json.load(f)["ablation"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): Real-Video Ground-Truth (ICAR-CNR SBI, 5 Sequences)
    ax0 = axes[0]
    agg = sbi["aggregate"]
    sbi_labels = [
        "Telea (2004)",
        "MI-GAN ONNX",
        "OpenCV MOG2",
        "Last-Seen Copy",
        "Noppl (stride=1)",
        "Noppl (stride=2)",
    ]
    cols_a = ["#64748b", "#e69f00", "#56b4e9", "#0072b2", "#009e73", "#d55e00"]
    mks_a = ["s", "^", "D", "o", "P", "*"]
    szs_a = [65, 80, 65, 65, 95, 190]
    offs_a = [
        (8, -12),
        (8, 6),
        (-74, -14),
        (8, -13),
        (-85, -14),
        (-88, 10),
    ]

    for row, lbl, col, mk, sz, off in zip(agg, sbi_labels, cols_a, mks_a, szs_a, offs_a):
        fps_v = row["fps"]
        psnr_v = row["occluded_roi_psnr_mean_db"]
        std_v = row["occluded_roi_psnr_std_db"]
        ax0.errorbar(
            fps_v,
            psnr_v,
            yerr=std_v,
            fmt="none",
            ecolor=col,
            elinewidth=1.0,
            capsize=2.5,
            alpha=0.65,
            zorder=3,
        )
        ax0.scatter(fps_v, psnr_v, color=col, marker=mk, s=sz, zorder=4, edgecolors="#0f172a", linewidths=0.7)
        ax0.annotate(
            lbl,
            (fps_v, psnr_v),
            xytext=off,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if "Noppl" in lbl else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6),
        )

    ax0.set_xscale("log")
    max_fps = max(r["fps"] for r in agg)
    ax0.set_xlim(1.2, max(65.0, max_fps * 1.45))
    ax0.set_xticks([2, 5, 10, 20, 40])
    ax0.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ys = [r["occluded_roi_psnr_mean_db"] for r in agg]
    stds = [r["occluded_roi_psnr_std_db"] for r in agg]
    ax0.set_ylim(min(y - s for y, s in zip(ys, stds)) - 3.0, max(y + s for y, s in zip(ys, stds)) + 4.5)
    ax0.set_xlabel("Main-Thread CPU Throughput (FPS, log scale)")
    ax0.set_ylabel("Occluded-ROI Ground-Truth PSNR (dB) ↑")
    ax0.set_title("(a) Real-Video GT (SBI Dataset, 5 Seq, Mean±SD)")
    ax0.grid(True, linestyle=":", alpha=0.5)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel (b): Per-Sequence Occlusion Clearance Recall (%) on Real SBI Videos
    ax1 = axes[1]
    per_seq = sbi["per_sequence"]
    seq_names = [s["sequence"] for s in per_seq]
    det_rec = [s["detector_only_recall_pct"] for s in per_seq]
    noppl_rec = [s["noppl_occlusion_recall_pct"] for s in per_seq]
    x = np.arange(len(seq_names))
    w_bar = 0.36
    b1 = ax1.bar(x - w_bar / 2, det_rec, width=w_bar, color="#94a3b8", edgecolor="#1e293b", linewidth=0.6, label="Detector Mask Only")
    b2 = ax1.bar(x + w_bar / 2, noppl_rec, width=w_bar, color="#009e73", edgecolor="#1e293b", linewidth=0.6, label="Noppl (+Shadow/Edge/Track)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(seq_names, rotation=18, ha="right", fontsize=8.2)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Foreground Occlusion Clearance (%) ↑")
    ax1.set_title("(b) Real-Video Occlusion Clearance Recall")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)
    for b in b2:
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel (c): Controlled Synthetic Module Ablation (Shadow-ROI & Full PSNR)
    ax2 = axes[2]
    pick_names = [
        ("OpenCV MOG2 Background Restore", "MOG2"),
        ("Naive Last-Seen Background Copy", "Last-Seen"),
        ("Noppl (Causal Memory Only)", "Mem Only"),
        ("Noppl (+ Affine Exposure/Glare)", "+Affine"),
        ("Noppl (+ LAB Shadow & Edge Flood)", "+Shadow"),
        ("Noppl Full (seg_stride=2, Default)", "Noppl Full"),
    ]
    abl_map = {r["variant"]: r for r in abl}
    picked = [abl_map[k] for k, _ in pick_names]
    p_lbls = [s for _, s in pick_names]
    cx = np.arange(len(picked))
    full_p = [r["psnr_db"] for r in picked]
    full_sd = [r["psnr_std"] for r in picked]
    sh_p = [r["shadow_roi_psnr_db"] for r in picked]

    ax2.bar(cx - 0.18, full_p, yerr=full_sd, capsize=2.0, width=0.35, color="#0072b2", edgecolor="#1e293b", linewidth=0.6, label="Full PSNR (dB)")
    ax2.bar(cx + 0.18, sh_p, width=0.35, color="#d55e00", edgecolor="#1e293b", linewidth=0.6, label="Shadow-ROI PSNR (dB)")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(p_lbls, rotation=20, ha="right", fontsize=8.2)
    ax2.set_ylim(0, max(max(full_p), max(sh_p)) * 1.18)
    ax2.set_ylabel("PSNR (dB, Synthetic Unit Check) ↑")
    ax2.set_title("(c) Controlled Module Ablation (Mean±SD)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    plt.tight_layout(pad=1.2)
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()

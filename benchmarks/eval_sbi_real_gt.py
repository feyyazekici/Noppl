# -*- coding: utf-8 -*-
"""
Real-Video Ground-Truth Evaluation on Official ICAR-CNR SBI Dataset (AMD Ryzen 5 5600X CPU).

Automatically downloads 5 real-world indoor/corridor sequences and their official Ground-Truth
clean background plates from the Scene Background Initialization (SBI) dataset
(Maddalena & Petrosino, SBMI 2015 / Pattern Recognition Letters 2016):
  - IBMtest2       (indoor corridor walking)
  - HumanBody2     (indoor walking person + cast shadows)
  - CaVignal       (intermittent stationary-then-walking person indoors)
  - Board          (heavy close-up foreground occlusion)
  - HallAndMonitor (indoor corridor + carried object + multiple walkers)

Compares 6 causal methods against Ground-Truth clean plates:
  1. OpenCV Telea (2004)
  2. Frame-by-Frame MI-GAN ONNX (ICCV 2023)
  3. OpenCV MOG2 Background Restore
  4. Naive Last-Seen Background Copy
  5. Noppl (seg_stride=1, Every-Frame Apache-2.0 RTMDet-Ins)
  6. Noppl (seg_stride=2, Default Real-Time Causal Engine)

Also measures Occlusion Clearance Recall (%) & Residual Foreground Leakage (%)
and renders a 3-panel `[Real Input | Noppl Output | Official Ground-Truth]` GIF.
"""
from __future__ import annotations

import glob
import json
import os
import re
import ssl
import sys
import time
from typing import Optional
import urllib.request
import zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity as ssim_fn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from noppl.inpainter import MIGANInpainter
from noppl.models import ensure_model
from noppl.pipeline import EraseMode, NopplPipeline

SBI_BASE = "https://sbmi2015.na.icar.cnr.it/MODLab/BckgInit"
SEQUENCES = ["IBMtest2", "HumanBody2", "CaVignal", "Board", "HallAndMonitor"]
CACHE_DIR = os.path.join(REPO_ROOT, "benchmarks", ".cache", "sbi")
OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "sbi_real_gt_5600x.json")
OUT_GIF = os.path.join(REPO_ROOT, "assets", "noppl_sbi_gt_demo.gif")


def _natural_key(s: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(s))]


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    ctx = ssl._create_unverified_context()
    tmp = dest + ".tmp"
    print(f"[SBI] Downloading {url} ...", flush=True)
    with urllib.request.urlopen(url, context=ctx, timeout=90) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dest)


def _imread_unicode(path: str) -> Optional[np.ndarray]:
    """Unicode-safe OpenCV BGR reader (avoids Windows ANSI `cv2.imread` failure on non-ASCII paths)."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def load_sbi_sequence(seq: str, max_frames: int = 150) -> tuple[list[np.ndarray], np.ndarray]:
    seq_dir = os.path.join(CACHE_DIR, seq)
    zip_path = os.path.join(CACHE_DIR, f"{seq}.zip")
    gt_path = os.path.join(CACHE_DIR, f"GT_{seq}.png")

    _download(f"{SBI_BASE}/Sequences/{seq}.zip", zip_path)
    _download(f"{SBI_BASE}/GT/GT_{seq}.png", gt_path)

    if not os.path.isdir(seq_dir) or not os.listdir(seq_dir):
        os.makedirs(seq_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(seq_dir)

    exts = ("*.png", "*.bmp", "*.jpg", "*.jpeg")
    files: list[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(seq_dir, "**", ext), recursive=True))
    files = sorted(set(files), key=_natural_key)
    if not files:
        raise RuntimeError(f"No image frames extracted for SBI sequence {seq}")

    stride = max(1, int(round(len(files) / float(max_frames)))) if len(files) > max_frames else 1
    files = files[::stride]

    frames = []
    for fp in files:
        im = _imread_unicode(fp)
        if im is not None:
            frames.append(im)

    gt = _imread_unicode(gt_path)
    if gt is None:
        raise RuntimeError(f"Failed to read GT image {gt_path}")
    h, w = frames[0].shape[:2]
    if gt.shape[:2] != (h, w):
        gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_AREA)
    return frames, gt


def psnr_full(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    return 60.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))


def psnr_masked(pred: np.ndarray, gt: np.ndarray, mask_bool: np.ndarray) -> Optional[float]:
    if int(np.count_nonzero(mask_bool)) < 25:
        return None
    mse = float(np.mean((pred[mask_bool].astype(np.float64) - gt[mask_bool].astype(np.float64)) ** 2))
    return 60.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))


def evaluate_sequence(seq: str, migan: MIGANInpainter) -> tuple[dict, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    frames, gt = load_sbi_sequence(seq, max_frames=140)
    n = len(frames)
    eval_start = n // 2
    k3 = np.ones((3, 3), np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    # Ground-truth foreground occlusion masks (|I_t - I_GT|_inf > 28)
    gt_fgs: list[np.ndarray] = []
    for fr in frames:
        dmax = np.max(np.abs(fr.astype(np.int16) - gt.astype(np.int16)), axis=2)
        fg = cv2.morphologyEx((dmax > 28).astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
        gt_fgs.append(fg > 0)

    # 1) Noppl stride=2 (default real-time) + capture detector-only recall vs full erase-mask recall
    pipe_s2 = NopplPipeline(
        mode=EraseMode.ERASE_ALL,
        conf_threshold=0.25,
        seg_stride=2,
        enable_shadow_removal=True,
        enable_edge_refinement=True,
        enable_async_migan=True,
        num_threads=6,
    )
    noppl_s2_preds, noppl_s2_masks, s2_lats, det_only_recalls, full_recalls = [], [], [], [], []
    try:
        for t, fr in enumerate(frames):
            t0 = time.perf_counter()
            out, tel, em, _ = pipe_s2.process_frame(fr, return_masks=True)
            s2_lats.append((time.perf_counter() - t0) * 1000.0)
            noppl_s2_preds.append(out)
            noppl_s2_masks.append(em.copy())

            if t >= eval_start and int(np.count_nonzero(gt_fgs[t])) >= 60:
                raw_union = np.zeros(fr.shape[:2], dtype=np.uint8)
                for tr in pipe_s2.last_tracks:
                    raw_union = cv2.bitwise_or(raw_union, tr.mask)
                raw_dil = cv2.dilate(raw_union, k_dil) > 0
                fg_px = float(np.count_nonzero(gt_fgs[t]))
                det_only_recalls.append(100.0 * float(np.count_nonzero(raw_dil & gt_fgs[t])) / fg_px)
                full_recalls.append(100.0 * float(np.count_nonzero((em > 0) & gt_fgs[t])) / fg_px)
        s2_worker_ms = (pipe_s2.migan.total_cpu_ms / n) if pipe_s2.migan is not None else 0.0
    finally:
        pipe_s2.close()

    # 2) Noppl stride=1 (every-frame segmentation)
    pipe_s1 = NopplPipeline(
        mode=EraseMode.ERASE_ALL,
        conf_threshold=0.25,
        seg_stride=1,
        enable_shadow_removal=True,
        enable_edge_refinement=True,
        enable_async_migan=True,
        num_threads=6,
    )
    noppl_s1_preds, s1_lats = [], []
    try:
        for fr in frames:
            t0 = time.perf_counter()
            out, _ = pipe_s1.process_frame(fr)
            s1_lats.append((time.perf_counter() - t0) * 1000.0)
            noppl_s1_preds.append(out)
        s1_worker_ms = (pipe_s1.migan.total_cpu_ms / n) if pipe_s1.migan is not None else 0.0
    finally:
        pipe_s1.close()

    mean_seg_overhead = float(np.mean(s2_lats)) * 0.65

    # 3) Naive Last-Seen Copy (causal unmasked overwrite using exact same erase_mask, no stability/exposure/shadow)
    ls_preds, ls_lats = [], []
    bg_buf = None
    seen_buf = np.zeros(frames[0].shape[:2], dtype=bool)
    for fr, em in zip(frames, noppl_s2_masks):
        t0 = time.perf_counter()
        if bg_buf is None:
            bg_buf = fr.copy()
        unm = em == 0
        bg_buf[unm] = fr[unm]
        seen_buf |= unm
        out = fr.copy()
        hole = em > 0
        kh = hole & seen_buf
        uh = hole & (~seen_buf)
        out[kh] = bg_buf[kh]
        if np.any(uh):
            fb = cv2.inpaint(fr, uh.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
            out[uh] = fb[uh]
        ls_lats.append(mean_seg_overhead + (time.perf_counter() - t0) * 1000.0)
        ls_preds.append(out)

    # 4) OpenCV MOG2 Background Restore
    mog2 = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=True)
    mog2_preds, mog2_lats = [], []
    for fr, em in zip(frames, noppl_s2_masks):
        t0 = time.perf_counter()
        mog2.apply(fr, learningRate=0.04)
        bg_est = mog2.getBackgroundImage()
        out = fr.copy()
        if bg_est is not None:
            out[em > 0] = bg_est[em > 0]
        mog2_lats.append(mean_seg_overhead + (time.perf_counter() - t0) * 1000.0)
        mog2_preds.append(out)

    # 5) OpenCV Telea (eval window)
    telea_preds: dict[int, np.ndarray] = {}
    telea_lats = []
    for t in range(eval_start, n):
        t0 = time.perf_counter()
        telea_preds[t] = cv2.inpaint(frames[t], noppl_s2_masks[t], 3, cv2.INPAINT_TELEA)
        telea_lats.append(mean_seg_overhead + (time.perf_counter() - t0) * 1000.0)

    # 6) Frame-by-Frame MI-GAN ONNX (sample up to 12 evenly-spaced eval frames for fast exact comparison)
    eval_indices = list(range(eval_start, n))
    mg_step = max(1, len(eval_indices) // 10)
    mg_indices = eval_indices[::mg_step]
    migan_preds: dict[int, np.ndarray] = {}
    migan_lats = []
    for t in mg_indices:
        t0 = time.perf_counter()
        migan_preds[t] = migan.inpaint(frames[t], noppl_s2_masks[t])
        migan_lats.append(mean_seg_overhead + (time.perf_counter() - t0) * 1000.0)

    def summarize(pred_lookup: dict[int, np.ndarray] | list[np.ndarray], idxs: list[int], lats: list[float], extra_cpu: float = 0.0) -> dict:
        f_psnrs, r_psnrs, ssims, mads = [], [], [], []
        prev_p = None
        for idx in idxs:
            p = pred_lookup[idx]
            f_psnrs.append(psnr_full(p, gt))
            ssims.append(float(ssim_fn(gt, p, channel_axis=2, data_range=255)))
            rp = psnr_masked(p, gt, gt_fgs[idx])
            if rp is not None:
                r_psnrs.append(rp)
            if prev_p is not None:
                mads.append(float(np.mean(np.abs(p.astype(np.float32) - prev_p.astype(np.float32)))))
            prev_p = p

        m_ms = float(np.mean(lats))
        return {
            "full_psnr_db": round(float(np.mean(f_psnrs)), 2),
            "occluded_roi_psnr_db": round(float(np.mean(r_psnrs)), 2) if r_psnrs else round(float(np.mean(f_psnrs)), 2),
            "ssim": round(float(np.mean(ssims)), 4),
            "temporal_mad": round(float(np.mean(mads)), 3) if mads else 0.0,
            "main_thread_ms": round(m_ms, 2),
            "total_cpu_ms": round(m_ms + extra_cpu, 2),
            "fps": round(1000.0 / max(m_ms, 0.1), 1),
        }

    seq_res = {
        "sequence": seq,
        "resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}",
        "frames_total": n,
        "frames_evaluated": len(eval_indices),
        "detector_only_recall_pct": round(float(np.mean(det_only_recalls)), 1) if det_only_recalls else 0.0,
        "noppl_occlusion_recall_pct": round(float(np.mean(full_recalls)), 1) if full_recalls else 0.0,
        "residual_leakage_pct": round(100.0 - float(np.mean(full_recalls)), 1) if full_recalls else 0.0,
        "methods": {
            "OpenCV Telea (2004)": summarize(telea_preds, eval_indices, telea_lats),
            "MI-GAN ONNX (ICCV 2023)": summarize(migan_preds, mg_indices, migan_lats),
            "OpenCV MOG2 Restore": summarize(mog2_preds, eval_indices, mog2_lats[eval_start:]),
            "Naive Last-Seen Copy": summarize(ls_preds, eval_indices, ls_lats[eval_start:]),
            "Noppl (seg_stride=1)": summarize(noppl_s1_preds, eval_indices, s1_lats[eval_start:], s1_worker_ms),
            "Noppl (seg_stride=2, Default)": summarize(noppl_s2_preds, eval_indices, s2_lats[eval_start:], s2_worker_ms),
        },
    }

    demo_triplets = []
    if seq in ("HallAndMonitor", "Board"):
        step_g = max(1, len(eval_indices) // 10)
        for idx in eval_indices[::step_g][:10]:
            demo_triplets.append((frames[idx], noppl_s2_preds[idx], gt))
    return seq_res, demo_triplets


def render_sbi_gt_gif(triplets: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    if not triplets:
        return
    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 13)
        f_sub = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 11)
    except Exception:
        f_title = f_sub = ImageFont.load_default()

    pw, ph = 252, 190
    W, H = 796, 252
    pil_frames: list[Image.Image] = []
    for orig, pred, gt in triplets:
        psnr_val = psnr_full(pred, gt)
        canvas = np.full((H, W, 3), (18, 24, 36), dtype=np.uint8)
        for k_i, (img, border_col) in enumerate([
            (orig, (100, 116, 139)),
            (pred, (34, 197, 94)),
            (gt, (59, 130, 246)),
        ]):
            x0 = 10 + k_i * (pw + 10)
            canvas[34 : 34 + ph, x0 : x0 + pw] = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (x0, 34), (x0 + pw, 34 + ph), border_col, 2)

        pil_im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil_im)
        dr.text((12, 10), "REAL INPUT (ICAR-CNR SBI)", fill=(226, 232, 240), font=f_title)
        dr.text((22 + pw, 10), "NOPPL CAUSAL CPU", fill=(74, 222, 128), font=f_title)
        dr.text((32 + 2 * pw, 10), "OFFICIAL GROUND-TRUTH", fill=(96, 165, 250), font=f_title)
        dr.text(
            (12, 231),
            f"ICAR-CNR SBI Real-Video Benchmark | Noppl vs Ground-Truth PSNR: {psnr_val:5.2f} dB (Apache-2.0 RTMDet-Ins + Causal Memory)",
            fill=(148, 163, 184),
            font=f_sub,
        )
        pil_frames.append(pil_im)

    quantized = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im in pil_frames]
    os.makedirs(os.path.dirname(OUT_GIF), exist_ok=True)
    quantized[0].save(OUT_GIF, save_all=True, append_images=quantized[1:], duration=210, loop=0, optimize=True)
    print(f"Saved Real-GT SBI Demo GIF -> {OUT_GIF} ({len(quantized)} frames, {os.path.getsize(OUT_GIF)/1024:.1f} KB)")


def main() -> None:
    migan_path = ensure_model(os.path.join(REPO_ROOT, "models", "migan_pipeline_v2.onnx"), "migan_pipeline_v2.onnx")
    migan = MIGANInpainter(migan_path, num_threads=6)

    per_seq = []
    all_triplets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for seq in SEQUENCES:
        print(f"[SBI] Evaluating real-video GT sequence: {seq} ...", flush=True)
        res, trips = evaluate_sequence(seq, migan)
        per_seq.append(res)
        all_triplets.extend(trips)

    method_names = list(per_seq[0]["methods"].keys())
    aggregate = []
    for m_name in method_names:
        f_vals = [s["methods"][m_name]["full_psnr_db"] for s in per_seq]
        r_vals = [s["methods"][m_name]["occluded_roi_psnr_db"] for s in per_seq]
        ss_vals = [s["methods"][m_name]["ssim"] for s in per_seq]
        md_vals = [s["methods"][m_name]["temporal_mad"] for s in per_seq]
        ms_vals = [s["methods"][m_name]["main_thread_ms"] for s in per_seq]
        cpu_vals = [s["methods"][m_name]["total_cpu_ms"] for s in per_seq]
        mean_ms = float(np.mean(ms_vals))
        aggregate.append({
            "method": m_name,
            "full_psnr_mean_db": round(float(np.mean(f_vals)), 2),
            "full_psnr_std_db": round(float(np.std(f_vals)), 2),
            "occluded_roi_psnr_mean_db": round(float(np.mean(r_vals)), 2),
            "occluded_roi_psnr_std_db": round(float(np.std(r_vals)), 2),
            "ssim_mean": round(float(np.mean(ss_vals)), 4),
            "ssim_std": round(float(np.std(ss_vals)), 4),
            "temporal_mad_mean": round(float(np.mean(md_vals)), 3),
            "main_thread_ms": round(mean_ms, 2),
            "total_cpu_ms": round(float(np.mean(cpu_vals)), 2),
            "fps": round(1000.0 / max(mean_ms, 0.1), 1),
        })

    det_recs = [s["detector_only_recall_pct"] for s in per_seq]
    noppl_recs = [s["noppl_occlusion_recall_pct"] for s in per_seq]
    leak_vals = [s["residual_leakage_pct"] for s in per_seq]

    payload = {
        "benchmark": "ICAR-CNR Scene Background Initialization (SBI) Real-Video Ground-Truth Dataset",
        "dataset_url": "https://sbmi2015.na.icar.cnr.it/SBIdataset.html",
        "cpu": "AMD Ryzen 5 5600X (6-Core / 12-Thread)",
        "segmenter": "RTMDet-Ins-tiny 640x640 (Apache-2.0)",
        "sequences_evaluated": len(per_seq),
        "occlusion_clearance_summary": {
            "detector_only_recall_mean_pct": round(float(np.mean(det_recs)), 1),
            "noppl_full_recall_mean_pct": round(float(np.mean(noppl_recs)), 1),
            "noppl_residual_leakage_mean_pct": round(float(np.mean(leak_vals)), 1),
        },
        "aggregate": aggregate,
        "per_sequence": per_seq,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))
    render_sbi_gt_gif(all_triplets)


if __name__ == "__main__":
    main()

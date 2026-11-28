# -*- coding: utf-8 -*-
"""
Noppl Controlled Synthetic Unit Ablation & Module Verification (AMD Ryzen 5 5600X CPU).

NOTE ON METHODOLOGY:
This script is a *controlled synthetic module ablation* designed to isolate each subsystem's
behavior under known ground-truth perturbations (+/-14% sinusoidal exposure drift + cast shadow).
For independent real-video Ground-Truth evaluation, run `python benchmarks/eval_sbi_real_gt.py`
(ICAR-CNR Scene Background Initialization dataset).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Optional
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

OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "results_5600x.json")
OUT_GIF = os.path.join(REPO_ROOT, "assets", "noppl_ablation_demo.gif")


def make_indoor_scene(h: int = 480, w: int = 640) -> np.ndarray:
    """Create a multi-textured static indoor scene (wall, framed art, bookshelf, plank floor)."""
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wall_grad = 1.0 - 0.16 * (xx / w) + 0.04 * np.sin(xx * 0.05) * np.cos(yy * 0.05)
    canvas[:315, :, 0] = np.clip(182 * wall_grad[:315], 0, 255).astype(np.uint8)
    canvas[:315, :, 1] = np.clip(194 * wall_grad[:315], 0, 255).astype(np.uint8)
    canvas[:315, :, 2] = np.clip(206 * wall_grad[:315], 0, 255).astype(np.uint8)

    cv2.rectangle(canvas, (235, 65), (415, 205), (58, 46, 38), -1)
    cv2.rectangle(canvas, (245, 75), (405, 195), (225, 218, 205), -1)
    cv2.circle(canvas, (300, 130), 34, (65, 115, 175), -1)
    cv2.rectangle(canvas, (338, 105), (392, 178), (85, 145, 115), -1)

    cv2.rectangle(canvas, (455, 88), (605, 314), (72, 54, 42), -1)
    book_colors = [(160, 75, 55), (55, 115, 155), (85, 140, 95), (175, 140, 70), (120, 75, 130)]
    for row_y in (148, 226):
        cv2.line(canvas, (462, row_y), (598, row_y), (45, 34, 26), 5)
        bx = 468
        for bi in range(6):
            bw = 16 + (bi % 3) * 3
            col = book_colors[(bi + row_y) % len(book_colors)]
            cv2.rectangle(canvas, (bx, row_y - 46), (bx + bw, row_y - 4), col, -1)
            bx += bw + 4

    cv2.rectangle(canvas, (0, 304), (w, 318), (225, 228, 232), -1)

    floor_grain = (
        np.sin(yy[318:] * 0.32 + np.sin(xx[318:] * 0.035) * 4.0) * 7.0
        + np.cos(xx[318:] * 0.02) * 5.0
    )
    canvas[318:, :, 0] = np.clip(78 + floor_grain, 35, 140).astype(np.uint8)
    canvas[318:, :, 1] = np.clip(112 + floor_grain * 1.1, 55, 175).astype(np.uint8)
    canvas[318:, :, 2] = np.clip(154 + floor_grain * 1.2, 80, 210).astype(np.uint8)
    for py in range(342, h, 28):
        cv2.line(canvas, (0, py), (w, py), (54, 80, 112), 2)
    for pi, px in enumerate(range(45, w, 95)):
        y_off = 318 if pi % 2 == 0 else 342
        for y0 in range(y_off, h, 56):
            cv2.line(canvas, (px, y0), (px, min(h - 1, y0 + 28)), (54, 80, 112), 2)

    return canvas


def build_sequence(n_frames: int = 36) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Build GT exposure-drifted frames, degraded frames with walking person+shadow, and masks."""
    base = make_indoor_scene(480, 640)
    h, w = base.shape[:2]

    gt_frames: list[np.ndarray] = []
    in_frames: list[np.ndarray] = []
    person_masks: list[np.ndarray] = []
    shadow_masks: list[np.ndarray] = []

    for t in range(n_frames):
        gain = 1.0 + 0.14 * np.sin(2.0 * np.pi * t / max(1, n_frames - 1))
        gt = np.clip(base.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        gt_frames.append(gt)

        cx = int(95 + (430.0 * t / max(1, n_frames - 1)))
        stride = int(16 * np.sin(t * 0.72))
        bob = int(4 * abs(np.sin(t * 0.72)))
        foot_y = 398 - bob

        p_mask = np.zeros((h, w), dtype=np.uint8)
        s_mask = np.zeros((h, w), dtype=np.uint8)

        sh_pts = np.array([
            [cx - 18, foot_y - 6],
            [cx + 18, foot_y - 6],
            [cx + 74, min(h - 10, foot_y + 42)],
            [cx + 18, min(h - 10, foot_y + 48)],
        ], dtype=np.int32)
        cv2.fillPoly(s_mask, [sh_pts], 255)
        cv2.ellipse(s_mask, (cx + 28, min(h - 14, foot_y + 18)), (44, 15), 14, 0, 360, 255, -1)

        cv2.circle(p_mask, (cx, foot_y - 235), 25, 255, -1)
        cv2.rectangle(p_mask, (cx - 10, foot_y - 212), (cx + 10, foot_y - 196), 255, -1)
        cv2.ellipse(p_mask, (cx, foot_y - 142), (34, 60), 0, 0, 360, 255, -1)
        cv2.line(p_mask, (cx - 26, foot_y - 182), (cx - 32 - stride // 2, foot_y - 105), 255, 18)
        cv2.line(p_mask, (cx + 26, foot_y - 182), (cx + 32 + stride // 2, foot_y - 105), 255, 18)
        cv2.line(p_mask, (cx - 14, foot_y - 94), (cx - 16 + stride, foot_y), 255, 22)
        cv2.line(p_mask, (cx + 14, foot_y - 94), (cx + 16 - stride, foot_y), 255, 22)

        s_mask[p_mask > 0] = 0

        cur = gt.copy()
        sh_alpha = cv2.GaussianBlur(s_mask.astype(np.float32) / 255.0, (15, 15), 0)
        cur = np.clip(cur.astype(np.float32) * (1.0 - 0.42 * sh_alpha[..., None]), 0, 255).astype(np.uint8)

        fg_layer = cur.copy()
        cv2.circle(fg_layer, (cx, foot_y - 235), 25, (158, 182, 220), -1)
        cv2.ellipse(fg_layer, (cx, foot_y - 246), (25, 14), 0, 180, 360, (42, 34, 30), -1)
        cv2.ellipse(fg_layer, (cx, foot_y - 142), (34, 60), 0, 0, 360, (145, 72, 42), -1)
        cv2.line(fg_layer, (cx - 26, foot_y - 182), (cx - 32 - stride // 2, foot_y - 105), (145, 72, 42), 18)
        cv2.line(fg_layer, (cx + 26, foot_y - 182), (cx + 32 + stride // 2, foot_y - 105), (145, 72, 42), 18)
        cv2.line(fg_layer, (cx - 14, foot_y - 94), (cx - 16 + stride, foot_y), (48, 52, 62), 22)
        cv2.line(fg_layer, (cx + 14, foot_y - 94), (cx + 16 - stride, foot_y), (48, 52, 62), 22)
        p_bool = p_mask > 0
        cur[p_bool] = fg_layer[p_bool]

        in_frames.append(cur)
        person_masks.append(p_mask)
        shadow_masks.append(s_mask)

    return gt_frames, in_frames, person_masks, shadow_masks


def psnr_roi(pred: np.ndarray, gt: np.ndarray, roi_mask: np.ndarray) -> Optional[float]:
    """Compute PSNR inside `roi_mask > 0`; returns `None` on empty ROI to avoid synthetic inflation."""
    idx = roi_mask > 0
    if not np.any(idx):
        return None
    mse = float(np.mean((pred[idx].astype(np.float64) - gt[idx].astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 60.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def warping_error(prev_pred: np.ndarray, cur_pred: np.ndarray, prev_gt: np.ndarray, cur_gt: np.ndarray) -> float:
    g0 = cv2.cvtColor(prev_gt, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cur_gt, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 13, 2, 5, 1.1, 0)
    h, w = g0.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warped_prev = cv2.remap(
        prev_pred,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    diff = (warped_prev.astype(np.float32) - cur_pred.astype(np.float32)) / 255.0
    return float(np.mean(diff ** 2) * 1000.0)


def eval_variant(
    name: str,
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    p_masks: list[np.ndarray],
    s_masks: list[np.ndarray],
    main_latencies_ms: list[float],
    core_latencies_ms: list[float],
    async_worker_cpu_ms_per_frame: float,
    eval_indices: list[int],
) -> dict:
    psnrs, ssims, hole_psnrs, sh_psnrs, ewarps = [], [], [], [], []
    prev_i = None
    for i in eval_indices:
        p, g = preds[i], gts[i]
        mse_full = float(np.mean((p.astype(np.float64) - g.astype(np.float64)) ** 2))
        psnrs.append(60.0 if mse_full < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse_full)))
        ssims.append(float(ssim_fn(g, p, channel_axis=2, data_range=255)))
        hp = psnr_roi(p, g, p_masks[i])
        if hp is not None:
            hole_psnrs.append(hp)
        sp = psnr_roi(p, g, s_masks[i])
        if sp is not None:
            sh_psnrs.append(sp)
        if prev_i is not None and i == prev_i + 1:
            ewarps.append(warping_error(preds[prev_i], p, gts[prev_i], g))
        prev_i = i

    mean_main_ms = float(np.mean(main_latencies_ms))
    mean_core_ms = float(np.mean(core_latencies_ms))
    total_cpu_ms = mean_main_ms + async_worker_cpu_ms_per_frame
    return {
        "variant": name,
        "psnr_db": round(float(np.mean(psnrs)), 2),
        "psnr_std": round(float(np.std(psnrs)), 2),
        "hole_roi_psnr_db": round(float(np.mean(hole_psnrs)), 2),
        "hole_roi_psnr_std": round(float(np.std(hole_psnrs)), 2),
        "shadow_roi_psnr_db": round(float(np.mean(sh_psnrs)), 2),
        "shadow_roi_psnr_std": round(float(np.std(sh_psnrs)), 2),
        "ssim": round(float(np.mean(ssims)), 4),
        "e_warp_x1e3": round(float(np.mean(ewarps)), 3),
        "e_warp_std": round(float(np.std(ewarps)), 3),
        "core_inpaint_ms": round(mean_core_ms, 2),
        "latency_ms": round(mean_main_ms, 2),
        "total_cpu_ms": round(total_cpu_ms, 2),
        "fps": round(1000.0 / max(mean_main_ms, 0.05), 1),
    }


def make_demo_gif(
    in_frames: list[np.ndarray],
    full_preds: list[np.ndarray],
    full_tels: list[dict],
) -> None:
    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 15)
        font_hud = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 12)
    except Exception:
        font_title = font_hud = ImageFont.load_default()

    pw, ph = 386, 290
    W, H = 804, 356
    pil_frames: list[Image.Image] = []

    for idx, (orig, pred, tel) in enumerate(zip(in_frames, full_preds, full_tels)):
        if idx % 2 != 0:
            continue
        canvas = np.full((H, W, 3), (18, 24, 36), dtype=np.uint8)
        o_sm = cv2.resize(orig, (pw, ph), interpolation=cv2.INTER_AREA)
        p_sm = cv2.resize(pred, (pw, ph), interpolation=cv2.INTER_AREA)

        canvas[36 : 36 + ph, 12 : 12 + pw] = o_sm
        canvas[36 : 36 + ph, 20 + pw : 20 + 2 * pw] = p_sm

        cv2.rectangle(canvas, (12, 36), (12 + pw, 36 + ph), (71, 85, 105), 2)
        cv2.rectangle(canvas, (20 + pw, 36), (20 + 2 * pw, 36 + ph), (34, 197, 94), 2)

        pil_im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil_im)

        dr.text((14, 11), "SYNTHETIC INPUT (Exposure Drift + Shadow)", fill=(226, 232, 240), font=font_title)
        dr.text((22 + pw, 11), "NOPPL OUTPUT (Module Ablation)", fill=(74, 222, 128), font=font_title)

        hud = (
            f"Ryzen 5 5600X CPU | {tel['fps']:4.1f} FPS ({tel['total_ms']:4.1f}ms) | "
            f"BG Memory: {tel['bg_coverage_pct']:5.1f}% | Shadow Masked: {tel['shadow_pixels']:4d} px"
        )
        dr.text((14, 333), hud, fill=(148, 163, 184), font=font_hud)
        pil_frames.append(pil_im)

    quantized = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im in pil_frames]
    os.makedirs(os.path.dirname(OUT_GIF), exist_ok=True)
    quantized[0].save(
        OUT_GIF,
        save_all=True,
        append_images=quantized[1:],
        duration=135,
        loop=0,
        optimize=True,
    )
    print(f"Saved Controlled Ablation GIF: {OUT_GIF} ({len(quantized)} frames, {os.path.getsize(OUT_GIF)/1024:.1f} KB)")


def main() -> None:
    gt_frames, in_frames, person_masks, shadow_masks = build_sequence(n_frames=36)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))

    # Measure Apache-2.0 RTMDet-Ins-tiny segmentation latencies for stride=2 (default) and stride=1
    seg_lats_by_stride: dict[int, float] = {}
    idle_ms_s2 = 0.0
    for st_val in (1, 2):
        e2e_pipe = NopplPipeline(num_threads=6, enable_async_migan=True, seg_stride=st_val)
        try:
            for _ in range(2):
                e2e_pipe.process_frame(in_frames[0])
            e2e_pipe.reset_memory()
            s_times, t_times = [], []
            for f in in_frames:
                _, tel = e2e_pipe.process_frame(f)
                s_times.append(tel.seg_ms)
                t_times.append(tel.total_ms)
            seg_lats_by_stride[st_val] = float(np.mean(s_times))
            if st_val == 2:
                idle_ms_s2 = float(np.mean(t_times))
        finally:
            e2e_pipe.close()

    mean_seg_s2 = seg_lats_by_stride[2]
    mean_seg_s1 = seg_lats_by_stride[1]
    eval_idxs = list(range(12, 26))

    def run_classical_inpaint(method_flag: int) -> tuple[list[np.ndarray], list[float], list[float]]:
        preds_map: dict[int, np.ndarray] = {}
        core_lats, e2e_lats = [], []
        for i in eval_idxs:
            dil_m = cv2.dilate(person_masks[i], k_dil)
            t0 = time.perf_counter()
            out = cv2.inpaint(in_frames[i], dil_m, 3, method_flag)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            core_lats.append(dt_ms)
            e2e_lats.append(mean_seg_s2 + dt_ms)
            preds_map[i] = out
        return [preds_map.get(i, in_frames[i]) for i in range(len(in_frames))], e2e_lats, core_lats

    telea_list, telea_lats, telea_core = run_classical_inpaint(cv2.INPAINT_TELEA)
    ns_list, ns_lats, ns_core = run_classical_inpaint(cv2.INPAINT_NS)

    # Naive Last-Seen Background Copy (causal unmasked pixel overwrite without exposure/shadow/stability)
    last_seen_preds, last_seen_lats, last_seen_core = [], [], []
    bg_buf = None
    seen_buf = np.zeros(in_frames[0].shape[:2], dtype=bool)
    for t_i, f in enumerate(in_frames):
        em = cv2.dilate(person_masks[t_i], k_dil)
        t0 = time.perf_counter()
        if bg_buf is None:
            bg_buf = f.copy()
        unmasked = em == 0
        bg_buf[unmasked] = f[unmasked]
        seen_buf |= unmasked
        out = f.copy()
        hole = em > 0
        known_hole = hole & seen_buf
        unseen_hole = hole & (~seen_buf)
        out[known_hole] = bg_buf[known_hole]
        if np.any(unseen_hole):
            fb = cv2.inpaint(f, unseen_hole.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
            out[unseen_hole] = fb[unseen_hole]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        last_seen_core.append(dt_ms)
        last_seen_lats.append(mean_seg_s2 + dt_ms)
        last_seen_preds.append(out)

    # OpenCV MOG2 Background Subtractor Restore
    mog2 = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=16, detectShadows=True)
    mog2_preds, mog2_lats, mog2_core = [], [], []
    for t_i, f in enumerate(in_frames):
        em = cv2.dilate(person_masks[t_i], k_dil)
        t0 = time.perf_counter()
        mog2.apply(f, learningRate=0.05)
        bg_est = mog2.getBackgroundImage()
        out = f.copy()
        if bg_est is not None:
            out[em > 0] = bg_est[em > 0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        mog2_core.append(dt_ms)
        mog2_lats.append(mean_seg_s2 + dt_ms)
        mog2_preds.append(out)

    # Synchronous Frame-by-Frame MI-GAN ONNX
    migan_path = ensure_model(os.path.join(REPO_ROOT, "models", "migan_pipeline_v2.onnx"), "migan_pipeline_v2.onnx")
    migan = MIGANInpainter(migan_path, num_threads=6)
    migan_preds: dict[int, np.ndarray] = {}
    migan_core, migan_lats = [], []
    for i in eval_idxs:
        dil_m = cv2.dilate(person_masks[i], k_dil)
        t0 = time.perf_counter()
        out = migan.inpaint(in_frames[i], dil_m)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        migan_core.append(dt_ms)
        migan_lats.append(mean_seg_s2 + dt_ms)
        migan_preds[i] = out
    migan_list = [migan_preds.get(i, in_frames[i]) for i in range(len(in_frames))]

    def run_noppl_ablation(
        exposure: bool, shadow: bool, async_migan: bool, seg_ms_ref: float
    ) -> tuple[list[np.ndarray], list[float], list[float], float, list[dict]]:
        p = NopplPipeline(
            enable_exposure_matching=exposure,
            enable_shadow_removal=shadow,
            enable_edge_refinement=shadow,
            enable_async_migan=async_migan,
            num_threads=6,
        )
        preds, lats, core_lats, tels = [], [], [], []
        try:
            empty_prot = np.zeros_like(person_masks[0])
            for t_i, f in enumerate(in_frames):
                em = cv2.dilate(person_masks[t_i], k_dil)
                guard = cv2.dilate(person_masks[t_i], k_guard)
                t0 = time.perf_counter()
                out, tel, _, _ = p.composite_from_masks(
                    frame_bgr=f,
                    erase_mask=em,
                    protected_mask=empty_prot,
                    all_fg_guard=guard,
                    erased_count=1,
                    detected_count=1,
                    seg_ms=seg_ms_ref,
                    t_start=t0,
                )
                comp_ms = (time.perf_counter() - t0) * 1000.0
                e2e_ms = seg_ms_ref + comp_ms
                core_lats.append(comp_ms)
                lats.append(e2e_ms)
                preds.append(out)
                tels.append({
                    "total_ms": round(e2e_ms, 1),
                    "fps": round(1000.0 / max(e2e_ms, 0.1), 1),
                    "bg_coverage_pct": tel.bg_coverage_pct,
                    "shadow_pixels": tel.shadow_pixels,
                })
                if async_migan and t_i == 0:
                    time.sleep(0.05)
            worker_ms = (p.migan.total_cpu_ms / len(in_frames)) if p.migan is not None else 0.0
        finally:
            p.close()
        return preds, lats, core_lats, worker_ms, tels

    mem_preds, mem_lats, mem_core, mem_w, _ = run_noppl_ablation(False, False, False, mean_seg_s2)
    exp_preds, exp_lats, exp_core, exp_w, _ = run_noppl_ablation(True, False, False, mean_seg_s2)
    shd_preds, shd_lats, shd_core, shd_w, _ = run_noppl_ablation(True, True, False, mean_seg_s2)
    full_s1_preds, full_s1_lats, full_s1_core, full_s1_w, _ = run_noppl_ablation(True, True, True, mean_seg_s1)
    full_preds, full_lats, full_core, full_w, full_tels = run_noppl_ablation(True, True, True, mean_seg_s2)

    results = [
        eval_variant("OpenCV Telea (2004)", telea_list, gt_frames, person_masks, shadow_masks, telea_lats, telea_core, 0.0, eval_idxs),
        eval_variant("OpenCV Navier-Stokes (2001)", ns_list, gt_frames, person_masks, shadow_masks, ns_lats, ns_core, 0.0, eval_idxs),
        eval_variant("Frame-by-Frame MI-GAN ONNX (ICCV 2023)", migan_list, gt_frames, person_masks, shadow_masks, migan_lats, migan_core, 0.0, eval_idxs),
        eval_variant("OpenCV MOG2 Background Restore", mog2_preds, gt_frames, person_masks, shadow_masks, mog2_lats, mog2_core, 0.0, eval_idxs),
        eval_variant("Naive Last-Seen Background Copy", last_seen_preds, gt_frames, person_masks, shadow_masks, last_seen_lats, last_seen_core, 0.0, eval_idxs),
        eval_variant("Noppl (Causal Memory Only)", mem_preds, gt_frames, person_masks, shadow_masks, mem_lats, mem_core, mem_w, eval_idxs),
        eval_variant("Noppl (+ Affine Exposure/Glare)", exp_preds, gt_frames, person_masks, shadow_masks, exp_lats, exp_core, exp_w, eval_idxs),
        eval_variant("Noppl (+ LAB Shadow & Edge Flood)", shd_preds, gt_frames, person_masks, shadow_masks, shd_lats, shd_core, shd_w, eval_idxs),
        eval_variant("Noppl Full (seg_stride=1, Every-Frame)", full_s1_preds, gt_frames, person_masks, shadow_masks, full_s1_lats, full_s1_core, full_s1_w, eval_idxs),
        eval_variant("Noppl Full (seg_stride=2, Default)", full_preds, gt_frames, person_masks, shadow_masks, full_lats, full_core, full_w, eval_idxs),
    ]

    e2e_profile = {
        "segmenter": "RTMDet-Ins-tiny 640x640 (Apache-2.0)",
        "seg_ms_stride1": round(mean_seg_s1, 2),
        "seg_ms_stride2_amortized": round(mean_seg_s2, 2),
        "e2e_idle_stride2_ms": round(idle_ms_s2, 2),
        "e2e_active_stride2_ms": results[-1]["latency_ms"],
        "e2e_active_stride2_total_cpu_ms": results[-1]["total_cpu_ms"],
        "e2e_active_stride2_fps": results[-1]["fps"],
        "main_thread_speedup_vs_migan": round(results[2]["latency_ms"] / results[-1]["latency_ms"], 1),
    }

    payload = {
        "experiment_type": "controlled_synthetic_unit_ablation",
        "note": "Synthetic unit ablation isolating exposure/shadow modules. See sbi_real_gt_5600x.json for real-video GT evaluation.",
        "cpu": "AMD Ryzen 5 5600X (6-Core / 12-Thread)",
        "resolution": "640x480",
        "eval_frames": len(eval_idxs),
        "ablation": results,
        "e2e_profile": e2e_profile,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(payload, indent=2))
    make_demo_gif(in_frames, full_preds, full_tels)


if __name__ == "__main__":
    main()

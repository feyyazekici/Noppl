# -*- coding: utf-8 -*-
"""
Real-World Zero-GT Retail CCTV Baseline Comparison (AMD Ryzen 5 5600X CPU).

Evaluates OpenCV Telea (2004), OpenCV Navier-Stokes (2001), Frame-by-Frame MI-GAN ONNX (ICCV 2023),
and Noppl (Causal Engine) over identical frames and identical foreground masks from
`E43A inside the Retail store in USA #2.mp4` (`640x360`, 30 consecutive test frames after causal warmup).

Metrics (Reference-Free Video Consistency & Seam Quality):
  - `hole_e_warp_x1e3`: Optical-flow warping error * 10^3 strictly inside erased mask (flicker)
  - `full_e_warp_x1e3`: Full-frame optical-flow warping error * 10^3
  - `hole_temporal_mad`: Inter-frame MAD inside erased region
  - `boundary_seam_grad`: Mean Sobel gradient magnitude along 3-px seam boundary ring
  - `e2e_ms` & `e2e_fps`: End-to-end segmentation + inpainting latency/throughput on CPU
"""
from __future__ import annotations

import json
import os
import sys
import time
import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from noppl.inpainter import MIGANInpainter
from noppl.pipeline import EraseMode, NopplPipeline

VIDEO_PATH = r"C:\Users\Admin\Downloads\E43A inside the Retail store in USA #2.mp4"
OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "cctv_baselines_5600x.json")


def eval_method(
    name: str,
    preds: list[np.ndarray],
    flows: list[np.ndarray],
    masks: list[np.ndarray],
    core_lats_ms: list[float],
    seg_lats_ms: list[float],
) -> dict:
    h, w = preds[0].shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    k3 = np.ones((3, 3), dtype=np.uint8)

    hole_ewarps, full_ewarps, hole_mads, seam_grads = [], [], [], []
    for t in range(len(preds)):
        g_cur = cv2.cvtColor(preds[t], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_cur, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        ring = cv2.subtract(cv2.dilate(masks[t], k3), cv2.erode(masks[t], k3)) > 0
        if np.any(ring):
            seam_grads.append(float(np.mean(gmag[ring])))

        if t == 0:
            continue
        flow = flows[t - 1]
        warped_prev = cv2.remap(
            preds[t - 1],
            grid_x + flow[..., 0],
            grid_y + flow[..., 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        sq = ((warped_prev.astype(np.float32) - preds[t].astype(np.float32)) / 255.0) ** 2
        full_ewarps.append(float(np.mean(sq) * 1000.0))

        m_bool = masks[t] > 0
        if np.any(m_bool):
            hole_ewarps.append(float(np.mean(sq[m_bool]) * 1000.0))
            hole_mads.append(float(np.mean(np.abs(preds[t][m_bool].astype(np.float32) - preds[t - 1][m_bool].astype(np.float32)))))

    mean_core = float(np.mean(core_lats_ms))
    mean_e2e = float(np.mean(seg_lats_ms)) + mean_core
    return {
        "method": name,
        "hole_e_warp_x1e3": round(float(np.mean(hole_ewarps)), 3),
        "full_e_warp_x1e3": round(float(np.mean(full_ewarps)), 3),
        "hole_temporal_mad": round(float(np.mean(hole_mads)), 2),
        "boundary_seam_grad": round(float(np.mean(seam_grads)), 2),
        "core_ms": round(mean_core, 2),
        "e2e_ms": round(mean_e2e, 2),
        "e2e_fps": round(1000.0 / max(mean_e2e, 0.1), 1),
    }


def main() -> None:
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    proc_h = int(round(640 * src_h / max(1, src_w)))
    if proc_h % 2 != 0:
        proc_h += 1

    START_EVAL = 540
    N_EVAL = 30

    pipe = NopplPipeline(
        mode=EraseMode.ERASE_ALL,
        conf_threshold=0.22,
        enable_shadow_removal=True,
        enable_edge_refinement=True,
        enable_held_object_absorption=True,
        enable_async_migan=True,
        enable_tiled_audit=True,
        tile_audit_interval=4,
        mask_dilate_px=13,
        feather_px=13,
        num_threads=6,
    )

    origs, masks, noppl_preds, noppl_core, seg_lats, flows = [], [], [], [], [], []
    prev_gray = None
    try:
        for i in range(START_EVAL + N_EVAL):
            ok, raw = cap.read()
            if not ok:
                break
            fr = cv2.resize(raw, (640, proc_h), interpolation=cv2.INTER_AREA)
            out, tel, em, _ = pipe.process_frame(fr, return_masks=True)
            if i >= START_EVAL:
                origs.append(fr)
                masks.append(em.copy())
                noppl_preds.append(out)
                seg_lats.append(float(tel.seg_ms))
                noppl_core.append(float(tel.memory_ms + tel.shadow_ms + tel.blend_ms))
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    flows.append(cv2.calcOpticalFlowFarneback(prev_gray, g, None, 0.5, 2, 13, 2, 5, 1.1, 0))
                prev_gray = g
    finally:
        cap.release()
        pipe.close()

    telea_preds, telea_core = [], []
    ns_preds, ns_core = [], []
    for fr, m in zip(origs, masks):
        t0 = time.perf_counter()
        telea_preds.append(cv2.inpaint(fr, m, 3, cv2.INPAINT_TELEA))
        telea_core.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        ns_preds.append(cv2.inpaint(fr, m, 3, cv2.INPAINT_NS))
        ns_core.append((time.perf_counter() - t0) * 1000.0)

    migan = MIGANInpainter(os.path.join(REPO_ROOT, "models", "migan_pipeline_v2.onnx"), num_threads=6)
    migan_preds, migan_core = [], []
    for fr, m in zip(origs, masks):
        t0 = time.perf_counter()
        migan_preds.append(migan.inpaint(fr, m))
        migan_core.append((time.perf_counter() - t0) * 1000.0)

    rows = [
        eval_method("OpenCV Telea (2004)", telea_preds, flows, masks, telea_core, seg_lats),
        eval_method("OpenCV Navier-Stokes (2001)", ns_preds, flows, masks, ns_core, seg_lats),
        eval_method("MI-GAN ONNX (ICCV 2023)", migan_preds, flows, masks, migan_core, seg_lats),
        eval_method("Noppl (Causal CPU Engine)", noppl_preds, flows, masks, noppl_core, seg_lats),
    ]

    payload = {
        "source_video": os.path.basename(VIDEO_PATH),
        "resolution": f"640x{proc_h}",
        "cpu": "AMD Ryzen 5 5600X (6-Core / 12-Thread)",
        "warmup_frames": START_EVAL,
        "eval_frames": len(origs),
        "results": rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

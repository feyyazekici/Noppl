# -*- coding: utf-8 -*-
"""
Generate Noppl's Retail Shelf Occlusion-Clearance Demo GIF (AMD Ryzen 5 5600X CPU).

Accepts `--video <path>` via CLI (no hardcoded local filesystem paths).
To uphold privacy on real store footage, all faces/heads in the left "INPUT FEED" panel
are automatically pixelated & Gaussian-blurred before rendering, while Noppl clears
occluding shoppers on the right panel to expose unobstructed retail shelves.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from noppl.pipeline import EraseMode, NopplPipeline

OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "retail_cctv_5600x.json")

try:
    FONT_TITLE = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 13)
    FONT_HUD = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 11)
except Exception:
    FONT_TITLE = FONT_HUD = ImageFont.load_default()


def _blur_box(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    h, w = img.shape[:2]
    bx1, by1 = max(0, x1), max(0, y1)
    bx2, by2 = min(w, x2), min(h, y2)
    if bx2 - bx1 < 4 or by2 - by1 < 4:
        return
    roi = img[by1:by2, bx1:bx2]
    rh, rw = roi.shape[:2]
    small = cv2.resize(roi, (max(3, rw // 6), max(3, rh // 6)), interpolation=cv2.INTER_LINEAR)
    mosaic = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    img[by1:by2, bx1:bx2] = cv2.GaussianBlur(mosaic, (15, 15), 5)


def anonymize_left_panel(
    frame_bgr: np.ndarray,
    pipe: NopplPipeline,
    frontal_cascade: object | None,
    profile_cascade: object | None,
) -> np.ndarray:
    """Blur all head/face regions of tracked & low-threshold detected people on the display copy."""
    anon = frame_bgr.copy()
    h, w = anon.shape[:2]

    boxes = [tr.bbox for tr in pipe.last_tracks]
    # Low-threshold pass on display frame so even low-confidence distant heads are anonymized
    low_dets, _ = pipe.segmenter.segment_with_objects(frame_bgr, obj_conf_threshold=1.01, conf_override=0.18)  # type: ignore[call-arg]
    boxes.extend(d.bbox for d in low_dets)

    for x1, y1, x2, y2 in boxes:
        bh = max(1, y2 - y1)
        bw = max(1, x2 - x1)
        pad_x = max(5, int(0.10 * bw))
        head_y2 = y1 + max(20, int(0.38 * bh))
        _blur_box(anon, x1 - pad_x, max(0, y1 - 6), min(w, x2 + pad_x), min(h, head_y2))

    if frontal_cascade is not None or profile_cascade is not None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        for casc in (frontal_cascade, profile_cascade):
            if casc is None or casc.empty():
                continue
            faces = casc.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(14, 14))
            for fx, fy, fw, fh in faces:
                _blur_box(anon, fx - 4, fy - 4, fx + fw + 4, fy + fh + 4)

    return anon


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Noppl face-anonymized retail shelf demo GIF")
    p.add_argument("--video", type=str, required=True, help="Path to input retail store video (.mp4)")
    p.add_argument("--start-frame", type=int, default=540)
    p.add_argument("--end-frame", type=int, default=810)
    p.add_argument("--out-gif", type=str, default=os.path.join(REPO_ROOT, "assets", "noppl_retail_demo.gif"))
    p.add_argument("--preview-dir", type=str, default="", help="Optional directory to dump 3 PNG preview frames")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Input video not found: {args.video}")

    cap = cv2.VideoCapture(args.video)
    fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    proc_h = int(round(640 * src_h / max(1, src_w)))
    if proc_h % 2 != 0:
        proc_h += 1

    frontal = None
    profile = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        haar_dir = getattr(cv2.data, "haarcascades", "")
        f_xml = os.path.join(haar_dir, "haarcascade_frontalface_default.xml")
        p_xml = os.path.join(haar_dir, "haarcascade_profileface.xml")
        if os.path.exists(f_xml):
            frontal = cv2.CascadeClassifier(f_xml)
        if os.path.exists(p_xml):
            profile = cv2.CascadeClassifier(p_xml)

    pipe = NopplPipeline(
        mode=EraseMode.ERASE_ALL,
        conf_threshold=0.25,
        seg_stride=2,
        enable_shadow_removal=True,
        enable_edge_refinement=True,
        enable_held_object_absorption=True,
        enable_async_migan=True,
        mask_dilate_px=13,
        feather_px=13,
        num_threads=6,
    )

    PW, PH = 360, 202
    W, H = 744, 268
    pil_frames: list[Image.Image] = []
    span = max(1, args.end_frame - args.start_frame)
    preview_targets = {
        args.start_frame + int(span * 0.10): 1,
        args.start_frame + int(span * 0.50): 2,
        args.start_frame + int(span * 0.90): 3,
    }

    clip_lats, clip_seg, clip_mem, clip_shd, clip_bld, clip_erased = [], [], [], [], [], []
    try:
        for f_idx in range(args.end_frame + 1):
            ok, raw = cap.read()
            if not ok:
                break
            frame = cv2.resize(raw, (640, proc_h), interpolation=cv2.INTER_AREA)
            erased, tel = pipe.process_frame(frame)

            if args.start_frame <= f_idx <= args.end_frame:
                clip_lats.append(tel.total_ms)
                clip_seg.append(tel.seg_ms)
                clip_mem.append(tel.memory_ms)
                clip_shd.append(tel.shadow_ms)
                clip_bld.append(tel.blend_ms)
                clip_erased.append(tel.persons_erased)

                anon_left = anonymize_left_panel(frame, pipe, frontal, profile)
                canvas = np.full((H, W, 3), (18, 24, 36), dtype=np.uint8)
                o_sm = cv2.resize(anon_left, (PW, PH), interpolation=cv2.INTER_AREA)
                p_sm = cv2.resize(erased, (PW, PH), interpolation=cv2.INTER_AREA)
                canvas[34 : 34 + PH, 10 : 10 + PW] = o_sm
                canvas[34 : 34 + PH, 14 + PW : 14 + 2 * PW] = p_sm
                cv2.rectangle(canvas, (10, 34), (10 + PW, 34 + PH), (71, 85, 105), 2)
                cv2.rectangle(canvas, (14 + PW, 34), (14 + 2 * PW, 34 + PH), (34, 197, 94), 2)

                pil_im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                dr = ImageDraw.Draw(pil_im)
                t_sec = f_idx / fps_src
                dr.text((12, 10), f"INPUT (Faces Anonymized, t={t_sec:4.1f}s)", fill=(226, 232, 240), font=FONT_TITLE)
                dr.text((16 + PW, 10), "NOPPL SHELF VIEW (Causal CPU)", fill=(74, 222, 128), font=FONT_TITLE)
                hud = (
                    f"Ryzen 5 5600X CPU | {tel.fps:4.1f} FPS ({tel.total_ms:4.1f}ms) | "
                    f"Apache-2.0 RTMDet-Ins | BG: {tel.bg_coverage_pct:5.1f}% | Cleared: {tel.persons_erased}"
                )
                dr.text((12, 245), hud, fill=(148, 163, 184), font=FONT_HUD)

                if (f_idx - args.start_frame) % 11 == 0:
                    pil_frames.append(pil_im)
                if args.preview_dir and f_idx in preview_targets:
                    os.makedirs(args.preview_dir, exist_ok=True)
                    pil_im.save(os.path.join(args.preview_dir, f"noppl_retail_preview_{preview_targets[f_idx]}.png"))
        worker_cpu_ms = (pipe.migan.total_cpu_ms / max(1, args.end_frame + 1)) if pipe.migan is not None else 0.0
    finally:
        cap.release()
        pipe.close()

    quantized = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im in pil_frames]
    os.makedirs(os.path.dirname(args.out_gif), exist_ok=True)
    quantized[0].save(
        args.out_gif,
        save_all=True,
        append_images=quantized[1:],
        duration=155,
        loop=0,
        optimize=True,
    )

    mean_ms = float(np.mean(clip_lats))
    payload = {
        "scenario": "retail_shelf_occlusion_clearance",
        "segmenter": "RTMDet-Ins-tiny 640x640 (Apache-2.0, seg_stride=2)",
        "processing_resolution": f"640x{proc_h}",
        "clip_window_sec": [round(args.start_frame / fps_src, 1), round(args.end_frame / fps_src, 1)],
        "frames_evaluated": len(clip_lats),
        "cpu": "AMD Ryzen 5 5600X (6-Core / 12-Thread)",
        "mean_main_thread_ms": round(mean_ms, 2),
        "mean_total_cpu_ms": round(mean_ms + worker_cpu_ms, 2),
        "mean_fps": round(1000.0 / max(mean_ms, 0.1), 1),
        "mean_seg_ms": round(float(np.mean(clip_seg)), 2),
        "mean_memory_ms": round(float(np.mean(clip_mem)), 2),
        "mean_shadow_ms": round(float(np.mean(clip_shd)), 2),
        "mean_blend_ms": round(float(np.mean(clip_bld)), 2),
        "mean_shoppers_cleared": round(float(np.mean(clip_erased)), 2),
        "gif_frames": len(quantized),
        "gif_size_kb": round(os.path.getsize(args.out_gif) / 1024.0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

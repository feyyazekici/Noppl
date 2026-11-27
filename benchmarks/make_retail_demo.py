# -*- coding: utf-8 -*-
"""
Generate Noppl's dual real-world Retail Store CCTV Demo GIFs & MP4s on AMD Ryzen 5 5600X CPU:
  1) E43A inside the Retail store in USA #2.mp4 -> Noppl/assets/noppl_retail_demo.gif
  2) HD CCTV Camera video 3MP 4MP iProx CCTV HDCCTVCameras.net retail store.mp4 -> Noppl/assets/noppl_iprox_demo.gif
Both run strictly causally (zero future lookahead) with Amortized Upper-Tile Audit + Stationary Persistence.
"""
from __future__ import annotations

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

SCRATCH_DIR = r"C:\Users\Admin\.gemini\antigravity\brain\04a32824-81ea-4ce1-a2ce-64d2cacf95c8\scratch"
OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "retail_cctv_5600x.json")

try:
    FONT_TITLE = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 13)
    FONT_HUD = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 11)
except Exception:
    FONT_TITLE = FONT_HUD = ImageFont.load_default()


def run_video_demo(
    tag: str,
    video_path: str,
    start_clip: int,
    end_clip: int,
    gif_step: int,
    gif_duration_ms: int,
    out_gif_name: str,
    out_mp4_name: str,
    preview_prefix: str,
    conf_thresh: float = 0.24,
) -> dict:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    proc_h = int(round(640 * src_h / max(1, src_w)))
    if proc_h % 2 != 0:
        proc_h += 1

    pipe = NopplPipeline(
        mode=EraseMode.ERASE_ALL,
        conf_threshold=conf_thresh,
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

    PW, PH = 360, 202
    W, H = 744, 268
    out_gif = os.path.join(REPO_ROOT, "assets", out_gif_name)
    out_mp4 = os.path.join(SCRATCH_DIR, out_mp4_name)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (W, H))

    pil_frames: list[Image.Image] = []
    clip_span = max(1, end_clip - start_clip)
    p1 = start_clip + int(clip_span * 0.10)
    p2 = start_clip + int(clip_span * 0.50)
    p3 = start_clip + int(clip_span * 0.90)
    preview_targets = {p1: 1, p2: 2, p3: 3}

    clip_lats, clip_seg, clip_mem, clip_shd, clip_bld, clip_erased = [], [], [], [], [], []
    try:
        for f_idx in range(end_clip + 1):
            ok, raw = cap.read()
            if not ok:
                break
            frame = cv2.resize(raw, (640, proc_h), interpolation=cv2.INTER_AREA)
            erased, tel = pipe.process_frame(frame)

            if start_clip <= f_idx <= end_clip:
                clip_lats.append(tel.total_ms)
                clip_seg.append(tel.seg_ms)
                clip_mem.append(tel.memory_ms)
                clip_shd.append(tel.shadow_ms)
                clip_bld.append(tel.blend_ms)
                clip_erased.append(tel.persons_erased)

                canvas = np.full((H, W, 3), (18, 24, 36), dtype=np.uint8)
                o_sm = cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)
                p_sm = cv2.resize(erased, (PW, PH), interpolation=cv2.INTER_AREA)
                canvas[34 : 34 + PH, 10 : 10 + PW] = o_sm
                canvas[34 : 34 + PH, 14 + PW : 14 + 2 * PW] = p_sm
                cv2.rectangle(canvas, (10, 34), (10 + PW, 34 + PH), (71, 85, 105), 2)
                cv2.rectangle(canvas, (14 + PW, 34), (14 + 2 * PW, 34 + PH), (34, 197, 94), 2)

                pil_im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                dr = ImageDraw.Draw(pil_im)
                t_sec = f_idx / fps_src
                dr.text((12, 10), f"ORIGINAL CCTV FEED (t={t_sec:4.1f}s)", fill=(226, 232, 240), font=FONT_TITLE)
                dr.text((16 + PW, 10), "NOPPL OUTPUT (Causal CPU Engine)", fill=(74, 222, 128), font=FONT_TITLE)
                hud = (
                    f"Ryzen 5 5600X CPU | {tel.fps:4.1f} FPS ({tel.total_ms:4.1f}ms) | "
                    f"BG: {tel.bg_coverage_pct:5.1f}% | Erased: {tel.persons_erased}/{tel.persons_detected}"
                )
                dr.text((12, 245), hud, fill=(148, 163, 184), font=FONT_HUD)
                writer.write(cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR))

                if (f_idx - start_clip) % gif_step == 0:
                    pil_frames.append(pil_im)
                if f_idx in preview_targets:
                    pil_im.save(os.path.join(SCRATCH_DIR, f"{preview_prefix}_{preview_targets[f_idx]}.png"))
    finally:
        cap.release()
        writer.release()
        pipe.close()

    quantized = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im in pil_frames]
    os.makedirs(os.path.dirname(out_gif), exist_ok=True)
    quantized[0].save(
        out_gif,
        save_all=True,
        append_images=quantized[1:],
        duration=gif_duration_ms,
        loop=0,
        optimize=True,
    )

    mean_ms = float(np.mean(clip_lats))
    return {
        "name": tag,
        "source_video": os.path.basename(video_path),
        "processing_resolution": f"640x{proc_h}",
        "clip_window_sec": [round(start_clip / fps_src, 1), round(end_clip / fps_src, 1)],
        "frames_evaluated": len(clip_lats),
        "cpu": "AMD Ryzen 5 5600X (6-Core / 12-Thread)",
        "mean_total_ms": round(mean_ms, 2),
        "mean_fps": round(1000.0 / max(mean_ms, 0.1), 1),
        "mean_seg_ms": round(float(np.mean(clip_seg)), 2),
        "mean_memory_ms": round(float(np.mean(clip_mem)), 2),
        "mean_shadow_ms": round(float(np.mean(clip_shd)), 2),
        "mean_blend_ms": round(float(np.mean(clip_bld)), 2),
        "mean_shoppers_erased": round(float(np.mean(clip_erased)), 2),
        "gif_frames": len(quantized),
        "gif_size_kb": round(os.path.getsize(out_gif) / 1024.0, 1),
    }


def main() -> None:
    res_e43a = run_video_demo(
        tag="us_retail_e43a",
        video_path=r"C:\Users\Admin\Downloads\E43A inside the Retail store in USA #2.mp4",
        start_clip=540,
        end_clip=810,
        gif_step=11,
        gif_duration_ms=155,
        out_gif_name="noppl_retail_demo.gif",
        out_mp4_name="noppl_retail_demo.mp4",
        preview_prefix="noppl_retail_preview",
        conf_thresh=0.22,
    )
    res_iprox = run_video_demo(
        tag="hd_retail_iprox",
        video_path=r"C:\Users\Admin\Downloads\HD CCTV Camera video 3MP 4MP iProx CCTV HDCCTVCameras.net retail store.mp4",
        start_clip=440,
        end_clip=620,
        gif_step=7,
        gif_duration_ms=160,
        out_gif_name="noppl_iprox_demo.gif",
        out_mp4_name="noppl_iprox_demo.mp4",
        preview_prefix="noppl_iprox_preview",
        conf_thresh=0.24,
    )

    payload = {"benchmarks": [res_e43a, res_iprox]}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

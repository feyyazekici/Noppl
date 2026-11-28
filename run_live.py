# -*- coding: utf-8 -*-
"""
Noppl Live CLI: Webcam / Video / Virtual Camera Person Removal.

Controls:
  [Left Click]  Selective mode: toggle clicked person | Keep-Host mode: lock clicked person as Host
  [1]           ERASE_ALL mode (erase every person in scene)
  [2]           KEEP_HOST mode (keep locked Host, erase anyone entering background)
  [3]           SELECTIVE mode (click people to vanish)
  [c]           Capture current empty frame as clean-plate background (enables detached-limb guard)
  [r]           Reset causal background memory
  [s]           Toggle CIE-LAB cast-shadow removal
  [v]           Toggle split-screen (Original | Noppl)
  [b]           Toggle person bounding-box / track overlay
  [q]           Quit
"""
from __future__ import annotations

import argparse
import os
import sys
import cv2

from noppl.pipeline import EraseMode, NopplPipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Noppl Real-Time Person Removal CLI")
    p.add_argument("--source", type=str, default="0", help="Webcam index (e.g. 0) or path to video file")
    p.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "dshow", "msmf"],
        help="Camera capture backend on Windows (default: auto -> DirectShow first)",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="erase_all",
        choices=["erase_all", "keep_host", "selective"],
        help="Initial erasure mode",
    )
    p.add_argument("--width", type=int, default=640, help="Capture width")
    p.add_argument("--height", type=int, default=480, help="Capture height")
    p.add_argument("--camera-motion", action="store_true", help="Enable sparse Lucas-Kanade background motion stabilization")
    p.add_argument("--no-shadow", action="store_true", help="Disable CIE-LAB cast-shadow removal")
    p.add_argument("--no-migan", action="store_true", help="Disable async MI-GAN ONNX cold-start worker")
    p.add_argument("--no-exposure", action="store_true", help="Disable affine exposure/glare matching")
    p.add_argument("--split", action="store_true", default=True, help="Show Original | Noppl side-by-side")
    p.add_argument("--no-split", dest="split", action="store_false", help="Show output only")
    p.add_argument("--boxes", action="store_true", help="Show Track ID bounding boxes")
    p.add_argument("--virtual-cam", action="store_true", help="Stream output to pyvirtualcam (Zoom/Teams/OBS)")
    p.add_argument("--save-out", type=str, default="", help="Optional path to save output video (.mp4)")
    p.add_argument("--seg-onnx", type=str, default="", help="Optional custom instance-segmentation ONNX path")
    p.add_argument("--seg-stride", type=int, default=0, help="Segmentation stride (0 = auto: 2 on 640 CPU, 1 otherwise)")
    p.add_argument("--threads", type=int, default=6, help="ONNXRuntime intra-op CPU threads")
    return p.parse_args()


def open_capture(src: int | str, width: int, height: int, backend: str = "auto") -> cv2.VideoCapture:
    """Open webcam (preferring CAP_DSHOW on Windows to avoid MSMF freezes) or video file."""
    if not isinstance(src, int):
        return cv2.VideoCapture(src)

    cap: cv2.VideoCapture | None = None
    if os.name == "nt":
        if backend in ("auto", "dshow"):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened() and backend == "auto":
                cap.release()
                cap = cv2.VideoCapture(src)
        elif backend == "msmf":
            cap = cv2.VideoCapture(src, cv2.CAP_MSMF)
    if cap is None:
        cap = cv2.VideoCapture(src)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if (width, height) != (640, 480):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main() -> int:
    args = parse_args()
    mode_map = {
        "erase_all": EraseMode.ERASE_ALL,
        "keep_host": EraseMode.KEEP_HOST,
        "selective": EraseMode.SELECTIVE,
    }

    src: int | str = int(args.source) if args.source.isdigit() else args.source
    print(f"[1/3] Opening camera/source ({args.source}, backend={args.backend})...", flush=True)
    cap = open_capture(src, args.width, args.height, args.backend)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}", file=sys.stderr, flush=True)
        return 1

    print("[2/3] Loading ONNX models (RTMDet-Ins-tiny Apache-2.0 + MI-GAN MIT)...", flush=True)
    pipe = NopplPipeline(
        seg_onnx_path=args.seg_onnx or None,
        seg_stride=args.seg_stride if args.seg_stride > 0 else None,
        mode=mode_map[args.mode],
        enable_shadow_removal=not args.no_shadow,
        enable_async_migan=not args.no_migan,
        enable_exposure_matching=not args.no_exposure,
        camera_motion=args.camera_motion,
        num_threads=args.threads,
    )

    vcam = None
    if args.virtual_cam:
        try:
            import pyvirtualcam  # type: ignore

            vcam = pyvirtualcam.Camera(width=args.width, height=args.height, fps=30)
            print(f"[VirtualCam] Streaming to {vcam.device}", flush=True)
        except ImportError:
            print(
                "[WARN] pyvirtualcam is not installed. Run `pip install pyvirtualcam` "
                "(and install OBS Virtual Camera driver on Windows) to enable Zoom/Teams output.",
                flush=True,
            )

    writer = None
    state = {"split": args.split, "boxes": args.boxes, "frame_w": args.width}
    win_name = "Noppl Live"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        local_x = x % max(1, state["frame_w"]) if state["split"] else x
        tid = pipe.handle_click(local_x, y)
        if tid is not None:
            print(
                f"[Click] Track ID {tid} updated (mode={pipe.mode.value}, "
                f"host={pipe.tracker.host_id}, erased={pipe.tracker.erased_ids})",
                flush=True,
            )

    cv2.setMouseCallback(win_name, on_mouse)
    print(
        "[3/3] Noppl live window ready. Controls: "
        "[1/2/3] Mode | [Click] Toggle/Host | [c] CleanPlate | [r] Reset | "
        "[s] Shadow | [v] Split | [b] Boxes | [q] Quit",
        flush=True,
    )

    first_frame_shown = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if isinstance(src, int) and (frame.shape[1], frame.shape[0]) != (args.width, args.height):
                frame = cv2.resize(frame, (args.width, args.height))
            state["frame_w"] = frame.shape[1]

            erased, tel = pipe.process_frame(frame)
            vis = pipe.draw_hud(frame, erased, tel, split_view=state["split"], show_boxes=state["boxes"])

            if not first_frame_shown:
                cv2.resizeWindow(win_name, min(1280, vis.shape[1]), min(720, vis.shape[0]))
                try:
                    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
                    cv2.imshow(win_name, vis)
                    cv2.waitKey(1)
                    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
                except Exception:
                    pass
                first_frame_shown = True

            if vcam is not None:
                out_rgb = cv2.cvtColor(cv2.resize(erased, (args.width, args.height)), cv2.COLOR_BGR2RGB)
                vcam.send(out_rgb)
                vcam.sleep_until_next_frame()

            if args.save_out:
                if writer is None:
                    os.makedirs(os.path.dirname(os.path.abspath(args.save_out)), exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.save_out, fourcc, 25.0, (vis.shape[1], vis.shape[0]))
                writer.write(vis)

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("1"):
                pipe.mode = EraseMode.ERASE_ALL
                print("[Mode] ERASE_ALL", flush=True)
            elif key == ord("2"):
                pipe.mode = EraseMode.KEEP_HOST
                pipe.tracker.auto_select_host(frame.shape[1], frame.shape[0])
                print(f"[Mode] KEEP_HOST (host_id={pipe.tracker.host_id})", flush=True)
            elif key == ord("3"):
                pipe.mode = EraseMode.SELECTIVE
                print("[Mode] SELECTIVE (click any person box)", flush=True)
            elif key == ord("c"):
                pipe.capture_clean_plate(frame)
                print("[Memory] Clean plate captured & anti-bleed locked.", flush=True)
            elif key == ord("r"):
                pipe.reset_memory()
                print("[Memory] Background memory reset.", flush=True)
            elif key == ord("s"):
                pipe.enable_shadow_removal = not pipe.enable_shadow_removal
                print(f"[Shadow] Cast-shadow removal = {pipe.enable_shadow_removal}", flush=True)
            elif key == ord("v"):
                state["split"] = not state["split"]
            elif key == ord("b"):
                state["boxes"] = not state["boxes"]
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if vcam is not None:
            vcam.close()
        pipe.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

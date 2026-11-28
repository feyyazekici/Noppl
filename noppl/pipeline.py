# -*- coding: utf-8 -*-
"""Noppl End-to-End Real-Time Causal Diminished Reality Pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np

from noppl.inpainter import AsyncMIGANWorker, MIGANInpainter
from noppl.memory import CausalBackgroundMemory
from noppl.models import ensure_model
from noppl.segmenter import ObjectDetection, create_segmenter
from noppl.shadow import CastShadowDetector
from noppl.tracker import PersonTracker, TrackedPerson, bbox_iou


class EraseMode(str, Enum):
    ERASE_ALL = "ERASE_ALL"
    KEEP_HOST = "KEEP_HOST"
    SELECTIVE = "SELECTIVE"


@dataclass
class FrameTelemetry:
    total_ms: float
    seg_ms: float
    memory_ms: float
    shadow_ms: float
    blend_ms: float
    fps: float
    persons_detected: int
    persons_erased: int
    bg_coverage_pct: float
    unseen_hole_pct: float
    migan_jobs: int
    shadow_pixels: int


class NopplPipeline:
    """
    Real-Time Causal Diminished Reality Engine designed for pure CPU execution
    on commodity CPUs (e.g., AMD Ryzen 5 5600X) as well as GPU acceleration.
    """

    def __init__(
        self,
        seg_onnx_path: Optional[str] = None,
        migan_onnx_path: Optional[str] = None,
        yolo_onnx_path: Optional[str] = None,
        mode: EraseMode = EraseMode.ERASE_ALL,
        enable_shadow_removal: bool = True,
        enable_async_migan: bool = True,
        enable_exposure_matching: bool = True,
        enable_held_object_absorption: bool = True,
        enable_edge_refinement: bool = True,
        enable_clean_plate_fg_union: bool = True,
        enable_tiled_audit: Optional[bool] = None,
        tile_audit_interval: int = 6,
        seg_stride: Optional[int] = None,
        camera_motion: bool = False,
        mask_dilate_px: int = 13,
        feather_px: int = 13,
        conf_threshold: float = 0.30,
        num_threads: int = 6,
    ) -> None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        explicit_seg = seg_onnx_path or yolo_onnx_path
        seg_path = explicit_seg or ensure_model(
            os.path.join(base_dir, "models", "rtmdet_ins_tiny_80x80.onnx"),
            "rtmdet_ins_tiny_80x80.onnx",
        )
        default_migan = os.path.join(base_dir, "models", "migan_pipeline_v2.onnx")
        migan_path = migan_onnx_path or (
            ensure_model(default_migan, "migan_pipeline_v2.onnx") if enable_async_migan else default_migan
        )

        self.mode = mode
        self.enable_shadow_removal = enable_shadow_removal
        self.enable_async_migan = enable_async_migan
        self.enable_held_object_absorption = enable_held_object_absorption
        self.enable_edge_refinement = enable_edge_refinement
        self.enable_clean_plate_fg_union = enable_clean_plate_fg_union
        self.tile_audit_interval = max(1, tile_audit_interval)
        self.mask_dilate_px = mask_dilate_px
        self.feather_px = feather_px
        self._frame_idx = 0
        self._tile_toggle = 0

        self.segmenter = create_segmenter(
            model_path=seg_path,
            conf_threshold=conf_threshold,
            num_threads=num_threads,
        )
        on_cuda = "CUDAExecutionProvider" in getattr(self.segmenter, "providers", [])
        if seg_stride is None:
            self.seg_stride = 2 if (not on_cuda and self.segmenter.input_w >= 640) else 1
        else:
            self.seg_stride = max(1, int(seg_stride))

        if enable_tiled_audit is None:
            # Native 640x640 segmenter resolves distant subjects without needing zoomed crops
            self.enable_tiled_audit = self.segmenter.input_w < 640
        else:
            self.enable_tiled_audit = bool(enable_tiled_audit)

        self.tracker = PersonTracker(
            iou_match_threshold=0.25,
            max_missed=8,
            max_stationary_missed=120,
        )
        self.memory = CausalBackgroundMemory(
            ema_alpha=0.04,
            camera_motion=camera_motion,
            exposure_matching=enable_exposure_matching,
        )
        self.shadow_detector = CastShadowDetector()

        self.migan: Optional[MIGANInpainter] = None
        self.async_migan: Optional[AsyncMIGANWorker] = None
        if enable_async_migan and os.path.exists(migan_path):
            self.migan = MIGANInpainter(migan_path, num_threads=1)
            self.async_migan = AsyncMIGANWorker(self.migan, min_interval_sec=0.60)

        k_d = max(3, (mask_dilate_px // 2) * 2 + 1)
        self._k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_d, k_d))
        self._k_bg_guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_d + 10, k_d + 10))
        self._k_migan_hole = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._ema_fps = 40.0
        self.last_tracks: List[TrackedPerson] = []
        self._last_objs: List[ObjectDetection] = []

    def reset_memory(self) -> None:
        self.memory.reset()
        self.tracker.reset()
        self._frame_idx = 0
        self._last_objs = []
        if self.async_migan is not None:
            self.async_migan.reset()

    def capture_clean_plate(self, frame_bgr: np.ndarray) -> None:
        self.memory.capture_clean_plate(frame_bgr)

    def handle_click(self, x: int, y: int) -> Optional[int]:
        """Interactive click handler: sets Host in KEEP_HOST mode, toggles erase in SELECTIVE mode."""
        if self.mode == EraseMode.KEEP_HOST:
            return self.tracker.handle_click(x, y, set_as_host=True)
        if self.mode == EraseMode.ERASE_ALL:
            self.mode = EraseMode.SELECTIVE
        return self.tracker.handle_click(x, y, set_as_host=False)

    def _select_masks(
        self,
        frame_shape: Tuple[int, int],
        tracks: List[TrackedPerson],
        held_objects: Optional[List[ObjectDetection]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        h, w = frame_shape
        all_fg = np.zeros((h, w), dtype=np.uint8)
        erase_mask = np.zeros((h, w), dtype=np.uint8)
        protected_mask = np.zeros((h, w), dtype=np.uint8)

        if self.mode == EraseMode.KEEP_HOST and self.tracker.host_id is None and tracks:
            self.tracker.auto_select_host(w, h)

        erased_count = 0
        for tr in tracks:
            all_fg = cv2.bitwise_or(all_fg, tr.mask)
            should_erase = False
            if self.mode == EraseMode.ERASE_ALL:
                should_erase = True
            elif self.mode == EraseMode.KEEP_HOST:
                should_erase = tr.track_id != self.tracker.host_id
            elif self.mode == EraseMode.SELECTIVE:
                should_erase = tr.track_id in self.tracker.erased_ids

            if should_erase:
                erase_mask = cv2.bitwise_or(erase_mask, tr.mask)
                erased_count += 1
            else:
                protected_mask = cv2.bitwise_or(protected_mask, tr.mask)

        if cv2.countNonZero(erase_mask) > 0:
            erase_mask = cv2.dilate(erase_mask, self._k_dilate)
            if held_objects:
                has_prot = cv2.countNonZero(protected_mask) > 0
                for obj in held_objects:
                    obj_area = max(1, cv2.countNonZero(obj.mask))
                    if cv2.countNonZero(cv2.bitwise_and(erase_mask, obj.mask)) > 0:
                        if has_prot:
                            prot_overlap = cv2.countNonZero(cv2.bitwise_and(protected_mask, obj.mask))
                            if prot_overlap / float(obj_area) >= 0.25:
                                continue
                        obj_dil = cv2.dilate(obj.mask, self._k_dilate)
                        erase_mask = cv2.bitwise_or(erase_mask, obj_dil)
                        all_fg = cv2.bitwise_or(all_fg, obj_dil)

            if cv2.countNonZero(protected_mask) > 0:
                erase_mask[protected_mask > 0] = 0

        if cv2.countNonZero(all_fg) > 0:
            all_fg_guard = cv2.dilate(all_fg, self._k_bg_guard)
        else:
            all_fg_guard = all_fg

        return erase_mask, protected_mask, all_fg_guard, erased_count

    def _fast_cold_start_fallback(self, roi_bgr: np.ndarray, roi_hole_u8: np.ndarray) -> np.ndarray:
        """Ultra-fast (<1 ms) downscaled Telea fill on ROI used only before MI-GAN returns."""
        rh, rw = roi_bgr.shape[:2]
        sw, sh = max(24, rw // 4), max(24, rh // 4)
        small_img = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        small_msk = cv2.resize(roi_hole_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
        filled_small = cv2.inpaint(small_img, small_msk, 3, cv2.INPAINT_TELEA)
        return cv2.resize(filled_small, (rw, rh), interpolation=cv2.INTER_LINEAR)

    def composite_from_masks(
        self,
        frame_bgr: np.ndarray,
        erase_mask: np.ndarray,
        protected_mask: np.ndarray,
        all_fg_guard: np.ndarray,
        erased_count: int = 1,
        detected_count: int = 1,
        seg_ms: float = 0.0,
        t_start: Optional[float] = None,
    ) -> Tuple[np.ndarray, FrameTelemetry, np.ndarray, np.ndarray]:
        """Run Causal Memory + Affine Glare Matching + Shadow/Edge Flood + ROI Composite."""
        if t_start is None:
            t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        t0 = time.perf_counter()
        self.memory.update(frame_bgr, all_fg_guard)
        has_erase = cv2.countNonZero(erase_mask) > 0

        if not has_erase:
            memory_ms = (time.perf_counter() - t0) * 1000.0
            result = frame_bgr.copy()
            shadow_mask = np.zeros((h, w), dtype=np.uint8)
            shadow_ms = 0.0
            blend_ms = 0.0
            shadow_pixels = 0
            unseen_hole_pct = 0.0
        else:
            bx, by, bw, bh = cv2.boundingRect(erase_mask)
            pad = max(self.shadow_detector.halo_radius + 16, 90)
            x1 = max(0, bx - pad)
            y1 = max(0, by - pad // 2)
            x2 = min(w, bx + bw + pad)
            y2 = min(h, by + bh + pad)

            bg_roi, known_roi = self.memory.get_matched_roi(frame_bgr, erase_mask, x1, y1, x2, y2)
            memory_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            shadow_mask = np.zeros((h, w), dtype=np.uint8)
            roi_cur = frame_bgr[y1:y2, x1:x2]
            roi_erase = erase_mask[y1:y2, x1:x2].copy()
            roi_prot = protected_mask[y1:y2, x1:x2] if cv2.countNonZero(protected_mask) > 0 else None

            roi_shadow, edge_extra = self.shadow_detector.expand_mask_roi(
                roi_cur,
                bg_roi,
                known_roi,
                roi_erase,
                roi_prot,
                enable_shadow=self.enable_shadow_removal,
                enable_edges=self.enable_edge_refinement,
            )
            shadow_pixels = cv2.countNonZero(roi_shadow)
            if shadow_pixels > 0:
                shadow_mask[y1:y2, x1:x2] = roi_shadow
                roi_erase = cv2.bitwise_or(roi_erase, roi_shadow)
            if cv2.countNonZero(edge_extra) > 0:
                roi_erase = cv2.bitwise_or(roi_erase, edge_extra)
            if shadow_pixels > 0 or cv2.countNonZero(edge_extra) > 0:
                erase_mask[y1:y2, x1:x2] = roi_erase
            shadow_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            erase_bool = roi_erase > 0
            unseen_hole = erase_bool & (~known_roi)
            unseen_count = int(unseen_hole.sum())
            unseen_hole_pct = 100.0 * unseen_count / float(h * w)

            fill_roi = bg_roi
            if unseen_count > 64:
                fill_roi = bg_roi.copy()
                if self.async_migan is not None:
                    if self.async_migan.can_submit():
                        # Feed MI-GAN clean learned background everywhere known so moving crowds do not bleed
                        migan_img = frame_bgr.copy()
                        bg_known_u8 = (known_roi.astype(np.uint8) * 255)
                        if cv2.countNonZero(bg_known_u8) > 0:
                            migan_roi_view = migan_img[y1:y2, x1:x2]
                            cv2.copyTo(bg_roi, bg_known_u8, migan_roi_view)
                        unseen_full_u8 = np.zeros((h, w), dtype=np.uint8)
                        unseen_full_u8[y1:y2, x1:x2][unseen_hole] = 255
                        unseen_full_u8 = cv2.dilate(unseen_full_u8, self._k_migan_hole)
                        self.async_migan.submit_if_idle(migan_img, unseen_full_u8)
                    cached = self.async_migan.get_cached_fill((h, w))
                    if cached is not None:
                        fill_roi[unseen_hole] = cached[y1:y2, x1:x2][unseen_hole]
                    else:
                        fb = self._fast_cold_start_fallback(roi_cur, roi_erase)
                        fill_roi[unseen_hole] = fb[unseen_hole]
                else:
                    fb = self._fast_cold_start_fallback(roi_cur, roi_erase)
                    fill_roi[unseen_hole] = fb[unseen_hole]

            k_f = max(3, (self.feather_px // 2) * 2 + 1)
            alpha_u8 = cv2.multiply(cv2.GaussianBlur(roi_erase, (k_f, k_f), 0), 1.35)

            result = frame_bgr.copy()
            comp_roi = roi_cur.copy()
            solid = cv2.compare(alpha_u8, 255, cv2.CMP_EQ)
            if cv2.countNonZero(solid) > 0:
                cv2.copyTo(fill_roi, solid, comp_roi)

            band = (alpha_u8 > 0) & (alpha_u8 < 255)
            if np.any(band):
                a = (alpha_u8[band].astype(np.float32) * (1.0 / 255.0))[:, np.newaxis]
                comp_roi[band] = (
                    a * fill_roi[band].astype(np.float32) + (1.0 - a) * roi_cur[band].astype(np.float32)
                ).astype(np.uint8)

            result[y1:y2, x1:x2] = comp_roi
            blend_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        inst_fps = 1000.0 / max(total_ms, 0.1)
        self._ema_fps = 0.85 * self._ema_fps + 0.15 * inst_fps

        telemetry = FrameTelemetry(
            total_ms=round(total_ms, 2),
            seg_ms=round(seg_ms, 2),
            memory_ms=round(memory_ms, 2),
            shadow_ms=round(shadow_ms, 2),
            blend_ms=round(blend_ms, 2),
            fps=round(self._ema_fps, 1),
            persons_detected=detected_count,
            persons_erased=erased_count,
            bg_coverage_pct=round(self.memory.coverage_ratio * 100.0, 1),
            unseen_hole_pct=round(unseen_hole_pct, 2),
            migan_jobs=self.async_migan.completed_jobs if self.async_migan else 0,
            shadow_pixels=shadow_pixels,
        )
        return result, telemetry, erase_mask, shadow_mask

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        return_masks: bool = False,
    ) -> Tuple[np.ndarray, FrameTelemetry] | Tuple[np.ndarray, FrameTelemetry, np.ndarray, np.ndarray]:
        """Process a single live BGR frame end-to-end and return `(erased_bgr, telemetry)`."""
        t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        t0 = time.perf_counter()
        run_seg_now = (self._frame_idx % self.seg_stride == 0)
        if run_seg_now:
            seg_call_idx = self._frame_idx // self.seg_stride
            if self.enable_held_object_absorption:
                dets, objs = self.segmenter.segment_with_objects(frame_bgr)
            else:
                dets, objs = self.segmenter.segment(frame_bgr), []

            # Frame-0 full upper-tile bootstrap + amortized upper-tile discovery for compact (<640) models
            if self.enable_tiled_audit:
                upper_tiles = (
                    (0, 0, int(w * 0.56), int(h * 0.65)),
                    (int(w * 0.44), 0, w, int(h * 0.65)),
                )
                tile_conf = max(0.18, min(0.26, self.segmenter.conf_threshold))
                if seg_call_idx == 0:
                    tiles_to_run = upper_tiles
                elif seg_call_idx % self.tile_audit_interval == 0:
                    tiles_to_run = (upper_tiles[self._tile_toggle],)
                    self._tile_toggle = 1 - self._tile_toggle
                else:
                    tiles_to_run = ()

                for tile_roi in tiles_to_run:
                    tile_dets = self.segmenter.segment_tile(frame_bgr, tile_roi, conf_threshold=tile_conf)
                    for td in tile_dets:
                        if all(bbox_iou(td.bbox, d.bbox) < 0.35 for d in dets):
                            dets.append(td)

            tracks = self.tracker.update(frame_bgr, dets)
            self._last_objs = objs
            if not self.memory.locked_clean_plate:
                for tr in tracks:
                    if (
                        tr.missed_frames == 0
                        and tr.age >= 5
                        and (tr.velocity[0] * tr.velocity[0] + tr.velocity[1] * tr.velocity[1]) < 2.25
                    ):
                        self.memory.purge_contaminated_mask(frame_bgr, tr.mask, dilate_kernel=self._k_dilate)
        else:
            tracks = self.tracker.step_interpolated(w, h)
            objs = self._last_objs

        self._frame_idx += 1
        self.last_tracks = tracks
        erase_mask, protected_mask, all_fg_guard, erased_count = self._select_masks((h, w), tracks, objs)

        # In ERASE_ALL with a locked clean plate, catch detached chair-gap knees or close-up border limbs
        if (
            self.mode == EraseMode.ERASE_ALL
            and self.enable_clean_plate_fg_union
            and self.memory.locked_clean_plate
        ):
            bg_full, known_full = self.memory.get_matched_background(frame_bgr, erase_mask)
            fg_extra = self.shadow_detector.detect_locked_plate_foreground(
                frame_bgr, bg_full, known_full, erase_mask
            )
            if cv2.countNonZero(fg_extra) > 0:
                erase_mask = cv2.bitwise_or(erase_mask, fg_extra)
                all_fg_guard = cv2.bitwise_or(all_fg_guard, fg_extra)
                if erased_count == 0:
                    erased_count = 1

        seg_ms = (time.perf_counter() - t0) * 1000.0

        result, telemetry, final_erase, shadow_mask = self.composite_from_masks(
            frame_bgr=frame_bgr,
            erase_mask=erase_mask,
            protected_mask=protected_mask,
            all_fg_guard=all_fg_guard,
            erased_count=erased_count,
            detected_count=len(tracks),
            seg_ms=seg_ms,
            t_start=t_start,
        )
        if return_masks:
            return result, telemetry, final_erase, shadow_mask
        return result, telemetry

    def draw_hud(
        self,
        original_bgr: np.ndarray,
        erased_bgr: np.ndarray,
        tel: FrameTelemetry,
        split_view: bool = False,
        show_boxes: bool = False,
    ) -> np.ndarray:
        """Render clean engineering telemetry overlay and optional side-by-side comparison."""
        vis = erased_bgr.copy()
        if show_boxes:
            for tr in self.last_tracks:
                if tr.missed_frames > 0:
                    continue
                x1, y1, x2, y2 = tr.bbox
                is_host = self.mode == EraseMode.KEEP_HOST and tr.track_id == self.tracker.host_id
                is_erased = (
                    self.mode == EraseMode.ERASE_ALL
                    or (self.mode == EraseMode.KEEP_HOST and not is_host)
                    or (self.mode == EraseMode.SELECTIVE and tr.track_id in self.tracker.erased_ids)
                )
                col = (50, 220, 90) if is_host else ((40, 80, 240) if is_erased else (220, 180, 50))
                tag = f"ID:{tr.track_id} {'HOST' if is_host else ('ERASED' if is_erased else 'KEEP')}"
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cv2.putText(vis, tag, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)

        if split_view:
            left = original_bgr.copy()
            cv2.putText(left, "ORIGINAL LIVE FEED", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(vis, f"NOPPL ({self.mode.value})", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 130), 2, cv2.LINE_AA)
            vis = np.hstack([left, vis])

        h, w = vis.shape[:2]
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, h - 34), (w, h), (15, 20, 30), -1)
        cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0, vis)
        hud_txt = (
            f"Noppl | {self.mode.value} | {tel.fps:4.1f} FPS ({tel.total_ms:.1f}ms: "
            f"Seg {tel.seg_ms:.1f} + Mem {tel.memory_ms:.1f} + Shd {tel.shadow_ms:.1f}) | "
            f"BG:{tel.bg_coverage_pct:.0f}% | Erased:{tel.persons_erased}/{tel.persons_detected}"
        )
        cv2.putText(vis, hud_txt, (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 235, 250), 1, cv2.LINE_AA)
        return vis

    def close(self) -> None:
        if self.async_migan is not None:
            self.async_migan.close()

# -*- coding: utf-8 -*-
"""Unit & integration tests for Noppl (stdlib unittest)."""
from __future__ import annotations

import os
import sys
import time
import unittest
import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from noppl.inpainter import MIGANInpainter
from noppl.memory import CausalBackgroundMemory
from noppl.models import ensure_model
from noppl.pipeline import EraseMode, NopplPipeline
from noppl.segmenter import ATTACHABLE_CLASS_IDS, PersonDetection, YOLO11PersonSegmenter
from noppl.shadow import CastShadowDetector
from noppl.tracker import PersonTracker


class TestNoppl(unittest.TestCase):
    YOLO_PATH = os.path.join(REPO_ROOT, "models", "yolo11n-seg.onnx")
    MIGAN_PATH = os.path.join(REPO_ROOT, "models", "migan_pipeline_v2.onnx")

    def test_01_segmenter_loads_and_runs(self) -> None:
        seg = YOLO11PersonSegmenter(self.YOLO_PATH, num_threads=4)
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        dets = seg.segment(frame)
        self.assertIsInstance(dets, list)

    def test_02_tracker_persistence_host_and_click(self) -> None:
        tracker = PersonTracker(iou_match_threshold=0.25, max_missed=5)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        m1 = np.zeros((240, 320), dtype=np.uint8)
        m1[40:200, 100:220] = 255
        m2 = np.zeros((240, 320), dtype=np.uint8)
        m2[60:180, 20:70] = 255

        tracks = tracker.update(
            frame,
            [
                PersonDetection(bbox=(100, 40, 220, 200), confidence=0.92, mask=m1),
                PersonDetection(bbox=(20, 60, 70, 180), confidence=0.81, mask=m2),
            ],
        )
        self.assertEqual(len(tracks), 2)
        host_id = tracker.auto_select_host(320, 240)
        self.assertEqual(host_id, 1)

        for _ in range(3):
            kept = tracker.update(frame, [])
        self.assertEqual(len(kept), 2)

        clicked = tracker.handle_click(45, 110, set_as_host=False)
        self.assertEqual(clicked, 2)
        self.assertIn(2, tracker.erased_ids)

    def test_03_causal_memory_exposure_and_camera_motion(self) -> None:
        mem = CausalBackgroundMemory(ema_alpha=0.05, camera_motion=False, exposure_matching=True)
        bg = np.zeros((160, 200, 3), dtype=np.uint8)
        for y in range(160):
            bg[y, :] = (70 + y // 3, 95, 120)
        fg = np.zeros((160, 200), dtype=np.uint8)
        mem.update(bg, fg)

        bright_bg = np.clip(bg.astype(np.float32) * 1.20, 0, 255).astype(np.uint8)
        erase = np.zeros((160, 200), dtype=np.uint8)
        erase[40:120, 70:130] = 255
        matched, known = mem.get_matched_background(bright_bg, erase)
        self.assertTrue(np.all(known))

        mae_unmatched = float(np.mean(np.abs(bg[40:120, 70:130].astype(np.float32) - bright_bg[40:120, 70:130])))
        mae_matched = float(np.mean(np.abs(matched[40:120, 70:130].astype(np.float32) - bright_bg[40:120, 70:130])))
        self.assertLess(mae_matched, mae_unmatched * 0.35)

        mem_cam = CausalBackgroundMemory(camera_motion=True, exposure_matching=False)
        rng = np.random.default_rng(42)
        textured = rng.integers(30, 220, (160, 200, 3), dtype=np.uint8)
        mem_cam.update(textured, fg)
        M = np.float32([[1, 0, 3.0], [0, 1, 1.5]])
        shifted = cv2.warpAffine(textured, M, (200, 160))
        mem_cam.update(shifted, fg)
        self.assertGreater(mem_cam.coverage_ratio, 0.85)

    def test_04_cast_shadow_detector_recalls_shadow_and_rejects_color_object(self) -> None:
        det = CastShadowDetector()
        bg = np.full((240, 320, 3), (125, 145, 165), dtype=np.uint8)
        bg_known = np.ones((240, 320), dtype=bool)

        erase_mask = np.zeros((240, 320), dtype=np.uint8)
        erase_mask[70:180, 120:170] = 255

        protected_mask = np.zeros((240, 320), dtype=np.uint8)
        protected_mask[80:180, 60:105] = 255

        cur = bg.copy()
        shadow_gt = np.zeros((240, 320), dtype=bool)
        shadow_gt[145:185, 170:215] = True
        cur[shadow_gt] = np.clip(bg[shadow_gt].astype(np.float32) * 0.62, 0, 255).astype(np.uint8)
        cur[90:130, 175:205] = (30, 35, 225)
        cur[145:175, 70:100] = np.clip(bg[145:175, 70:100].astype(np.float32) * 0.60, 0, 255).astype(np.uint8)

        sh_mask = det.detect_cast_shadow(cur, bg, bg_known, erase_mask, protected_mask)
        recall = float(np.mean(sh_mask[shadow_gt] > 0))
        self.assertGreater(recall, 0.70)
        self.assertEqual(int(np.count_nonzero(sh_mask[90:130, 175:205])), 0)
        self.assertEqual(int(np.count_nonzero(sh_mask[protected_mask > 0])), 0)

    def test_05_migan_inpainter_runs_with_correct_mask_contract(self) -> None:
        inp = MIGANInpainter(self.MIGAN_PATH, num_threads=4)
        img = np.full((240, 320, 3), 135, dtype=np.uint8)
        hole = np.zeros((240, 320), dtype=np.uint8)
        hole[60:180, 110:200] = 255
        out = inp.inpaint(img, hole)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_06_pipeline_end_to_end_modes(self) -> None:
        pipe = NopplPipeline(
            yolo_onnx_path=self.YOLO_PATH,
            migan_onnx_path=self.MIGAN_PATH,
            enable_async_migan=False,
            num_threads=4,
        )
        try:
            frame = np.full((480, 640, 3), 110, dtype=np.uint8)
            for mode in (EraseMode.ERASE_ALL, EraseMode.KEEP_HOST, EraseMode.SELECTIVE):
                pipe.mode = mode
                out, tel = pipe.process_frame(frame)
                self.assertEqual(out.shape, frame.shape)
                self.assertGreater(tel.fps, 0.0)
        finally:
            pipe.close()

    def test_07_affine_exposure_handles_strong_backlight_and_clipped_highlights(self) -> None:
        mem = CausalBackgroundMemory(camera_motion=False, exposure_matching=True)
        bg = np.full((240, 320, 3), (110, 125, 135), dtype=np.uint8)
        bg[:55, 80:240] = 250
        mem.capture_clean_plate(bg)

        bright = np.clip(bg.astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
        erase = np.zeros((240, 320), dtype=np.uint8)
        erase[60:220, 90:230] = 255

        matched, _ = mem.get_matched_roi(bright, erase, 0, 0, 320, 240)
        mae_unmatched = float(np.mean(np.abs(bg[70:210, 100:220].astype(np.float32) - bright[70:210, 100:220])))
        mae_matched = float(np.mean(np.abs(matched[70:210, 100:220].astype(np.float32) - bright[70:210, 100:220])))
        self.assertLess(mae_matched, mae_unmatched * 0.25)

    def test_08_cast_shadow_fast_on_large_closeup_mask(self) -> None:
        det = CastShadowDetector()
        bg = np.full((480, 640, 3), (125, 140, 150), dtype=np.uint8)
        bg_known = np.ones((480, 640), dtype=bool)
        erase = np.zeros((480, 640), dtype=np.uint8)
        erase[40:475, 80:560] = 255
        cur = bg.copy()
        cur[180:460, 560:610] = np.clip(bg[180:460, 560:610].astype(np.float32) * 0.65, 0, 255).astype(np.uint8)

        det.detect_cast_shadow_roi(cur, bg, bg_known, erase)
        t0 = time.perf_counter()
        out = det.detect_cast_shadow_roi(cur, bg, bg_known, erase)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(out.shape, (480, 640))
        self.assertLess(dt_ms, 8.0)

    def test_09_held_object_attachment_excludes_furniture_and_edge_refinement(self) -> None:
        self.assertIn(67, ATTACHABLE_CLASS_IDS)
        self.assertIn(41, ATTACHABLE_CLASS_IDS)
        self.assertNotIn(56, ATTACHABLE_CLASS_IDS)
        self.assertNotIn(62, ATTACHABLE_CLASS_IDS)

        det = CastShadowDetector()
        bg = np.full((240, 320, 3), (130, 145, 160), dtype=np.uint8)
        known = np.ones((240, 320), dtype=bool)
        erase = np.zeros((240, 320), dtype=np.uint8)
        erase[60:210, 80:160] = 255
        cur = bg.copy()
        cur[95:140, 160:182] = (20, 20, 25)
        cur[20:50, 260:290] = (25, 25, 30)

        extra = det.refine_foreground_edges_roi(cur, bg, known, erase)
        self.assertGreater(float(np.mean(extra[100:135, 162:180] > 0)), 0.70)
        self.assertEqual(int(np.count_nonzero(extra[20:50, 260:290])), 0)

    def test_10_affine_veiling_glare_and_locked_plate_chair_gap_knee(self) -> None:
        # 1) Affine matching: +25% multiplicative gain + +28 additive veiling glare on textured wall
        mem = CausalBackgroundMemory(camera_motion=False, exposure_matching=True)
        rng = np.random.default_rng(7)
        bg = rng.integers(55, 145, (240, 320, 3), dtype=np.uint8)
        mem.capture_clean_plate(bg)

        glared = np.clip(bg.astype(np.float32) * 1.25 + 28.0, 0, 255).astype(np.uint8)
        erase = np.zeros((240, 320), dtype=np.uint8)
        erase[60:200, 90:220] = 255
        matched, _ = mem.get_matched_roi(glared, erase, 0, 0, 320, 240)
        mae_raw = float(np.mean(np.abs(bg[70:190, 100:210].astype(np.float32) - glared[70:190, 100:210])))
        mae_aff = float(np.mean(np.abs(matched[70:190, 100:210].astype(np.float32) - glared[70:190, 100:210])))
        self.assertLess(mae_aff, mae_raw * 0.25)

        # 2) Locked-plate detached foreground guard catches chair-gap knee outside YOLO mask
        det = CastShadowDetector()
        cur = bg.copy()
        knee_box = (180, 185, 210, 215)  # 30x30 detached limb far from person_erase
        cur[knee_box[1]:knee_box[3], knee_box[0]:knee_box[2]] = (20, 22, 26)
        existing_erase = np.zeros((240, 320), dtype=np.uint8)
        existing_erase[20:140, 30:100] = 255
        fg_extra = det.detect_locked_plate_foreground(cur, bg, np.ones((240, 320), dtype=bool), existing_erase)
        self.assertGreater(float(np.mean(fg_extra[188:212, 183:207] > 0)), 0.70)

    def test_11_tiled_audit_and_stationary_persistence(self) -> None:
        # 1) Stationary track stays alive past max_missed while appearance matches, drops once gone
        tracker = PersonTracker(iou_match_threshold=0.25, max_missed=5, max_stationary_missed=60)
        bg = np.full((240, 320, 3), 185, dtype=np.uint8)
        frame_person = bg.copy()
        frame_person[40:140, 200:250] = (30, 35, 45)
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[40:140, 200:250] = 255
        tracker.update(frame_person, [PersonDetection(bbox=(200, 40, 250, 140), confidence=0.60, mask=mask)])

        # Misses 20 frames while stationary person pixels remain unchanged
        for _ in range(20):
            kept = tracker.update(frame_person, [])
        self.assertEqual(len(kept), 1)

        # Now person leaves -> pixels return to background -> expires once normal max_missed elapses
        tracker_quick = PersonTracker(iou_match_threshold=0.25, max_missed=4, max_stationary_missed=60)
        tracker_quick.update(frame_person, [PersonDetection(bbox=(200, 40, 250, 140), confidence=0.60, mask=mask)])
        for _ in range(6):
            gone = tracker_quick.update(bg, [])
        self.assertEqual(len(gone), 0)

        # 2) segment_tile maps ROI coordinates cleanly into full frame shape
        seg = YOLO11PersonSegmenter(self.YOLO_PATH, num_threads=4)
        tile_dets = seg.segment_tile(frame_person, (160, 0, 320, 180))
        self.assertIsInstance(tile_dets, list)

    def test_12_no_premature_baking_on_missed_crowd_frame(self) -> None:
        mem = CausalBackgroundMemory(ema_alpha=0.05, camera_motion=False, exposure_matching=False)
        bg = np.full((160, 200, 3), (170, 175, 180), dtype=np.uint8)
        fg_crowd = np.zeros((160, 200), dtype=np.uint8)
        fg_crowd[20:100, 20:60] = 255  # Another tracked shopper present -> occupied scene

        # Simulate a missed person at (120:170, 40:120) on frame 0 and frame 1
        missed_frame = bg.copy()
        missed_frame[40:120, 120:170] = (25, 30, 35)
        for _ in range(3):
            mem.update(missed_frame, fg_crowd)
        self.assertLess(float(np.max(mem.confidence[40:120, 120:170])), 0.35)

        # Shopper leaves -> background immediately resets and requires ~6 stable frames to verify
        mem.update(bg, fg_crowd)
        self.assertLess(float(np.max(mem.confidence[40:120, 120:170])), 0.35)
        for _ in range(5):
            mem.update(bg, fg_crowd)
        self.assertTrue(bool(np.all(mem.confidence[40:120, 120:170] >= 0.35)))

        # Once verified clean plate, a 2-frame missed shopper must NOT corrupt bg_frame
        mem.update(missed_frame, fg_crowd)
        mem.update(missed_frame, fg_crowd)
        mae = float(np.mean(np.abs(mem.bg_frame[40:120, 120:170] - bg[40:120, 120:170].astype(np.float32))))
        self.assertLess(mae, 1.0)

    def test_13_self_healing_decontamination_purges_baked_stationary_person(self) -> None:
        mem = CausalBackgroundMemory(ema_alpha=0.05, camera_motion=False, exposure_matching=False)
        clean_bg = np.full((160, 200, 3), (185, 190, 195), dtype=np.uint8)
        person_frame = clean_bg.copy()
        person_frame[30:130, 80:130] = (25, 28, 32)
        person_mask = np.zeros((160, 200), dtype=np.uint8)
        person_mask[30:130, 80:130] = 255
        empty_fg = np.zeros((160, 200), dtype=np.uint8)

        # Case 1: Person over clean background -> distinct pixels, should NOT purge clean background
        mem.update(clean_bg, empty_fg)
        self.assertFalse(mem.purge_contaminated_mask(person_frame, person_mask))
        self.assertTrue(bool(np.all(mem.confidence[30:130, 80:130] >= 0.35)))

        # Case 2: Baked stationary person in background memory -> purges confidence back to 0.0
        mem_baked = CausalBackgroundMemory(ema_alpha=0.05, camera_motion=False, exposure_matching=False)
        mem_baked.update(person_frame, empty_fg)
        self.assertTrue(bool(np.all(mem_baked.confidence[30:130, 80:130] >= 0.35)))
        self.assertTrue(mem_baked.purge_contaminated_mask(person_frame, person_mask))
        self.assertEqual(float(np.max(mem_baked.confidence[30:130, 80:130])), 0.0)

    def test_14_ensure_model_returns_existing_path(self) -> None:
        resolved = ensure_model(self.YOLO_PATH, "yolo11n-seg.onnx")
        self.assertEqual(resolved, self.YOLO_PATH)


if __name__ == "__main__":
    unittest.main()

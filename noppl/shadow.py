# -*- coding: utf-8 -*-
"""Glare-Immune 0.35x CIE-LAB Cast-Shadow Expansion & Full-ROI Connected Held-Object Flood."""
from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np


class CastShadowDetector:
    """
    Detects moving cast shadows anchored to erased foreground masks using physical
    illumination invariance in CIE-LAB color space (Horprasert 1999 / Cucchiara 2003),
    and floods connected foreground objects/edges (e.g., tilted handheld phone) across the ROI.
    """

    def __init__(
        self,
        halo_radius: int = 50,
        alpha_min: float = 0.40,
        alpha_max: float = 0.93,
        min_l_drop: float = 5.5,
        max_chroma_dist: float = 11.0,
    ) -> None:
        self.halo_radius = halo_radius
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.min_l_drop = min_l_drop
        self.max_chroma_dist = max_chroma_dist

        # Full-resolution kernels (used when max(rh, rw) < 200)
        k_size = max(7, (halo_radius // 2) * 2 + 1)
        self._k_halo_1x = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        self._k_close_1x = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._k_open_1x = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k_touch_1x = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self._k_penumbra_1x = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

        # Fast 0.35x kernels (used when max(rh, rw) >= 200)
        self._k_halo_ds = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self._k_close_ds = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k_open_ds = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k_touch_ds = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._k_penumbra_ds = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def _filter_connected_to_border(
        self, cand_u8: np.ndarray, border: np.ndarray, min_area: int
    ) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
        if num_labels <= 1:
            return np.zeros_like(cand_u8)
        kept = np.zeros_like(cand_u8)
        touch_labels = set(np.unique(labels[border])) - {0}
        for lbl in touch_labels:
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
                kept[labels == lbl] = 255
        return kept

    def expand_mask_roi(
        self,
        roi_cur: np.ndarray,
        roi_bg: np.ndarray,
        roi_known: np.ndarray,
        roi_erase: np.ndarray,
        roi_protected: np.ndarray | None = None,
        enable_shadow: bool = True,
        enable_edges: bool = True,
        edge_diff_thresh: float = 44.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute `(shadow_mask, edge_mask)` inside ROI in a single shared 0.35x pass.
        Excludes blown-out ceiling glare (>=235) and allows connected held-object flooding across the ROI.
        """
        rh, rw = roi_cur.shape[:2]
        empty = np.zeros((rh, rw), dtype=np.uint8)
        if (not enable_shadow and not enable_edges) or cv2.countNonZero(roi_erase) == 0 or not np.any(roi_known):
            return empty, empty.copy()

        downscale = max(rh, rw) >= 200
        if downscale:
            sw, sh = max(24, int(round(rw * 0.35))), max(24, int(round(rh * 0.35)))
            cur = cv2.resize(roi_cur, (sw, sh), interpolation=cv2.INTER_AREA)
            bg = cv2.resize(roi_bg, (sw, sh), interpolation=cv2.INTER_AREA)
            known = cv2.resize(roi_known.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            erase = cv2.resize(roi_erase, (sw, sh), interpolation=cv2.INTER_NEAREST)
            prot = cv2.resize(roi_protected, (sw, sh), interpolation=cv2.INTER_NEAREST) if roi_protected is not None else None
            k_halo, k_open, k_close, k_touch, k_pen = (
                self._k_halo_ds, self._k_open_ds, self._k_close_ds, self._k_touch_ds, self._k_penumbra_ds
            )
            min_sh_area, min_ed_area = 10, 10
        else:
            cur, bg, known, erase, prot = roi_cur, roi_bg, roi_known, roi_erase, roi_protected
            k_halo, k_open, k_close, k_touch, k_pen = (
                self._k_halo_1x, self._k_open_1x, self._k_close_1x, self._k_touch_1x, self._k_penumbra_1x
            )
            min_sh_area, min_ed_area = 45, 35

        # Glare exclusion: blown-out ceiling lamp highlights (>=235) never generate fake shadows/edges
        cur_gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        not_glare = (cur_gray < 235) & (bg_gray < 235)

        person_border = cv2.dilate(erase, k_touch) > 0
        sh_ds = np.zeros(cur.shape[:2], dtype=np.uint8)
        ed_ds = np.zeros(cur.shape[:2], dtype=np.uint8)

        # 1. Glare-immune CIE-LAB cast shadow expansion
        if enable_shadow:
            halo = (cv2.dilate(erase, k_halo, iterations=2) > 0) & (erase == 0) & known & not_glare
            if prot is not None:
                halo &= prot == 0
            if np.any(halo):
                lab_cur = cv2.cvtColor(cur, cv2.COLOR_BGR2LAB).astype(np.float32)
                lab_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
                l_cur, l_bg = lab_cur[:, :, 0], lab_bg[:, :, 0]
                alpha = l_cur / (l_bg + 1.0)
                l_drop = l_bg - l_cur
                chroma_dist = np.hypot(lab_cur[:, :, 1] - lab_bg[:, :, 1], lab_cur[:, :, 2] - lab_bg[:, :, 2])
                cand = (
                    halo
                    & (l_bg > 24.0)
                    & (alpha >= self.alpha_min)
                    & (alpha <= self.alpha_max)
                    & (l_drop >= self.min_l_drop)
                    & (chroma_dist <= self.max_chroma_dist)
                )
                cand_u8 = cand.astype(np.uint8) * 255
                if cv2.countNonZero(cand_u8) > 0:
                    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_OPEN, k_open)
                    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, k_close)
                    sh_ds = self._filter_connected_to_border(cand_u8, person_border, min_sh_area)
                    if cv2.countNonZero(sh_ds) > 0:
                        sh_ds = cv2.dilate(sh_ds, k_pen)
                        if prot is not None:
                            sh_ds[prot > 0] = 0

        # 2. Full-ROI connected foreground / handheld-object flood touching person_border
        if enable_edges:
            combined_erase = cv2.bitwise_or(erase, sh_ds) if cv2.countNonZero(sh_ds) > 0 else erase
            search_zone = (combined_erase == 0) & known & not_glare
            if prot is not None:
                search_zone &= prot == 0
            if np.any(search_zone):
                bgr_diff = np.max(cv2.absdiff(cur, bg), axis=2).astype(np.float32)
                cand_u8 = (search_zone & (bgr_diff >= edge_diff_thresh)).astype(np.uint8) * 255
                if cv2.countNonZero(cand_u8) > 0:
                    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, k_close)
                    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_OPEN, k_open)
                    ed_ds = self._filter_connected_to_border(cand_u8, person_border, min_ed_area)
                    if cv2.countNonZero(ed_ds) > 0:
                        ed_ds = cv2.dilate(ed_ds, k_open)
                        if prot is not None:
                            ed_ds[prot > 0] = 0

        if downscale:
            sh_out = (
                np.where(cv2.resize(sh_ds, (rw, rh), interpolation=cv2.INTER_LINEAR) >= 127, 255, 0).astype(np.uint8)
                if cv2.countNonZero(sh_ds) > 0
                else empty
            )
            ed_out = (
                np.where(cv2.resize(ed_ds, (rw, rh), interpolation=cv2.INTER_LINEAR) >= 127, 255, 0).astype(np.uint8)
                if cv2.countNonZero(ed_ds) > 0
                else empty.copy()
            )
            if roi_protected is not None:
                prot_mask = roi_protected > 0
                sh_out[prot_mask] = 0
                ed_out[prot_mask] = 0
            return sh_out, ed_out

        return sh_ds, ed_ds

    def detect_locked_plate_foreground(
        self,
        frame_bgr: np.ndarray,
        bg_bgr: np.ndarray,
        bg_known: np.ndarray,
        existing_erase: np.ndarray,
        diff_thresh: float = 36.0,
    ) -> np.ndarray:
        """
        Catch detached partial limbs (e.g. chair-gap knees or close-up forearms at frame borders)
        outside `existing_erase` when a clean plate is explicitly locked in ERASE_ALL mode.
        Runs at 0.35x in <0.6 ms CPU.
        """
        h, w = frame_bgr.shape[:2]
        sw, sh = max(24, int(round(w * 0.35))), max(24, int(round(h * 0.35)))
        cur = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        bg = cv2.resize(bg_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        known = cv2.resize(bg_known.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        erase = cv2.resize(existing_erase, (sw, sh), interpolation=cv2.INTER_NEAREST)

        cur_gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        not_glare = (cur_gray < 235) & (bg_gray < 235)

        bgr_diff = np.max(cv2.absdiff(cur, bg), axis=2).astype(np.float32)
        cand_u8 = ((erase == 0) & known & not_glare & (bgr_diff >= diff_thresh)).astype(np.uint8) * 255
        if cv2.countNonZero(cand_u8) == 0:
            return np.zeros((h, w), dtype=np.uint8)

        cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_OPEN, self._k_open_ds)
        cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, self._k_close_ds)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
        kept = np.zeros_like(cand_u8)
        for lbl in range(1, num_labels):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= 18:
                kept[labels == lbl] = 255
        if cv2.countNonZero(kept) == 0:
            return np.zeros((h, w), dtype=np.uint8)

        kept = cv2.dilate(kept, self._k_close_ds)
        up = cv2.resize(kept, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.where(up >= 127, 255, 0).astype(np.uint8)

    def detect_cast_shadow_roi(
        self,
        roi_cur: np.ndarray,
        roi_bg: np.ndarray,
        roi_known: np.ndarray,
        roi_erase: np.ndarray,
        roi_protected: np.ndarray | None = None,
    ) -> np.ndarray:
        """Detect cast-shadow mask inside a cropped ROI."""
        sh, _ = self.expand_mask_roi(
            roi_cur, roi_bg, roi_known, roi_erase, roi_protected, enable_shadow=True, enable_edges=False
        )
        return sh

    def refine_foreground_edges_roi(
        self,
        roi_cur: np.ndarray,
        roi_bg: np.ndarray,
        roi_known: np.ndarray,
        roi_erase: np.ndarray,
        roi_protected: np.ndarray | None = None,
        diff_thresh: float = 38.0,
    ) -> np.ndarray:
        """Absorb contiguous high-contrast edge slivers or non-COCO handheld items adjacent to `roi_erase`."""
        _, ed = self.expand_mask_roi(
            roi_cur,
            roi_bg,
            roi_known,
            roi_erase,
            roi_protected,
            enable_shadow=False,
            enable_edges=True,
            edge_diff_thresh=diff_thresh,
        )
        return ed

    def detect_cast_shadow(
        self,
        frame_bgr: np.ndarray,
        bg_bgr: np.ndarray,
        bg_known: np.ndarray,
        erase_mask: np.ndarray,
        protected_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Return a binary uint8 mask (0/255) of cast-shadow pixels belonging to `erase_mask`.
        Any pixels inside `protected_mask` are strictly excluded.
        """
        h, w = frame_bgr.shape[:2]
        if cv2.countNonZero(erase_mask) == 0 or not np.any(bg_known):
            return np.zeros((h, w), dtype=np.uint8)

        x, y, bw, bh = cv2.boundingRect(erase_mask)
        pad = self.halo_radius + 10
        y1 = max(0, y - pad // 2)
        y2 = min(h, y + bh + pad)
        x1 = max(0, x - pad)
        x2 = min(w, x + bw + pad)

        roi_prot = protected_mask[y1:y2, x1:x2] if protected_mask is not None else None
        kept = self.detect_cast_shadow_roi(
            frame_bgr[y1:y2, x1:x2],
            bg_bgr[y1:y2, x1:x2],
            bg_known[y1:y2, x1:x2],
            erase_mask[y1:y2, x1:x2],
            roi_prot,
        )
        out = np.zeros((h, w), dtype=np.uint8)
        out[y1:y2, x1:x2] = kept
        return out

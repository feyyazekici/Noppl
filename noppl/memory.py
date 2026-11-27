# -*- coding: utf-8 -*-
"""Causal Clean-Plate Background Memory with Anti-Bleed Lock & Affine Exposure + Veiling-Glare Matching."""
from __future__ import annotations

from typing import Optional, Tuple
import cv2
import numpy as np


class CausalBackgroundMemory:
    """
    Maintains a causal per-pixel background estimate strictly from past & current
    unoccluded observations (zero future-frame lookahead) using SIMD OpenCV operations.
    Supports affine illumination + veiling-glare compensation (`a * bg + b`).
    """

    DS_W = 160
    DS_H = 120

    def __init__(
        self,
        ema_alpha: float = 0.04,
        camera_motion: bool = False,
        exposure_matching: bool = True,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.camera_motion = camera_motion
        self.exposure_matching = exposure_matching

        self.bg_frame: Optional[np.ndarray] = None
        self.confidence: Optional[np.ndarray] = None
        self._bg_u8: Optional[np.ndarray] = None
        self._bg_ds: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._ema_a: Optional[np.ndarray] = None
        self._ema_b: Optional[np.ndarray] = None
        self.frame_count = 0
        self.locked_clean_plate = False

        # Safe margin kernel at 0.25x (~26 px at 1x) so dark sleeves never contaminate gain estimation
        self._k_erase_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    def reset(self) -> None:
        self.bg_frame = None
        self.confidence = None
        self._bg_u8 = None
        self._bg_ds = None
        self._prev_gray = None
        self._ema_a = None
        self._ema_b = None
        self.frame_count = 0
        self.locked_clean_plate = False

    def capture_clean_plate(self, frame_bgr: np.ndarray) -> None:
        """Immediately lock the current empty frame as a 100%-confidence anti-bleed clean plate."""
        self.bg_frame = frame_bgr.astype(np.float32)
        self.confidence = np.ones(frame_bgr.shape[:2], dtype=np.float32)
        self._bg_u8 = frame_bgr.copy()
        self._bg_ds = cv2.resize(frame_bgr, (self.DS_W, self.DS_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        self._prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self._ema_a = None
        self._ema_b = None
        self.locked_clean_plate = True

    def _warp_for_camera_motion(self, frame_bgr: np.ndarray, exclude_mask: np.ndarray) -> None:
        """Estimate 2D similarity transform on static background keypoints and warp memory."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self.bg_frame is None or self.confidence is None:
            self._prev_gray = gray
            return

        h, w = gray.shape
        valid_mask = cv2.bitwise_not(exclude_mask)
        pts0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=140,
            qualityLevel=0.02,
            minDistance=16,
            mask=valid_mask,
        )
        if pts0 is not None and len(pts0) >= 12:
            pts1, st, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts0, None)
            if pts1 is not None and st is not None:
                good0 = pts0[st.ravel() == 1]
                good1 = pts1[st.ravel() == 1]
                if len(good0) >= 8:
                    M, inliers = cv2.estimateAffinePartial2D(
                        good0, good1, method=cv2.RANSAC, ransacReprojThreshold=2.5
                    )
                    if M is not None and inliers is not None and int(inliers.sum()) >= 6:
                        shift = float(np.hypot(M[0, 2], M[1, 2]))
                        rot = float(abs(M[0, 1]))
                        if shift > 0.35 or rot > 0.002:
                            self.bg_frame = cv2.warpAffine(
                                self.bg_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                            )
                            self.confidence = cv2.warpAffine(
                                self.confidence, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                            )
                            self.confidence *= 0.985
        self._prev_gray = gray

    def update(self, frame_bgr: np.ndarray, all_foreground_mask: np.ndarray) -> None:
        """Update causal background memory (zero-cost no-op when static clean plate is locked)."""
        h, w = frame_bgr.shape[:2]
        if (
            self.locked_clean_plate
            and not self.camera_motion
            and self.bg_frame is not None
            and self.bg_frame.shape[:2] == (h, w)
        ):
            self.frame_count += 1
            return

        if self.bg_frame is None or self.bg_frame.shape[:2] != (h, w):
            self.bg_frame = np.zeros((h, w, 3), dtype=np.float32)
            self.confidence = np.zeros((h, w), dtype=np.float32)
            self._prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            self.locked_clean_plate = False
            self._ema_a = None
            self._ema_b = None
        elif self.camera_motion:
            self._warp_for_camera_motion(frame_bgr, all_foreground_mask)

        self.frame_count += 1
        bg_valid_u8 = cv2.compare(all_foreground_mask, 0, cv2.CMP_EQ)
        total_valid = cv2.countNonZero(bg_valid_u8)
        if total_valid == 0:
            return

        has_fg = cv2.countNonZero(all_foreground_mask) > 0
        unseen_u8 = cv2.compare(self.confidence, 0.05, cv2.CMP_LT)
        unseen_valid_u8 = cv2.bitwise_and(bg_valid_u8, unseen_u8)
        n_unseen = cv2.countNonZero(unseen_valid_u8)

        if not has_fg:
            # Room is 100% empty: safe to initialize immediately so static empty start reaches full coverage
            if n_unseen > 0:
                cv2.copyTo(frame_bgr.astype(np.float32), unseen_valid_u8, self.bg_frame)
                self.confidence = np.where(unseen_valid_u8 > 0, 0.65, self.confidence).astype(np.float32)

            if n_unseen < total_valid:
                seen_valid_u8 = cv2.bitwise_and(bg_valid_u8, cv2.bitwise_not(unseen_valid_u8))
                alpha = 0.015 if self.locked_clean_plate else (0.18 if self.frame_count <= 15 else self.ema_alpha)
                cv2.accumulateWeighted(frame_bgr, self.bg_frame, alpha, mask=seen_valid_u8)
                cv2.add(self.confidence, 0.08, dst=self.confidence, mask=seen_valid_u8)
                cv2.min(self.confidence, 1.0, dst=self.confidence)
        else:
            # Occupied scene: require multi-frame temporal stability before promoting pixels to clean plate
            if n_unseen > 0:
                cv2.copyTo(frame_bgr.astype(np.float32), unseen_valid_u8, self.bg_frame)
                self.confidence = np.where(unseen_valid_u8 > 0, 0.08, self.confidence).astype(np.float32)

            if n_unseen < total_valid:
                seen_valid_u8 = cv2.bitwise_and(bg_valid_u8, cv2.bitwise_not(unseen_valid_u8))
                bg_ref = self._bg_u8 if self._bg_u8 is not None else np.clip(self.bg_frame, 0, 255).astype(np.uint8)
                diff_gray = cv2.cvtColor(cv2.absdiff(frame_bgr, bg_ref), cv2.COLOR_BGR2GRAY)
                stable_u8 = cv2.compare(diff_gray, 20, cv2.CMP_LT)
                stable_valid_u8 = cv2.bitwise_and(seen_valid_u8, stable_u8)
                unstable_valid_u8 = cv2.bitwise_and(seen_valid_u8, cv2.bitwise_not(stable_u8))

                if cv2.countNonZero(stable_valid_u8) > 0:
                    alpha = 0.015 if self.locked_clean_plate else (0.18 if self.frame_count <= 15 else self.ema_alpha)
                    cv2.accumulateWeighted(frame_bgr, self.bg_frame, alpha, mask=stable_valid_u8)
                    cv2.add(self.confidence, 0.06, dst=self.confidence, mask=stable_valid_u8)
                    cv2.min(self.confidence, 1.0, dst=self.confidence)

                if cv2.countNonZero(unstable_valid_u8) > 0:
                    unverified_u8 = cv2.compare(self.confidence, 0.35, cv2.CMP_LT)
                    unverified_unstable = cv2.bitwise_and(unstable_valid_u8, unverified_u8)
                    verified_unstable = cv2.bitwise_and(unstable_valid_u8, cv2.bitwise_not(unverified_u8))

                    if cv2.countNonZero(unverified_unstable) > 0:
                        cv2.copyTo(frame_bgr.astype(np.float32), unverified_unstable, self.bg_frame)
                        self.confidence = np.where(unverified_unstable > 0, 0.08, self.confidence).astype(np.float32)

                    if cv2.countNonZero(verified_unstable) > 0:
                        # Protect already-learned clean plate from missed-crowd smears; decay confidence gently
                        decayed = (self.confidence * np.float32(0.96)).astype(np.float32)
                        cv2.copyTo(decayed, verified_unstable, self.confidence)

        self._bg_u8 = np.clip(self.bg_frame, 0, 255).astype(np.uint8)
        self._bg_ds = cv2.resize(self._bg_u8, (self.DS_W, self.DS_H), interpolation=cv2.INTER_AREA).astype(np.float32)

    def purge_contaminated_mask(
        self,
        frame_bgr: np.ndarray,
        person_mask: np.ndarray,
        dilate_kernel: Optional[np.ndarray] = None,
        diff_thresh: float = 18.0,
    ) -> bool:
        """
        Self-healing anti-bake guard: if a freshly detected stationary person matches
        the learned background closely inside their mask, reset confidence so MI-GAN refills it.
        """
        if self.locked_clean_plate or self.bg_frame is None or self.confidence is None:
            return False
        mask_bool = person_mask > 0
        mask_px = int(np.count_nonzero(mask_bool))
        if mask_px == 0:
            return False

        known_person = mask_bool & (self.confidence >= 0.35)
        known_px = int(np.count_nonzero(known_person))
        if known_px < max(40, int(0.30 * mask_px)):
            return False

        bg_ref = self._bg_u8 if self._bg_u8 is not None else np.clip(self.bg_frame, 0, 255).astype(np.uint8)
        diffs = np.abs(frame_bgr[known_person].astype(np.float32) - bg_ref[known_person].astype(np.float32))
        mean_diff = float(np.mean(diffs))
        median_diff = float(np.median(diffs))
        if mean_diff < diff_thresh and median_diff < 14.0:
            purge_mask = cv2.dilate(person_mask, dilate_kernel) if dilate_kernel is not None else person_mask
            self.confidence[purge_mask > 0] = 0.0
            return True
        return False

    def _compute_affine_illumination(
        self,
        frame_bgr: np.ndarray,
        erase_mask: np.ndarray,
        known_full: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Estimate a sleeve-safe, highlight-safe affine illumination & veiling-glare transform `(a, b)`
        at 0.25x (`frame ~ a * bg + b`) smoothed with adaptive EMA.
        """
        dw, dh = self.DS_W, self.DS_H
        cur_sm = cv2.resize(frame_bgr, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
        bg_sm = (
            self._bg_ds
            if self._bg_ds is not None
            else cv2.resize(self.bg_frame, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
        )
        erase_sm = cv2.resize(erase_mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
        erase_safe = cv2.dilate(erase_sm, self._k_erase_safe)
        known_sm = cv2.resize(known_full.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0

        cur_gray = 0.114 * cur_sm[:, :, 0] + 0.587 * cur_sm[:, :, 1] + 0.299 * cur_sm[:, :, 2]
        bg_gray = 0.114 * bg_sm[:, :, 0] + 0.587 * bg_sm[:, :, 1] + 0.299 * bg_sm[:, :, 2]

        ref = (
            (erase_safe == 0)
            & known_sm
            & (cur_gray > 18.0)
            & (cur_gray < 235.0)
            & (bg_gray > 18.0)
            & (bg_gray < 235.0)
        )
        if int(np.count_nonzero(ref)) < 40:
            ref = (
                (erase_sm == 0)
                & known_sm
                & (cur_gray > 18.0)
                & (cur_gray < 235.0)
                & (bg_gray > 18.0)
                & (bg_gray < 235.0)
            )
        if int(np.count_nonzero(ref)) < 20:
            if self._ema_a is None or self._ema_b is None:
                return None
            return self._ema_a, self._ema_b

        cur_vals = cur_sm[ref]
        bg_vals = bg_sm[ref]
        m_cur = np.mean(cur_vals, axis=0).astype(np.float32)
        m_bg = np.mean(bg_vals, axis=0).astype(np.float32)
        s_cur = np.std(cur_vals, axis=0).astype(np.float32)
        s_bg = np.std(bg_vals, axis=0).astype(np.float32)

        a_raw = np.empty(3, dtype=np.float32)
        b_raw = np.empty(3, dtype=np.float32)
        for ch in range(3):
            if float(s_bg[ch]) > 8.0:
                a_c = float(np.clip((s_cur[ch] + 4.0) / (s_bg[ch] + 4.0), 0.72, 1.45))
                b_c = float(np.clip(m_cur[ch] - a_c * m_bg[ch], -38.0, 38.0))
            else:
                a_c = float(np.clip((m_cur[ch] + 2.0) / (m_bg[ch] + 2.0), 0.60, 1.65))
                b_c = 0.0
            a_raw[ch] = a_c
            b_raw[ch] = b_c

        if self._ema_a is None or self._ema_b is None:
            self._ema_a = a_raw
            self._ema_b = b_raw
        else:
            da = float(np.max(np.abs(a_raw - self._ema_a)))
            db = float(np.max(np.abs(b_raw - self._ema_b)))
            alpha = 0.85 if (da > 0.02 or db > 3.5) else 0.25
            self._ema_a = (1.0 - alpha) * self._ema_a + alpha * a_raw
            self._ema_b = (1.0 - alpha) * self._ema_b + alpha * b_raw

        return self._ema_a, self._ema_b

    def get_matched_roi(
        self,
        frame_bgr: np.ndarray,
        erase_mask: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        min_confidence: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return affine-matched `(bg_roi_uint8, known_roi_bool)` strictly inside `[y1:y2, x1:x2]`."""
        roi_frame = frame_bgr[y1:y2, x1:x2]
        if self.bg_frame is None or self.confidence is None:
            return roi_frame.copy(), np.zeros(roi_frame.shape[:2], dtype=bool)

        known_full = self.confidence >= min_confidence
        roi_known = known_full[y1:y2, x1:x2]

        if self.exposure_matching and cv2.countNonZero(erase_mask) > 0:
            ab = self._compute_affine_illumination(frame_bgr, erase_mask, known_full)
            if ab is not None:
                a, b = ab
                if float(np.max(np.abs(a - 1.0))) >= 0.015 or float(np.max(np.abs(b))) >= 1.5:
                    bg_scaled = self.bg_frame[y1:y2, x1:x2] * a[None, None, :] + b[None, None, :]
                    return np.clip(bg_scaled, 0.0, 255.0).astype(np.uint8), roi_known

        if self._bg_u8 is not None:
            return self._bg_u8[y1:y2, x1:x2], roi_known
        return np.clip(self.bg_frame[y1:y2, x1:x2], 0.0, 255.0).astype(np.uint8), roi_known

    def get_matched_background(
        self,
        frame_bgr: np.ndarray,
        erase_mask: np.ndarray,
        min_confidence: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return full-frame `(bg_uint8, known_mask)` affine-matched around `erase_mask`."""
        h, w = frame_bgr.shape[:2]
        return self.get_matched_roi(frame_bgr, erase_mask, 0, 0, w, h, min_confidence=min_confidence)

    @property
    def coverage_ratio(self) -> float:
        if self.confidence is None or self.confidence.size == 0:
            return 0.0
        return float(np.mean(self.confidence >= 0.35))

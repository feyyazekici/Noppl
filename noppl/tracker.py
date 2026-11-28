# -*- coding: utf-8 -*-
"""Lightweight multi-person IoU/appearance tracker with Host-Lock & Appearance-Verified Stationary Persistence."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

from noppl.segmenter import PersonDetection


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _compute_color_signature(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compact 16x16 HS color histogram inside person mask for Re-ID robustness."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256]).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return hist / (norm + 1e-6)


def _extract_patch(frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, bbox[0]))
    y1 = max(0, min(h - 1, bbox[1]))
    x2 = max(x1 + 1, min(w, bbox[2]))
    y2 = max(y1 + 1, min(h, bbox[3]))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)


@dataclass
class TrackedPerson:
    track_id: int
    bbox: Tuple[int, int, int, int]
    mask: np.ndarray
    confidence: float
    signature: np.ndarray
    last_appearance: Optional[np.ndarray] = None
    missed_frames: int = 0
    velocity: Tuple[float, float] = (0.0, 0.0)
    age: int = 1


class PersonTracker:
    """
    IoU + HSV-signature multi-person tracker with:
      - Normal `max_missed` tolerance for moving subjects,
      - Appearance-verified `max_stationary_missed` persistence for motionless/occluded
        subjects (e.g., ladder worker or checkout cashier) so they stay cleanly erased.
    """

    def __init__(
        self,
        iou_match_threshold: float = 0.25,
        max_missed: int = 8,
        max_stationary_missed: int = 120,
    ) -> None:
        self.iou_match_threshold = iou_match_threshold
        self.max_missed = max_missed
        self.max_stationary_missed = max_stationary_missed
        self._next_id = 1
        self.tracks: Dict[int, TrackedPerson] = {}
        self.host_id: Optional[int] = None
        self.erased_ids: Set[int] = set()
        self._host_signature: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.tracks.clear()
        self.host_id = None
        self.erased_ids.clear()
        self._host_signature = None
        self._next_id = 1

    def update(self, frame_bgr: np.ndarray, detections: List[PersonDetection]) -> List[TrackedPerson]:
        """Match detections to active tracks and keep verified stationary tracks cleanly persisted."""
        h, w = frame_bgr.shape[:2]
        unmatched_tracks = set(self.tracks.keys())
        unmatched_dets = set(range(len(detections)))

        det_sigs = [_compute_color_signature(frame_bgr, d.mask) for d in detections]
        pairs: List[Tuple[float, int, int]] = []
        for tid, tr in self.tracks.items():
            vx, vy = tr.velocity
            pred_box = (
                int(tr.bbox[0] + vx),
                int(tr.bbox[1] + vy),
                int(tr.bbox[2] + vx),
                int(tr.bbox[3] + vy),
            )
            for di in unmatched_dets:
                iou = bbox_iou(pred_box, detections[di].bbox)
                if iou >= self.iou_match_threshold:
                    sim = float(np.sum(tr.signature * det_sigs[di]))
                    pairs.append((0.75 * iou + 0.25 * sim, tid, di))

        pairs.sort(key=lambda x: x[0], reverse=True)
        for _score, tid, di in pairs:
            if tid not in unmatched_tracks or di not in unmatched_dets:
                continue
            tr = self.tracks[tid]
            det = detections[di]
            old_cx = 0.5 * (tr.bbox[0] + tr.bbox[2])
            old_cy = 0.5 * (tr.bbox[1] + tr.bbox[3])
            new_cx = 0.5 * (det.bbox[0] + det.bbox[2])
            new_cy = 0.5 * (det.bbox[1] + det.bbox[3])
            tr.velocity = (0.6 * tr.velocity[0] + 0.4 * (new_cx - old_cx), 0.6 * tr.velocity[1] + 0.4 * (new_cy - old_cy))
            tr.bbox = det.bbox
            tr.mask = det.mask
            tr.confidence = det.confidence
            tr.signature = 0.85 * tr.signature + 0.15 * det_sigs[di]
            tr.signature /= float(np.linalg.norm(tr.signature)) + 1e-6
            tr.last_appearance = _extract_patch(frame_bgr, det.bbox)
            tr.missed_frames = 0
            tr.age += 1
            if tid == self.host_id:
                self._host_signature = tr.signature.copy()
            unmatched_tracks.remove(tid)
            unmatched_dets.remove(di)

        for di in sorted(unmatched_dets):
            det = detections[di]
            tid = self._next_id
            self._next_id += 1
            tr = TrackedPerson(
                track_id=tid,
                bbox=det.bbox,
                mask=det.mask,
                confidence=det.confidence,
                signature=det_sigs[di],
                last_appearance=_extract_patch(frame_bgr, det.bbox),
            )
            self.tracks[tid] = tr
            if self.host_id is not None and self.host_id not in self.tracks and self._host_signature is not None:
                if float(np.sum(self._host_signature * det_sigs[di])) > 0.78:
                    self.host_id = tid

        expired: List[int] = []
        for tid in unmatched_tracks:
            tr = self.tracks[tid]
            tr.missed_frames += 1

            # Appearance-verified stationary persistence (strict to avoid empty-display ghost tracks)
            limit = self.max_missed
            vx, vy = tr.velocity
            if math.hypot(vx, vy) < 1.8 and tr.last_appearance is not None:
                cur_patch = _extract_patch(frame_bgr, tr.bbox)
                if cur_patch is not None:
                    mad = float(np.mean(cv2.absdiff(cur_patch, tr.last_appearance)))
                    if mad < 22.0:
                        limit = self.max_stationary_missed

            if tr.missed_frames > limit:
                expired.append(tid)
            elif limit == self.max_missed and tr.missed_frames <= 4 and (abs(vx) > 0.5 or abs(vy) > 0.5):
                M = np.float32([[1, 0, vx * 0.5], [0, 1, vy * 0.5]])
                tr.mask = cv2.warpAffine(tr.mask, M, (w, h), flags=cv2.INTER_NEAREST)

        for tid in expired:
            del self.tracks[tid]

        return list(self.tracks.values())

    def step_interpolated(self, frame_w: int, frame_h: int) -> List[TrackedPerson]:
        """Propagate active tracks by 1 frame velocity without incrementing detector `missed_frames`."""
        for tr in self.tracks.values():
            if tr.missed_frames > 0:
                continue
            vx, vy = tr.velocity
            if abs(vx) >= 0.5 or abs(vy) >= 0.5:
                M = np.float32([[1.0, 0.0, vx], [0.0, 1.0, vy]])
                tr.mask = cv2.warpAffine(tr.mask, M, (frame_w, frame_h), flags=cv2.INTER_NEAREST)
                x1 = int(np.clip(round(tr.bbox[0] + vx), 0, frame_w - 1))
                y1 = int(np.clip(round(tr.bbox[1] + vy), 0, frame_h - 1))
                x2 = int(np.clip(round(tr.bbox[2] + vx), x1 + 1, frame_w))
                y2 = int(np.clip(round(tr.bbox[3] + vy), y1 + 1, frame_h))
                tr.bbox = (x1, y1, x2, y2)
        return list(self.tracks.values())

    def auto_select_host(self, frame_w: int, frame_h: int) -> Optional[int]:
        """Pick the largest foreground person closest to the horizontal center as Host."""
        if not self.tracks:
            return None
        best_tid = None
        best_score = -1.0
        for tid, tr in self.tracks.items():
            if tr.missed_frames > 0:
                continue
            area = max(1, (tr.bbox[2] - tr.bbox[0]) * (tr.bbox[3] - tr.bbox[1]))
            cx = 0.5 * (tr.bbox[0] + tr.bbox[2]) / max(1, frame_w)
            center_weight = 1.0 - 0.45 * abs(cx - 0.5)
            score = area * center_weight
            if score > best_score:
                best_score = score
                best_tid = tid
        if best_tid is not None:
            self.host_id = best_tid
            self._host_signature = self.tracks[best_tid].signature.copy()
        return best_tid

    def handle_click(self, x: int, y: int, set_as_host: bool = False) -> Optional[int]:
        """Toggle a clicked person's erasure status (or lock them as Host if `set_as_host=True`)."""
        hit_tid: Optional[int] = None
        for tid, tr in self.tracks.items():
            h, w = tr.mask.shape[:2]
            if 0 <= y < h and 0 <= x < w and tr.mask[y, x] > 0:
                hit_tid = tid
                break
        if hit_tid is None:
            for tid, tr in self.tracks.items():
                x1, y1, x2, y2 = tr.bbox
                if x1 <= x <= x2 and y1 <= y <= y2:
                    hit_tid = tid
                    break

        if hit_tid is None:
            return None

        if set_as_host:
            self.host_id = hit_tid
            self._host_signature = self.tracks[hit_tid].signature.copy()
            self.erased_ids.discard(hit_tid)
        else:
            if hit_tid in self.erased_ids:
                self.erased_ids.remove(hit_tid)
            else:
                self.erased_ids.add(hit_tid)
        return hit_tid

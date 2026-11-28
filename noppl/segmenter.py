# -*- coding: utf-8 -*-
"""
ONNXRuntime Person + Portable Handheld-Object Instance Segmenters:
  - `RTMDetInsSegmenter` (Default, Apache-2.0 OpenMMLab RTMDet-Ins-tiny 640x640 -> 80x80 mask logits)
  - `YOLO11PersonSegmenter` (Optional user-supplied backend for custom 2-output YOLO-seg ONNX files)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import FrozenSet, List, Protocol, Tuple
import cv2
import numpy as np
import onnxruntime as ort


# Portable/handheld COCO classes that may be held or worn by a person (explicitly excludes furniture/TV)
ATTACHABLE_CLASS_IDS: FrozenSet[int] = frozenset(
    {24, 25, 26, 27, 28, 32, 34, 35, 38, 39, 40, 41, 42, 43, 44, 45, 63, 64, 65, 66, 67, 73, 76, 77}
)


@dataclass
class PersonDetection:
    """Single detected person instance with bounding box, confidence, and binary mask."""
    bbox: Tuple[int, int, int, int]
    confidence: float
    mask: np.ndarray  # (H, W) uint8 binary mask (0 or 255)


@dataclass
class ObjectDetection:
    """Portable COCO object instance candidate for held-object absorption."""
    bbox: Tuple[int, int, int, int]
    class_id: int
    confidence: float
    mask: np.ndarray  # (H, W) uint8 binary mask (0 or 255)


class PersonSegmenterProtocol(Protocol):
    conf_threshold: float
    input_h: int
    input_w: int
    providers: List[str]

    def segment(self, frame_bgr: np.ndarray) -> List[PersonDetection]: ...
    def segment_with_objects(
        self, frame_bgr: np.ndarray, obj_conf_threshold: float = 0.25
    ) -> Tuple[List[PersonDetection], List[ObjectDetection]]: ...
    def segment_tile(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: Tuple[int, int, int, int],
        conf_threshold: float | None = None,
    ) -> List[PersonDetection]: ...


def _make_ort_session(
    model_path: str, num_threads: int = 6, providers: List[str] | None = None
) -> Tuple[ort.InferenceSession, List[str]]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if providers is None:
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not providers:
            providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    return sess, sess.get_providers()


def _suppress_overlapping_masks(
    dets: List[PersonDetection], overlap_thr: float = 0.85
) -> List[PersonDetection]:
    """Remove duplicate nested person masks produced by single-stage mask heads."""
    if len(dets) <= 1:
        return dets
    ranked = sorted(dets, key=lambda d: d.confidence, reverse=True)
    kept: List[PersonDetection] = []
    kept_areas: List[int] = []
    for cand in ranked:
        c_area = max(1, cv2.countNonZero(cand.mask))
        dup = False
        for prev, p_area in zip(kept, kept_areas):
            ix1 = max(cand.bbox[0], prev.bbox[0])
            iy1 = max(cand.bbox[1], prev.bbox[1])
            ix2 = min(cand.bbox[2], prev.bbox[2])
            iy2 = min(cand.bbox[3], prev.bbox[3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = cv2.countNonZero(
                cv2.bitwise_and(cand.mask[iy1:iy2, ix1:ix2], prev.mask[iy1:iy2, ix1:ix2])
            )
            if inter / float(min(c_area, p_area)) >= overlap_thr:
                dup = True
                break
        if not dup:
            kept.append(cand)
            kept_areas.append(c_area)
    return kept


class RTMDetInsSegmenter:
    """
    Apache-2.0 OpenMMLab RTMDet-Ins ONNX wrapper (`rtmdet_ins_tiny_80x80.onnx` or `640x640`).
    Supports both 80x80 mask-logit outputs and 640x640 probability outputs across all 80 COCO classes.
    """

    PERSON_CLASS_ID = 0
    MEAN_BGR = np.array([103.53, 116.28, 123.675], dtype=np.float32)
    INV_STD_BGR = (1.0 / np.array([57.375, 57.12, 58.395], dtype=np.float32)).astype(np.float32)

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        mask_threshold: float = 0.50,
        mask_overlap_threshold: float = 0.85,
        num_threads: int = 6,
        providers: List[str] | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.mask_threshold = float(np.clip(mask_threshold, 0.05, 0.95))
        self.logit_threshold = float(math.log(self.mask_threshold / (1.0 - self.mask_threshold)))
        self.mask_overlap_threshold = mask_overlap_threshold

        self.session, self.providers = _make_ort_session(model_path, num_threads=num_threads, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _preprocess(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = frame_bgr.shape[:2]
        scale = min(self.input_w / float(w), self.input_h / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        norm = (canvas.astype(np.float32) - self.MEAN_BGR) * self.INV_STD_BGR
        blob = norm.transpose(2, 0, 1)[np.newaxis, ...]
        return blob, scale, new_w, new_h

    def _decode_mask(
        self,
        raw_m: np.ndarray,
        bbox: Tuple[int, int, int, int],
        new_w: int,
        new_h: int,
        orig_w: int,
        orig_h: int,
    ) -> np.ndarray:
        mh, mw = raw_m.shape[:2]
        is_logits = mh < self.input_h
        thresh = self.logit_threshold if is_logits else self.mask_threshold
        valid_w = max(1, min(mw, int(round(new_w * (mw / float(self.input_w))))))
        valid_h = max(1, min(mh, int(round(new_h * (mh / float(self.input_h))))))
        sub = raw_m[:valid_h, :valid_w]
        up = cv2.resize(sub, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        bx1, by1, bx2, by2 = bbox
        mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        roi = up[by1:by2, bx1:bx2] >= thresh
        mask[by1:by2, bx1:bx2] = np.where(roi, 255, 0).astype(np.uint8)
        return mask

    def segment_with_objects(
        self, frame_bgr: np.ndarray, obj_conf_threshold: float = 0.25, conf_override: float | None = None
    ) -> Tuple[List[PersonDetection], List[ObjectDetection]]:
        orig_h, orig_w = frame_bgr.shape[:2]
        blob, scale, new_w, new_h = self._preprocess(frame_bgr)
        dets_out, labels_out, masks_out = self.session.run(self.output_names, {self.input_name: blob})

        dets = dets_out[0]
        labels = labels_out[0]
        masks = masks_out[0] if masks_out.ndim == 4 else masks_out
        p_thresh = self.conf_threshold if conf_override is None else conf_override

        persons: List[PersonDetection] = []
        objects: List[ObjectDetection] = []
        for i in range(len(labels)):
            cid = int(labels[i])
            score = float(dets[i, 4])
            if cid == self.PERSON_CLASS_ID:
                if score < p_thresh:
                    continue
            elif cid in ATTACHABLE_CLASS_IDS:
                if score < obj_conf_threshold:
                    continue
            else:
                continue

            bx1 = int(np.clip(round(float(dets[i, 0]) / scale), 0, orig_w - 1))
            by1 = int(np.clip(round(float(dets[i, 1]) / scale), 0, orig_h - 1))
            bx2 = int(np.clip(round(float(dets[i, 2]) / scale), bx1 + 1, orig_w))
            by2 = int(np.clip(round(float(dets[i, 3]) / scale), by1 + 1, orig_h))
            bbox = (bx1, by1, bx2, by2)
            mask = self._decode_mask(masks[i], bbox, new_w, new_h, orig_w, orig_h)
            if cv2.countNonZero(mask) == 0:
                continue

            if cid == self.PERSON_CLASS_ID:
                persons.append(PersonDetection(bbox=bbox, confidence=score, mask=mask))
            else:
                objects.append(ObjectDetection(bbox=bbox, class_id=cid, confidence=score, mask=mask))

        persons = _suppress_overlapping_masks(persons, self.mask_overlap_threshold)
        return persons, objects

    def segment(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        persons, _ = self.segment_with_objects(frame_bgr, obj_conf_threshold=1.01)
        return persons

    def segment_tile(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: Tuple[int, int, int, int],
        conf_threshold: float | None = None,
    ) -> List[PersonDetection]:
        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 1, roi_xyxy[0]))
        y1 = max(0, min(h - 1, roi_xyxy[1]))
        x2 = max(x1 + 2, min(w, roi_xyxy[2]))
        y2 = max(y1 + 2, min(h, roi_xyxy[3]))
        crop = frame_bgr[y1:y2, x1:x2]
        local_persons, _ = self.segment_with_objects(
            crop, obj_conf_threshold=1.01, conf_override=conf_threshold
        )
        mapped: List[PersonDetection] = []
        for lp in local_persons:
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y1:y2, x1:x2] = lp.mask
            lx1, ly1, lx2, ly2 = lp.bbox
            mapped.append(
                PersonDetection(
                    bbox=(x1 + lx1, y1 + ly1, x1 + lx2, y1 + ly2),
                    confidence=lp.confidence,
                    mask=full_mask,
                )
            )
        return mapped


class YOLO11PersonSegmenter:
    """Optional ONNXRuntime wrapper for user-supplied 2-output YOLO-seg ONNX files."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.38,
        iou_threshold: float = 0.45,
        mask_threshold: float = 0.45,
        num_threads: int = 6,
        providers: List[str] | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.mask_threshold = mask_threshold

        self.session, self.providers = _make_ort_session(model_path, num_threads=num_threads, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 384
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 384
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _letterbox(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = frame_bgr.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = (self.input_w - new_w) // 2
        pad_h = (self.input_h - new_h) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[np.newaxis, ...]
        return blob, scale, pad_w, pad_h

    def _decode_class_instances(
        self,
        preds: np.ndarray,
        class_scores: np.ndarray,
        conf_thresh: float,
        protos_flat: np.ndarray,
        proto_hw: Tuple[int, int],
        crop_window: Tuple[int, int, int, int],
        letterbox_meta: Tuple[float, int, int, int, int],
    ) -> List[Tuple[Tuple[int, int, int, int], float, np.ndarray]]:
        keep = class_scores >= conf_thresh
        if not np.any(keep):
            return []

        sub_preds = preds[keep]
        sub_scores = class_scores[keep]
        boxes_cxcywh = sub_preds[:, :4]
        mask_coeffs = sub_preds[:, 84:]

        x1_in = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
        y1_in = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5
        nms_boxes = np.stack([x1_in, y1_in, boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, sub_scores.tolist(), conf_thresh, self.iou_threshold)
        if len(indices) == 0:
            return []

        idxs = np.array(indices).reshape(-1)
        ph, pw = proto_hw
        px0, py0, px1, py1 = crop_window
        scale, pad_w, pad_h, orig_w, orig_h = letterbox_meta

        sel_coeffs = mask_coeffs[idxs]
        raw_masks = 1.0 / (1.0 + np.exp(-np.clip(sel_coeffs @ protos_flat, -20.0, 20.0)))
        raw_masks = raw_masks.reshape(-1, ph, pw)

        results: List[Tuple[Tuple[int, int, int, int], float, np.ndarray]] = []
        for k, idx in enumerate(idxs):
            bx1 = int(np.clip((x1_in[idx] - pad_w) / scale, 0, orig_w - 1))
            by1 = int(np.clip((y1_in[idx] - pad_h) / scale, 0, orig_h - 1))
            bx2 = int(np.clip((x1_in[idx] + boxes_cxcywh[idx, 2] - pad_w) / scale, bx1 + 1, orig_w))
            by2 = int(np.clip((y1_in[idx] + boxes_cxcywh[idx, 3] - pad_h) / scale, by1 + 1, orig_h))

            cropped_proto = raw_masks[k, py0:py1, px0:px1]
            full_prob = cv2.resize(cropped_proto, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

            mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            roi = full_prob[by1:by2, bx1:bx2] >= self.mask_threshold
            mask[by1:by2, bx1:bx2] = np.where(roi, 255, 0).astype(np.uint8)
            results.append(((bx1, by1, bx2, by2), float(sub_scores[idx]), mask))
        return results

    def segment_with_objects(
        self, frame_bgr: np.ndarray, obj_conf_threshold: float = 0.25
    ) -> Tuple[List[PersonDetection], List[ObjectDetection]]:
        orig_h, orig_w = frame_bgr.shape[:2]
        blob, scale, pad_w, pad_h = self._letterbox(frame_bgr)
        out0, out1 = self.session.run(self.output_names, {self.input_name: blob})

        preds = out0[0].T
        protos = out1[0]
        _, ph, pw = protos.shape
        protos_flat = protos.reshape(32, -1)

        px0 = int(round(pad_w * pw / self.input_w))
        py0 = int(round(pad_h * ph / self.input_h))
        px1 = max(px0 + 1, int(round((self.input_w - pad_w) * pw / self.input_w)))
        py1 = max(py0 + 1, int(round((self.input_h - pad_h) * ph / self.input_h)))

        crop_win = (px0, py0, px1, py1)
        meta = (scale, pad_w, pad_h, orig_w, orig_h)

        person_raw = self._decode_class_instances(
            preds, preds[:, 4 + self.PERSON_CLASS_ID], self.conf_threshold, protos_flat, (ph, pw), crop_win, meta
        )
        persons = [PersonDetection(bbox=b, confidence=c, mask=m) for b, c, m in person_raw]

        objects: List[ObjectDetection] = []
        attach_cols = list(ATTACHABLE_CLASS_IDS)
        col_max = preds[:, [4 + cid for cid in attach_cols]].max(axis=0)
        for cid, mscore in zip(attach_cols, col_max):
            if mscore < obj_conf_threshold:
                continue
            obj_raw = self._decode_class_instances(
                preds, preds[:, 4 + cid], obj_conf_threshold, protos_flat, (ph, pw), crop_win, meta
            )
            for b, c, m in obj_raw:
                objects.append(ObjectDetection(bbox=b, class_id=cid, confidence=c, mask=m))

        return persons, objects

    def segment(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        orig_h, orig_w = frame_bgr.shape[:2]
        blob, scale, pad_w, pad_h = self._letterbox(frame_bgr)
        out0, out1 = self.session.run(self.output_names, {self.input_name: blob})

        preds = out0[0].T
        protos = out1[0]
        _, ph, pw = protos.shape
        protos_flat = protos.reshape(32, -1)

        px0 = int(round(pad_w * pw / self.input_w))
        py0 = int(round(pad_h * ph / self.input_h))
        px1 = max(px0 + 1, int(round((self.input_w - pad_w) * pw / self.input_w)))
        py1 = max(py0 + 1, int(round((self.input_h - pad_h) * ph / self.input_h)))

        person_raw = self._decode_class_instances(
            preds,
            preds[:, 4 + self.PERSON_CLASS_ID],
            self.conf_threshold,
            protos_flat,
            (ph, pw),
            (px0, py0, px1, py1),
            (scale, pad_w, pad_h, orig_w, orig_h),
        )
        return [PersonDetection(bbox=b, confidence=c, mask=m) for b, c, m in person_raw]

    def segment_tile(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: Tuple[int, int, int, int],
        conf_threshold: float | None = None,
    ) -> List[PersonDetection]:
        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 1, roi_xyxy[0]))
        y1 = max(0, min(h - 1, roi_xyxy[1]))
        x2 = max(x1 + 2, min(w, roi_xyxy[2]))
        y2 = max(y1 + 2, min(h, roi_xyxy[3]))

        crop = frame_bgr[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        blob, scale, pad_w, pad_h = self._letterbox(crop)
        out0, out1 = self.session.run(self.output_names, {self.input_name: blob})

        preds = out0[0].T
        protos = out1[0]
        _, ph, pw = protos.shape
        protos_flat = protos.reshape(32, -1)

        px0 = int(round(pad_w * pw / self.input_w))
        py0 = int(round(pad_h * ph / self.input_h))
        px1 = max(px0 + 1, int(round((self.input_w - pad_w) * pw / self.input_w)))
        py1 = max(py0 + 1, int(round((self.input_h - pad_h) * ph / self.input_h)))

        thresh = self.conf_threshold if conf_threshold is None else conf_threshold
        local_raw = self._decode_class_instances(
            preds,
            preds[:, 4 + self.PERSON_CLASS_ID],
            thresh,
            protos_flat,
            (ph, pw),
            (px0, py0, px1, py1),
            (scale, pad_w, pad_h, cw, ch),
        )
        mapped: List[PersonDetection] = []
        for (lx1, ly1, lx2, ly2), conf, local_mask in local_raw:
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y1:y2, x1:x2] = local_mask
            mapped.append(
                PersonDetection(
                    bbox=(x1 + lx1, y1 + ly1, x1 + lx2, y1 + ly2),
                    confidence=conf,
                    mask=full_mask,
                )
            )
        return mapped


def create_segmenter(
    model_path: str,
    conf_threshold: float = 0.30,
    num_threads: int = 6,
    providers: List[str] | None = None,
) -> PersonSegmenterProtocol:
    """Auto-detect ONNX graph signature: 3 outputs -> Apache-2.0 RTMDet-Ins, 2 outputs -> YOLO-seg."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    probe = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    n_outs = len(probe.get_outputs())
    del probe
    if n_outs == 3:
        return RTMDetInsSegmenter(
            model_path=model_path,
            conf_threshold=conf_threshold,
            num_threads=num_threads,
            providers=providers,
        )
    return YOLO11PersonSegmenter(
        model_path=model_path,
        conf_threshold=conf_threshold,
        num_threads=num_threads,
        providers=providers,
    )

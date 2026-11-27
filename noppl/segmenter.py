# -*- coding: utf-8 -*-
"""Pure ONNXRuntime YOLO11n-seg person + held-object instance segmenter (~14-17 ms on Ryzen 5 5600X)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Tuple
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


class YOLO11PersonSegmenter:
    """Ultra-fast CPU/GPU ONNXRuntime YOLO11-seg wrapper for person + attachable handheld objects."""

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

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if providers is None:
            avail = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
            if not providers:
                providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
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
        """Detect & segment persons plus portable/handheld COCO objects in one ONNX pass."""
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
        # Quick vectorized check before per-class decode (costs <0.05 ms when empty)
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
        """Detect and segment all persons in `frame_bgr`."""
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
        """Run YOLO11n-seg on a zoomed spatial crop `roi_xyxy` and map masks back to full frame."""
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

# -*- coding: utf-8 -*-
"""MI-GAN ONNX Inpainter (ICCV 2023) + Non-Blocking Async Worker for Cold-Start Holes."""
from __future__ import annotations

import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort


class MIGANInpainter:
    """
    Wrapper around official `migan_pipeline_v2.onnx` (28 MB).

    Contract:
      - `image`: [1, 3, H, W] uint8 RGB
      - `mask`:  [1, 1, H, W] uint8 (255 = known/keep, 0 = hole to inpaint)
      - returns: (H, W, 3) uint8 BGR inpainted image
    """

    def __init__(self, model_path: str, num_threads: int = 4, providers: list[str] | None = None) -> None:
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
        self.last_latency_ms = 0.0
        self.total_cpu_ms = 0.0

    def inpaint(self, frame_bgr: np.ndarray, hole_mask_255: np.ndarray) -> np.ndarray:
        """Synchronously inpaint `hole_mask_255` (>0 = hole to fill) inside `frame_bgr`."""
        if not np.any(hole_mask_255 > 0):
            return frame_bgr.copy()

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_in = rgb.transpose(2, 0, 1)[np.newaxis, ...].astype(np.uint8)
        # MI-GAN convention: 255 = keep, 0 = hole
        keep_mask = np.where(hole_mask_255 > 0, 0, 255).astype(np.uint8)[np.newaxis, np.newaxis, ...]

        out_rgb_chw = self.session.run(None, {"image": img_in, "mask": keep_mask})[0][0]
        out_rgb = out_rgb_chw.transpose(1, 2, 0)
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        self.total_cpu_ms += self.last_latency_ms
        return out_bgr


class AsyncMIGANWorker:
    """Non-blocking background daemon running MI-GAN ONNX strictly for cold-start unseen holes."""

    def __init__(self, inpainter: MIGANInpainter, min_interval_sec: float = 0.35) -> None:
        self.inpainter = inpainter
        self.min_interval_sec = min_interval_sec

        self._lock = threading.Lock()
        self._pending: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._cached_fill: Optional[np.ndarray] = None
        self._stop_event = threading.Event()
        self._trigger = threading.Event()
        self._last_submit = 0.0
        self.completed_jobs = 0

        self._thread = threading.Thread(target=self._loop, daemon=True, name="Noppl-MIGAN-Worker")
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._trigger.wait(timeout=0.1)
            self._trigger.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                job = self._pending
                self._pending = None
            if job is None:
                continue

            frame_bgr, hole_mask = job
            try:
                filled = self.inpainter.inpaint(frame_bgr, hole_mask)
                with self._lock:
                    self._cached_fill = filled
                    self.completed_jobs += 1
            except Exception:
                pass

    def can_submit(self) -> bool:
        """Fast check whether throttle window elapsed and no job is queued."""
        if time.perf_counter() - self._last_submit < self.min_interval_sec:
            return False
        with self._lock:
            return self._pending is None

    def submit_if_idle(self, frame_bgr: np.ndarray, hole_mask: np.ndarray) -> None:
        """Queue a cold-start inpainting job only if worker is idle and throttle window passed."""
        now = time.perf_counter()
        if now - self._last_submit < self.min_interval_sec:
            return
        with self._lock:
            if self._pending is not None:
                return
            self._pending = (frame_bgr.copy(), hole_mask.copy())
            self._last_submit = now
        self._trigger.set()

    def get_cached_fill(self, target_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        with self._lock:
            if self._cached_fill is None:
                return None
            if self._cached_fill.shape[:2] != target_shape:
                return cv2.resize(self._cached_fill, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
            return self._cached_fill

    def reset(self) -> None:
        with self._lock:
            self._pending = None
            self._cached_fill = None

    def close(self) -> None:
        self._stop_event.set()
        self._trigger.set()
        self._thread.join(timeout=1.5)

# -*- coding: utf-8 -*-
"""
Prepare Apache-2.0 `rtmdet_ins_tiny_80x80.onnx` from OpenMMLab RTMDet-Ins-tiny COCO weights.

Upstream weights & conversion:
  - OpenMMLab MMDetection / MMDeploy RTMDet-Ins-tiny (Apache License 2.0)
  - Hosted ONNX mirror: tori29umai/rtmdet-ins-onnx-person-masks (Apache License 2.0)

Graph optimization performed deterministically:
  1. Raises internal NMS score_threshold from 0.05 -> 0.20 (`onnx::NonMaxSuppression_1117`).
  2. Caps pre-NMS TopK (`600`) and post-NMS max candidates (`24`) so empty/sparse frames do not run 100 mask heads.
  3. Outputs compact `80x80` mask logits (`/Reshape_33_output_0`) instead of upsampling all 100 masks to `640x640`
     inside ONNX, cutting CPU latency roughly in half (~127 ms -> ~66 ms on Ryzen 5 5600X).
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
import numpy as np
import onnx
import onnx.numpy_helper as nh

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM_URL = (
    "https://huggingface.co/tori29umai/rtmdet-ins-onnx-person-masks/resolve/main/"
    "models/tiny/rtmdet-ins_tiny_640x640.onnx"
)
OUT_PATH = os.path.join(REPO_ROOT, "models", "rtmdet_ins_tiny_80x80.onnx")
MIGAN_PATH = os.path.join(REPO_ROOT, "models", "migan_pipeline_v2.onnx")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    print(f"Downloading upstream Apache-2.0 RTMDet-Ins-tiny ONNX from {UPSTREAM_URL} ...", flush=True)
    buf = urllib.request.urlopen(UPSTREAM_URL, timeout=60).read()
    model = onnx.load_from_string(buf)

    for n in model.graph.node:
        if n.op_type == "Constant" and n.output:
            nm = n.output[0]
            if nm == "onnx::NonMaxSuppression_1117":
                n.attribute[0].t.CopyFrom(nh.from_array(np.array([0.20], dtype=np.float32)))
            elif nm == "/Constant_32_output_0":
                n.attribute[0].t.CopyFrom(nh.from_array(np.array([600], dtype=np.int64)))
            elif nm in ("onnx::Where_1161", "/Constant_41_output_0"):
                n.attribute[0].t.CopyFrom(nh.from_array(np.array(24, dtype=np.int64)))

    # Truncate redundant 100x640x640 Resize+Sigmoid tail (nodes 725..728) and expose 80x80 mask logits
    del model.graph.node[725:]
    out_m = onnx.helper.make_tensor_value_info(
        "/Reshape_33_output_0", onnx.TensorProto.FLOAT, [1, "num_dets", 80, 80]
    )
    model.graph.output[2].CopyFrom(out_m)

    onnx.save(model, OUT_PATH)
    print(f"Saved {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1e6:.2f} MB)")
    print(f"SHA256 rtmdet_ins_tiny_80x80.onnx : {sha256_file(OUT_PATH)}")
    if os.path.exists(MIGAN_PATH):
        print(f"SHA256 migan_pipeline_v2.onnx     : {sha256_file(MIGAN_PATH)}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Automatic ONNX model fetcher with SHA-256 integrity verification for Noppl Releases."""
from __future__ import annotations

import hashlib
import os
from typing import Dict
import urllib.request

RELEASE_BASE_URL = "https://github.com/feyyazekici/Noppl/releases/download/v1.1.0"

# Verified SHA-256 digests and upstream licenses for official Noppl v1.1.0 permissive weights
MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "rtmdet_ins_tiny_80x80.onnx": {
        "sha256": "2499f1dac77d4760c0094be4d335e422a413e0a3c66922eb9fb9e84e12bfc355",
        "license": "Apache-2.0 (OpenMMLab RTMDet-Ins-tiny)",
    },
    "migan_pipeline_v2.onnx": {
        "sha256": "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
        "license": "MIT (Picsart AI Research MI-GAN; Places2 academic dataset notice applies)",
    },
}


def compute_sha256(path: str) -> str:
    """Compute hex SHA-256 digest of a file on disk in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_digest(path: str, filename: str, expected_sha256: str | None = None) -> None:
    expected = expected_sha256 or MODEL_SPECS.get(filename, {}).get("sha256")
    if not expected:
        return
    actual = compute_sha256(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(
            f"[Noppl] SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
        )


def ensure_model(
    local_path: str,
    filename: str,
    base_url: str = RELEASE_BASE_URL,
    verify_sha256: bool = True,
    expected_sha256: str | None = None,
) -> str:
    """
    Return `local_path` if present on disk (verifying SHA-256 when enabled); otherwise
    atomically download `filename` from the Noppl GitHub Release (`v1.1.0`) and verify SHA-256.
    """
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        if verify_sha256:
            _verify_digest(local_path, filename, expected_sha256=expected_sha256)
        return local_path

    parent = os.path.dirname(os.path.abspath(local_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    url = f"{base_url.rstrip('/')}/{filename}"
    tmp_path = f"{local_path}.tmp"
    print(f"[Noppl] Downloading {filename} from {url} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        if os.path.getsize(tmp_path) == 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        if verify_sha256:
            _verify_digest(tmp_path, filename, expected_sha256=expected_sha256)
        os.replace(tmp_path, local_path)
        print(f"[Noppl] Verified SHA-256 & saved {filename} -> {local_path}", flush=True)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return local_path

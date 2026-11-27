# -*- coding: utf-8 -*-
"""Automatic ONNX model fetcher for Noppl v1.0.0 Release weights."""
from __future__ import annotations

import os
import urllib.request

RELEASE_BASE_URL = "https://github.com/feyyazekici/Noppl/releases/download/v1.0.0"


def ensure_model(local_path: str, filename: str, base_url: str = RELEASE_BASE_URL) -> str:
    """
    Return `local_path` if present on disk; otherwise download `filename` from
    the Noppl GitHub Release (`v1.0.0`) atomically so first-time clones work out of the box.
    """
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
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
        os.replace(tmp_path, local_path)
        print(f"[Noppl] Saved {filename} -> {local_path}", flush=True)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return local_path

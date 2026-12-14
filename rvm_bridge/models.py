"""Download and cache the official RVM ONNX weights.

The weights are GPL-3.0 (from https://github.com/PeterL1n/RobustVideoMatting)
and are downloaded on first run rather than stored in this repository.
"""
from __future__ import annotations

import logging
import shutil
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

RELEASE_URL = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/{name}"
VARIANTS = ("mobilenetv3", "resnet50")
PRECISIONS = ("fp16", "fp32")


def model_filename(variant: str, precision: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}; expected one of {VARIANTS}")
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}; expected one of {PRECISIONS}")
    return f"rvm_{variant}_{precision}.onnx"


def ensure_model(variant: str, precision: str, model_dir: Path) -> Path:
    """Return the path to the requested model, downloading it if needed."""
    name = model_filename(variant, precision)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / name
    if target.exists() and target.stat().st_size > 0:
        return target

    url = RELEASE_URL.format(name=name)
    tmp = target.with_suffix(".part")
    log.info("Downloading %s ...", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(target)
    log.info("Saved %s (%.1f MB)", target, target.stat().st_size / 1e6)
    return target

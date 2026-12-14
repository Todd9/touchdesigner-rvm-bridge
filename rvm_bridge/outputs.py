"""Frame outputs: Spout (RGBA to TouchDesigner) and an optional virtual webcam."""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import cv2
import numpy as np

log = logging.getLogger(__name__)

GL_RGBA = 0x1908  # standard order; GL_BGRA was read as RGBA by receivers (R/B swapped)


def make_rgba(bgr: np.ndarray, alpha: np.ndarray, premultiply: bool = False) -> np.ndarray:
    """CPU fallback (used for premultiplied output or when matting is off)."""
    if premultiply:
        a3 = cv2.merge([alpha, alpha, alpha])
        bgr = cv2.multiply(bgr, a3, scale=1.0 / 255.0)
    b, g, r = cv2.split(bgr)
    return cv2.merge([r, g, b, alpha])


class SpoutOutput:
    """Sends RGBA frames as a Spout sender. Windows only (needs SpoutGL)."""

    def __init__(self, sender_name: str, invert: bool = False):
        try:
            import SpoutGL  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("SpoutGL is not installed (pip install SpoutGL); Spout works on Windows only") from exc
        self._SpoutGL = SpoutGL
        self.invert = invert
        self._sender = None
        self.sender_name = ""
        self.set_name(sender_name)

    def set_name(self, name: str) -> None:
        if name == self.sender_name and self._sender is not None:
            return
        self.close()
        self._sender = self._SpoutGL.SpoutSender()
        self._sender.setSenderName(name)
        self.sender_name = name
        log.info("Spout sender '%s' ready", name)

    def send(self, rgba: np.ndarray) -> bool:
        if self._sender is None:
            return False
        frame = np.ascontiguousarray(rgba)
        h, w = frame.shape[:2]
        ok = self._sender.sendImage(frame, w, h, GL_RGBA, self.invert, 0)
        self._sender.setFrameSync(self.sender_name)
        return bool(ok)

    def close(self) -> None:
        if self._sender is not None:
            try:
                self._sender.releaseSender()
            except Exception:  # pragma: no cover - best effort on shutdown
                pass
            self._sender = None


class VirtualCamOutput:
    """Optional virtual webcam via pyvirtualcam.

    mode "raw":    the untouched camera image (best for MediaPipe tracking)
    mode "matted": the person composited over a solid colour
    mode "alpha":  the person with a real alpha channel. Needs the Unity
                   Capture driver, which offers frames as ARGB32 to apps that
                   ask for it (TouchDesigner's Video Device In, OBS). Apps that
                   ignore alpha just see the camera image.

    Driver needed: OBS Virtual Camera or Unity Capture for raw/matted; Unity
    Capture for alpha (OBS's camera is YUV-only, so it can't carry alpha).
    """

    ALPHA_BACKEND = "unitycapture"

    def __init__(self, backend: str = "", device: str = "", mode: str = "raw",
                 color: Sequence[int] = (0, 255, 0)):
        try:
            import pyvirtualcam  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("pyvirtualcam is not installed (pip install pyvirtualcam)") from exc
        self._pyvirtualcam = pyvirtualcam
        self.backend = backend or None
        self.device = device or None
        self.mode = mode
        self.set_color(color)
        self._cam = None
        self._key = None
        self._bg: Optional[np.ndarray] = None

    def set_color(self, rgb: Sequence[int]) -> None:
        r, g, b = (int(max(0, min(255, c))) for c in list(rgb)[:3])
        self.color_bgr = (b, g, r)
        self._bg = None

    def _backend_for_mode(self):
        if self.mode != "alpha":
            return self.backend
        if self.backend and self.backend != self.ALPHA_BACKEND:
            raise RuntimeError(f"alpha mode needs the Unity Capture driver; backend is set to '{self.backend}'")
        return self.ALPHA_BACKEND

    def _ensure(self, w: int, h: int, fps: float) -> None:
        fps = fps if fps and fps > 0 else 30.0
        pvc = self._pyvirtualcam
        fmt = pvc.PixelFormat.RGBA if self.mode == "alpha" else pvc.PixelFormat.BGR
        backend = self._backend_for_mode()
        key = (w, h, fps, fmt, backend)
        if self._cam is not None and self._key == key:
            return
        self.close()
        try:
            self._cam = pvc.Camera(width=w, height=h, fps=fps, fmt=fmt, backend=backend, device=self.device)
        except Exception as exc:
            if self.mode == "alpha":
                raise RuntimeError(f"alpha mode needs the Unity Capture driver installed ({exc})") from exc
            raise
        self._key = key
        log.info("Virtual webcam '%s' (%s) %dx%d@%g %s", self._cam.device, self._cam.backend, w, h, fps,
                 "RGBA" if self.mode == "alpha" else "RGB")

    @property
    def device_name(self) -> str:
        return self._cam.device if self._cam is not None else ""

    def send(self, bgr: np.ndarray, alpha: Optional[np.ndarray], fps: float,
             rgba: Optional[np.ndarray] = None) -> None:
        """``rgba`` (HxWx4, RGBA order) is reused for alpha mode when the
        engine already built it on the GPU; otherwise it's made here."""
        h, w = bgr.shape[:2]
        self._ensure(w, h, fps)
        if self.mode == "alpha":
            if rgba is None:
                a = alpha if alpha is not None else np.full((h, w), 255, np.uint8)
                rgba = make_rgba(bgr, a)
            out = rgba
        elif self.mode == "matted" and alpha is not None:
            if self._bg is None or self._bg.shape[:2] != (h, w):
                self._bg = np.empty((h, w, 3), np.uint8)
                self._bg[:] = self.color_bgr
            wa = alpha.astype(np.float32) * (1.0 / 255.0)
            out = cv2.blendLinear(bgr, self._bg, wa, 1.0 - wa)
        else:
            out = bgr
        self._cam.send(np.ascontiguousarray(out))

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:  # pragma: no cover
                pass
            self._cam = None
            self._key = None

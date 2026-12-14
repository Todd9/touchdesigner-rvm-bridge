"""The bridge: camera -> RVM -> Spout / virtual webcam, controlled over OSC.

Threads:
  capture  - owns the camera (see capture.py)
  osc      - receives commands from TouchDesigner
  main     - RVM inference (engine changes are queued here with ``_on_main``)
  outputs  - Spout, virtual webcam and preview. Runs in parallel with
             inference, so frame time is the slower of the two rather than
             their sum. Spout's OpenGL context belongs to this thread, so
             output changes are queued here with ``_on_output``.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

from . import __version__
from .cameras import COMMON_MODES, FOURCCS, PROPERTY_IDS, list_devices, ref_from_id
from .capture import LIVE, CaptureInfo, CaptureThread
from .config import BridgeConfig, default_model_dir
from .matting import RVMEngine
from .models import ensure_model
from .outputs import SpoutOutput, VirtualCamOutput, make_rgba

log = logging.getLogger(__name__)


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "yes")
    return bool(v)


def parse_mode(text: str):
    """'1920x1080@60' -> (1920, 1080, 60.0)"""
    size, _, fps = text.partition("@")
    w, _, h = size.lower().partition("x")
    return int(w), int(h), float(fps or 30)


class Bridge:
    def __init__(self, cfg: BridgeConfig, cfg_path: Path, preview: bool = False):
        self.cfg = cfg
        self.preview = preview
        self.cfg_path = cfg_path
        self._main_tasks: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._running = threading.Event()
        self._send_lock = threading.Lock()

        self.engine: Optional[RVMEngine] = None
        self.spout: Optional[SpoutOutput] = None
        self.vcam: Optional[VirtualCamOutput] = None

        self.out_fps = 0.0
        self.latency_ms = 0.0
        self.infer_ms = 0.0  # running average of the matting step (0 when off)
        # Per-stage time totals and counts for the periodic log line.
        self._stages = {k: [0.0, 0] for k in ("infer", "spout", "vcam", "preview")}
        self.outputs = OutputWorker(self)
        self._last_out = 0.0
        self._heartbeat = 0

        self._osc_client = None
        self._osc_server = None
        self.capture = CaptureThread(cfg.camera, cfg.source_file,
                                     on_status=self._camera_status, on_info=self._camera_info)

    # =====================================================================
    # OSC
    # =====================================================================
    def send(self, address: str, *args) -> None:
        if self._osc_client is None:
            return
        try:
            with self._send_lock:
                self._osc_client.send_message(address, list(args))
        except OSError as exc:  # TouchDesigner not running yet, etc.
            log.debug("OSC send %s failed: %s", address, exc)

    def _start_osc(self) -> None:
        from pythonosc.dispatcher import Dispatcher
        from pythonosc.osc_server import ThreadingOSCUDPServer
        from pythonosc.udp_client import SimpleUDPClient

        o = self.cfg.osc
        self._osc_client = SimpleUDPClient(o.td_host, o.td_port)
        d = Dispatcher()
        routes = {
            "/rvm/ping": self._h_ping,
            "/rvm/devices/refresh": lambda *a: self.send_devices(),
            "/rvm/camera/select": self._h_select,
            "/rvm/camera/backend": self._h_backend,
            "/rvm/camera/mode": self._h_mode,
            "/rvm/camera/fourcc": self._h_fourcc,
            "/rvm/camera/prop": self._h_prop,
            "/rvm/camera/dialog": lambda *a: self.capture.open_settings_dialog(),
            "/rvm/camera/reopen": lambda *a: self.capture.reopen(),
            "/rvm/matting/enable": self._h_matting_enable,
            "/rvm/matting/downsample": self._h_downsample,
            "/rvm/matting/reset": lambda *a: self._on_main(self._reset_engine),
            "/rvm/matting/model": self._h_model,
            "/rvm/spout/enable": self._h_spout_enable,
            "/rvm/spout/name": self._h_spout_name,
            "/rvm/spout/invert": self._h_spout_invert,
            "/rvm/spout/source": self._h_spout_source,
            "/rvm/spout/premultiply": self._h_spout_premult,
            "/rvm/vcam/enable": self._h_vcam_enable,
            "/rvm/vcam/mode": self._h_vcam_mode,
            "/rvm/vcam/color": self._h_vcam_color,
            "/rvm/save": lambda *a: self.save(),
            "/rvm/quit": lambda *a: self.stop(),
        }
        for addr, fn in routes.items():
            d.map(addr, self._guard(fn))
        d.set_default_handler(lambda addr, *a: log.warning("Unknown OSC address %s %s", addr, a))

        self._osc_server = ThreadingOSCUDPServer((o.listen_host, o.listen_port), d)
        threading.Thread(target=self._osc_server.serve_forever, name="osc", daemon=True).start()
        log.info("OSC: listening on %s:%d, sending to %s:%d", o.listen_host, o.listen_port, o.td_host, o.td_port)

    def _guard(self, fn):
        def handler(address, *args):
            log.debug("OSC in %s %s", address, args)
            try:
                fn(*args)
            except Exception as exc:
                log.exception("OSC %s failed", address)
                self.send("/rvm/error", f"{address}: {exc}")
        return handler

    def _on_main(self, fn: Callable[[], None]) -> None:
        self._main_tasks.put(fn)

    def _on_output(self, fn: Callable[[], None]) -> None:
        self.outputs.post(fn)

    # ---- handlers -------------------------------------------------------
    def _h_ping(self, *args) -> None:
        self.send("/rvm/hello", __version__)
        self.send_full_state()

    def _h_select(self, stable_id, *args) -> None:
        devices = list_devices(self.cfg.camera.backend)
        self.capture.select_device(ref_from_id(str(stable_id), devices))

    def _h_backend(self, name, *args) -> None:
        name = str(name).lower()
        if name not in ("dshow", "msmf"):
            raise ValueError("backend must be dshow or msmf")
        if name == self.cfg.camera.backend:
            return
        self.cfg.camera.backend = name
        self.capture.reopen()
        self.send_devices()

    def _h_mode(self, *args) -> None:
        if len(args) == 1 and isinstance(args[0], str):
            w, h, fps = parse_mode(args[0])
            fourcc = ""
        else:
            w, h, fps = int(args[0]), int(args[1]), float(args[2])
            fourcc = str(args[3]) if len(args) > 3 else ""
        self.capture.set_mode(w, h, fps, fourcc)

    def _h_fourcc(self, fourcc, *args) -> None:
        c = self.cfg.camera
        self.capture.set_mode(c.width, c.height, c.fps, str(fourcc).upper())

    def _h_prop(self, name, value, *args) -> None:
        name = str(name).lower()
        if name not in PROPERTY_IDS:
            raise ValueError(f"unknown property {name}")
        self.capture.set_property(name, float(value))

    def _h_matting_enable(self, value, *args) -> None:
        self.cfg.matting_enabled = _truthy(value)

    def _h_downsample(self, value, *args) -> None:
        ratio = float(value)
        self.cfg.model.downsample_ratio = ratio

        def apply():
            if self.engine:
                self.engine.downsample_ratio = ratio
                self.send_model()
        self._on_main(apply)

    def _h_model(self, variant, precision=None, *args) -> None:
        m = self.cfg.model
        variant = str(variant).lower()
        precision = str(precision).lower() if precision else m.precision
        if (variant, precision) == (m.variant, m.precision) and self.engine is not None:
            return  # TouchDesigner re-sends everything on connect; don't reload
        m.variant, m.precision = variant, precision
        m.model_path = ""  # an explicit path would override the choice
        self._on_main(self._load_engine)

    def _h_spout_enable(self, value, *args) -> None:
        self.cfg.spout.enabled = _truthy(value)
        self._on_output(self._sync_spout)

    def _h_spout_name(self, name, *args) -> None:
        self.cfg.spout.sender_name = str(name)
        self._on_output(self._sync_spout)

    def _h_spout_invert(self, value, *args) -> None:
        self.cfg.spout.invert = _truthy(value)
        self._on_output(self._sync_spout)

    def _h_spout_source(self, value, *args) -> None:
        value = str(value).lower()
        if value not in ("camera", "foreground"):
            raise ValueError("source must be camera or foreground")
        self.cfg.spout.rgb_source = value

    def _h_spout_premult(self, value, *args) -> None:
        self.cfg.spout.premultiply = _truthy(value)

    def _h_vcam_enable(self, value, *args) -> None:
        self.cfg.virtualcam.enabled = _truthy(value)
        self._on_output(self._sync_vcam)

    def _h_vcam_mode(self, value, *args) -> None:
        value = str(value).lower()
        if value not in ("raw", "matted", "alpha"):
            raise ValueError("vcam mode must be raw, matted or alpha")
        self.cfg.virtualcam.mode = value
        self._on_output(self._sync_vcam)

    def _h_vcam_color(self, r, g, b, *args) -> None:
        rgb = [float(r), float(g), float(b)]
        if max(rgb) <= 1.0:  # TouchDesigner colours are 0..1
            rgb = [c * 255.0 for c in rgb]
        self.cfg.virtualcam.color = [int(round(c)) for c in rgb]
        self._on_output(self._sync_vcam)

    # ---- state reports ----------------------------------------------------
    def send_devices(self) -> None:
        devices = list_devices(self.cfg.camera.backend)
        flat: List[str] = []
        for d in devices:
            flat += [d.stable_id, d.label]
        self.send("/rvm/devices", *flat)

    def send_camera(self) -> None:
        info = self.capture.info
        dev = info.device
        self.send("/rvm/camera", dev.stable_id if dev else "", dev.label if dev else "",
                  info.width, info.height, float(info.fps), info.fourcc)
        flat: list = []
        for k, v in info.properties.items():
            flat += [k, float(v)]
        if flat:
            self.send("/rvm/props", *flat)

    def send_model(self) -> None:
        e = self.engine
        self.send("/rvm/model", self.cfg.model.variant, self.cfg.model.precision,
                  e.device if e else "none", ",".join(e.providers) if e else "",
                  float(self.cfg.model.downsample_ratio), e.model_name if e else "")

    def send_full_state(self) -> None:
        self.send("/rvm/modes", *[f"{w}x{h}@{f}" for w, h, f in COMMON_MODES])
        self.send("/rvm/fourccs", *FOURCCS)
        self.send("/rvm/propnames", *PROPERTY_IDS.keys())
        self.send_devices()
        self.send("/rvm/status", self.capture.state, "")
        self.send_camera()
        self.send_model()
        self.send("/rvm/outputs", int(self.spout is not None), self.cfg.spout.sender_name,
                  int(self.vcam is not None), self.vcam.device_name if self.vcam else "")

    def _camera_status(self, state: str, msg: str) -> None:
        self.send("/rvm/status", state, msg)

    def _camera_info(self, info: CaptureInfo) -> None:
        self.send_camera()

    # =====================================================================
    # Engine and outputs (main thread only)
    # =====================================================================
    def _load_engine(self) -> None:
        m = self.cfg.model
        self.send("/rvm/status", self.capture.state, f"loading model {m.variant} {m.precision}...")
        try:
            model_dir = Path(m.model_dir) if m.model_dir else default_model_dir()
            path = Path(m.model_path) if m.model_path else ensure_model(m.variant, m.precision, model_dir)
            self.engine = RVMEngine(path, m.providers, m.downsample_ratio, trt_cache_dir=model_dir / "trt_cache")
            if self.engine.device == "cpu":
                self.send("/rvm/error", "RVM is running on the CPU: install onnxruntime-gpu and CUDA for real-time speed")
        except Exception as exc:
            log.exception("Could not load RVM model")
            self.send("/rvm/error", f"model load failed: {exc}")
        self.send_model()

    def _reset_engine(self) -> None:
        if self.engine:
            self.engine.reset()

    def _sync_spout(self) -> None:
        s = self.cfg.spout
        if not s.enabled:
            if self.spout:
                self.spout.close()
                self.spout = None
            return
        try:
            if self.spout is None:
                self.spout = SpoutOutput(s.sender_name, s.invert)
            else:
                self.spout.set_name(s.sender_name)
                self.spout.invert = s.invert
        except Exception as exc:
            log.error("Spout unavailable: %s", exc)
            self.send("/rvm/error", f"spout: {exc}")
            s.enabled = False
            self.spout = None

    def _sync_vcam(self) -> None:
        v = self.cfg.virtualcam
        if not v.enabled:
            if self.vcam:
                self.vcam.close()
                self.vcam = None
            return
        try:
            if self.vcam is None:
                self.vcam = VirtualCamOutput(v.backend, v.device, v.mode, v.color)
            else:
                self.vcam.mode = v.mode
                self.vcam.set_color(v.color)
        except Exception as exc:
            log.error("Virtual webcam unavailable: %s", exc)
            self.send("/rvm/error", f"virtual webcam: {exc}")
            v.enabled = False
            self.vcam = None

    # =====================================================================
    # Lifecycle
    # =====================================================================
    def save(self) -> None:
        self.cfg.save(self.cfg_path)
        self.send("/rvm/saved", str(self.cfg_path))

    def stop(self) -> None:
        self._running.clear()

    def run(self) -> None:
        self._running.set()
        self._start_osc()
        self.send("/rvm/hello", __version__)
        self._load_engine()
        self.outputs.start()
        self._on_output(self._sync_spout)
        self._on_output(self._sync_vcam)
        self.capture.start()
        self.send_full_state()

        last_seq = 0
        next_beat = 0.0
        next_log = time.perf_counter() + 5.0
        try:
            while self._running.is_set():
                self._run_main_tasks()
                seq, frame, t_frame = self.capture.wait_frame(last_seq, timeout=0.1)
                now = time.perf_counter()
                if now >= next_beat:
                    self._beat()
                    next_beat = now + self.cfg.osc.heartbeat_interval
                if now >= next_log:
                    self._log_stats()
                    next_log = now + 5.0
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                self._process(frame, t_frame)
        except KeyboardInterrupt:
            log.info("Interrupted")
        finally:
            self._shutdown()

    def _run_main_tasks(self) -> None:
        while True:
            try:
                fn = self._main_tasks.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as exc:
                log.exception("main-thread task failed")
                self.send("/rvm/error", str(exc))

    def _stage(self, key: str, seconds: float) -> None:
        acc = self._stages[key]
        acc[0] += seconds
        acc[1] += 1

    def _process(self, frame: np.ndarray, t_frame: float) -> None:
        """Main thread: matting only, then hand the frame to the output thread.

        Spout and the alpha virtual webcam each get their own RGBA image built
        on the GPU: Spout's follows the Spout RGB and Premultiply settings,
        and the virtual webcam's matches its mode (raw, matted, or straight
        alpha)."""
        s = self.cfg.spout
        spout_key = vcam_key = None
        if self.spout is not None:
            spout_key = "rgba_{}{}_u8".format("fgr" if s.rgb_source == "foreground" else "cam",
                                              "_pm" if s.premultiply else "")
        if self.vcam is not None:
            vcam_key = self.vcam.gpu_key()
        t0 = time.perf_counter()
        res = {}
        if self.cfg.matting_enabled and self.engine is not None:
            wanted = {"pha_u8"} | {k for k in (spout_key, vcam_key) if k}
            try:
                bg = self.vcam.color_rgb01 if self.vcam is not None else (0.0, 1.0, 0.0)
                res = self.engine.process(frame, outputs=wanted, bg_rgb=bg)
            except Exception as exc:
                log.exception("Inference failed")
                self.send("/rvm/error", f"inference: {exc}")
                self.engine = None
        # alpha None = matting off (or failed): the image is fully opaque, so
        # every output is the same RGBA and is built once on the output thread.
        alpha = res.get("pha_u8")
        dt = time.perf_counter() - t0
        self._stage("infer", dt)
        self.infer_ms = dt * 1000.0 if self.infer_ms == 0 else self.infer_ms * 0.9 + dt * 100.0
        self.outputs.submit((frame, alpha, res.get(spout_key), res.get(vcam_key), vcam_key, t_frame))

    def _output(self, job) -> None:
        """Output thread: Spout, virtual webcam, preview."""
        frame, alpha, spout_rgba, vcam_rgba, vcam_key, t_frame = job
        t1 = time.perf_counter()  # the shared conversion below counts toward "spout"
        if alpha is None:
            # Matting off: one fast conversion (alpha = 255) serves every
            # output. Premultiplying and compositing change nothing at full
            # opacity, so all modes share it.
            opaque = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
            spout_rgba = vcam_rgba = opaque
            vcam_key = VirtualCamOutput.OPAQUE
        if self.spout is not None:
            if spout_rgba is None:  # matting failed for this frame
                spout_rgba = make_rgba(frame, alpha)
            self.spout.send(spout_rgba)
            t2 = time.perf_counter()
            self._stage("spout", t2 - t1)
            t1 = t2
        if self.vcam is not None:
            try:
                self.vcam.send(frame, alpha, self.capture.info.fps, rgba=vcam_rgba, rgba_key=vcam_key)
            except Exception as exc:
                log.exception("Virtual webcam send failed")
                self.send("/rvm/error", f"virtual webcam: {exc}")
                self.cfg.virtualcam.enabled = False
                self.vcam.close()
                self.vcam = None
            t2 = time.perf_counter()
            self._stage("vcam", t2 - t1)
            t1 = t2
        if self.preview:
            self._show_preview(frame, alpha)
            self._stage("preview", time.perf_counter() - t1)

        done = time.perf_counter()
        self.latency_ms = (done - t_frame) * 1000.0
        if self._last_out:
            dt = done - self._last_out
            if dt > 0:
                inst = 1.0 / dt
                self.out_fps = inst if self.out_fps == 0 else self.out_fps * 0.9 + inst * 0.1
        self._last_out = done

    def _show_preview(self, frame: np.ndarray, alpha: np.ndarray) -> None:
        """Debug window: camera | alpha | composite over grey. Press q to quit."""
        import cv2

        h, w = frame.shape[:2]
        scale = min(1.0, 640.0 / w)
        size = (int(w * scale), int(h * scale))
        f = cv2.resize(frame, size)
        a = cv2.resize(alpha, size) if alpha is not None else np.full(size[::-1], 255, np.uint8)
        grey = np.full_like(f, 128)
        wa = a.astype(np.float32) / 255.0
        comp = cv2.blendLinear(f, grey, wa, 1.0 - wa)
        cv2.imshow("rvm_bridge preview (q to quit)", np.hstack([f, cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), comp]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self.stop()

    def _log_stats(self) -> None:
        stages, self._stages = self._stages, {k: [0.0, 0] for k in self._stages}
        if self.capture.state != LIVE:
            return
        parts = [f"{'matting' if k == 'infer' else k} {tot * 1000.0 / n:.1f}"
                 for k, (tot, n) in stages.items() if n]
        dropped, self.outputs.dropped = self.outputs.dropped, 0
        log.info("camera %.1f fps | output %.1f fps | latency %.1f ms | avg ms: %s%s",
                 self.capture.measured_fps, self.out_fps, self.latency_ms, ", ".join(parts),
                 f" | output busy, skipped {dropped}" if dropped else "")

    def _beat(self) -> None:
        self._heartbeat += 1
        self.send("/rvm/heartbeat", self._heartbeat)
        live = self.capture.state == LIVE
        self.send("/rvm/stats",
                  float(self.capture.measured_fps if live else 0.0),
                  float(self.out_fps if live else 0.0),
                  float(self.infer_ms if live else 0.0),
                  float(self.latency_ms))

    def _shutdown(self) -> None:
        log.info("Shutting down")
        self.capture.stop()
        self.capture.join(timeout=3)
        self.outputs.stop()
        self.outputs.join(timeout=3)
        self.send("/rvm/status", "stopped", "bridge exited")
        if self._osc_server:
            self._osc_server.shutdown()


class OutputWorker(threading.Thread):
    """Runs the outputs on their own thread. Holds at most one pending frame:
    if outputs fall behind, the older frame is replaced by the newest one,
    so latency can't build up."""

    def __init__(self, bridge: "Bridge"):
        super().__init__(name="outputs", daemon=True)
        self.bridge = bridge
        self._tasks: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._cond = threading.Condition()
        self._job = None
        self._stop_flag = False
        self.dropped = 0

    def submit(self, job) -> None:
        with self._cond:
            if self._job is not None:
                self.dropped += 1
            self._job = job
            self._cond.notify()

    def post(self, fn: Callable[[], None]) -> None:
        self._tasks.put(fn)
        with self._cond:
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop_flag = True
            self._cond.notify()

    def _run_tasks(self) -> None:
        while True:
            try:
                fn = self._tasks.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as exc:
                log.exception("output task failed")
                self.bridge.send("/rvm/error", str(exc))

    def run(self) -> None:
        b = self.bridge
        while True:
            self._run_tasks()
            with self._cond:
                if self._job is None and not self._stop_flag:
                    self._cond.wait(0.1)
                if self._stop_flag:
                    break
                job, self._job = self._job, None
            if job is None:
                continue
            try:
                b._output(job)
            except Exception as exc:
                log.exception("output failed")
                b.send("/rvm/error", f"output: {exc}")
        # Spout/vcam/preview resources were created on this thread; release here.
        if b.spout:
            b.spout.close()
            b.spout = None
        if b.vcam:
            b.vcam.close()
            b.vcam = None
        if b.preview:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass

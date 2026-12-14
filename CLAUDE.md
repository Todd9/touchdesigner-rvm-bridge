# CLAUDE.md: working notes for this repo

Handoff notes for anyone (human or AI) continuing development. The README is
for users. This file covers how the code fits together, why it's built that
way, and what has been learned on real hardware.

## What this is

A Python app that captures a webcam, runs Robust Video Matting (RVM) on the GPU
with ONNX Runtime, and sends RGBA (camera colour + matte) to TouchDesigner over
Spout. It's controlled over OSC by a TouchDesigner component. An optional
virtual webcam output uses pyvirtualcam. Windows + NVIDIA only (v1). GPL-3.0.

Maintainer setup: Windows, RTX 3090 Ti, Elgato Facecam (YoloCam S3 also
available), TouchDesigner 2025, repo at `R:\Projects\TouchDesigner Toys\touchdesigner-rvm-bridge`.
Python is launched as `py` (plain `python` hits the Microsoft Store shortcut).

## Layout

| Path | Role |
|---|---|
| `rvm_bridge/__main__.py` | CLI (`python -m rvm_bridge`), merges flags into the config |
| `rvm_bridge/config.py` | Dataclass config, JSON load/save (unknown keys ignored) |
| `rvm_bridge/cameras.py` | Camera enumeration, stable IDs, `match_device`, property names |
| `rvm_bridge/capture.py` | `CaptureThread`: owns the camera, reconnects, newest-frame slot |
| `rvm_bridge/matting.py` | ONNX graph wrapping + `RVMEngine` (IO binding, recurrent state) |
| `rvm_bridge/models.py` | Downloads official RVM weights to `%LOCALAPPDATA%\rvm_bridge\models` |
| `rvm_bridge/outputs.py` | `SpoutOutput`, `VirtualCamOutput`, `make_rgba` CPU fallback |
| `rvm_bridge/bridge.py` | `Bridge` (OSC, inference loop, stats) + `OutputWorker` thread |
| `td/src/*.py` | TouchDesigner component source (logic module + callback DATs + builder) |
| `td/create_rvm_bridge_comp.py` | **Generated** single-file builder (paste into a Text DAT) |
| `tools/build_td_setup.py` | Regenerates the file above from `td/src/` |
| `tests/` | pytest; downloads the small MobileNetV3 fp32 model once |

## Architecture

```
camera -> [capture thread] -> latest-frame slot -> [main thread: RVM] -> one-slot job -> [output thread] -> Spout / vcam / preview
                                         ^                     ^                                 ^
                                         +----- OSC thread queues commands to the owning thread -+
```

- **Three pipeline threads, each owning its resources.** Capture owns the
  `cv2.VideoCapture` (not thread-safe). Main owns the ONNX session. The output
  thread owns Spout (its OpenGL context is thread-bound), the virtual webcam
  and the preview window. Other threads never touch these directly: they post
  closures (`CaptureThread._post`, `Bridge._on_main`, `Bridge._on_output`).
- **Newest frame wins.** Both hand-offs hold a single slot, and a newer frame
  overwrites an unconsumed one (`OutputWorker.dropped` counts these; it shows
  as "output busy, skipped N" in the log). Latency can't build up.
- **Throughput is max(stage), not sum(stage),** because inference and output
  overlap.

### Matting (`matting.py`)

- `wrap_model()` edits the official RVM ONNX graph (opset 12) once and caches
  it next to the model as `*_bridge_vN.onnx`. Added:
  - Input `src_bgr_u8` [1,H,W,3] uint8: the OpenCV frame as-is. Cast, scale,
    BGR to RGB and NHWC to NCHW all happen in-graph.
  - Input `bg_rgb` [3] float (0..1): background colour for the matted image.
  - Outputs (`IMAGE_OUTPUTS`): `pha_u8`, `fgr_bgr_u8`, `rgba_cam_u8`,
    `rgba_fgr_u8`, `rgba_cam_pm_u8`, `rgba_fgr_pm_u8` (premultiplied),
    `rgba_raw_u8` (opaque camera), `rgba_matted_u8` (person over `bg_rgb`).
- `RVMEngine.process(frame, outputs=..., bg_rgb=...)` binds only the requested
  outputs to CPU. Everything else, plus the recurrent state `r1..r4`, stays on
  the GPU (OrtValues fed back each frame).
- Recurrent state resets on resolution change, `downsample_ratio` change, or
  `/rvm/matting/reset`.
- **When you change the wrapped graph, bump `WRAP_SUFFIX`** (currently
  `_bridge_v5.onnx`), or users keep the stale cached graph. The test
  `test_wrapped_model_matches_original` checks it against the raw model.
- `ort.preload_dlls()` loads CUDA/cuDNN from the `onnxruntime-gpu[cuda,cudnn]`
  pip extras. ORT log severity is 3 (errors only) unless `--log-level DEBUG`.

### Per-frame routing (`Bridge._process` / `_output`)

- Spout's key is `rgba_{cam|fgr}[_pm]_u8`, from the Spout RGB and Premultiply settings.
- The virtual webcam's key comes from `VirtualCamOutput.gpu_key()` per mode. The key
  travels with the job, and `send()` ignores an image built for a different mode
  (the mode can change between inference and output).
- **Matting off (alpha is None):** the output thread does one
  `cv2.cvtColor(BGR2RGBA)` and every output shares it (key `OPAQUE`). At full
  opacity, premultiply, matted and alpha all equal the camera image.

### Camera identity (`cameras.py`)

Never store OpenCV indices (Windows reorders them). The `CameraRef` holds the
device path, VID/PID and name. `match_device` tries, in order: exact path
(case-insensitive) → VID/PID (prefer same name) → name. An empty ref means the first
camera. Uses `cv2_enumerate_cameras`. DirectShow is the default backend
(property control and the settings dialog only work there).
`OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` is set before importing cv2.

### OSC and the TouchDesigner component

- The bridge listens on 7400 and sends to 7401. The full protocol table is in the README.
- **TD's parameters are the source of truth while connected.** On every
  `/rvm/hello`, TD re-sends all settings (`rvm_logic.push_all`). The bridge
  ignores settings it already has (same camera, mode, model, backend), so
  reconnects never interrupt the feed. Keep new handlers idempotent the same way.
- Incoming messages only update read-only status params and menus, which
  avoids parameter feedback loops.
- Watchdog: if no heartbeat arrives for 2 s, Alive goes off, and TD pings every 2 s.
- **After editing `td/src/`, run `python tools/build_td_setup.py`.** CI fails if
  the generated file is stale. Users must re-run the builder in TD (it replaces
  the component, so Python Exe and Working Dir have to be set again).
- The TD code was written without TD available. The parameter-name guesses are
  wrapped in `setp()`. It has been confirmed working in TD 2025.32460.

## Lessons from real hardware

- **Spout: send `GL_RGBA`.** Sending BGRA with `GL_BGRA_EXT` arrived in TD with
  R and B swapped. The GPU graph builds RGBA directly.
- **Premultiply bug (fixed):** never let one output reuse another output's RGBA
  unless both want the same variant. Spout and the vcam have separate keys.
- **ONNX Runtime "1 Memcpy nodes are added" warning:** it copies the
  4-byte `downsample_ratio` to the GPU. Harmless, and now hidden.
- **Facecam negotiates UYVY** when YUY2 is requested. Both are uncompressed 4:2:2, so this is fine.
- **Unity Capture driver:** lists all 22 modes as 24-bit RGB first, then the same modes as 32-bit
  ARGB, all at 30 Hz. TD's Video Device In shows each resolution once and
  picks the 24-bit one, so **alpha over the virtual webcam doesn't reach TD**,
  and TD receives 30 fps. pyvirtualcam's OBS backend accepts only 3-channel
  input (no RGBA). These limitations are documented in the README, and the fork
  is listed on the roadmap.

## Measured performance (3090 Ti, 1080p60, Facecam)

| Config | Matting ms | Spout ms | Notes |
|---|---|---|---|
| ResNet50 fp16, downsample 0.25 | 7.5–11 | | Before parallel outputs: Spout 5.1 ms (CPU merge) |
| ResNet50 fp16, downsample 0.4, parallel outputs, GPU RGBA | ~10.7 | 0.9 | Output steady at 60, latency ~15 ms (preview on, ~3.7 ms) |
| MobileNetV3 fp16 + vcam alpha (Unity Capture) | 9.5–10.5 | 1.0 | vcam alpha ~1.3 ms. Raw/matted also ~1.3 ms after the GPU-built change |

The matting time includes the frame upload and the requested downloads. Larger
`downsample_ratio` values cost roughly in proportion to the pixels in the coarse pass.

## Open threads / next ideas

- **Second AI model (pose, depth, hands…).** With RVM at ~8–11 ms of the
  16.7 ms frame budget, a second model probably needs its own thread. Idea
  under consideration: give it the **previous frame's matte** (cached, one frame
  old) so it can mask its input without waiting for RVM. A "last matte" slot
  fed by the main thread would fit the existing pattern. Images go out as
  extra Spout senders. Keypoints and boxes go to TD over OSC (or something more
  compact at high rates).
- Roadmap (README): forked Unity Capture driver (ARGB first, 60 fps, own name,
  built by GitHub Actions), NDI output, macOS (Syphon/CoreML).

## Testing

- `pytest` (16 tests): camera matching, graph-wrap equivalence vs the raw model,
  premultiplied/raw/matted outputs, the virtual webcam via a fake pyvirtualcam,
  and config round-trips.
- The Windows parts (Spout, DirectShow, real drivers) can only be tested on
  the maintainer's machine. For simulations, inject fake `SpoutGL` /
  `pyvirtualcam` modules via `sys.modules` and run `Bridge` with
  `cfg.source_file` pointing to a looping video (`--source` on the CLI).
- The log line every 5 s gives camera/output fps, latency and average ms per stage.

# TouchDesigner RVM Bridge

Real-time background removal for TouchDesigner using
[Robust Video Matting (RVM)](https://github.com/PeterL1n/RobustVideoMatting).

A small Python app captures your webcam, runs RVM on the GPU, and sends the
result into TouchDesigner over **Spout** as one RGBA image: the camera picture in
RGB with RVM's soft alpha matte in the alpha channel. Image and matte always
arrive as a matched pair, so there is no delay to line up the way there is with
the NVIDIA Background TOP. A TouchDesigner component controls everything over
OSC.

```
 webcam ──► rvm_bridge (Python) ──Spout RGBA──► TouchDesigner (Spout In TOP)
                 │       ▲
                 │       └──── OSC control ◄──── rvm_bridge COMP parameters
                 └──► optional virtual webcam (raw or matted) ──► MediaPipe, OBS, Zoom…
```

**Why RVM?** It produces a real alpha matte (hair, motion blur, soft edges)
instead of a hard mask, and it uses information from previous frames, so edges
stay steadier than per-frame segmentation.

> **Status: v0.1.** Tested on Windows with an RTX 3090 Ti and an Elgato Facecam
> at 1080p60: camera capture, RVM on CUDA, Spout into TouchDesigner, the
> TouchDesigner component, and the virtual webcam all work. One known limitation:
> alpha over the virtual webcam doesn't reach TouchDesigner (see
> [Virtual webcam](#virtual-webcam)). Please open an issue with what you find on
> other hardware.

## Requirements

- Windows 10/11 and an NVIDIA RTX GPU with a current driver
- Python 3.10–3.13. This is a separate install from TouchDesigner's built-in Python.
- TouchDesigner 2023 or newer
- Optional, for the virtual webcam output: the
  [Unity Capture](https://github.com/schellingb/UnityCapture) driver (needed for
  alpha), or [OBS Studio](https://obsproject.com) (provides "OBS Virtual Camera")

## Install

```bat
git clone https://github.com/Todd9/touchdesigner-rvm-bridge.git
cd touchdesigner-rvm-bridge
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`onnxruntime-gpu[cuda,cudnn]` installs the CUDA and cuDNN libraries through
pip, so you don't need a separate CUDA Toolkit install. On first run, the RVM
weights (15–100 MB) are downloaded to `%LOCALAPPDATA%\rvm_bridge\models`.

## Try it without TouchDesigner

```bat
python -m rvm_bridge --list-cameras
python -m rvm_bridge --camera "YoloCam S3" --mode 1920x1080@60 --preview
```

`--preview` opens a window showing camera | alpha | composite. Press `q` to quit.
If the log says `RVM ... on cpu`, the GPU isn't being used. See Troubleshooting.

## TouchDesigner setup

1. Create a **Text DAT**, paste in the contents of
   [`td/create_rvm_bridge_comp.py`](td/create_rvm_bridge_comp.py), then
   right-click it and choose **Run Script**. This builds an `rvm_bridge` component next to it.
2. On the component's **Bridge** page:
   - **Python Exe**: `py` (the default, the Windows Python launcher) works if you
     installed the requirements into your normal Python. If you used a venv, give
     the full path instead: `C:\path\to\touchdesigner-rvm-bridge\.venv\Scripts\python.exe`.
     Plain `python` often points at the Microsoft Store shortcut and fails.
   - **Working Dir**: `C:\path\to\touchdesigner-rvm-bridge`
   - Press **Start Bridge** (or turn on **Start With Project**).
3. Choose your camera under **Camera › Device**. The component's output
   (`out1`) is the RGBA image.
4. Right-click the component and choose **Save Component .tox** to reuse it.

You can also run the bridge yourself from a terminal. The component finds it
through OSC whether or not it launched it.

### Parameters

| Page | Parameter | What it does |
|---|---|---|
| Bridge | Status / Message / Alive | Connection and camera state; **Alive** turns off if heartbeats stop for 2 s |
| Bridge | Camera FPS / Output FPS / Inference ms / Latency ms | Live performance numbers |
| Camera | Backend | DirectShow (default, best for camera controls) or Media Foundation |
| Camera | Device | Camera menu. Stores a stable ID, not an index (see below) |
| Camera | Mode / Pixel Format | e.g. `1920x1080@60`, `YUY2`. Use uncompressed formats (YUY2/NV12) for clean edges |
| Camera | Property / Value / Set | UVC controls (exposure, gain, focus, white balance…). Values depend on the driver |
| Camera | Driver Settings Dialog | Opens the camera driver's own settings window (DirectShow only) |
| Matting | Model / Precision | MobileNetV3 (fast) or ResNet50 (better edges); FP16 recommended |
| Matting | Downsample Ratio | See *Tuning* |
| Matting | Reset Temporal State | Clears RVM's memory of previous frames if it gets stuck on something wrong |
| Outputs | Spout RGB | Camera image, or RVM's predicted foreground (removes background colour spill on edges) |
| Outputs | Flip / Premultiply | Spout image options |
| Outputs | Virtual Webcam / Image / Colour | Optional webcam output: raw, composited over a colour, or with alpha |

## Camera selection that survives reordering

Windows renumbers cameras when devices are plugged, unplugged or woken up, so
the bridge never stores an index. It stores the camera's **device path**,
**USB VID/PID** and **name**, and matches them against the current device list
every time it opens a camera:

1. **Exact device path:** same camera on the same USB port. This also tells
   two identical cameras apart.
2. **Same VID/PID:** same camera model, moved to a different port.
3. **Same name.**

If the camera disappears, the bridge reports `lost`, keeps retrying with
increasing intervals, and reconnects on its own when the camera comes back.
The last working choice is saved in the config file, so it reconnects after a
reboot too.

## Tuning

**Downsample ratio.** RVM finds the person at reduced resolution, then refines
the edges at full resolution. The RVM authors suggest choosing a ratio so the
reduced image is roughly 256–512 px:

| Input | Portrait / upper body | Full body |
|---|---|---|
| 1280×720 | 0.375 | 0.6 |
| 1920×1080 | 0.25 | 0.4 |
| 3840×2160 | 0.125 | 0.2 |

Other tips:
- **ResNet50** gives noticeably better hair and fine edges and is still fast on a modern RTX card.
- **1080p60 usually beats 4K30** for live work: RVM works at reduced resolution internally anyway, and 60 fps makes the jump between frames smaller.
- Lock exposure, gain, white balance and focus. Automatic adjustments make the edges crawl.
- **TensorRT** (optional, faster): add `"TensorrtExecutionProvider"` to the front of `model.providers` in the config file. The first run builds an engine for your GPU, which can take several minutes. Engines are cached afterwards.

## Virtual webcam

Turn it on with **Outputs › Virtual Webcam** or `--vcam`. Choose the image with
**Virtual Webcam Image** or `--vcam-mode`:

| Mode | What apps receive | Driver needed |
|---|---|---|
| **Raw** | The untouched camera image. Since the bridge owns the camera, this is how other apps can still use it | OBS Virtual Camera or Unity Capture |
| **Matted** | The person composited over **Colour** | OBS Virtual Camera or Unity Capture |
| **Alpha** | The person with a real alpha channel, *if* the receiving app selects the 32-bit format (see limitations below) | Unity Capture only |

**Alpha mode** works the way some commercial virtual cameras deliver
transparency: the [Unity Capture](https://github.com/schellingb/UnityCapture)
driver offers its frames to Windows apps as 32-bit ARGB. Apps that ask for that
format (TouchDesigner's Video Device In TOP, OBS with *Video Format: ARGB*) get
the alpha; apps that don't (Zoom, browsers) just see the camera image. OBS's own
virtual camera only outputs YUV, so it can't carry alpha.

To install Unity Capture, download the repository, put its `Install` folder
somewhere permanent (the driver is registered from that location), and run
`Install.bat`. If registering fails, right-click it and choose *Run as
administrator*. With no backend configured, the bridge uses Unity Capture when it's installed
and falls back to OBS's camera otherwise. Unity Capture is also the faster
choice: it accepts RGBA, so every mode is sent as an image the GPU has already
built. Set `virtualcam.backend` to `"obs"` in the config file to force OBS.

The virtual webcam always sends straight (non-premultiplied) alpha.

### Known limitations of the stock Unity Capture driver

- **Alpha doesn't reach TouchDesigner.** Unity Capture offers every resolution
  twice: first as 24-bit RGB (no alpha), then as 32-bit ARGB. The Video Device
  In TOP's *Signal Format* menu lists each resolution only once and picks the
  24-bit version, with no way to select the ARGB one. The bridge does send
  alpha to the driver; it's lost when TouchDesigner chooses the format. Apps
  that let you choose the format explicitly (OBS: *Video Format: ARGB*) can
  receive it. **Use Spout for alpha in TouchDesigner.**
- **Advertised as 30 fps.** The driver lists every mode at 30 Hz, so apps that
  take the listed rate (TouchDesigner included) receive 30 fps even though the
  bridge sends 60.

Both are driver behaviours, not bridge settings. See [Roadmap](#roadmap).

Spout is still the better route into TouchDesigner: it hands over a GPU texture
directly, while a virtual webcam goes through shared memory and DirectShow.

For MediaPipe in TouchDesigner, the
[torinmb MediaPipe plugin](https://github.com/torinmb/mediapipe-touchdesigner)
also accepts Spout input, so you may not need the virtual webcam for it at all.

## OSC reference

The bridge listens on port **7400** and sends to **7401** (both on 127.0.0.1;
change with `--osc-port` / `--td-port` or the config file).

**To the bridge**

| Address | Arguments |
|---|---|
| `/rvm/ping` | Replies with `/rvm/hello` and the full current state |
| `/rvm/devices/refresh` | Re-sends `/rvm/devices` |
| `/rvm/camera/select` | `id` (from `/rvm/devices`; `""` = first camera) |
| `/rvm/camera/backend` | `dshow` \| `msmf` |
| `/rvm/camera/mode` | `w h fps [fourcc]`, or a single string such as `"1920x1080@60"` |
| `/rvm/camera/fourcc` | `YUY2` \| `NV12` \| `MJPG` |
| `/rvm/camera/prop` | `name value` (names listed in `/rvm/propnames`) |
| `/rvm/camera/dialog`, `/rvm/camera/reopen` | none |
| `/rvm/matting/enable` | `0/1` |
| `/rvm/matting/model` | `mobilenetv3\|resnet50 [fp16\|fp32]` |
| `/rvm/matting/downsample` | `float` |
| `/rvm/matting/reset` | none |
| `/rvm/spout/enable`, `/rvm/spout/invert`, `/rvm/spout/premultiply` | `0/1` |
| `/rvm/spout/name` | `string` |
| `/rvm/spout/source` | `camera` \| `foreground` |
| `/rvm/vcam/enable` | `0/1` |
| `/rvm/vcam/mode` | `raw` \| `matted` \| `alpha` |
| `/rvm/vcam/color` | `r g b` (0–1 or 0–255) |
| `/rvm/save` | Writes current settings to the config file |
| `/rvm/quit` | Exits the bridge |

Settings the bridge already has are ignored, so a controller can safely re-send
everything whenever it reconnects. The TouchDesigner component does exactly that.

**From the bridge**

| Address | Arguments |
|---|---|
| `/rvm/hello` | `version` |
| `/rvm/heartbeat` | `counter` (every 0.5 s) |
| `/rvm/status` | `state message`, state = `connecting` \| `live` \| `lost` \| `error` \| `stopped` |
| `/rvm/devices` | `id1 label1 id2 label2 …` |
| `/rvm/camera` | `id label width height fps fourcc` (what was actually opened) |
| `/rvm/props` | `name1 value1 name2 value2 …` |
| `/rvm/modes`, `/rvm/fourccs`, `/rvm/propnames` | lists for menus |
| `/rvm/model` | `variant precision device providers downsample filename` |
| `/rvm/outputs` | `spout_on spout_name vcam_on vcam_device` |
| `/rvm/stats` | `camera_fps output_fps inference_ms latency_ms` |
| `/rvm/error` | `message` |
| `/rvm/saved` | `path` |

## Configuration file

Default location: `%APPDATA%\rvm_bridge\config.json` (override with
`--config`). It's created by `--save` or the **Save Bridge Config** pulse.
Unknown keys are ignored, so it's safe to edit by hand. Run
`python -m rvm_bridge --help` for the command-line options.

## Troubleshooting

- **Log says `on cpu`:** check that `onnxruntime-gpu` (not plain
  `onnxruntime`) is installed. Having both installed conflicts: `pip uninstall
  onnxruntime onnxruntime-gpu`, then reinstall `onnxruntime-gpu[cuda,cudnn]`.
  Also update your NVIDIA driver.
- **Image is upside down in TouchDesigner:** turn on **Flip Spout Vertically**.
- **`could not open … (in use by another app?)`:** only one program can use a
  webcam at a time. Close the camera's own app, OBS, browser tabs, or any Video
  Device In TOP using it.
- **`opened but sent no frames (mode not supported?)`:** the camera doesn't
  support that resolution, frame rate and format combination. Try MJPG or a
  lower mode. **Active Camera** shows what was actually negotiated.
- **Camera properties do nothing:** some drivers ignore some controls through
  OpenCV. Use **Driver Settings Dialog**, or the camera maker's app. Many
  cameras store those settings in the camera itself.
- **Edges flicker or stick to the wrong object:** press **Reset Temporal State**,
  try ResNet50, and adjust the downsample ratio.

## Roadmap

Possible future work. Nothing here is scheduled.

- **Forked virtual camera driver.** A lightly modified build of Unity Capture
  (its filter is MIT-licensed) that lists the 32-bit ARGB modes first and
  advertises 60 fps, installed under its own name (for example "RVM Bridge
  Camera"). This would let TouchDesigner and other apps that take the first
  matching mode receive alpha at full frame rate over an ordinary webcam
  input. The driver has to be compiled with Visual Studio, so the plan is a
  GitHub Actions workflow that builds the DLLs from source, so users don't have
  to trust a prebuilt binary.
- **NDI output** for running the bridge on a separate machine from the show
  computer. The output code is a swappable module, so this can be added
  alongside Spout.
- **macOS support** via Syphon and CoreML.

## Development

```bat
pip install -e .[dev,vcam]
pytest
```

The tests download the small MobileNetV3 model once and check that the
bridge's GPU-friendly wrapped model gives the same output as the official one.
The TouchDesigner script is generated from `td/src/`. After editing those
files, run `python tools/build_td_setup.py`.

## License and credits

GPL-3.0, matching Robust Video Matting. See [LICENSE](LICENSE).

The RVM model and weights are by Shanchuan Lin, Linjie Yang, Imran Saleemi and
Soumyadip Sengupta. They are downloaded at runtime from the official RVM releases:

> Lin et al., *Robust High-Resolution Video Matting with Temporal Guidance*, WACV 2022.

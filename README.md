# ComfyUI-OpenCamera3DScan

ComfyUI custom nodes that turn a phone video (optionally with synchronized IMU) into a 3D mesh, plus the GPL Android
capture app that records it. A router decides per capture whether to use a single-object generative path
(Pixal3D / TRELLIS.2) or a multi-view dense path (Depth Anything 3 → 2DGS → TSDF), and an optional overnight
"full-suite" lane fits a held-out-benchmarked, provenance-labelled mesh for orbit captures of one object.

> **Licensing is mixed.** The ComfyUI node code, viewer and example are MIT. `android/` is **GPL-3.0-or-later**.
> Model weights are **not** included and each has its own licence (some non-commercial or gated). Read
> [LICENSES.md](LICENSES.md) before using this commercially.

![Example: rubber duck, final descriptive fit](examples/duck/turntable.png)

## What it does

| Capture | Route | Output |
| --- | --- | --- |
| Turntable or hand-held orbit around one object, synchronized IMU | 4 timestamp/quality-selected views → Pixal3D + TRELLIS.2 (INT8 default) → watertight check | textured GLB |
| Interior sweep or exterior walk, ≥ 8 frames | DA3-SMALL poses/depth → COLMAP → 2DGS (WSL, non-commercial) → TSDF mesh | PLY |
| Plain MP4 or `video_only` package (no proven sync) | explicit RGB-only dense fallback with a visible warning, ≥ 8 frames | PLY |
| Orbit of one object, overnight | ingest → consensus → posterior → TRELLIS.2 prior + LargeSteps refinement, scored on a frozen held-out benchmark | GLB with per-vertex provenance |
| Frames with **known cameras** (COLMAP text model or `transforms.json`) | permissive DA3-SMALL depth (pose-conditioned, triangulation-anchored) → Open3D TSDF; fails closed if views disagree | PLY |

The router never treats a plain MP4 as synchronized, never fabricates IMU data, and falls back to dense (or raises a
clear error) when the classifier is unsure or the capture is out of distribution. Details: [docs/WORKFLOWS.md](docs/WORKFLOWS.md).

## Quick start

1. Install ComfyUI (tested with 0.46.3, Python 3.13, PyTorch 2.12 + CUDA 13) and
   [ComfyUI_essentials](https://github.com/cubiq/ComfyUI_essentials).
2. Clone this repository into `ComfyUI/custom_nodes/ComfyUI-OpenCamera3DScan` and install
   `requirements.txt` into ComfyUI's Python.
3. Create the isolated runtimes you need (each script previews by default; add `-Apply`):
   `scripts/setup_python_runtimes.ps1` (mask and Mitsuba venvs, pinned ONNX models),
   `scripts/setup_dense_runtime.ps1` (DA3), optional `scripts/setup_2dgs_wsl.ps1`.
4. Download the model weights yourself, accepting each licence (DINOv3 is gated by Meta). See [docs/INSTALL.md](docs/INSTALL.md).
5. Copy `opencamera3d.example.json` to `opencamera3d.local.json`, edit the paths and run
   `python opencamera_config.py --check`.
6. Load `workflows/unified_video_to_3d.json`, set `capture_path` and queue.

Windows 10/11 with an NVIDIA GPU (12 GB tested) is the supported platform. See [docs/HARDWARE.md](docs/HARDWARE.md).

## Documentation

| Topic | File |
| --- | --- |
| Installation, runtimes, model acquisition and hashes | [docs/INSTALL.md](docs/INSTALL.md) |
| Workflows and nodes | [docs/WORKFLOWS.md](docs/WORKFLOWS.md) |
| Capturing with the Android app; package format | [docs/CAPTURE.md](docs/CAPTURE.md), [android/docs/CAPTURE_PACKAGE_SPEC.md](android/docs/CAPTURE_PACKAGE_SPEC.md) |
| VRAM, INT8/BF16, offload | [docs/HARDWARE.md](docs/HARDWARE.md) |
| Capture-regime classifier and OOD handling | [docs/CLASSIFIER.md](docs/CLASSIFIER.md) |
| Fidelity lane and frozen benchmark | [docs/FIDELITY.md](docs/FIDELITY.md), [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| Dense backends (2DGS, DA3 + TSDF) | [docs/DENSE_BACKENDS.md](docs/DENSE_BACKENDS.md) |
| Interactive GLB viewer | [docs/VIEWER.md](docs/VIEWER.md) |
| What has been validated, with numbers | [docs/VALIDATION.md](docs/VALIDATION.md) |
| Known limitations | [docs/LIMITATIONS.md](docs/LIMITATIONS.md) |
| Troubleshooting | [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) |
| Licences | [LICENSES.md](LICENSES.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |

## Example

[`examples/duck/`](examples/duck/) contains one sanitized result: a rubber duck fitted from a Pixel 10 Pro orbit
video. It is an **in-sample descriptive** fit, not held-out evidence; its vertices are labelled measured,
measured + prior, or prior-only. The source video is not published.

## Limitations (short version)

- Only views that were captured can be verified. The duck's underside and low elevations are prior-only.
- Held-out scores measure the method on folds, not the final refit on all frames.
- Distances are in SfM units unless a measured scale reference exists.
- The fidelity lane assumes one rigid object on a support plane; other captures are refused, not guessed.
- 2DGS is non-commercial and runs only under WSL2. The permissive alternative (DA3 + TSDF) needs known cameras and
  gives less detail.

Full list: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Built with DINOv3

Pixal3D and TRELLIS.2 condition on Meta's DINOv3 image encoder, which is licensed separately under the
[DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). This repository does not include
DINOv3 weights. If you redistribute them you must include a copy of that agreement, and research results produced
with them must acknowledge their use. See [LICENSES.md](LICENSES.md).

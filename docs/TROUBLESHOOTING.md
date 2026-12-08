# Troubleshooting

## Setup

| Symptom | Cause and fix |
| --- | --- |
| A node says a runtime or model is missing | Run `python opencamera_config.py --check`. `MISSING:` lines are required; `optional:` lines (2DGS, SAM2) matter only if you use those features. Set the path in `opencamera3d.local.json` or point `OPENCAMERA3D_CONFIG` at your config. See [INSTALL.md](INSTALL.md). |
| The nodes don't appear in ComfyUI | Check the ComfyUI console for an import error. The repository folder must sit directly in `custom_nodes/`, and ComfyUI's own Python needs only `requirements.txt`. Heavy dependencies live in the separate runtimes. |
| `pip` wants to downgrade NumPy in ComfyUI's venv | Don't. DA3 and Open3D go in their own venv (`scripts/setup_dense_runtime.ps1`). Never install `requirements/*-runtime.txt` into ComfyUI's Python. |
| A setup script did nothing | The scripts only preview unless you pass `-Apply`. |

## Dense route

| Symptom | Cause and fix |
| --- | --- |
| `NameError: reference_view_strategy` from `da3 images` | A bug in the pinned DA3 revision. The node calls `da3 auto` instead; use that if you run DA3 by hand. |
| `UnicodeEncodeError` / `charmap` codec errors from DA3 on Windows | DA3 prints emoji, which a CP1252 console can't encode. Set `PYTHONIOENCODING=utf-8`. The node does this for you. |
| 2DGS fails to start | Check that WSL2 is installed, `wsl -l -v` shows your distro, and `scripts/setup_2dgs_wsl.ps1 -Apply` completed. The 2DGS solve needs CUDA 11.8 and several GB of disk inside WSL. |
| 2DGS runs out of GPU memory | Raise `resolution_divisor`, use fewer frames (`dense_frame_count`), or lower `iterations` for a smoke test. 10k iterations peaked at 11.7 GB on 24 views. |
| The dense output looks worse than expected | Check which `solver_mode` ran. `da3_poisson_fallback` is lower quality and only runs when you choose it. A failed 2DGS run is an error, not a silent fallback. |
| `DA3 + TSDF … rejected the views as inconsistent` | The depth-consistency gate failed, so no mesh is written. Check that the cameras belong to these exact frames (matching file names, same image size, undistorted), that neighbouring views overlap and have texture, and keep `drop_failed_views` on. The manifest path in the error lists the reasons. The gate cannot detect cameras that are wrong in the same way for every view. |
| `DA3 + TSDF` can't read my cameras | Supply a COLMAP **text** model (`cameras.txt`, `images.txt`) with PINHOLE / SIMPLE_PINHOLE cameras, or a NeRF `transforms.json`. Binary COLMAP models and distorted camera models are not accepted. |

## Routing

| Symptom | Cause and fix |
| --- | --- |
| An object orbit was routed to dense | The heuristic is untuned and calls long orbits `exterior_walk`. Set `route_override = pixal3d`, train a classifier, or use the full-suite workflow. |
| `RGB-only capture has N frames; dense fallback requires at least 8` | Plain video or images without IMU need at least 8 frames. Lower `sample_stride` or record longer. |
| `route_override = pixal3d` is refused | Pixal3D needs a synchronized capture (IMU), at least 4 frames and 2 s. |
| A package from the app says `video_only` | The manifest lists the reasons, such as a non-REALTIME timestamp source, too few matched frames or missing IMU. See [CAPTURE.md](CAPTURE.md) and [android/docs/CAPTURE_PACKAGE_SPEC.md](../android/docs/CAPTURE_PACKAGE_SPEC.md). |

## Pixal3D and TRELLIS.2

| Symptom | Cause and fix |
| --- | --- |
| Out of memory with the BF16 TRELLIS.2 checkpoint | Start ComfyUI with `--reserve-vram 3.5` so it offloads part of the model, or use the INT8 default. |
| `ValidateWatertightMesh` blocks the save | The mesh has open, non-manifold, degenerate or mis-wound edges. The output is unsuitable; it is not a validator bug. Check that the four views show one object. |
| The DINOv3 encoder can't be downloaded | DINOv3 is gated under Meta's licence. Accept the licence on Hugging Face, then download it yourself; this repository does not redistribute it. See [INSTALL.md](INSTALL.md). |
| Pixal3D weights are unavailable in your region | The Pixal3D model card sets `extra_gated_eu_disallowed`, so access may be refused from the EU. Check the card's current terms; we can't offer a workaround. |

## Full suite and fidelity

| Symptom | Cause and fix |
| --- | --- |
| A job waits and doesn't start | Another job holds the shared GPU lock (default `%TEMP%\comfy-opencamera-consensus-cuda0.lock`, or `gpu.lock_file`). Jobs wait for it, up to 12 hours for full-suite stages. It is an operating-system lock, so a crashed worker releases it. The file staying on disk is normal; don't delete it. If a job still waits, look for a running worker Python process. |
| `Whole-device VRAM budget already exhausted`, or a worker stops with a VRAM error | GPU memory in use, by any process, reached `max_vram_mib`. Close other GPU applications, or raise the budget to at most 11,776 MiB. |
| `FidelityBenchmark` refuses to run | It needs a frozen benchmark for the capture and a fold other than `ALL`. Any change to the frozen code or settings fails closed by design. See [FIDELITY.md](FIDELITY.md). |
| `FidelityRefine` can't find the prior spread | `prior_vertex_spread.npy` must sit next to the prior mesh. Use the mesh written by `TrellisPriorObserver`. |
| The capture fails at consensus | The lane needs one rigid object on a support plane. Scenes, moving objects and handheld objects are rejected. |

# Installation

Tested on Windows 11 with an RTX 3060 12 GB, ComfyUI 0.46.3 (Comfy Desktop), Python 3.13.12 and PyTorch
2.12.1 + cu130. Linux is untested; the 2DGS backend requires WSL2 on Windows.

The pipeline deliberately keeps heavy dependencies **out of ComfyUI's Python**. It calls three separate Python 3.12
virtual environments as subprocesses. Each is optional, and each node tells you which one it is missing.

| Runtime | Used by | Created by | Requirements |
| --- | --- | --- | --- |
| ComfyUI Python | all nodes (thin wrappers) | ComfyUI | [`requirements.txt`](../requirements.txt) |
| `isolation-venv` | generic foreground masks (BiRefNet ONNX + palm detector, CPU) | `scripts/setup_python_runtimes.ps1` | [`requirements/isolation-runtime.txt`](../requirements/isolation-runtime.txt) |
| `mitsuba-venv` | posterior fit (`FullSuiteOrbitScan`, `stop_after = overnight`) | `scripts/setup_python_runtimes.ps1` | [`requirements/mitsuba-runtime.txt`](../requirements/mitsuba-runtime.txt) |
| `da3-venv` | DA3 depth/poses, Open3D meshing, TSDF, fidelity scripts | `scripts/setup_dense_runtime.ps1` | [`requirements/da3-runtime.txt`](../requirements/da3-runtime.txt) |
| WSL `runtime/2dgs` (optional, **non-commercial**) | 2DGS dense backend | `scripts/setup_2dgs_wsl.ps1` | pinned in `scripts/setup_2dgs_wsl.sh` |

## 1. ComfyUI and node dependencies

1. Install ComfyUI and [ComfyUI_essentials](https://github.com/cubiq/ComfyUI_essentials). The unified workflow
   uses its `RemBGSession+` (U²-Net, CPU) and `ImageRemoveBackground+` nodes.
2. Clone this repository:

   ```powershell
   cd <ComfyUI>\custom_nodes
   git clone https://github.com/mdesenfants/ComfyUI-OpenCamera3DScan
   <ComfyUI python> -m pip install -r ComfyUI-OpenCamera3DScan\requirements.txt
   ```

3. The Pixal3D and TRELLIS.2 nodes in the workflows are ComfyUI core nodes in 0.46.x. Older ComfyUI versions do not
   have them.

## 2. Isolated runtimes

Every script prints what it would do and exits unless you pass `-Apply`. By default they install under
`<workspace>\runtime`. The workspace is `OPENCAMERA3D_WORKSPACE` if set, otherwise the ComfyUI folder that
contains `custom_nodes`. This matches the defaults in `opencamera_config.py`. You need a Python 3.12 interpreter
(`py -3.12`), passed with `-Python312` if it is not found automatically.

```powershell
cd <ComfyUI>\custom_nodes\ComfyUI-OpenCamera3DScan
# Mask (isolation) and Mitsuba venvs, plus the two pinned ONNX models (~977 MB, SHA-256 verified):
.\scripts\setup_python_runtimes.ps1 -Apply -DownloadModels
# DA3 runtime (CUDA 13 PyTorch wheels, several GB) and the ungated DA3-SMALL checkpoint (137 MB):
.\scripts\setup_dense_runtime.ps1 -Apply -DownloadModel
# Optional: 2DGS in WSL2 Ubuntu-22.04 (~3 GB conda solve; Python 3.8, PyTorch 2.0, CUDA 11.8)
.\scripts\setup_2dgs_wsl.ps1 -Apply
.\scripts\smoke_dense_runtime.ps1
```

`setup_dense_runtime.ps1` pins Depth Anything 3 to commit `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` and calls
`da3 auto` with `PYTHONIOENCODING=utf-8`. In that commit `da3 images` fails with a `reference_view_strategy`
NameError, and Windows CP1252 consoles cannot print its emoji. `setup_2dgs_wsl.ps1` pins 2DGS to
`f3e3b9fa67bbd1c75e05167ff37391d8dab2a678`. It neither installs nor enables WSL, drivers or system packages.

## 3. Configuration

```powershell
copy opencamera3d.example.json opencamera3d.local.json   # git-ignored
<ComfyUI python> opencamera_config.py --check
```

Paths are resolved in this order: `OPENCAMERA3D_CONFIG`, then `opencamera3d.local.json` beside the nodes, then
built-in defaults. Relative paths resolve against `workspace`. `--check` prints every resolved path and whether it
exists. It exits with status 1 if a required location is missing. The optional `twodgs_runtime` and the study-only
`sam2_runtime` are reported as `optional:` and do not fail the check. Keys:

| Key | Default | Purpose |
| --- | --- | --- |
| `workspace` | ComfyUI folder | base for relative paths |
| `output_root` | `output/opencamera3d` | stage caches and results |
| `python.da3` / `.mitsuba` / `.isolation` | `runtime/<name>-venv/Scripts/python.exe` | isolated interpreters |
| `python.comfy` | ComfyUI's Python | used by command-line helpers |
| `models.birefnet_onnx` | `runtime/models/birefnet-general.onnx` | foreground masks |
| `models.palm_onnx` | `runtime/models/palm_detection_mediapipe_2023feb.onnx` | hand rejection |
| `models.da3_small` | `runtime/models/DA3-SMALL` | dense depth/poses |
| `models.comfy_models` | `<ComfyUI>/models` | Pixal3D / TRELLIS.2 / MoGe weights |
| `models.fidelity_third_party` | `runtime/fidelity-third-party` | MoGe, StableNormal, Marigold source checkouts ([FIDELITY.md](FIDELITY.md)) |
| `models.twodgs_runtime` | `runtime/2dgs` | WSL 2DGS install |
| `models.sam2_runtime` | `runtime/sam2-observer` | only for `studies/duck_prepared` |
| `gpu.cap_mib` | `11776` | per-job VRAM budget; workers terminate their own process above it |

## 4. Model weights (download them yourself)

**No weights are included in this repository.** Download each file from its source and accept that source's licence.
The fidelity and observer scripts check the SHA-256 values below and refuse files they do not recognise. ComfyUI's own
loader nodes do not check hashes, so verify downloads yourself (`Get-FileHash <file> -Algorithm SHA256`).

### ComfyUI models folder (`<ComfyUI>/models/…`)

| File | Folder | Source | Size | SHA-256 | Licence |
| --- | --- | --- | ---: | --- | --- |
| `pixal3d_int8_convrot.safetensors` | `diffusion_models` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D/tree/f37641be376725d324c56626007cc477f1249a69) @ `f37641be` | 5,584,555,824 | `4621eac3b715484f79303c7152af641fe0b2b14f4d0e3d394fd6922d00f955ec` | MIT (Pixal3D) |
| `pixal3d_multiview_int8_convrot.safetensors` | `diffusion_models` | same | 5,584,555,824 | `6b1eb3328930d921d3b57508d9c46cceec1c174dcedeebc14f176ab67d49f477` | MIT (Pixal3D) |
| `dino_v3_L_naf_fp32.safetensors` | `clip_vision` | same | 1,215,214,176 | `4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f` | **Meta DINOv3 License** (see below); bundled NAF Apache-2.0 |
| `trellis_2_shape_vae_bf16.safetensors` | `vae` | same, or [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) | 1,095,844,024 | `de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4` | MIT (TRELLIS.2) |
| `trellis_2_texture_vae_bf16.safetensors` | `vae` | same | 948,461,364 | `714e5ebf094a610e12a8e3b5175c18a62f37f6ea4218acb6073644456b73ab0e` | MIT (TRELLIS.2) |
| `trellis_2_int8_convrot.safetensors` (fidelity prior, default) | `diffusion_models` | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) | 5,253,048,192 | `d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31` | MIT (TRELLIS.2) |
| `trellis_2_bf16.safetensors` (optional BF16 prior) | `diffusion_models` | same | 10,338,297,616 | `bf8ebe29f2d73722ca8a17b7aa65ef07650eb26d04799ae600482058f96921b5` | MIT (TRELLIS.2) |

The router and Pixal3D workflows use the INT8 Pixal3D checkpoint and the `dino_v3_L_naf_fp32` encoder. The fidelity
lane uses the INT8 TRELLIS.2 checkpoint by default. BF16 is an option (`precision = bf16`); on the duck it gave no
fidelity gain and needs CPU offload on 12 GB ([HARDWARE.md](HARDWARE.md)).

**DINOv3.** The DINOv3 encoder weights are Meta "DINO Materials". Before you download any DINOv3-derived file,
including the Comfy-Org repackaging, request and accept Meta's licence at
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). That
repository is gated with manual approval. A re-hosted copy does not replace your acceptance of Meta's terms. Do not
redistribute DINOv3 weights without including a copy of the agreement. Publications must acknowledge their use.

**Pixal3D availability.** The upstream [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) card is MIT
but sets `extra_gated_eu_disallowed: true`. When last checked, the repository itself was not gated, so that flag had
no effect. Its gating may change; check it, and the terms, from your location before relying on it.

### Isolated runtime models (`<workspace>/runtime/models/…`)

| File | Fetched by | SHA-256 | Licence |
| --- | --- | --- | --- |
| `birefnet-general.onnx` (972,666,916 bytes) | `setup_python_runtimes.ps1 -DownloadModels`, from [rembg release v0.0.0](https://github.com/danielgatis/rembg/releases/tag/v0.0.0) `BiRefNet-general-epoch_244.onnx` | `58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c` | **not stated on the asset**; upstream BiRefNet code and weights are MIT. See [LICENSES.md](../LICENSES.md) |
| `palm_detection_mediapipe_2023feb.onnx` (3,905,734 bytes) | same, from OpenCV Zoo commit `48b10fa5` | `78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c` | Apache-2.0 |
| `DA3-SMALL/` (`model.safetensors` 137,248,940 bytes + `config.json`) | `setup_dense_runtime.ps1 -DownloadModel`, from [depth-anything/DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL) | `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf` | Apache-2.0 |

Only DA3-SMALL is supported. DA3-LARGE, GIANT and NESTED are CC BY-NC 4.0, and the pipeline was not validated with
them.

### Fidelity lane extras

The held-out benchmark and the fidelity refinement also need MoGe-2 (`geometry_estimation/moge_2_vitl_normal_fp16.safetensors`),
StableNormal / YOSO-normal, Marigold-normals, DINOv2-small (photo metric), optionally DINOv2-base (feature probe), LPIPS
and DISTS. Download and checkout steps:
[FIDELITY.md](FIDELITY.md).

## 5. Verify

```powershell
<ComfyUI python> opencamera_config.py --check
<da3-venv python> -m unittest discover -s tests
```

Then start ComfyUI, confirm that the eleven nodes appear under **3D/OpenCameraScan**, and load
`workflows/unified_video_to_3d.json`. [TROUBLESHOOTING.md](TROUBLESHOOTING.md) lists common failures.

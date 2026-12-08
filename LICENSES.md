# Licence matrix

This repository mixes components under different licences. **It is not "all MIT".** Read this page before you redistribute
anything or use it commercially. Licence texts and model cards were re-read in December 2026; they can change, so check the
linked sources before relying on them. This page records what the sources say. It is not legal advice.

## What this repository ships

| Path | Licence | Notes |
|---|---|---|
| Everything outside `android/` and `viewer/vendor/`: ComfyUI nodes, scripts, workflows, tests, viewer code, docs, `examples/` | MIT ([LICENSE](LICENSE)) | Unless a file or folder states otherwise. |
| `android/` | GPL-3.0-or-later | A modified fork of [OpenCamera Sensors](https://github.com/prime-slam/OpenCamera-Sensors) (GPL-3.0; formerly `MobileRoboticsSkoltech/OpenCamera-Sensors`), itself derived from [Open Camera](https://opencamera.org.uk/) (GPL v3 or later). Licence text: [android/LICENSE.md](android/LICENSE.md). Attribution and changes: [android/PUBLIC_EXPORT_NOTES.md](android/PUBLIC_EXPORT_NOTES.md). Some files inside keep their own Apache-2.0 notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#android-capture-app-android). |
| `viewer/vendor/` | MIT (three.js r170) | `viewer/vendor/three.LICENSE.txt`. |

**No model weights, datasets, phone captures or signed apps are distributed.** Everything in the tables below is something you
install or download yourself, and its own licence applies.

### ComfyUI and GPL

ComfyUI is GPL-3.0. Whether a custom node loaded into the ComfyUI process must itself be GPL is not settled: there is no official
Comfy-Org statement ([ComfyUI issue #3362](https://github.com/comfyanonymous/ComfyUI/issues/3362) is open), and the GPL FAQ says
it depends on how a plug-in is invoked. The node code here is MIT, which is GPL-compatible, so it can be combined with ComfyUI and
redistributed under GPL-3.0 if that is required.

## Models

"Commercial use" is a summary of the stated licence, not a guarantee. "Default" means the shipped workflows or config select it.

| Model | Used for | Licence | Commercial use | Access | Source |
|---|---|---|---|---|---|
| TRELLIS.2-4B, Comfy-Org repackage (`trellis_2_int8_convrot`, `trellis_2_bf16`, shape and texture VAEs) | Single/multi-view 3D proposals, fidelity prior. **INT8 is the default.** | MIT | Yes | Open | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| Pixal3D (`pixal3d_int8_convrot`, `pixal3d_multiview_int8`) | Synchronized-capture object route | MIT | Yes | Card has `extra_gated_eu_disallowed: true` but no `gated` key; the HF API reports `gated=False`. Not tested from the EU. | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D), [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) |
| DINOv3 ViT-L (`dino_v3_L_naf_fp32`) | Image conditioner required by the TRELLIS.2 and Pixal3D nodes | Meta DINOv3 License (custom) | Allowed, subject to use restrictions (trade controls; no military, weapons, nuclear or espionage use) | **Gated (manual approval).** You must accept Meta's terms yourself. Never bundled here. | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), [licence](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| Depth Anything 3 **DA3-SMALL** | Default dense depth/pose model | Apache-2.0 | Yes | Open | [depth-anything/DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL) |
| DA3-BASE, DA3METRIC-LARGE, DA3MONO-LARGE, DA3-LARGE-1.1 | Optional larger DA3 models | Apache-2.0 | Yes | Open | Hugging Face `depth-anything/*` |
| DA3-LARGE, DA3-GIANT, DA3NESTED-GIANT-LARGE, DA3-GIANT-1.1, DA3NESTED-GIANT-LARGE-1.1 | Not used by default | CC-BY-NC-4.0 | **No** | Open | Hugging Face `depth-anything/*` |
| BiRefNet-general ONNX (`BiRefNet-general-epoch_244.onnx`, 972,666,916 bytes, sha256 `58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c`) | Generic foreground masks (CPU) | **No licence stated on the ONNX asset.** Upstream BiRefNet code and weights are MIT; the rembg README says model weights keep their own licences. | Unclear for this file | Open | [rembg release v0.0.0](https://github.com/danielgatis/rembg/releases/tag/v0.0.0), upstream [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) |
| OpenCV Zoo palm detector (`palm_detection_mediapipe_2023feb.onnx`) | Rejects hand-covered frames | Apache-2.0 | Yes | Open | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe) |
| U²-Net (`u2net`, via rembg in ComfyUI_essentials) | Background removal in `unified_video_to_3d.json` | Apache-2.0 | Yes | Open | [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net) |
| MoGe-2 ViT-L normal (`Ruicheng/moge-2-vitl-normal`) | Normal supervision during fidelity refinement | MIT | Yes | Open | [Hugging Face](https://huggingface.co/Ruicheng/moge-2-vitl-normal) |
| StableNormal YOSO (`Stable-X/yoso-normal-v1-8-1`) | Benchmark-only normal estimator (never used for fitting) | Apache-2.0 | Yes | Open | [Hugging Face](https://huggingface.co/Stable-X/yoso-normal-v1-8-1) |
| Marigold normals LCM (`prs-eth/marigold-normals-lcm-v0-1`) | Benchmark-only normal estimator (never used for fitting) | Apache-2.0 (card) | Yes, per the card. It is a fine-tune of Stable Diffusion 2, so check the Stable Diffusion 2 terms too. | Open | [Hugging Face](https://huggingface.co/prs-eth/marigold-normals-lcm-v0-1) |
| DINOv2 small (`facebook/dinov2-small`) | Benchmark-only DINO patch-feature photo metric | Apache-2.0 | Yes | Open | [Hugging Face](https://huggingface.co/facebook/dinov2-small) |
| DINOv2 base (`facebook/dinov2-base`) | Optional benchmark-only feature probe (`dinov2probe`) | Apache-2.0 | Yes | Open | [Hugging Face](https://huggingface.co/facebook/dinov2-base) |
| SAM 2.1 tiny | Only in `studies/duck_prepared/` | Apache-2.0 | Yes | Open | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) |

### Restrictions inside upstream TRELLIS.2 and Pixal3D

These do **not** affect the shipped ComfyUI workflows, but they do affect you if you install the upstream reference pipelines:

- **nvdiffrast** and **nvdiffrec** are dependencies of Microsoft's reference TRELLIS.2 repository and are under NVIDIA Source Code
  Licenses that allow only non-commercial use outside NVIDIA. ComfyUI's native TRELLIS.2 and Pixal3D nodes (ComfyUI 0.46.3, which
  these workflows use) contain no nvdiffrast or nvdiffrec references, and this repository does not install them.
- **briaai/RMBG-2.0** is the default `rembg_model` in the upstream `pipeline.json` files of TRELLIS.2-4B and Pixal3D. It is gated,
  and its Hugging Face tag is `license:other`; secondary sources say commercial use needs a paid agreement. The shipped workflows use
  U²-Net or BiRefNet instead.

## Optional runtimes and Python packages

All of these are installed by you into separate environments; nothing here is vendored.

| Component | Used for | Licence | Commercial use |
|---|---|---|---|
| ComfyUI | Host application | GPL-3.0 | Yes (copyleft) |
| ComfyUI_essentials | `RemBGSession+` / `ImageRemoveBackground+` in the unified workflow | MIT | Yes |
| rembg | Background-removal sessions | MIT | Yes |
| Depth Anything 3 (code) | Dense depth/poses | Apache-2.0 | Yes |
| Open3D | TSDF fusion, mesh processing | MIT | Yes |
| OpenCV (`opencv-python`, `opencv-python-headless`) | SIFT anchoring for DA3 + TSDF, image I/O | Apache-2.0 | Yes |
| COLMAP / pycolmap | SfM, bundle adjustment | BSD-3-Clause | Yes |
| Mitsuba 3 / Dr.Jit | Differentiable rendering for the posterior fit | BSD-3-Clause (Mitsuba adds an "Enhancements" paragraph) | Yes |
| **2D Gaussian Splatting** (`diff-surfel-rasterization`, `simple-knn`) | Optional `2dgs_tsdf` dense mode | Inria/MPII Gaussian-Splatting License | **No.** Non-commercial research and evaluation only. Not installed by default. |
| MoGe and utils3d (source checkouts) | Fidelity normal estimator | MIT | Yes |
| StableNormal (source checkout) | Benchmark estimator | Apache-2.0 | Yes |
| Marigold (code) | Benchmark estimator | Apache-2.0 | Yes |
| LPIPS | Benchmark metric | BSD-2-Clause | Yes |
| DISTS_pytorch | Benchmark metric | MIT | Yes |
| onnxruntime, trimesh, fast-simplification, remotezip | Various | MIT | Yes |
| scikit-image, psutil | Various | BSD-3-Clause | Yes |
| Pillow | Images | MIT-CMU | Yes |
| LightGlue (with ALIKED features) / ALIKED | Feature matching, only in `studies/duck_prepared/` pose scripts | Apache-2.0 / BSD-3-Clause. LightGlue's SuperPoint weights have a restrictive licence; nothing here uses them. | Yes |

## Datasets cited in the validation evidence

Not redistributed. Only measurements from them are reported in [docs/VALIDATION.md](docs/VALIDATION.md).

| Dataset | Licence | Commercial use |
|---|---|---|
| ETH3D (`relief`) | CC BY-NC-SA 4.0 | No |
| DX.GL Polyhaven-10 "Apple" renders | CC0 1.0 | Yes |
| simorautiainen/moving-in-messy-apartment-video-with-imu (Samsung S21 video + IMU) | MIT | Yes |

## The example mesh

`examples/duck/` contains a mesh made by this pipeline from the maintainer's own phone video, with a TRELLIS.2 prior that was
conditioned with DINOv3. The DINOv3 License defines "DINO Materials" as the models, weights and code that Meta distributes;
outputs are not included in that definition and are not called derivative works, and the licence neither grants nor claims
ownership of outputs. The example is therefore offered under this repository's MIT licence, as is, with a DINOv3 acknowledgement.
Regions labelled `prior-only` in its provenance attribute are generated, not observed.

## Acknowledgements

**Built with DINOv3.** The TRELLIS.2 and Pixal3D nodes that this pipeline calls use Meta's DINOv3 vision model as their image
conditioner, and the example mesh and the TRELLIS.2 results in the docs were produced with it. DINOv3 is licensed under the
[DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), which requires publications of results
obtained with DINO Materials to acknowledge that use, and requires anyone who redistributes DINO Materials to include a copy of
the Agreement. This repository does not redistribute them.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attributions and the files you must keep if you redistribute.

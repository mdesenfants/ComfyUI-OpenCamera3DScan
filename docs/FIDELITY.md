# Fidelity lane

The fidelity lane turns one capture into a detailed, watertight mesh and measures how faithful that mesh is on
photos the fit never saw. It works on any capture that can be described by a **capture manifest**
(`fid_capture_v1`): the main pipeline's own orbit outputs, a NeRF-style `transforms.json` dataset, or a manifest you
write yourself. Nothing in it is tied to a particular object; the duck in [BENCHMARK.md](BENCHMARK.md) is a
historical study, not a calibration.

```
capture manifest ─► held-out folds ─► freeze ─┬─► train-only hull (baseline)
                                              ├─► TRELLIS.2 prior (train frames) ─► LargeSteps refinement (b3_ls_e)
                                              │      ─► provenance GLB ─► turntable
                                              └─► frozen benchmark: score any mesh on a fold's held-out frames
```

## Running it

| Entry point | Use |
| --- | --- |
| `FullSuiteOrbitScan` (`stop_after = fidelity`) | Main pipeline; its `capture_manifest` output feeds the nodes below. |
| `TrellisPriorObserver` → `FidelityRefine` | Prior, refinement and provenance GLB for one fold (or `ALL`, the in-sample final build). `TrellisPriorObserver.precision` selects the INT8 (default) or BF16 TRELLIS.2 checkpoint. |
| `FidelityBenchmark` | Scores a mesh on one fold's held-out frames. Refuses `ALL` and refuses a drifted freeze. |
| `orbit_fidelity.py` | Python API / CLI used by the nodes (below). |
| `fidelity/fid_*.py` | The individual scripts. Each reads the manifest named by `FID_CAPTURE_MANIFEST`. |

In `orbit_fidelity_fold_benchmark.json`, two string nodes, **Capture manifest** and **Fold**, feed all three nodes.
Paste the `capture_manifest` path printed by `FullSuiteOrbitScan` into the first. The fold is set in one place, so the
prior, the refinement and the score always use the same held-out frames.

```python
from pathlib import Path
import orbit_fidelity as of

job = Path("D:/jobs/apple")                       # keep job paths short (Windows MAX_PATH, see Limits)
manifest = of.prepare_capture(job, Path("D:/data/apple/transforms.json"), kind="nerf")
print(of.fold_names(manifest))                    # ['ALL', 'A0', 'A1', 'A2', ...]
lane = of.run_lane(job, manifest, fold="A0", views=4, res=1024, seeds="42", n_sets=1)   # INT8 by default
score = of.stage_for(job, manifest, "score", "A0", 11776, mesh=Path(lane["mesh"]), stride=2, photo=True)
print(of.summarize(score / "score.json", "A0"))
```

* `prepare_capture(job, source, kind="descriptive"|"nerf"|"manifest", budget=11776)` builds and validates the
  manifest, generates the folds and writes this capture's freeze, each as a cached, content-addressed stage. It
  returns the manifest path.
* `stage_for(job, manifest, step, fold, budget, **options)` runs one step: `prior`, `refine`, `export`,
  `turntable` or `score`. It verifies the freeze first.
* `run_lane(job, manifest, fold="ALL", recipe="b3_ls_e", **prior_options)` runs prior → refine → export → turntable
  and returns `prior`, `mesh`, `glb`, `provenance`, `turntable`, `scope`, `labels`, `freeze_sha256`, `manifest` and
  `trellis_precision`.
* `verify_freeze(manifest)` returns the freeze hash or raises; `summarize(score_json, fold)` returns the decision
  metrics.
* `python orbit_fidelity.py --step STEP --manifest M --fold F --stage-dir DIR [...]` is the stage worker that the
  API launches; use the API (or the nodes) rather than calling it directly.

Every stage runs in the `python.da3` interpreter from [the configuration](INSTALL.md). Stages are restartable: a
completed stage is a cache hit, and a failed one re-runs in the same folder with its `worker.log` appended.

## Capture manifest (`fid_capture_v1`)

One JSON file binds the lane to exactly one capture. Relative paths resolve against the manifest's directory.
`fidelity/fid_manifest.py validate MANIFEST` checks it.

| Key | Required | Meaning |
| --- | :---: | --- |
| `schema` | ✓ | `"fid_capture_v1"` |
| `capture` | ✓ | `{id, sha256, description}`; `sha256` identifies the source capture (64 hex characters) |
| `work_dir` | ✓ | Folds, freeze, caches, candidates and scores of **this capture only** |
| `pose_source` | ✓ | For example `colmap_sfm_all_frames` or `dataset` |
| `pose_leakage` | ✓ | Plain-language disclosure (see [Held-out folds](#held-out-folds)) |
| `imu_status` | ✓ | `synchronized`, `video_only` or `not_applicable`. Never synthesised. |
| `camera.K_convention` | ✓ | `corner` (COLMAP/NeRF: pixel centres at +0.5) or `center` (OpenCV) |
| `camera.source` | ✓ | `{K, size [w, h], distortion {model: none \| opencv, coeffs}}` of the recorded frames |
| `camera.pinhole` | ✓ | `{K, size}` of the undistorted frame that every render and metric uses |
| `frames[]` | ✓ | `{index, image, mask \| null, mask_status, registered, extrinsic, image_sha256?, mask_sha256?}`; `extrinsic` is 3×4 or 4×4 world→camera in OpenCV axes, `null` when not registered |
| `mask` | | `{threshold: 127, channel: gray \| alpha}` |
| `usable_mask_status` | | Statuses that may train or test (default `ok`, `uncertain`) |
| `up_hint`, `ground_plane` | | Approximate world up; support plane `{normal, distance}`. Estimated or omitted when absent. |
| `baselines` | | `{name: mesh}` optional reference meshes in the pose frame |
| `feature_boxes` | | `{name: {frame: [x0, y0, x1, y1]}}` optional named regions (e.g. a part you care about). Never required. |
| `scale` | | Default `{units: sfm_world_units, metric: false}`. Metric only with a measured reference. |

The validator rejects, with the offending key in the message: missing image or mask files, non-finite or ill-shaped
matrices, non-orthonormal rotations, principal points outside the frame, duplicate frame indices, image sizes that do
not match `camera.source.size`, unknown distortion models or coefficient counts, and unknown IMU statuses.

### Adapters

| Source | Command | Notes |
| --- | --- | --- |
| Main pipeline | `fid_manifest.py from-descriptive --descriptive JOB/…/descriptive.json --out M.json` | COLMAP poses of the generic lane, its masks and undistortion. `pose_source = colmap_sfm_all_frames`. |
| NeRF `transforms.json` | `fid_manifest.py from-nerf --transforms DATA/transforms.json --out M.json` | OpenGL camera-to-world → OpenCV world-to-camera; one shared camera from `fl_x/fl_y/cx/cy/w/h` (or `camera_angle_x`) and optional `k1/k2/p1/p2`; masks from each frame's `mask_file_path` or `mask_path` (frames without one are unusable). `pose_source = dataset`, `imu_status = not_applicable`. |
| Another manifest | `fid_manifest.py rebase --manifest OTHER.json --out M.json` | Copy with relative paths and a fresh `work_dir`. |

## Held-out folds

`fid_folds.py` derives folds from the manifest's own cameras, in **view space** rather than frame order:

1. **Up axis:** `up_hint`, else the ground-plane normal, else estimated from the cameras (the mean camera up vector,
   replaced by the orbit-plane normal when the camera centres are clearly planar). Any world convention works.
2. **Object centre:** the least-squares point closest to the rays through the mask centroids of all usable frames.
3. **Azimuth folds `A0…A{n-1}`:** the orbit is cut into contiguous arcs of 40° (30° or 45° when 40° does not tile
   evenly), and each fold holds out every n-th arc. Frames within 10° of a held-out arc are **buffer** frames: used
   for neither training nor testing.
4. **Elevation folds `E0` (lowest band) and `E1` (highest):** generated only when the capture spans at least 15° of
   elevation (10th–90th percentile), with a 4° buffer.
5. **Small captures** (tens of frames) still get folds. A fold left with fewer than 3 test or 6 training frames is
   dropped and listed under `dropped` with the reason. `folds.json` records every count.
6. **`ALL`** is the in-sample scope of the final build: every usable frame trains it and nothing is held out. It is
   never reported as held-out evidence and cannot be scored.

**Train-only fitting is enforced, not assumed.** Prior view selection, hull carving, refinement and provenance call
`assert_train_only` on every frame they read, and fail if a held-out or buffer frame of the fold reaches them.

**Pose-only leakage.** The poses come from one SfM (or the dataset) over all frames, including held-out ones. The
shape of a fold candidate is fitted on training frames only, but its camera poses were estimated with help from the
held-out frames. Every manifest carries this note in `pose_leakage`.

## Freeze protocol

Before any candidate is fitted, `fid_freeze.py freeze` writes `<work_dir>/benchmark/FROZEN.json`
(`fid_benchmark_freeze_v2`). It hashes:

* the generic benchmark code (`fid_manifest`, `fid_common`, `fid_env`, `fid_folds`, `fid_render`, `fid_metrics`,
  `fid_bench`, `fid_hull`, `fid_allfold`, `fid_estimators`, `fid_freeze`);
* the scoring settings, including the decision and dropped metrics;
* this capture's `folds.json`;
* the manifest's content hash and the capture id and sha256.

Rules:

* **One freeze per capture**, inside that capture's own `work_dir`. A freeze is never shared between captures.
* **Immutable.** `freeze` refuses to overwrite an existing `FROZEN.json`.
* **Fails closed.** `verify` (run by every `stage_for` call) recomputes every hash and stops on drift: changed code,
  settings, folds or manifest, an edited `FROZEN.json`, or a freeze or `folds.json` that belongs to another capture.
  A historical freeze with an older schema is also refused.
* To change anything frozen, start a new `work_dir` and freeze again. Scores from different freezes are not
  comparable.

Monocular estimator caches are computed after the freeze from frozen settings and are content-addressed by their own
files.

## Metrics

`fid_bench.py` renders the candidate at native resolution (1024 px object crops in the pinhole frame) for each
held-out frame and compares it with the photo:

* **Normals:** agreement with two independent monocular normal estimators, Marigold-normals and StableNormal (YOSO),
  overall (`err_med`), per estimator, in high-frequency bands (`mid_hf_corr`, `hf_err_med`), and as normal-edge
  F-scores at 1/2/4 px (`nedge_f2`). Pixels are weighted by estimator agreement; specular highlights are masked.
* **Silhouette:** IoU, F-scores and Chamfer distance of the rendered mask against the photo mask.
* **Photo:** LPIPS (AlexNet), DISTS, DINOv2-small patch similarity and gradient-SSIM of a view-dependent composite of
  the nearest training photos, on the whole crop and on each `feature_boxes` region when the manifest has one.
* **Paired statistics:** `fid_freeze.py compare --cand NAME --ref base_hull` reports deltas with block-bootstrap 95%
  confidence intervals per (fold, frame).

Decision metrics: `normals.err_med` (target ≥ 15% lower than the reference), `normals.lt22_A`,
`normals.mid_hf_corr`, `normals.nedge_f2`, `photo.lpips`, `photo.dists`, `photo.grad_ssim` (all better) and `iou`
(may not drop by more than 0.01). Metrics that failed the historical synthetic validation (high-frequency energy
ratios, depth-edge scores, photo high-frequency ratios) are reported but never decide anything.

**Estimators used for scoring never fit anything.** Marigold, StableNormal and DA3 (relative depth) run only on a
fold's test frames, after the freeze. The refinement uses a third estimator, **MoGe-2**, on training frames only.
The two scoring estimators disagree with each other by several degrees (about 10.7° median on the duck), so treat
normal errors as a ranking signal, not ground truth.

## TRELLIS.2 prior and its guard

`fid_trellis_prior.py` (stages `select → gen → align → fuse → sheet`):

* **View selection** uses training frames only. Each candidate frame gets a capture-independent detail score: the
  Laplacian variance of the photo inside the eroded object mask, plus half the standardised log mask area, plus a
  bonus for `feature_boxes` area when the manifest has any. Frames whose mask touches the frame border are skipped
  when enough others exist. Views in a set are chosen greedily to be sharp and at least 12° apart.
* **Generation** runs TRELLIS.2 through ComfyUI's native nodes in a private worker (`python.comfy`, `comfy_root`)
  under the shared GPU lock, with a whole-device VRAM cap. Every checkpoint is checked against a pinned SHA-256
  before use.
* **Alignment** maps each raw output to the capture's pose frame with a similarity transform fitted to training
  silhouettes only. Outputs below `--min-iou 0.75` are excluded from fusion.
* **Fusion** averages truncated SDFs of all aligned outputs; the per-vertex standard deviation becomes the spread map
  (`prior_vertex_spread.npy`) used as uncertainty.

**Guard.** The prior is *generated*. It is never a reference for the capture, never scored as evidence of the real
object, and every vertex that no photo confirms is labelled prior-only in the final GLB. Whether the prior helps is
decided only by held-out scores of a fold candidate against a train-only baseline.

### Precision: INT8 (default) or BF16

| `precision` | Checkpoint (`diffusion_models/`) | SHA-256 | Worker |
| --- | --- | --- | --- |
| `int8` (default) | `trellis_2_int8_convrot.safetensors` | `d01952ad…0bad3a31` | `--reserve-vram 1.0` |
| `bf16` | `trellis_2_bf16.safetensors` (Comfy-Org/TRELLIS.2) | `bf8ebe29…f96921b5` | adds `--reserve-vram 3.5` (offload) |

Choose it with the node's `precision` input, `run_lane(..., precision="bf16")` or
`fid_trellis_prior.py --precision bf16`. The chosen precision, checkpoint and hash are written to `DONE.json`,
`run.json` and the lane result. Historical duck result (folds A0 and E1): BF16 gave **no fidelity advantage**, was
about **1.28× slower**, peaked at 9.3–9.7 GB whole-device on a 12 GB card, and ran out of memory unless the worker
reserved 3.5 GB for CPU offload.

## Refinement, provenance and export

* **Recipe `b3_ls_e`** (`fid_fit.py`): starts from the prior (subdivided towards 900k faces), then moves vertices
  with LargeSteps (λ = 30) so that hit-point normals agree with MoGe-2 on training frames, every vertex projects
  inside every training silhouette, and contour vertices lie on mask boundaries. Frames are weighted by sharpness
  and viewing angle. The prior is used only as the initial shape.
* **Provenance** (`fid_provenance.py`): a z-buffered visibility test counts the frames that really see each vertex
  (facing > 0.3) and compares its normal with MoGe-2:

  | Code | Label | Rule |
  | --- | --- | --- |
  | 0 | measured | ≥ 3 frames see it, median normal error ≤ 22°, silhouette-consistent |
  | 1 | measured+prior | ≥ 1 frame sees it and median normal error ≤ 35°, but thinner evidence |
  | 2 | prior-only | never seen, or seen but not confirmed by the photos |

  The GLB stores `_PROVENANCE`, `_VIEW_COUNT`, `_NORMAL_ERR_DEG` and `_UNCERTAINTY` (prior spread in world units;
  not a calibrated interval) per vertex. **Photo colour** is the median over the up-to-three most frontal frames that
  actually see a vertex; unseen vertices copy the colour of the nearest seen vertex, so they are filled, not black.
* **Turntable** (`fid_turntable.py`): orbit videos and contact sheets at 30°, 55° and 80° elevation about the
  estimated up axis. Elevations outside the recorded range show surfaces that were never observed.

## Configuration and dependencies

All locations come from `opencamera_config` ([INSTALL.md](INSTALL.md)); nothing machine-specific is built in. A
missing dependency raises `ConfigError` naming the key to set.

| Key | Used for |
| --- | --- |
| `python.da3` | every fidelity script and `orbit_fidelity` stage |
| `python.comfy`, `comfy_root` | TRELLIS.2 worker interpreter and ComfyUI source tree (must contain `comfy/model_management.py` and `comfy_extras/nodes_trellis2.py`) |
| `models.comfy_models` | TRELLIS.2 checkpoints, `dino_v3_L_naf_fp32`, the shape VAE, and MoGe-2 (`geometry_estimation/moge_2_vitl_normal_fp16.safetensors`) |
| `models.da3_small` | DA3-Small relative depth (scoring only; hash-checked) |
| `models.fidelity_third_party` | source checkouts: `MoGe/` ([microsoft/MoGe](https://github.com/microsoft/MoGe)), `utils3d-moge/` ([EasternJournalist/utils3d-moge](https://github.com/EasternJournalist/utils3d-moge)), `StableNormal/` ([Stable-X/StableNormal](https://github.com/Stable-X/StableNormal)) |
| `gpu.cap_mib`, GPU lock | whole-device VRAM cap (default 11,776 MiB) and the shared lock file |

Hugging Face downloads on first use: `prs-eth/marigold-normals-lcm-v0-1`, `Stable-X/yoso-normal-v1-8-1`,
`facebook/dinov2-small` (photo metric) and, for the optional probe, `facebook/dinov2-base`; plus the `lpips` and
`DISTS_pytorch` packages. Licences: [../LICENSES.md](../LICENSES.md).

**GPU discipline.** Every GPU step takes the shared lock file and waits for it; it never breaks another job's lock.
One heavy GPU job runs at a time, and a worker stops itself if the whole device exceeds the cap.

## Validation

* **Unit tests** (CPU only, synthetic fixtures with 640×480 and 800×800 frames and paths with spaces):
  `python -m unittest discover -s tests -p "test_*fid*.py"`. They cover manifest validation errors, fold generation
  and train-only isolation, freeze immutability, drift and cross-capture rejection, missing-dependency errors, the
  precision mapping, provenance colour, and the command building of `orbit_fidelity`.
* **Equivalence with the historical duck study:** built from the duck's original pose and mask files, the
  generalised loader reproduces the original intrinsics, distortion, extrinsics, registered set, mask paths and
  statuses and image size exactly. Scoring the study's train-only hull of fold `A1` (37 held-out frames, photo
  metrics on) with the generalised benchmark reproduces every stored per-frame and aggregate metric bit for bit
  (maximum absolute difference 0.0, including LPIPS, DISTS and the bill-region metrics from the optional
  `feature_boxes`).
* **Non-duck end-to-end run:** DX.GL "Apple" (CC0 synthetic renders, 196 frames at 1024×1024, dataset poses, no
  IMU). See [Apple end-to-end](#apple-end-to-end) below.

### Apple end-to-end

One held-out azimuth fold (`A0`: 98 training, 32 buffer and 66 held-out frames) ran end to end through the public
API on a 12 GB RTX-class GPU under the shared lock: fold hull, then the TRELLIS.2 prior (INT8, one view set of 4
training views, seed 42, resolution 1024), then the `b3_ls_e` fit, then the provenance GLB and the turntable, then
held-out scoring of the hull and of the fitted mesh (all 66 held-out frames).

| GPU step | wall time | whole-device peak* | own peak |
|---|---|---|---|
| TRELLIS.2 prior (select, generate, align, fuse) | 650 s (generation 248 s) | 8,108 MiB | 5,890 MiB allocated / 6,324 MiB reserved |
| refine `b3_ls_e` (MoGe-2 on 98 training frames, then the fit) | 458 s (fit 332 s) | 4,578 MiB | MoGe-2 2,315 MiB, fit 578 MiB |
| export (provenance GLB) | 24 s | 3,230 MiB | – |
| turntable | 9 s | 3,632 MiB | – |
| score hull (Marigold, StableNormal and DA3 on 66 held-out frames, then the bench) | 738 s | 8,060 MiB | Marigold 4,921 MiB |
| score fit (estimator caches reused) | 403 s | 2,998 MiB | – |

\* `nvidia-smi` samples every ~3 s, including ~1.6 GB held by other desktop applications. The whole lane took about
38 min of GPU-slot time; the fold preparation (folds plus 5 train-only fold hulls) took 272 s on the CPU.

Held-out decision metrics (mean over 66 frames, 95% block-bootstrap interval):

| metric | fold hull | fitted mesh | fit − hull |
|---|---|---|---|
| silhouette IoU ↑ | 0.930 (0.929–0.932) | 0.990 (0.989–0.991) | +0.060 |
| silhouette F-score @2 px ↑ | 0.000 | 0.845 (0.826–0.865) | +0.845 |
| depth-edge F-score @2 px ↑ | 0.367 | 0.587 | +0.220 |
| normal error median, ° ↓ | 9.01 (8.34–9.86) | 9.24 (8.52–10.13) | +0.23 (overlapping intervals) |
| normals within 22.5° ↑ | 0.955 | 0.966 | +0.012 |
| mid-band normal detail correlation ↑ | 0.071 | 0.229 | +0.158 |
| normal-edge F-score @2 px ↑ | 0.040 | 0.037 | −0.003 |
| LPIPS ↓ | 0.407 (0.394–0.420) | 0.288 (0.275–0.300) | −0.120 |
| DISTS ↓ | 0.221 | 0.159 | −0.061 |
| gradient SSIM ↑ | 0.356 | 0.555 | +0.198 |

The fitted mesh is watertight (450,002 vertices). Provenance on the fold's training frames: 97.4% measured, 1.4%
measured+prior, 1.3% prior-only. The uncertainty layer is zero here because a single seed gives no ensemble spread.
There were no failures. The fold's estimator disagreement floor is 10.8°, so normal error differences below that
should be read with care.

Honesty notes: this is a synthetic CC0 render set with ground-truth dataset poses (`pose_source = dataset`), not a
phone capture. There is no IMU (`imu_status = not_applicable`) and none was synthesised. One fold measures the method
on that fold, not the final all-frame build.

## Limits

* **Fold scores measure the method, not the final refit.** The shipped `ALL` build is fitted on every frame; only
  train-only fold candidates scored on held-out frames are evidence.
* **Never-captured angles cannot be verified.** Held-out arcs and bands lie inside the recorded orbit; surfaces no
  camera saw (often the underside) are prior-only by construction.
* Poses are shared across folds (pose-only leakage, above).
* Scores are in the capture's own units and frame; folds of different captures are not comparable, and only scores
  under the same freeze compare with each other.
* The monocular estimators are not ground truth (about 10° mutual disagreement on the duck).
* Uncertainty is ensemble spread, not a calibrated credible interval.
* Synthetic datasets with ground-truth poses test the machinery, not phone-capture robustness.
* Stage folders are nested and content-addressed. On Windows keep job directories short (for example `D:\jobs\x`);
  very long paths can exceed the 260-character limit of some tools even with long paths enabled.

## The duck numbers are historical

The duck results in [BENCHMARK.md](BENCHMARK.md) were produced by the original study scripts under their own freeze
(`fid_benchmark_freeze_v1`, `426576d7…7777`). They are a record of that study, not a reference for other captures,
and nothing in this package writes into or reuses that freeze. The scripts that reproduce the study live in
`fidelity/studies/duck/` and need the original study workspace (`--duck-workspace` or
`OPENCAMERA3D_DUCK_WORKSPACE`).

# Workflows and nodes

All nodes are in the ComfyUI category **3D/OpenCameraScan**. Paths typed into a node resolve against ComfyUI's
`input/` directory (inputs) or `output/` directory (results) unless they are absolute.

## Workflows

| File | What it does | GPU |
| --- | --- | --- |
| `unified_video_to_3d.json` | One `capture_path` → router → **either** Pixal3D (4 views) **or** dense (DA3 → 2DGS → TSDF). The other branch is gated before any model loads. | up to ~11.7 GB (2DGS) |
| `single_input_router_pixal_api.json` / `single_input_router_dense_api.json` | API-format (`/prompt`) versions of each branch | as above |
| `pixal3d_public_object_api.json` | Pixal3D on four calibrated views of a public object (validation fixture) | ~8.9 GB |
| `orbit_full_suite_overnight.json` (+ `_api`) | `FullSuiteOrbitScan`: ingest → consensus → posterior fit for one object orbit | ≤ `max_vram_mib` |
| `orbit_fidelity_overnight.json` (+ `_api`) | `FullSuiteOrbitScan` with `stop_after = fidelity`: TRELLIS.2 prior → LargeSteps refinement → provenance GLB, fitted on **all** frames (in-sample) | ≤ 11,776 MiB |
| `orbit_fidelity_fold_benchmark.json` (+ `_api`) | The same chain on one held-out fold, scored by `FidelityBenchmark`. **Only this produces held-out evidence.** Paste the `capture_manifest` from `FullSuiteOrbitScan` into the *Capture manifest* node; the *Fold* node feeds all three nodes. | ≤ 11,776 MiB |
| `train_capture_classifier.json` | Train the capture-regime classifier from labelled captures | CPU |
| `dense_tsdf_known_cameras.json` (+ `_api`) | `PosedDepthTSDFMesh`: frames + known cameras → pose-conditioned DA3-SMALL depth → Open3D TSDF mesh. Permissive (Apache-2.0 / MIT). Not connected to the router. | < 5 GB measured (24–48 views) |

`*_api.json` files are for `POST /prompt`. The others load in the ComfyUI editor.

## Router: `OpenCamera 3D Scan Router`

Inputs:

- `capture_path`: an OpenCamera3D v1 ZIP or folder (with `opencamera3d_manifest.json`), an MP4/MOV with optional
  OpenCamera `_gyro.csv` / `_accel.csv` / `_timestamps.csv`, or a Sensor Logger ZIP or folder (video, or timestamped
  `Camera/*.jpg|png|webp` images).
- `model_path`: a trained classifier pickle. Leave it blank for heuristic routing.
- `dense_frame_count` (8–64, default 24), `sample_stride`, `tilt_tol_deg`: frame selection.
- `manifest_path`: where the route manifest JSON is written.
- `route_override`: `auto` (default), `pixal3d` or `dense`.

Outputs: the 4-view batch, the dense batch, the predicted regime, two lazy route booleans, diagnostics JSON and the
manifest path. The inactive branch receives a zero-length batch, and an enabled gate rejects it.

Routing rules:

- **Synchronized** captures (OpenCamera3D package with `capture_status = synchronized`, or Sensor Logger with IMU)
  are classified as turntable / orbit / interior_sweep / exterior_walk. Turntable and orbit go to Pixal3D, the other
  two to dense.
- **Plain MP4, image sequences without IMU, or `video_only` packages** are never treated as synchronized. They take
  the explicit `rgb_only_dense_fallback`: the timestamp basis is ordinal, IMU alignment is unavailable, a warning is
  recorded, and dense runs only with at least 8 frames.
- **Low confidence (< 0.55) or out-of-distribution** synchronized captures go to dense if they have ≥ 8 frames and
  ≥ 2 s; otherwise the router raises a clear error.
- `route_override = pixal3d` requires synchronized IMU, 4 frames and 2 s. `dense` requires 8 frames (and 2 s for
  timed captures). The classifier's original prediction stays in the diagnostics. An override does not guarantee
  that reconstruction succeeds.

How non-turntable Pixal3D views are chosen: the router integrates gyro rotation about the low-pass gravity direction,
estimates phone depression from gravity, and searches for four distinct sharp views. It rejects high gyro motion and
likely hand pixels in the last three seconds. These are proxies, not segmentation or ground-truth poses. Yaw drifts,
and depression assumes a centred subject. Front/left/back/right are progression labels, not verified directions.
`tilt_tol_deg` limits the spread of selected depressions. The diagnostics record angular gaps, quality, elevations
and any unmet tolerance.

## Other nodes

| Node | Purpose |
| --- | --- |
| `Gate Image Batch (Lazy)` / `Gate Branch Before Model Load` | Lazy gates. They return a silent `ExecutionBlocker` so the inactive branch never requests its DINO, UNet or VAE loaders. |
| `Depth Anything 3 Dense Mesh (Lazy)` | Dense backend in the isolated DA3 runtime. `solver_mode`: `2dgs_tsdf` (DA3 COLMAP export → official 2DGS in WSL → its TSDF mesh) or `da3_poisson_fallback` (explicit only; never substituted automatically for a failed 2DGS run). Blank `da3_executable` / `model_dir` / `wsl_2dgs_runtime` use the config. See [DENSE_BACKENDS.md](DENSE_BACKENDS.md). |
| `DA3 + TSDF Mesh from Known Cameras (permissive)` | `PosedDepthTSDFMesh`. Inputs: a frames folder, known cameras (COLMAP text model with PINHOLE / SIMPLE_PINHOLE and undistorted images, or a NeRF `transforms.json`, keyed by file name), optional masks, `process_res` (default 504), `max_views` (0 = all), `drop_failed_views`, and `close` (`none`, or a separately labelled `poisson` closure). Runs `dense_tsdf.py` in the DA3 runtime under the shared GPU lock. Returns the mesh path, run manifest and summary JSON, and raises an error when the consistency gate rejects the views. Mesh units are those of the cameras. See [DENSE_BACKENDS.md](DENSE_BACKENDS.md). |
| `Validate Watertight Mesh (Fail Closed)` | Welds coincident positions (tolerance `max(1e-6, extent·1e-6)`), keeps UVs, and fails on boundary, non-manifold, degenerate or winding-mismatch edges. Put it before `SaveGLB`. |
| `Full-suite scan (overnight)` | Resumable, content-addressed stages; `stop_after` ∈ `ingest`, `consensus`, `overnight`, `fidelity`. Returns evidence JSON, mesh path, scope and a capture manifest for the fidelity nodes. |
| `TRELLIS.2 prior observer`, `Fidelity refinement + provenance GLB`, `Frozen held-out fidelity benchmark` | The fidelity lane, one step per node: [FIDELITY.md](FIDELITY.md). |
| `Train Capture Regime Classifier` | [CLASSIFIER.md](CLASSIFIER.md). |
| `Per-Capture Surfel Fit and Preview; experimental` | Pure-PyTorch observed-only surfel fit from a validated evidence bundle. It is diagnostic and does not claim watertight geometry. On the duck it did not beat the visual-hull control. |

## Full-suite behaviour

- Queueing the same input again resumes from cached stages. Each stage is keyed by the hashes of its inputs, settings
  and code. If any of those change, a new stage key is created; frozen evidence files are never rewritten.
- GPU workers take a shared lock (`%TEMP%\comfy-opencamera-consensus-cuda0.lock`), sample whole-device memory, and
  terminate only their own worker if it exceeds the budget.
- `consensus` on a new capture stops at a descriptive visual hull. `overnight` continues to calibrated DA3 windows,
  triangulation, a fixed-weight surface, and a frozen three-seed posterior fit (seeds 17/41/73; 3 epochs at
  80→120→160 px crops with 2→4→6 samples per pixel).
- Distances are in unscaled SfM units. A final fit on all frames is **not** held-out evidence.
- A capture that is not one rigid object on a support plane fails explicitly rather than borrowing another
  capture's calibration or shape prior.

## Output locations

| Output | Location (under ComfyUI `output/`) |
| --- | --- |
| Route manifest | `scan_runs/route_manifest.json` (node input) |
| Dense run | `scan_runs/dense/` (`dense_manifest.json`, `2dgs_model/train/ours_*/fuse*_post.ply`) |
| DA3 + TSDF run | `scan_runs/dense_tsdf/` (`dense_tsdf.ply`, `dense_tsdf_manifest.json`) |
| Pixal3D mesh | `SaveGLB` prefix, normally `mesh/` |
| Full suite and fidelity | `orbit_jobs/<capture digest>/…`, `orbit_jobs/fidelity/<manifest digest>/…` |

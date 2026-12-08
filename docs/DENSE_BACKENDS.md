# Dense reconstruction backends

This page compares the dense (mesh) backends shipped with this package. It covers their licences, their conventions,
and what was measured on two public datasets.

Where each backend is exposed:

- `da3_tsdf_posed`: the **DA3 + TSDF Mesh from Known Cameras (permissive)** node (`PosedDepthTSDFMesh`) and the
  `workflows/dense_tsdf_known_cameras.json` workflow, plus the `dense_tsdf.py` command line.
- `2dgs_tsdf` and `da3_poisson_fallback`: the `DenseReconstructionAdapter` node (disabled by default; 2DGS is
  non-commercial research only).
- `da3_tsdf`: experimental and command line only; no node exposes it. Every number below comes from runs on an RTX 3060
12 GB, using DA3-SMALL at `process_res=504`. The evaluation harness and its outputs are kept outside this repository;
the ETH3D data in particular is licensed for evaluation only and is never redistributed.

## Summary

| Backend | Solver mode | Licence of the stack | Needs known cameras | Status |
|---|---|---|---|---|
| DA3-SMALL depth + Open3D TSDF, pose-conditioned, triangulation-anchored | `da3_tsdf_posed` | Apache-2.0 / MIT | **yes** | Recommended permissive backend |
| DA3-SMALL depth + Open3D TSDF, DA3's own cameras | `da3_tsdf` | Apache-2.0 / MIT | no | Experimental. The gate rejected all three test sets, and DA3's cameras were wrong on all of them |
| DA3 → 2DGS → TSDF | `2dgs_tsdf` | **non-commercial research only** (2DGS) | no (uses DA3 cameras) | Research-only. Wrong geometry when the DA3 cameras are wrong (see below) |
| DA3 point cloud → Poisson | `da3_poisson_fallback` | Apache-2.0 / MIT | no | Not measured here. Uses DA3's own cameras and has no consistency gate |

What the evidence shows:

- **Cameras dominate quality.** DA3's own cameras are not trustworthy:
  - DX.GL Apple: focal length +49 % / +52 % and absolute ATE 11–14 % of the camera extent (24 / 48 views).
  - ETH3D relief: ATE 23 % of the camera extent and 12.7° median relative rotation error.

  As a result, every pipeline that fuses or trains on DA3's cameras produced wrong geometry (F@5 % ≤ 0.16 on Apple,
  F@5 cm ≤ 0.035 on relief). That includes the existing `2dgs_tsdf` path.
- **With known cameras, DA3-SMALL + TSDF works on the object-centric case.**
  - Apple 24 views: F@1 % 0.53, F@5 % 0.92. Apple 48 views: F@1 % 0.54, F@5 % 0.99.
  - The mesh is one component with 0 non-manifold edges.
  - It takes about 12–17 s of GPU and 25–35 s of CPU, with a whole-device peak under 5 GB.
- **On the scene-scale case (relief) it is precise but incomplete.** Precision@5 cm is 0.74 but recall is 0.19, giving
  F@5 cm 0.31; fusing the laser-scan depth with the same cameras reaches 0.88. The cause is DA3-SMALL depth error at
  504 px (median AbsRel 3.7 % after anchoring). Even with oracle per-view scales the DA3 depth only reaches
  F@5 cm 0.54.
- **With identical inputs, 2DGS gives more detail and completeness, at a cost.** Both methods were given the same GT
  cameras, the same frames and the same anchored DA3 depth (fused by TSDF; used as 2DGS's initial points):
  - Apple 24, object only: 2DGS F@1 % 0.68 against 0.53 for TSDF, and F@5 % 0.98 against 0.89.
  - Relief 24: 2DGS is more complete (recall@5 cm 0.49 against 0.19) but much less precise (0.19 against 0.74):
    over 40 % of its surface samples are floaters at least 0.5 m in front of the scanned surface. F@5 cm is 0.28 for
    2DGS against 0.31 for TSDF.
  - 2DGS took about 8× (Apple) and 37× (relief) longer, used about 2× the peak device memory, and its meshes have
    floaters, 110+ components and non-manifold edges. Its mesh also depends on the initial depth: from un-anchored DA3
    depth it scored F@1 % 0.60 on Apple and F@5 cm 0.17 on relief.

**Recommendation.** `da3_tsdf_posed` is the permissive backend that complements 2DGS, and it is wired as the
`PosedDepthTSDFMesh` node. Use it whenever known cameras exist (SfM, AR tracking, calibrated rig), and run it with
triangulation anchoring and `drop_failed_views=True` (the node defaults). Through the node, Apple 24 produced the same
mesh as the scored command-line run: the same 403,870 vertices and 789,844 triangles, and zero Chamfer distance in
both directions. Only the vertex order differed, because Open3D's hash map is unordered. That run used 22 of 24 views,
peaked at 3.9 GB of device memory and took 21 s.

- It is not a quality replacement for 2DGS. 2DGS on the same known cameras remains the higher-detail research
  option, and it benefits from the same anchored depth as initialisation.
- Do not offer unconditioned `da3_tsdf` as a production mode. If it is exposed at all, label it experimental, keep its
  unverified-cameras warning, and do not allow view dropping.
- Neither backend can fix wrong cameras, so obtain verified cameras first.

## Backends

### `da3_tsdf_posed` (module `dense_tsdf.py`)

The pipeline runs these steps in order:

1. **Known cameras.** Input is a COLMAP text model (PINHOLE / SIMPLE_PINHOLE, undistorted images) or a NeRF
   `transforms.json`.
2. **Pose-conditioned DA3-SMALL.** Runs as `da3 auto <colmap_dir> --align-to-input-ext-scale`, under the shared GPU lock
   with VRAM capped.
3. **Camera check.** The export is checked to carry the supplied cameras.
4. **Per-view depth-scale anchoring.** Each view's depth is re-scaled to SIFT points triangulated from the known cameras.
5. **Multi-view consistency gate.**
6. **Fusion.** Open3D `VoxelBlockGrid` TSDF on the CPU, then keep the largest component.
7. **Optional closure.** A Poisson closure can be requested; the result is written as a separate, labelled file.

The run fails closed: `ConsistencyError` (CLI exit code 3) is raised unless `allow_inconsistent` is set, and the
manifest records any override. With `drop_failed_views`, views that fail per-view checks are removed and the full gate
is re-run. This repeats until the gate passes or fewer than `min_kept_fraction` of the views remain.

### `da3_tsdf` (unconditioned; experimental)

DA3 predicts depth and cameras together. The gate can only check that the views agree with each other; it cannot check
whether DA3's cameras are correct. Every manifest from this mode carries an "unverified cameras" warning. View dropping
is refused in this mode, because it can produce a gate-passing subset with wrong cameras (Apple 48, below).

### `2dgs_tsdf` (existing; research-only)

1. DA3-SMALL estimates cameras and a COLMAP sparse model.
2. Official 2D Gaussian Splatting is trained in WSL; the node default is 10k iterations at resolution divisor 4.
3. The 2DGS renders are fused into a TSDF mesh.

2DGS is licensed for non-commercial research and evaluation only. As currently wired, it trains on DA3's own cameras.

### `da3_poisson_fallback` (existing)

Takes the DA3 GLB point cloud (DA3's own cameras) and runs Open3D Poisson on it. This mode was not measured in this
evaluation. It uses the same unverified cameras as `da3_tsdf`, so the camera errors measured below would apply to it
too. It also has no consistency gate.

## Conventions

- **Extrinsics:** 4×4 **world-to-camera** matrices with OpenCV axes (x right, y down, z forward). This matches the
  DA3-SMALL card and DA3's npz export. `transforms.json` inputs (OpenGL camera-to-world) are converted.
- **Intrinsics:** in pixels, at the depth-map resolution. Integer pixel (u, v) is a pixel centre.
- **Depth:** z-depth along the optical axis.
- **Units:**
  - `da3_tsdf` uses `"da3_relative"`, DA3's arbitrary shared unit. It is **never metric**.
  - `da3_tsdf_posed` uses `"known_camera_units"`, i.e. whatever unit the supplied cameras use. The mesh is metric only
    if those cameras are metric.
- **Manifest:** each run writes `dense_tsdf_manifest.json`. It records the conventions, licences, timings, peak and
  baseline whole-device VRAM, the gate report, dropped views, anchoring scales and limitations.

## The consistency gate and its blind spots

### What the gate checks

`check_consistency` runs the following checks:

- **Reprojection agreement.** Each view's depth is warped into its 3 nearest views; for each pair the gate measures the
  relative depth error (median and p90) and the inlier ratio at 5 %.
- **Intrinsics plausibility.**
- **Pose sanity.** Poses must be finite with orthonormal rotations, and the camera spread is compared with the depth.
- **Per-view scale.** Each view's depth-scale ratio is compared against its neighbours.
- **Confident-pixel coverage.**

Per-view failures can be dropped (with known cameras only); scene-level failures cannot.

### What it cannot see

1. **Self-consistent but wrong cameras.**
   - On Apple 48, unposed DA3 plus view dropping passed the gate with 44 of 48 views.
   - Yet the fused views had a +52 % focal error and 44° median relative rotation error, and the mesh scored
     F@5 % 0.03.
   - This is why dropping requires known cameras.
2. **Smooth per-view scale drift.**
   - With known cameras, DA3's depth scale still drifts by up to about ±15 % across relief views.
   - Neighbouring views agree with each other, so the gate passes.
   - Fixing this is the job of triangulation anchoring.

### Depth-scale anchoring (`scale_anchor="auto"`, which means triangulated whenever known cameras are given)

- **How it works.** SIFT matches between each view and its neighbours are triangulated with the known cameras, and the
  view's depth is scaled by the median ratio.
- **When a view fails.** Views with fewer than 50 triangulated points, or with more than 5 % spread after scaling, fail
  the gate.
- **Measured accuracy** of the anchor scale against the reference scale:

  | Dataset | Median error | Max error |
  |---|---|---|
  | relief | 1.5 % | — |
  | Apple 24 | 0.7 % | 3.7 % |
  | Apple 48 | 0.55 % | — |

- **Effect on depth error** (median AbsRel against the reference, no alignment):

  | Dataset | Before anchoring | After anchoring |
  |---|---|---|
  | relief | 0.102 | 0.037 |
  | Apple 24 | 0.056 | 0.017 |
  | Apple 48 | 0.030 | 0.014 |

## Measured results

### Datasets

- **ETH3D high-res `relief`** (CC BY-NC-SA 4.0; evaluation only):
  - 24 undistorted DSLR views and the supplied calibration.
  - Reference: the official scan-evaluation laser scan, voxelised at 5 mm and restricted to points visible in the
    24 views.
  - Metrics: accuracy, completeness and F-score at 1 / 2 / 5 cm. Posed meshes are evaluated in the GT frame with no
    alignment.
- **DX.GL Apple** (Polyhaven `food_apple_01` render set, CC0):
  - 196 views at 1024² with masks, GT depth and `transforms.json`.
  - Subsets of 24 and 48 evenly spaced views.
  - The archive has no source mesh, so the reference is a TSDF of all 196 GT depth maps (median distance 0.16 % of the
    diagonal to the provided point cloud).
  - Tolerances are percentages of the GT bounding-box diagonal.

Unposed runs, which fail the gate, were fused with the override only so they could be evaluated. They were aligned to
GT by a sim(3) fit of the camera centres; a pixel-correspondence sim(3) and ICP were also tried and are reported where
better.

### DA3's own cameras vs ground truth

| | relief 24 | Apple 24 | Apple 48 |
|---|---|---|---|
| ATE (sim(3), % of camera extent) | 22.9 | 14.4 | 11.8 |
| Median relative rotation error | 12.7° | 39.4° | 59.0° |
| Median focal error | −0.5 % | +48.7 % | +51.8 % |
| Gate (unposed) | rejected | rejected | rejected |

### ETH3D relief (24 views)

| Mesh | F@1 cm | F@2 cm | F@5 cm | Precision / recall @5 cm | Topology |
|---|---|---|---|---|---|
| Oracle: laser-scan depth + GT cameras, same TSDF | 0.596 | 0.834 | 0.878 | 1.00 / 0.78 | — |
| Diagnostic: DA3 depth with per-view scale taken from the scan + GT cameras | 0.171 | 0.308 | 0.539 | 0.83 / 0.40 | — |
| **DA3 + TSDF posed, anchored** (22 of 24 views pass) | **0.060** | **0.133** | **0.307** | 0.74 / 0.19 | 504k vertices, 1 component, 0 non-manifold edges |
| DA3 + TSDF posed, not anchored | 0.019 | 0.040 | 0.091 | 0.16 / 0.06 | — |
| DA3 + TSDF unposed (gate rejected; override) | 0.004 | 0.009 | 0.033 | — | — |
| 2DGS 10k on DA3 cameras (existing path) | 0.006 | 0.014 | 0.030 | 0.04 / 0.02 | 4.1M vertices, 3,651 components, 41,554 non-manifold edges |
| 2DGS 1k on DA3 cameras (node default for a quick run) | 0.007 | 0.015 | 0.035 | — | 3.4M vertices, 24,815 non-manifold edges |
| 2DGS 10k on **GT cameras**, initialised from the same anchored DA3 depth (equal-input control) | 0.063 | 0.152 | 0.275 | 0.19 / 0.49 | 2.1M vertices, 110 components, 1,308 non-manifold edges |
| 2DGS 10k on GT cameras, initialised from un-anchored DA3 depth | 0.027 | 0.073 | 0.171 | 0.12 / 0.29 | 2.2M vertices, 195 components, 1,768 non-manifold edges |

In both GT-camera 2DGS runs about half of the surface samples lie at least 0.5 m from the scan, and over 90 % of those
are in front of the scanned surface: free-space floaters from training on 24 views. Cropping the oracle, TSDF and
GT-camera 2DGS meshes to the bounding box of the visible scan left their metrics unchanged, because that box spans
about 51 × 30 × 16 m. The un-anchored initial points had a median distance of 0.25 m to the scan; the anchored ones
0.06 m.

### DX.GL Apple

Values are F-scores at the given percentage of the bbox diagonal.

| Mesh | Views | F@0.5 % | F@1 % | F@2 % | F@5 % | Coverage @1 % |
|---|---|---|---|---|---|---|
| Oracle: GT depth + GT cameras | 24 | 0.977 | 0.981 | 0.987 | 0.998 | 0.96 |
| **DA3 + TSDF posed, anchored** (22 of 24 views pass) | 24 | **0.301** | **0.531** | **0.725** | **0.920** | 0.49 |
| DA3 + TSDF posed, not anchored | 24 | 0.109 | 0.219 | 0.346 | 0.738 | 0.18 |
| **DA3 + TSDF posed, anchored** (47 of 48 views pass) | 48 | **0.309** | **0.537** | **0.756** | **0.990** | 0.61 |
| DA3 + TSDF posed, not anchored | 48 | 0.187 | 0.344 | 0.618 | 0.982 | 0.40 |
| DA3 + TSDF unposed (gate rejected; override) | 24 / 48 | 0.000 / 0.000 | 0.000 / 0.000 | 0.002 / 0.000 | 0.034 / 0.003 | 0 |
| DA3 + TSDF unposed + view dropping (**gate passed**, 44 of 48 views) | 48 | 0.000 | 0.000 | 0.002 | 0.031 | 0 |
| 2DGS 10k on DA3 cameras (existing path; camera sim(3) / ICP) | 24 | 0.017 / 0.076 | 0.034 / 0.147 | 0.066 / 0.287 | 0.157 / 0.572 | 0.15 |

Equal-input control, object only. Both methods used the same 24 GT cameras and frames, and both meshes were carved by
the same visual hull (masks dilated 4 px). 2DGS was initialised either from the same anchored DA3 depth that TSDF
fused (22 views) or from the un-anchored DA3 depth. 2DGS trains on unmasked images, so without carving its mesh is
mostly background: F@5 % is 0.26–0.28, or 0.60–0.67 when cropped to the GT bbox.

| Mesh (Apple 24) | F@0.5 % | F@1 % | F@2 % | F@5 % | Accuracy median (% diag) | Completeness median (% diag) |
|---|---|---|---|---|---|---|
| DA3 + TSDF posed, anchored | 0.324 | 0.529 | 0.683 | 0.894 | 0.66 | 1.23 |
| 2DGS 10k, GT cameras, anchored DA3 init | **0.449** | **0.684** | **0.871** | **0.978** | 0.66 | 0.54 |
| 2DGS 10k, GT cameras, un-anchored DA3 init | 0.441 | 0.600 | 0.761 | 0.893 | 0.52 | 0.79 |
| Oracle: GT depth, 24 views | 0.977 | 0.981 | 0.987 | 0.998 | 0.06 | 0.06 |

### Runtime and VRAM

VRAM figures are whole-device `nvidia-smi` peaks; the baseline (other processes) is shown in brackets. CPU time excludes
waiting for the GPU lock.

| Run | GPU stage | CPU stage | Peak VRAM (baseline), MiB |
|---|---|---|---|
| DA3 + TSDF posed, anchored, relief 24 | DA3 13.2 s | 36.3 s (anchoring 18.1 s, fusion 14.3 s) | 3,230 (2,448) |
| DA3 + TSDF posed, anchored, Apple 24 | DA3 11.8 s | 24.6 s (anchoring 7.4 s, fusion 10.9 s) | 3,892 (1,621) |
| DA3 + TSDF posed, anchored, Apple 48 | DA3 16.5 s | 34.3 s (anchoring 14.6 s, fusion 14.1 s) | 4,830 (1,762) |
| 2DGS 10k, relief 24, DA3 cameras | train 2,300 s + mesh 134.8 s | — | 11,694 (first attempt ran out of memory at 11,878) |
| 2DGS 1k (node), relief 24 | 330.7 s total | — | 6,584 |
| 2DGS 10k, relief 24, GT cameras, anchored DA3 init | train 1,726.2 s + mesh 88.9 s = 1,815.2 s | — | 7,538 (1,621) |
| 2DGS 10k, relief 24, GT cameras, un-anchored DA3 init | train 1,674.4 s + mesh 91.1 s = 1,765.6 s | — | 7,494 (2,028) |
| 2DGS 10k, Apple 24, DA3 cameras (node path) | DA3 50.9 s + train 448.9 s + mesh 113.4 s = 613.3 s | — | 7,409 (1,688) |
| 2DGS 10k, Apple 24, GT cameras, anchored DA3 init | train 218.0 s + mesh 65.5 s, total 283.6 s | — | 7,149 (1,625) |
| 2DGS 10k, Apple 24, GT cameras, un-anchored DA3 init | train 194.2 s + mesh 71.9 s, total 266.2 s | — | 7,214 (1,621) |

The GT-camera 2DGS times exclude the DA3 run that produced the initial points (the same DA3 + anchoring run as the TSDF
rows). For the GT-camera 2DGS runs the peak comes from the mesh-extraction step; training peaked at 2.4 GB (Apple) and
5.5 GB (relief).

TSDF fusion runs on the CPU. The VoxelBlockGrid used 180–255 MiB of host memory.

## Licences

| Component | Licence | Notes |
|---|---|---|
| Depth Anything 3 code (`depth_anything_3`, `da3` CLI) | Apache-2.0 | From the package metadata and the repository LICENSE (ByteDance-Seed/Depth-Anything-3) |
| DA3-SMALL weights | Apache-2.0 | From the model card. Other DA3 checkpoints have their own licences; check before switching models |
| Open3D | MIT | |
| OpenCV (SIFT, used for anchoring) | Apache-2.0 | |
| 2D Gaussian Splatting (+ diff-surfel-rasterization) | Non-commercial research / evaluation only | Keep it opt-in and clearly labelled |
| ETH3D datasets | CC BY-NC-SA 4.0 | Used for evaluation only; not redistributed |
| DX.GL Apple (Polyhaven) | CC0 | |

## When to use which

- **Known cameras available, any use (including commercial):** use `da3_tsdf_posed` with the defaults (`scale_anchor="auto"`,
  `drop_failed_views=True`). It is fast and well-formed. The units are those of your cameras.
- **Known cameras available, research use, and the finest detail matters:** train 2DGS on those same cameras,
  initialised from the anchored DA3 depth. On Apple it gave the best mesh measured (object-only F@1 % 0.68 against
  0.53). It costs about 8–37× the time and about 2× the peak device memory, and it needs mask or bbox cleanup of
  floaters. On a sparse scene capture (relief) it traded precision for completeness and was not better overall.
- **No verified cameras:** neither backend produced usable geometry in these tests. Obtain cameras first (SfM or AR
  tracking), then use `da3_tsdf_posed`.
- **Scene-scale captures needing centimetre accuracy:** DA3-SMALL at 504 px limits recall (relief F@5 cm 0.31 against
  0.88 for scan depth). Expect a precise but incomplete surface.

## Limitations

- Surfaces are fused at the DA3 depth resolution (`process_res` on the long side), so fine detail is lost.
- Only observed surfaces are reconstructed. Meshes are not watertight unless the separately labelled Poisson closure
  is requested.
- Anchoring needs textured overlap between neighbouring views. Views that cannot be anchored are dropped, or the gate
  fails.
- The gate cannot detect errors that are consistent across all views, including wrong known cameras.
- DA3 processes all views in one forward pass, so VRAM grows with view count. 48 views at 504 px peaked about 3.1 GB
  above baseline.
- The evaluation covers one rendered object and one real scene; results on phone video with motion blur, rolling
  shutter or specular surfaces were not measured here.
- Cameras must be supplied as a COLMAP text model (PINHOLE / SIMPLE_PINHOLE, undistorted images) or a NeRF
  `transforms.json`, keyed by image file name. The scan pipeline's own camera manifests (which carry lens distortion)
  are not converted automatically, so this backend is not yet wired into the hands-off phone workflow.

## Not pursued: gsplat

gsplat (Apache-2.0) provides a 2DGS-style rasteriser and is the plausible permissive route to 2DGS-level fine detail.
It was not pursued in this evaluation:

- The failures that block unconditioned `da3_tsdf` came from DA3's cameras and per-view depth scale, which a different
  rasteriser does not fix.
- It would need a separate CUDA build in WSL, its own mesh extraction, floater control for 24-view captures, and its
  own dependency licence audit.

The equal-input controls do make it a justified follow-up: with identical cameras and initial depth, Gaussian-surfel
optimisation gave clearly finer object geometry than TSDF fusion (Apple F@1 % 0.68 against 0.53).

## Reproduce

```text
python dense_tsdf.py --images FRAMES --out RUN --cameras CAMERAS [--masks MASKS] --drop-failed-views
python dense_tsdf.py --images FRAMES --out RUN                       # da3_tsdf (experimental)
python -m unittest tests.test_dense_tsdf -v                          # CPU only, no model or network needed
```

`CAMERAS` is a COLMAP text model directory or a `transforms.json`. The DA3 executable, model directory, GPU lock and
VRAM cap come from the configuration (`opencamera_config.py`). The exit code is 3 when the consistency gate rejects the
input.

In ComfyUI, load `workflows/dense_tsdf_known_cameras.json` and fill in the frames folder, the cameras and (optionally)
the masks. The node runs the same command in the DA3 runtime environment, so Open3D is never installed into ComfyUI's
own Python. It returns the mesh path, the run manifest and a JSON summary, and it fails closed (raises an error) when
the gate rejects the views.

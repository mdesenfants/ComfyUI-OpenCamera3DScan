# Held-out fidelity benchmark

Silhouette IoU and average colour error reward a smooth blob with the right outline. On the duck, a visual hull
already reached IoU 0.947, and a bill only 2–14 px wide was invisible to a 160 px contour check. The benchmark
therefore scores **surface detail on photos the fit never saw**. To run it on your own capture, see
[FIDELITY.md](FIDELITY.md); this page explains the design and the duck results.

## Design

- **Held-out folds.** Every registered frame keeps its full-video pose, but the shape is fitted only on a fold's
  training frames. Folds hold out contiguous **azimuth arcs** (40°, with a 10° buffer) or **elevation bands** (4°
  buffer). Buffer frames are used for neither training nor testing. The poses themselves came from every frame;
  this pose-only leakage is documented.
- **Native resolution.** Scoring uses full-resolution 1024 px object crops, not the 80–160 px fitting crops.
- **Metrics on held-out frames:**
  - normal agreement with two independent monocular normal estimators (StableNormal and Marigold), overall and in
    high-frequency bands, with pixels weighted by estimator agreement and specular highlights masked;
  - normal-edge F-score at 1, 2 and 4 px and edge Chamfer distance;
  - silhouette IoU, F-score and Chamfer distance;
  - LPIPS, DISTS, DINOv2 patch similarity and gradient-SSIM, on the whole crop and on the bill;
  - paired block-bootstrap 95% confidence intervals per frame.
- **Fit and score stay separate.** The estimators used for scoring are never used for fitting. The fit uses a third
  one, MoGe-2.
- **The metrics are checked before use.** A sharp synthetic mesh was rendered along the real trajectory, together
  with decimated, smoothed, noisy and voxelized copies. A metric was kept only if the sharp mesh beat every degraded
  copy (paired 95% CI lower bound above 0). 25 metrics passed. Six were dropped: the high-frequency energy ratios,
  the depth-edge F-score and Chamfer, and the photo high-frequency ratios. Dropped metrics are still reported, but
  they never decide anything.
- **Noise floor.** The two normal estimators disagree with each other by about 10.7° median. Use them to rank
  candidates, not as ground truth.
- **Frozen before fitting.** The code, settings, folds, validation results and estimator caches are hashed into one
  freeze (`fid_benchmark_freeze_v1`) before any candidate is fitted. Changing any of them creates a new freeze.

## Success targets (relative to the baseline)

Held-out median normal error at least **15% lower**, plus better normal-edge F@2px, mid-band high-frequency
correlation, LPIPS, DISTS and gradient-SSIM. Silhouette IoU may not drop by more than **0.01**.

## Duck result

Five folds (A0–A2 azimuth arcs, E0–E1 elevation bands); 239 paired held-out frames; freeze `426576d7…7777`.

| Metric (held-out) | Fidelity lane (`b3_ls_e`) | 595-view posterior | Better |
| --- | --- | --- | --- |
| Median normal error | **12.88°** | 30.21° | −17.3° (95% CI −18.3 to −16.3) |
| Normal-edge F@2px | **0.113** | 0.039 | ✓ |
| Mid-band HF correlation | **0.272** | 0.067 | ✓ |
| LPIPS | **0.104** | 0.161 | ✓ |
| DISTS | **0.114** | 0.162 | ✓ |
| Gradient-SSIM | **0.816** | 0.771 | ✓ |
| Silhouette IoU | 0.944 | 0.938 | guard passes |

All six targets were met. The posterior and other non-fold baselines saw the held-out frames, so their IoU is
inflated. Worse or unconfirmed: the dropped depth-edge scores were worse than the posterior's, and normal
comparisons had 3% fewer valid pixels.

Most of the gain comes from the TRELLIS.2 prior; refinement adds a watertight mesh with better normals and
silhouette. TRELLIS.2 BF16 gave no measurable gain over INT8 on two folds.

Fold scores measure the **method**. The shipped all-frames refit is in-sample and is not held-out evidence.
The raw evidence is in [studies/duck/evidence/](studies/duck/evidence/).

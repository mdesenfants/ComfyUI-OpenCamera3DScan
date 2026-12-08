# Duck fidelity: final deliverables

Scope: `final_descriptive_all`. The shipped GLB is an **in-sample refit** on every registered frame. It is not held-out evidence. Held-out evidence is the per-fold, train-only scores in `..\benchmark\scores\` (239 paired held-out frames, benchmark freeze `426576d79939a98b31c32cb678f6b04e8d37a1adca938729c8b110abbc617777`).

## Winner

`b3_ls_e` = fused TRELLIS.2 prior (INT8-ConvRot, 1024^3, 6 outputs from view subsets, aligned to the SfM frame), used as initialisation, then LargeSteps refinement (lambda 30, 900k-face init, MoGe-2 normals, native-resolution crops).

The raw fused prior is almost as good on photo and high-frequency scores. Most of the gain comes from the prior. Refinement adds a watertight 450k-face mesh with better normals and silhouette.

## Held-out results vs the 595-view posterior (239 paired frames, 95% paired block-bootstrap)

| metric | b3_ls_e | posterior_595 | delta |
|---|---|---|---|
| normal error, median (deg) | 12.88 | 30.21 | -17.33 (-18.34, -16.34) |
| normal-edge F@2px | 0.113 | 0.039 | +0.074 |
| mid-band normal HF correlation | 0.272 | 0.067 | +0.205 |
| LPIPS | 0.104 | 0.161 | -0.057 |
| DISTS | 0.114 | 0.162 | -0.048 |
| gradient-SSIM | 0.816 | 0.771 | +0.046 |
| silhouette IoU (guard >= -0.01) | 0.944 | 0.938 | +0.006 |
| photo HF ratio, \|log\| from 1 (reported only) | 0.258 | 0.630 | closer to 1 |

All six targets met and the IoU guard passes. The estimator noise floor is about 10.7 deg median. The estimators are not ground truth.

Not met or worse (reported only, because metric validation dropped these metrics): the depth-edge agreement scores (`depth_edges.dedge_f2` 0.155 vs 0.194, `dedge_chamfer` 36.4 vs 22.8) are worse than the posterior. Normal comparisons use 3% fewer valid pixels (coverage 0.906 vs 0.943).

## Baselines (mean over 239 frames)

Only the hull and the candidates are train-only. All other rows saw the held-out frames, so their IoU is inflated. See `..\benchmark\baseline_scores.json`.

## Files

| file | what |
|---|---|
| `fidelity_descriptive_ALL.glb` | watertight GLB; vertex attributes `_PROVENANCE`, `_VIEW_COUNT`, `_NORMAL_ERR_DEG`, `_UNCERTAINTY`, `COLOR_0` |
| `fidelity_descriptive_ALL_mesh.ply` | same mesh, PLY |
| `fidelity_descriptive_ALL_provenance.{json,npz}` | per-vertex provenance (0 measured, 1 measured+prior, 2 prior-only), view count, median normal error, uncertainty |
| `prov_colors.npy` | provenance colours used for the heatmap (green measured, amber measured+prior, red prior-only, darker blue-tinted where no sampled frame saw the vertex) |
| `turntables\compare_el{15,40,65,85}.mp4` and `_sheet.png` | posterior_595 (in-sample) vs b3_ls_e ALL vs provenance heatmap, with off-orbit elevations. Captured elevation is only about 40-87 deg, so el 15 shows unobserved regions |
| `..\sheets\detail_final_bill.png`, `detail_final_full.png` | detail sheets: photo vs hull, posterior, Pixal-MV, TRELLIS prior and b3_ls_e (shaded + normals), 8 held-out frames across folds. Hull, prior and b3_ls_e are train-only; posterior and Pixal-MV are in-sample |
| `..\sheets\ab_bill_b3_ls_e_vs_posterior.png` and `.key.json` | blinded A/B sheet of the bill (X/Y order randomised; the key is in the JSON). It needs a human judgement and has not been judged |
| `..\lane_job\3888f98a...\` | `orbit_consensus --target fidelity` run (CLI): GLB, mesh, provenance, turntables |
| `..\candidates\TRIALS.json` | trial ledger |
| `..\phase0\diagnosis.json` | Phase 0 diagnosis |

Provenance fractions of the shipped GLB: measured 0.499, measured+prior 0.060, prior-only 0.441. 59% of vertices were seen by a sampled frame. The uncertainty is the TRELLIS ensemble SDF std at the nearest prior vertex, in SfM world units, and is not a credible interval.

## Limits

- Prior-only regions (44% of vertices, including the flat underside and anything below about 40 deg elevation) are TRELLIS-generated detail. They are labelled and are not verified.
- The b3_ls_e and raw-prior meshes show some seam and rim artefacts near the bill in the detail and A/B sheets.
- TRELLIS outputs disagree with each other (pairwise inside-volume IoU 0.42-0.95, lowest on folds A1 and A2), so the mean fusion is smooth. The spread map is uncalibrated.
- Training masks for frames 586, 530, 538, 208, 321 and 205 are bad.
- The INT8 vs BF16 quality cost was measured afterwards (see "TRELLIS.2 BF16 vs INT8" below): no fidelity advantage for BF16 on folds A0/E1. The shipped GLB is unchanged. A 1536^3 generation fits in 11.2 GiB (INT8) but did not improve train IoU.
- Pose-only leakage: held-out poses come from full-video registration, but the shape was fitted on training folds only.
- B0 (pose/material corrections; poses are sub-pixel and specular is 0.33% of the residual) and B4 (long Mitsuba refinement) were not run.
- No caliper or ruler ground truth. Angles and elevations that were never captured cannot be verified.
- Recommendation: a second, closer capture at higher and lower elevation (4K, locked exposure if possible), plus caliper measurements.

## TRELLIS.2 BF16 vs INT8 (added later; nothing above changed)

`..\candidates\trellis_precision\SUMMARY.md` (+ `summary.json`) compares the BF16 checkpoint (CPU-offloaded) with the INT8 one on folds A0 and E1 with matched views, seeds and resolution, scored on the frozen benchmark. Result: no fidelity advantage for BF16, ~1.3x slower, needs offload and `--reserve-vram 3.5`. Reviewable files: `..\candidates\trellis_precision\models\`, `prec_bf16_vs_int8_{bill,full}.png`, `turntables\`.

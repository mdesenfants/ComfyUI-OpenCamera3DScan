# TRELLIS.2 BF16 vs INT8-ConvRot on the duck

Everything here is new and CPU/GPU-serialised under the CUDA0 lock (cap 11,776 MiB). Nothing existing was changed: the frozen benchmark
(freeze sha `426576d7…7777`), the INT8 outputs, the shipped `fidelity_descriptive_ALL.glb` and the viewer are untouched.
Machine-readable copy of every number: `summary.json` (+ `cost_runs.json`, `gen_compare_{A0,E1}.json`, `score_compare_*.json`, `res1536_compare_A0.json`, `ls_surface_stats.json`).

## Verdict

* **No fidelity advantage for BF16.** On the frozen benchmark (71 held-out frames, folds A0 + E1) the BF16 raw prior is slightly *worse* than INT8 on edge F@2px,
  mid-band HF correlation, HF normal error, LPIPS and IoU, and unresolved on the headline normal error. After the LargeSteps refinement (the pipeline's actual
  `b3_ls_e` recipe) 7 of 9 metrics are unresolved, DISTS is marginally better for BF16 and IoU is slightly worse. None of this approaches the 15% normal-error gate (~2°); every delta is < 0.7°.
* **Precision effect << seed effect << view-set effect.** Same set + seed, BF16 vs INT8: ~2 px mean chamfer (A0) at the fuse grid; changing the seed moves the shape 13.8 px (A0) / 20.7 px (E1); changing the view set 9.9 / 12.6–14.1 px.
* **Generation is bit-deterministic** at a fixed seed (INT8 re-run: identical `raw.glb` sha256, chamfer 0.00 px, silhouette IoU 1.000), so the BF16-vs-INT8 differences are real but small, not run-to-run noise. (Verified for INT8 only; BF16 re-runs were not done.)
* **Cost:** BF16 needs CPU offload on this 12 GB GPU and is ~1.28× slower per generation slot (1.37× on the node graph; 1.35× at 1536³). With `--reserve-vram 3.5` it fits at 1024³ and 1536³ (device peak 9.5–9.6 GiB incl. other apps). Recommendation: keep INT8 in the pipeline; BF16 buys nothing measurable here.

## Matched design (and what differs)

Same: conditioning PNGs byte-copied from the INT8 run (`--seed-inputs`), same `selection.json`, 3 view-sets × 4 train-only views, seeds 42/43, 1024³ (plus one 1536³ pair), steps [12, 20, 12], cfg 7.5, stochastic multi-view conditioning, same align/fuse settings, same frozen scorer, same lock/cap.
Different (stated, not hidden):

| | INT8 (existing) | BF16 (new) |
|---|---|---|
| checkpoint | `trellis_2_int8_convrot.safetensors` 4.89 GiB | `trellis_2_bf16.safetensors` 9.63 GiB, sha256 `bf8ebe29…21b5` (verified) |
| compute dtype | bfloat16 (int8 ConvRot weights) | bfloat16 |
| ComfyUI args | `--reserve-vram 1.0` | `--reserve-vram 3.5` (1.0 OOMs: `attempt1_default_reserve1.0`) |
| placement | whole model on GPU | `Trellis2 loaded partially: 6.77 GB on GPU, 3.09 GB offloaded` (ComfyUI native partial load) |
| other-app GPU baseline | 2.4–2.6 GB | 1.5–1.8 GB (other apps' usage drifted) |

## Runtime and peak VRAM (per generation; `cost_runs.json`)

| 1024³ | n | node graph | GPU slot | structure | shape 512 | shape HR | torch alloc | torch reserved | device peak | peak − baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| INT8 A0 | 6 | 98.6 s | 113.9 s | 12.6 | 12.0 | 60.4 | 6,181 MiB | 6,723 | 9,337 | 6,874 |
| BF16 A0 | 6 | 137.9 s | 146.6 s | 15.7 | 20.6 | 85.7 | 7,221 | 7,612 | 9,568 | 7,800 |
| INT8 E1 | 6 | 91.5 s | 104.4 s | 11.5 | 11.7 | 55.2 | 6,237 | 6,798 | 9,379 | 6,960 |
| BF16 E1 | 6 | 122.4 s | 132.0 s | 15.0 | 19.0 | 73.1 | 7,227 | 7,736 | 9,472 | 7,887 |
| INT8 re-run A0 (control) | 2 | 92.6 s | 100.8 s | 11.0 | 11.1 | 57.8 | 6,266 | 6,839 | 8,650 | 7,062 |
| **pooled INT8 / BF16** | 12 / 12 | 95.1 / 130.2 s | 109.2 / 139.3 s | | | HR ×1.37 | | | 9,358 / 9,521 | 6,917 / 7,844 |

| 1536³ (A0, set 0, seed 42) | node graph | GPU slot | torch alloc | torch reserved | device peak | baseline |
|---|---|---|---|---|---|---|
| INT8 | 365.2 s | 376.5 s | 7,541 MiB | 8,326 | 11,204 | 2,564 |
| BF16 (offloaded) | 497.1 s | 508.9 s | 7,183 | 8,026 | 9,532 | 1,493 |

Offload makes BF16's whole-device peak lower than INT8's at 1536³ only because INT8 ran with the smaller reserve and kept everything resident; the cost is time.
The first INT8 run (120 s) was a cold cache and is not used. Per-stage sampling is in `summary.json`.

## Generation-level geometry (aligned to the SfM frame, 1 px = fuse grid ≈ 0.005 world units)

Multi-view silhouette IoU over 36 orthographic views (ray-parity occupancy is invalid: aligned PLYs are decimated to 400k faces and not watertight). Pair counts n=6/3/6.

| pair group | A0 chamfer (p95) | A0 sil-IoU | E1 chamfer (p95) | E1 sil-IoU |
|---|---|---|---|---|
| BF16 vs INT8, same set + seed | 2.20 px (6.0) | 0.979 | 5.19 px (13.9)¹ | 0.951¹ |
| fused prior, BF16 vs INT8 | 1.94 px (6.3) | 0.987 | 3.25 px (8.9) | 0.974 |
| INT8 re-run vs original | 0.00 px | 1.000 | – | – |
| seed 42 vs 43, same precision | 13.8 / 13.7 px | 0.92 | 20.6 / 20.8 px | 0.87–0.88 |
| view-set pairs, same precision | 9.9 px | 0.93 | 12.6 / 14.1 px | 0.88–0.89 |

¹ E1 is dominated by view-set 2 (15.6 px and 8.5 px); sets 0–1 are 1.3–2.2 px. Seed/view-set differences include alignment variability. E1's median-normal-deviation column is unreliable (flipped-normal pairs, up to 155°) and not used.
1536³ vs 1024³: INT8 1.29 px / BF16 1.37 px chamfer (sil-IoU 0.988 / 0.985); BF16 vs INT8 at 1536³ is 3.14 px (0.964), at 1024³ 3.01 px (0.970), same sample. Resolution changes the shape less than precision does.

## Frozen-benchmark scores (held-out frames, stride 2, photo + normals; paired block bootstrap 2000×, block 6; `score_compare_*.json`)

BF16 raw fused prior vs INT8 `cand_trellis_prior_raw`, pooled A0 + E1 (71 frames):

| metric | BF16 | INT8 | Δ [95% CI] | verdict |
|---|---|---|---|---|
| normal err median | 14.61° | 14.77° | −0.16 [−0.46, +0.11] | unresolved (A0 +0.18, E1 −0.50: sign flips by fold) |
| edge F@2px | 0.097 | 0.122 | −0.025 [−0.040, −0.012] | BF16 worse |
| mid-band HF corr | 0.388 | 0.402 | −0.014 [−0.023, −0.002] | BF16 worse |
| HF normal err | 21.21° | 20.59° | +0.61 [+0.31, +0.96] | BF16 worse |
| LPIPS | 0.1196 | 0.1164 | +0.0032 [+0.0014, +0.0049] | BF16 worse |
| DISTS | 0.1215 | 0.1218 | −0.0002 | unresolved |
| grad-SSIM | 0.8208 | 0.8214 | −0.0006 | unresolved |
| HF-ratio log-abs | 0.316 | 0.301 | +0.015 | unresolved |
| IoU | 0.9267 | 0.9322 | −0.0055 [−0.0093, −0.0018] | BF16 worse |

LargeSteps (`b3_ls_e`) refined from the BF16 prior vs the INT8-prior winner `cand_b3_ls_e`, pooled A0 + E1:

| metric | BF16 | INT8 | Δ [95% CI] | verdict |
|---|---|---|---|---|
| normal err median | 14.56° | 14.59° | −0.04 | unresolved |
| edge F@2px | 0.1245 | 0.1256 | −0.001 | unresolved |
| mid-band HF corr | 0.421 | 0.416 | +0.005 | unresolved |
| HF normal err | 20.11° | 19.86° | +0.25 | unresolved |
| LPIPS | 0.1203 | 0.1205 | −0.0002 | unresolved |
| DISTS | 0.1225 | 0.1248 | −0.0022 [−0.0047, −0.0000] | BF16 marginally better |
| grad-SSIM | 0.8177 | 0.8159 | +0.0018 | unresolved |
| HF-ratio log-abs | 0.349 | 0.350 | −0.001 | unresolved |
| IoU | 0.9388 | 0.9422 | −0.0035 [−0.0053, −0.0015] | BF16 worse (within the −0.01 no-regress allowance) |

Noise floor of the normal estimators ≈ 11.9°; the benchmark's 15%-better normal gate would be ≈ 2°. Per-fold results: `score_compare_{prior,ls}_{A0,E1}.json`.

## Qualitative (not in the frozen metrics)

`prec_bf16_vs_int8_{bill,full}.png` (photo | INT8 prior | BF16 prior | INT8 `b3_ls_e` | BF16 `b3_ls_e`, shaded + normals, 6 held-out frames × folds A0/E1) and `turntables/{prior,ls}_A0_int8_vs_bf16_el{30,55,80}.mp4` (+ `_sheet.png`).
The two priors are visually near-identical, including the bill. The existing INT8 `b3_ls_e` A0 mesh shows a thin ring seam around the head and a sliver gap under the tail; the BF16-prior refinement shows neither. However the BF16 refinements have more >30° dihedral edges (A0 4.9% vs 1.6%, E1 3.4% vs 1.2%; `ls_surface_stats.json`), i.e. slightly rougher micro-surface. One fold-sample each: treat the seam difference as an anecdote, not a result.

## Limits and missing evidence

* Single sample per cell, two folds only (A0, E1). Fold meshes use train frames only; they measure the method, not a final all-frames refit. No BF16 refit of the shipped `fidelity_descriptive_ALL.glb` was made.
* Different `--reserve-vram` and GPU baseline between precisions (above). BF16 determinism not re-checked (INT8 only). Runtimes are wall-clock with other apps on the GPU.
* 1536³ is one generation per precision and was not scored on the benchmark (raw single outputs are not comparable with fused priors).
* The earlier INT8 `b3_ls_e` A0 fit took 1,843 s (contended); the BF16-prior refit took 523 s (E1 516 s): do not compare those times.
* Hunyuan remains excluded. No blinded A/B was run for this comparison.

## Files

`models/`: `bf16_fused_prior_{A0,E1}.ply`, `bf16_b3_ls_e_{A0,E1}.{ply,glb}` (450,002 vertices, watertight), `bf16_raw_A0_set0_seed42_1024.glb` (210 MB raw TRELLIS output), `bf16_aligned_A0_set0_seed42_1536.ply`; sha256 in `summary.json`.
Full BF16 outputs, logs and offload evidence: `candidates/trellis_prior/{A0_bf16,E1_bf16,A0_bf16_r1536,A0_int8rep}/` (`gen/*/worker.log` has the `loaded partially` lines), `candidates/b3_ls_e-bf16prior/`, `benchmark/scores/prec_bf16_*.json`.
Scripts: `scripts/fid_trellis_precision.py`, `fid_precision_compare.py` (`cost|gen|scores|res1536`), `fid_precision_summary.py`.

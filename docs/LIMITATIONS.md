# Limitations

Read this before you rely on any output.

## What the outputs are

- **Pixal3D and TRELLIS.2 are generative.** They produce a plausible, complete object from a few views. Surfaces
  the camera never saw, such as the underside or the back of a bill, are **invented**. The fidelity lane labels every
  vertex as measured, measured + prior, or prior-only. Prior-only means no photo confirmed it. On the duck, 44% of
  vertices were prior-only, including the flat underside and everything below about 40° elevation.
- **Orbit outputs are in unscaled SfM units**, not metres. A known size reference is needed for metric scale.
- **The shipped all-frames fit is in-sample.** Only per-fold, train-only fits scored on held-out frames are evidence
  of fidelity. Fold scores measure the **method**, not the final refit.
- **Uncertainty values are not calibrated intervals.** They are the spread between TRELLIS samples.
- **Angles and elevations that were never recorded cannot be verified.**

## Routing

- **The heuristic router is untuned.** The one real phone orbit we have (the duck: 30 s, 284° net yaw) was labelled
  `exterior_walk` and routed to dense. Use `route_override`, train a classifier on your own captures, or use the
  full-suite workflow for object orbits.
- No trained classifier ships, and none has been validated on real labelled captures. The 0.55 confidence threshold
  is provisional.
- Non-turntable Pixal3D view selection uses gyro and gravity **proxies**. Yaw drifts, and front/left/back/right are
  progression labels, not verified directions.

## Captures

- A plain video is never treated as synchronized. It only gets the dense RGB route.
- The full-suite and fidelity lanes assume **one rigid object on a support plane**. Other scenes fail explicitly.
- Shiny surfaces, thin parts, transparent objects and textureless backgrounds reduce quality.
- On the duck, the training masks for six frames were bad. Bad masks are reported, not repaired.
- Development builds of the Android app were tested only on a Pixel 10 Pro and the emulator. The published Android
  source was built and passed its unit tests, but has not been run on a device.

## Fidelity lane

- Most of the duck improvement came from the TRELLIS.2 prior. TRELLIS samples disagreed with each other (pairwise
  IoU 0.42–0.95), so the fused prior is smooth where they disagree.
- The refined duck mesh shows some seam and rim artefacts near the bill.
- Depth-edge scores were worse than the posterior's (F@2px 0.155 vs 0.194). Those metrics failed validation, so they
  were reported but did not decide anything. Normal comparisons also covered 3% fewer valid pixels.
- The monocular normal estimators disagree with each other by about 10.7° median. Treat them as a ranking signal,
  not ground truth.
- The blinded A/B sheet has not been judged by a person.
- Pose and material corrections (B0) and the long Mitsuba refinement (B4) were not run.

## Platform

- Tested only on Windows with one RTX 3060 12 GB. 2DGS needs WSL2 and CUDA 11.8.
- The 2DGS backend is licensed for **non-commercial research and evaluation only** and is optional.
- DINOv3 and gated weights must be obtained by each user under their own licences. See [../LICENSES.md](../LICENSES.md).

## Recommended next capture

For a sharper result, record a second, closer pass at higher and lower elevations, in 4K with locked exposure, and
measure the object with calipers or a ruler.

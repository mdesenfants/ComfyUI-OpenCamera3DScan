# Validation evidence

What has actually been run, on what data, with measured results. Anything not listed here has not been
validated. All runs used the tested machine in [HARDWARE.md](HARDWARE.md).

## Unit tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover package parsing and strict sync validation, the video-only and RGB-only fallbacks, routing and
overrides, the classifier, the lazy gates, the watertight validator, the dense adapters' commands, the shipped
workflows' wiring, config resolution, the viewer server, and the fidelity lane's freeze and fold guards. They need no
GPU or model weights.

## Dense route: ETH3D `relief` (public RGB)

Source: the ETH3D high-resolution multi-view `relief` undistorted DSLR scene (<https://eth3d.ethz.ch/datasets>,
**CC BY-NC-SA 4.0**). Archive `relief_dslr_undistorted.7z`, 360,586,534 bytes, SHA-256
`6046B3CC59F9A3721812DA8290F0CFA26103798563DE219FD6442417AE9A6673`. The first 24 of its 31 views were used, and the
supplied calibration was **not** used in the DA3 stage.

| Stage | Result |
| --- | --- |
| DA3-SMALL | 24 views at 504 px, confidence percentile 92, 325,141 COLMAP points, 2,961 MiB, exit 0 |
| 2DGS | 10,000 iterations, resolution ÷ 4, 751,992 Gaussians, train PSNR 31.716 dB at 7,000, 11,694 MiB, 2,300.4 s |
| TSDF | 512 grid; 4,124,914 vertices / 8,319,673 triangles after post-processing, 6,591 MiB, 134.8 s |

In ComfyUI, the full one-input graph (router → automatic `rgb_only_dense_fallback` → dense node) on the same 24
frames completed in 327.2 s at 7,419 MiB. Its manifest records `predicted_regime: null` and
`classification_status: not_classified`, with zero IMU samples. A separate 1,000-iteration run of the dense node took
330.7 s at 6,584 MiB.

This validates DA3 poses and depth, the COLMAP handoff, 2DGS, TSDF meshing and a 12 GB profile. It does **not**
validate phone timing, IMU sync or classifier accuracy.

## Pixal3D: DX.GL Apple (public object)

Four calibrated views (36, 0, 108, 195) from the DX.GL Apple dataset (Poly Haven source, **CC0-1.0**; archive
405,522,108 bytes, SHA-256 `89B9CDBD24D71846ABA92B5CFA1DD775050F60B20EC273AD72C4D72356863035`), run with
`workflows/pixal3d_public_object_api.json`: 52.8 s, 8,856 MiB. The output had 668,453 vertices and 1,312,492 faces.
After welding coincident UV-seam positions, the geometry is 656,248 vertices, one body, Euler characteristic 2,
consistent winding and watertight.

## Phone + IMU ingestion: Samsung Galaxy S21 (public, MIT)

`scripts/extract_public_phone_capture.py` range-downloads 24 frame groups (image, gyro, accelerometer and nanosecond
timestamp) from Simo Rautiainen's MIT-licensed collection and converts them to a Sensor Logger-style folder. This is
a conversion fixture, not a native export.

Result: 24 frames over 0.927 s, strictly increasing paired timestamps, 24 aligned IMU samples and a heuristic
`turntable` route. That route has no ground-truth label, so it is not counted as accuracy, and the fixture has one IMU
sample per frame rather than a continuous stream. The full graph reached Pixal3D, and `ValidateWatertightMesh`
correctly **blocked** the unsuitable output, which had 42,037 bad edges. No GLB was saved.

## Real phone capture: Pixel 10 Pro duck orbit

A 30.2 s handheld orbit of a rubber duck on a Pixel 10 Pro (Android 17), recorded with a development build of the
OpenCamera3D Capture app (`capture_status = synchronized`):
906 frames, 12,185 gyro and 12,186 accelerometer samples (about 400 Hz), on the sensor timestamp basis.

- **Router:** the heuristic labelled it `exterior_walk` (net yaw 284°, tilt p95 65°, longer than 20 s) and sent it to
  dense. For an object orbit that is a **misroute**. See [LIMITATIONS.md](LIMITATIONS.md).
- **Full suite and fidelity lane:** this capture is the source of the duck results in [BENCHMARK.md](BENCHMARK.md).
  The held-out median normal error was 12.88° against 30.21° for the posterior, over 239 frames in 5 folds, with all
  six targets met. The example model in [`examples/duck/`](../examples/duck/) is the in-sample all-frames refit.
- **TRELLIS.2 precision:** on folds A0 and E1, BF16 gave no fidelity gain over INT8, was about 1.3× slower, and needed
  `--reserve-vram 3.5` with 3.09 GB offloaded. INT8 at 1536³ peaked at 11,204 MiB.

The raw video is not published.

## Android app

- **Published source:** built from a clean copy with `./gradlew testDebugUnitTest assembleDebug`, and all unit tests pass.
  The build record is in [android/PUBLIC_EXPORT_NOTES.md](../android/PUBLIC_EXPORT_NOTES.md#build-and-target-sdk-validation).
  It has not been installed or run on a device.
- **Development builds:** the same capture-package exporter, before sanitizing for publication, was run end to end on the
  Android emulator and on a Pixel 10 Pro (Android 17), including the duck capture above.

## Not validated

- Classifier accuracy on real labelled captures (no trained model ships).
- Any GPU other than an RTX 3060 12 GB; Linux or macOS hosts.
- Router → Pixal3D quality on a real phone object capture with a ground-truth label.
- Metric scale. All orbit outputs are in unscaled SfM units.

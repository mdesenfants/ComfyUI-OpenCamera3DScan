# Capture-regime classifier

The router has to decide whether a capture is an **object** (Pixal3D) or a **scene** (dense). It sorts synchronized
captures into four regimes: `turntable`, `orbit`, `interior_sweep` and `exterior_walk`. Turntable and orbit go to
Pixal3D; interior_sweep and exterior_walk go to dense.

Plain video and `video_only` packages never reach the classifier. They take the RGB dense fallback.

## Features (15)

Computed from the gyro, the accelerometer and a few sampled frames:

| Group | Features |
| --- | --- |
| Motion | `duration_sec`, `net_yaw_deg`, `peak_gyro_deg`, `gyro_rms`, `dominant_axis_ratio` |
| Tilt / gravity | `tilt_std_deg`, `tilt_p95_deg` |
| Shake | `accel_shake_mean`, `accel_shake_p95` |
| Image flow | `border_flow_px`, `center_flow_px`, `border_to_center_flow_ratio` |
| Revisit | `loop_closure_matches` |
| Light | `mean_luma`, `luma_std` |

## Without a model: heuristic rules

When `model_path` is blank, the router applies fixed rules:

- `net_yaw < 25°` and `peak_gyro < 25°/s` → turntable;
- otherwise `net_yaw < 240°` or fewer than 12 loop-closure matches → interior_sweep;
- otherwise `tilt_p95 > 22°` or longer than 20 s → exterior_walk;
- otherwise → orbit.

These rules are untuned guesses. There is no confidence score or out-of-distribution check, so treat the route as
a suggestion and use `route_override` when it is wrong.

## With a model: ClusterSnap

The model z-scores the features and fits up to three k-means sub-clusters per class (seed 42), each with a regularized
diagonal variance. A capture snaps to its nearest prototype. Class probabilities are a softmax of
`−3 × (nearest prototype distance per class)` (temperature 12 ÷ 4).

- **Out-of-distribution:** the threshold is `max(2.5, p95 of training nearest-prototype distance + 1)`. A capture
  farther than that is flagged OOD.
- **Fallback:** confidence below **0.55** (provisional, not calibrated) or OOD sends the capture to dense, if it has at
  least 8 frames and 2 s. Otherwise the router stops with an error.

## Training

Lay out labelled captures (ZIPs, videos or Sensor Logger folders) by class:

```
input/scan_dataset/
  turntable/  orbit/  interior_sweep/  exterior_walk/
```

Then either run the **Train Capture Regime Classifier** node (`workflows/train_capture_classifier.json`) or use the CLI:

```powershell
python classify_capture_regime.py featurize input/scan_dataset --out-csv features.csv
python classify_capture_regime.py train features.csv --model-out models/regime_model.pkl --training-mode mixed
python classify_capture_regime.py predict some_capture.zip --model models/regime_model.pkl
```

`bootstrap --samples-per-class N` writes synthetic feature rows, which are useful for testing the plumbing.

| `training_mode` | Trains on | Cross-validation |
| --- | --- | --- |
| `real_only` | real captures | stratified, up to 5 folds, real data only |
| `mixed` (default) | real + synthetic | validation folds are drawn **only from real captures**; synthetic rows only ever train |
| `synthetic` | synthetic | reported, with a warning that it is **not real-world accuracy** |

If a class has fewer than two real captures, no cross-validation is run and the metadata says so. The model bundle
records the feature names, the imputation medians, source and class counts, the per-fold accuracies and the OOD
threshold.

**No trained model ships with this repository.** Train one on your own labelled captures, or use the heuristic rules.

**Security:** model files are Python pickles. Loading a pickle can run arbitrary code, so only load models you
trained yourself.

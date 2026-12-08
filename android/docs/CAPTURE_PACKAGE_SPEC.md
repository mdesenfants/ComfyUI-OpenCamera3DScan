# OpenCamera3D Capture Package Specification v1 (minor revision 1)

Minor revision 1 (`schema_minor_version: 1`) adds the 3D-orbit capture locks, static camera calibration,
the sensor-to-encoded-frame mapping and a per-frame Camera2 metadata CSV. All additions are new files
or new manifest keys; `schema_version` stays `1`, nothing existing is renamed or reformatted, and a
reader written for revision 0 (no `schema_minor_version` key) can ignore them.

## Scope

This specification defines the local ZIP emitted after one OpenCamera3D recording session.
The package never uploads data. It either contains:

1. a verified synchronized capture with MP4, per-frame timing, accelerometer and gyroscope data; or
2. a playable video-only capture with an explicit warning and **no telemetry files**.

## ZIP layout

```text
CAPTURE/
  <capture>.mp4
  <capture>_frame_timing.csv      # synchronized only
  <capture>_timestamps.csv        # synchronized only
  <capture>_accel.csv             # synchronized only
  <capture>_gyro.csv              # synchronized only
  <capture>_frame_metadata.csv    # synchronized only, optional (v1.1)
  opencamera3d_manifest.json
```

`_frame_metadata.csv` is included only when the capture is synchronized and the metadata writer
finished without error; otherwise `frame_metadata.file` is `null` and `frame_metadata.notes` says why.
It is never present in a video-only ZIP.

`CAPTURE` and `<capture>` are the recorded video's file name without extension, for example
`VID_20261127_093325`. With Android scoped storage (API 29+) the name is the MediaStore display name;
if it cannot be read, `capture_<yyyyMMdd_HHmmss>` of the export time is used, so packages never
overwrite each other.

No network, account, cloud upload or signing key is included in the package.

## CSV formats

- `<capture>_accel.csv`: `x,y,z,timestamp_ns`
- `<capture>_gyro.csv`: `x,y,z,timestamp_ns`
  - acceleration is Android accelerometer units, m/s²
  - angular velocity is rad/s
  - timestamps use Android `SensorEvent.timestamp` nanoseconds
- `<capture>_timestamps.csv`: one camera sensor timestamp in nanoseconds per line
- `<capture>_frame_timing.csv`:
  `encoded_index,presentation_timestamp_us,camera_timestamp_ns,camera_relative_ns,relative_error_ns`

Camera timestamps come from the Camera2 `Image.getTimestamp()` stream targeted alongside
`MediaRecorder`. Sensor timestamps come from `SensorEvent.timestamp`. They can be compared only when
`CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE` is `REALTIME`.

### `<capture>_frame_metadata.csv` (v1.1)

One row per Camera2 `TotalCaptureResult` of the recording request, in arrival order, with a header row.
Join it to `_frame_timing.csv` on `camera_timestamp_ns`, which is `CaptureResult.SENSOR_TIMESTAMP`, the
same value as `Image.getTimestamp()` for that frame. Rows may exist for camera frames that were not
encoded (pre-roll or post-roll); `frame_metadata.matched_frame_coverage_ratio` reports how many matched
encoded frames have a row.

Missing values are written as `NA` and mean the device or API level did not report the key. Values are
never estimated. Booleans are `1`/`0`. Integer enums use the Android `CameraMetadata` constant values.

| column | Camera2 key | unit / encoding |
| --- | --- | --- |
| `camera_timestamp_ns` | `SENSOR_TIMESTAMP` | ns, `SENSOR_INFO_TIMESTAMP_SOURCE` clock; join key, never `NA` |
| `frame_number` | `CaptureResult.getFrameNumber()` | integer counter |
| `exposure_time_ns` | `SENSOR_EXPOSURE_TIME` | ns |
| `sensitivity_iso` | `SENSOR_SENSITIVITY` | ISO (analog + pre-RAW digital gain) |
| `post_raw_sensitivity_boost` | `CONTROL_POST_RAW_SENSITIVITY_BOOST` (API 24) | percent; 100 = none. Total gain = ISO × boost / 100 |
| `frame_duration_ns` | `SENSOR_FRAME_DURATION` | ns, start-to-start frame interval |
| `rolling_shutter_skew_ns` | `SENSOR_ROLLING_SHUTTER_SKEW` | ns between the first and last row exposure start of the full sensor readout |
| `focus_distance_diopters` | `LENS_FOCUS_DISTANCE` | diopters (1/m); 0 = infinity. Metric only if `lens_info_focus_distance_calibration` is `CALIBRATED` |
| `lens_state` | `LENS_STATE` | 0 = stationary, 1 = moving |
| `focal_length_mm` | `LENS_FOCAL_LENGTH` | mm (physical lens focal length) |
| `aperture_f_number` | `LENS_APERTURE` | f-number |
| `ois_mode` | `LENS_OPTICAL_STABILIZATION_MODE` | 0 = off, 1 = on |
| `video_stabilization_mode` | `CONTROL_VIDEO_STABILIZATION_MODE` | 0 = off, 1 = on, 2 = preview stabilization |
| `distortion_correction_mode` | `DISTORTION_CORRECTION_MODE` (API 28) | 0 = off, 1 = fast, 2 = high quality |
| `zoom_ratio` | `CONTROL_ZOOM_RATIO` (API 30) | ratio; 1.0 = no zoom on the logical camera |
| `crop_left`, `crop_top`, `crop_width`, `crop_height` | `SCALER_CROP_REGION` | sensor pixels; pre-correction array when `distortion_correction_mode` is 0, active array otherwise |
| `active_physical_id` | `LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID` (API 29) | physical camera ID string; `NA` on non-logical cameras |
| `ae_mode`, `ae_state`, `ae_lock` | `CONTROL_AE_MODE`, `CONTROL_AE_STATE`, `CONTROL_AE_LOCK` | enum, enum, boolean. `ae_mode` 0 = AE off (manual exposure) |
| `af_mode`, `af_state` | `CONTROL_AF_MODE`, `CONTROL_AF_STATE` | enum. `af_mode` 0 = AF off (fixed focus distance) |
| `awb_mode`, `awb_state`, `awb_lock` | `CONTROL_AWB_MODE`, `CONTROL_AWB_STATE`, `CONTROL_AWB_LOCK` | enum, enum, boolean |
| `intrinsic_fx`, `intrinsic_fy`, `intrinsic_cx`, `intrinsic_cy`, `intrinsic_s` | `LENS_INTRINSIC_CALIBRATION` result (API 28) | pre-correction active-array pixels, Camera2 pixel-centre convention (see below) |

Per-frame intrinsics are reported because devices may update them (for example with focus). They are
in sensor coordinates; convert them to video pixels with `encoded_frame_mapping`.

Timing-marker frames (see `capture_controls.timing_markers`) appear as rows whose `frame_duration_ns`
is about 1.5× the steady value; all their other values are the locked ones.

## Manifest v1

Required fields:

- `schema_version`: `1`
- `app`, `app_version`, `android_version`, `api_level`, `device_manufacturer`, `device_model`
- `capture_status`: `synchronized` or `video_only`
- `requested_synchronized`: boolean
- `camera_timestamp_source`
- `timing_basis`
- `warnings`: string array
- `contains_telemetry`: boolean
- `files`: package-relative file list
- `camera`: resolution, nominal/requested FPS, encoded average FPS, stabilization state
- `sensors.accelerometer` / `sensors.gyroscope`: file, valid, sample count, first/last timestamp,
  measured rate, name and maximum sampling rate
- `timing`: verified, camera frame count, encoded frame count, matched/dropped/extra counts,
  match ratio, estimated offset ns, median/p95/max residual ns, half-frame tolerance ns

`classification_status` is a ComfyUI/importer concern and must not be inferred in the Android app.

## Manifest v1.1 additions

All keys below are added by `schema_minor_version: 1`. A `null` value means the device, API level or
capture did not provide it. The app never substitutes a default. `NA` is used only inside CSV files.

### `calibration`

This section holds static `CameraCharacteristics` of the recorded camera ID, which is the logical camera
on multi-camera phones.

- `available`, `unavailable_reason`, `source`, `camera_id`, `lens_facing` (`back`, `front`, `external`)
- `lens_intrinsic_calibration`: `[fx, fy, cx, cy, s]`. These are pixels of the pre-correction active
  array, with the Camera2 pixel-centre convention: pixel `(i, j)` covers `[i, i+1) × [j, j+1)`. For
  OpenCV (centre at integer coordinates), use `cx − 0.5` and `cy − 0.5`.
  `lens_intrinsic_calibration_units` repeats this.
- `lens_distortion`: `LENS_DISTORTION` (API 28) in Camera2 order `[k1, k2, k3, p1, p2]`. This is a
  Brown–Conrady model on coordinates normalized by the focal length. `LENS_RADIAL_DISTORTION` (deprecated)
  is not used. `lens_distortion_source` and `lens_distortion_order` describe the source.
- `lens_pose_rotation`: quaternion `[x, y, z, w]`. `lens_pose_translation_m` is in metres.
  `lens_pose_reference` is `PRIMARY_CAMERA`, `GYROSCOPE`, `UNDEFINED` or `AUTOMOTIVE`.
- `lens_info_available_focal_lengths_mm`, `lens_info_available_apertures`
- `lens_info_minimum_focus_distance_diopters`, `lens_info_hyperfocal_distance_diopters`
- `lens_info_focus_distance_calibration`: `UNCALIBRATED`, `APPROXIMATE` or `CALIBRATED`
- `sensor_info_physical_size_mm` `{width, height}` and `sensor_info_pixel_array_size` `{width, height}`
- `sensor_info_active_array_size` and `sensor_info_pre_correction_active_array_size`
  `{left, top, width, height}`, in pixel-array pixels
- `sensor_orientation_degrees`
- `focal_length_px_estimate_from_physical_size`: a cross-check only,
  `focal_mm × pixel_array_width / physical_width_mm`.
- `sensor_info_timestamp_source`, `available_distortion_correction_modes`,
  `available_optical_stabilization_modes` and `available_video_stabilization_modes`
- `zoom_ratio_range`, `exposure_time_range_ns`, `sensitivity_range`,
  `post_raw_sensitivity_boost_range`, `max_frame_duration_ns`, `capabilities` (names)
- `logical_multi_camera` and `physical_camera_ids`
- `physical_cameras`: an object keyed by physical ID. Each entry repeats the lens and sensor fields above
  for that physical camera. Use the entry named by `encoded_frame_mapping.active_physical_id` when a
  pipeline needs per-lens values.
- `unavailable_fields`: the names of calibration keys the device did not provide.

### `capture_controls`

This section records what the 3D-orbit lock requested and what the camera actually did.

- `mode`: `orbit_locked` or `auto`.
- `requested`, `applied`, `unavailable_reason`: `camera_not_open`, `high_speed_video` or
  `no_capture_result_to_meter`.
- `max_exposure_ns`: the configured cap (`null` = no cap). `capture_fps` is the recording frame rate.
- `metered`: the last preview auto-exposure result before the lock. It records exposure, ISO, boost, frame
  duration, focus distance, AE/AF/AWB states, active physical ID and `result_age_ms`.
- `locked`: the values written to every recording request.
  - `exposure_method`:
    - `manual_capped_iso_compensated`: AE off, with exposure ≤ cap and ISO/boost raised to keep the
      metered brightness;
    - `ae_lock`: AE lock without a cap, used when the device lacks `MANUAL_SENSOR`;
    - `user_manual_kept`: the user's manual ISO/exposure;
    - `auto_unlocked`.
  - `exposure_time_ns`, `sensitivity_iso`, `post_raw_sensitivity_boost`, `frame_duration_ns`.
  - `required_total_iso`: the total gain needed at the capped exposure. `iso_shortfall_ev` is
    `log2(required / achieved)`; > 0 means frames are darker than metered. `exposure_cap_applied`.
  - `focus_method`: `af_off_fixed_distance` (AF off at the metered distance), `fixed_focus`,
    `user_manual_kept` or `auto_unlocked`. Also `focus_distance_diopters`.
  - `white_balance_method`: `awb_lock`, `user_manual_kept` or `auto_unlocked`.
    `color_correction_gains_rggb` holds `[R, G_even, G_odd, B]` from the metering result.
  - `zoom_ratio`: requested (`1.0`, API 30+).
  - `crop_region`: the requested full sensor region. It is the pre-correction array when distortion
    correction is set off, otherwise the active array.
  - `distortion_correction_mode`: requested (`0` = off).
  - `ois_requested` and `video_stabilization_requested`: always `off`.
  - `expected_active_physical_id`.
- `lock_notes`: versioned strings. Examples:
  - `iso_shortfall_underexposed` and `ae_not_converged_at_lock`;
  - `focus_not_converged_at_lock` and `metering_result_stale`;
  - `user_zoom_overridden`, `zoom_ratio_requires_api_30` and `exposure_not_capped`;
  - `no_manual_sensor_ae_lock_fallback`;
  - `ae_lock_unavailable`, `awb_lock_unavailable` and `focus_lock_unavailable`;
  - `ois_off_not_supported` and `video_stabilization_off_not_supported`.
- `timing_markers`: periodic longer frames that make the camera/MP4 alignment unambiguous.
  - Why: with manual exposure every frame has the same duration, so camera timestamps and MP4
    presentation timestamps are both perfectly periodic and match equally well when shifted by whole
    frames (`alignment_ambiguous`). Once per `interval_ms` during recording, the app submits one
    recording request with `SENSOR_FRAME_DURATION` ≈ 1.5 × the observed steady frame duration
    (clamped to `SENSOR_INFO_MAX_FRAME_DURATION`). That frame arrives late in both timelines, giving
    them shared landmarks. It is encoded and logged like any other frame.
  - `status`: `not_scheduled` (no lock, or recording did not start), `not_manual_exposure` (AE lock or
    user manual exposure, whose natural jitter is enough), `scheduled` (no marker submitted yet) or
    `active`.
  - `interval_ms`: milliseconds between markers (1000; the first is 500 ms after recording starts), or
    `null`.
  - `frame_duration_ns`: the last marker frame duration requested, in ns, or `null`.
  - `submitted_count` and `skipped_count`: markers sent, and timer ticks with no marker because the camera
    was busy, paused or had no steady frame duration yet.
  - Cost: at 30 fps one frame per second is 50 % longer, so the average encoded rate drops by ~1.6 %.
- `observed`: a summary of the per-frame results. It reports:
  - `frame_count` and the first/last camera timestamps;
  - `{min, max}` ranges of exposure, ISO, boost, frame duration, rolling-shutter skew, focus distance and
    focal length;
  - `active_physical_id_frame_counts`;
  - `crop_region_first`/`crop_region_varied`, `zoom_ratio_first`/`zoom_ratio_varied`,
    `intrinsics_first`/`intrinsics_varied` and `lens_moving_frames`;
  - the sets of distortion-correction, OIS, video-stabilization, AE, AF and AWB modes/states seen.

  Trust `observed` over `locked` when they disagree: the camera may ignore a request.

### `encoded_frame_mapping`

This section converts sensor intrinsics into pixels of the encoded MP4 frames.

1. The sensor window is the centred, maximum-area crop of `sensor_crop_region` that has the encoded
   aspect ratio.
2. It is scaled uniformly by `scale_encoded_px_per_sensor_px`.
3. Encoded frames are stored unrotated, in sensor orientation. `mp4_rotation_degrees` (clockwise) is
   display metadata only.

- `valid` is `true` only if every assumption held for the whole recording. `invalid_reasons` lists any
  violations:
  - `intrinsics_unavailable`, `crop_region_not_reported` or `crop_region_varied`;
  - `zoom_ratio_not_1`, `zoom_ratio_varied` or `active_physical_camera_switched`;
  - `distortion_correction_active_frames_are_undistorted`, `distortion_correction_mode_not_reported`;
  - `encoded_size_unknown` or `mp4_rotation_not_multiple_of_90`.

  Values are still emitted for diagnosis when `valid` is `false`.
- `notes`: for example `intrinsics_varied_use_per_frame_columns`, `mp4_rotation_unknown_assumed_0`,
  `capture_result_intrinsics_differ_from_static` and `lens_distortion_unavailable`.
- `pixel_center_convention` and `model`: descriptive strings.
- `encoded_width`, `encoded_height` and `encoded_size_source`: `mp4_track_format` or `video_profile`.
- `mp4_rotation_degrees` and `mp4_rotation_source`: `mp4_track_format` or
  `media_recorder_orientation_hint`.
- `intrinsics_source`: `capture_result_first_frame` or `camera_characteristics`.
- `crop_coordinate_system`: `pre_correction_active_array` or `active_array`. Also `sensor_crop_region`
  and `active_physical_id`, which is `null` unless exactly one physical camera produced every frame.
- `distortion_model`: `brown_conrady_normalized_by_focal_length`. `distortion_opencv_k1_k2_p1_p2_k3`
  holds the distortion in OpenCV order. It is unchanged by uniform scaling and cropping.
- `encoded_window_in_sensor`: `{left, top, width, height}` in sensor pixels.
- `video_intrinsics`: intrinsics for decoded frames as stored. It contains `width`, `height`,
  `rotation_applied_degrees: 0`, `fx`, `fy`, `cx`, `cy`, `s` (Camera2 convention), `opencv_cx`,
  `opencv_cy` and `opencv_distortion_k1_k2_p1_p2_k3`.
- `display_intrinsics`: the same after a player applies `mp4_rotation_degrees`. For 90° and 270°, width
  and height are swapped. Tangential coefficients are rotated; skew is `null` if non-zero and rotated.
- `rolling_shutter_window_fraction`: the encoded window height divided by the sensor height. The readout
  time of the encoded rows is `rolling_shutter_skew_ns × rolling_shutter_window_fraction`.

On the Pixel 10 Pro main lens at 1920×1080, the window is 4080×2295 and the scale is 0.470588. That gives
`fx ≈ 1340.9 px` with the principal point near the frame centre.

### `frame_metadata`

This section describes `_frame_metadata.csv`.

- `file`: the package-relative file name, or `null` when it is not packaged.
- `join_key`, `missing_value` (`NA`), `columns`, `writer_complete` and `writer_detail`.
- `header_valid`, `row_count`, `matched_frames_covered`, `matched_frame_count` and
  `matched_frame_coverage_ratio`. The ratio is the share of matched encoded frames whose camera
  timestamp has a metadata row.
- `notes`: `not_packaged_video_only`, `not_packaged_writer_incomplete`, `header_mismatch`,
  `some_encoded_frames_without_metadata` or `coverage_unreadable`.

Per-frame metadata is diagnostic. It never changes `capture_status` or timing verification.

## Alignment and synchronized status

1. Extract every encoded video presentation timestamp with `MediaExtractor`; reject unordered or
   non-monotonic presentation timestamps.
2. Reject unordered camera timestamps.
3. Estimate a single offset between the encoded presentation timeline and camera timestamp timeline.
   Evaluate plausible offset candidates by anchoring the first encoded PTS to each nearby camera
   timestamp; do not assume callback index 0 equals encoded sample 0. Preserve presentation order and
   enforce one-to-one camera-to-encoded assignment. If competing offsets have materially equal scores,
   classify the alignment as `alignment_ambiguous`.
4. For each encoded PTS, use the nearest eligible camera timestamp after applying the selected offset.
   A match is valid when the absolute residual is strictly below one half of the smaller adjacent
   spacing in the camera and presentation streams. A camera timestamp may match at most one encoded
   PTS. Duplicate encoded PTS is an error.
5. Require:
   - at least 2 encoded frames and 2 camera timestamps;
   - unambiguous offset;
   - encoded match ratio >= 0.95;
   - at least 95% of in-window camera callbacks are either matched or explicitly reported as pre-roll,
     post-roll or dropped;
   - p95 residual strictly below one half-frame;
   - max residual <= one encoded frame;
   - `REALTIME` camera timestamp source;
   - gyro and accelerometer streams finite, strictly monotonic, bracketing every matched camera
     timestamp, with maximum bracketing gap and measured rate within versioned profile limits;
   - no fabricated samples.
6. Report matched, dropped camera-callback, and extra encoded samples in the manifest.

`_frame_timing.csv` is the authoritative map. Its encoded indices, PTS, camera timestamps and
residuals are verified again by the importer; no ordinal reconstruction substitutes for it.

If any requirement fails on otherwise playable media, export a **video-only** ZIP. The manifest records the
exact warning code(s) and
contains no `_accel.csv`, `_gyro.csv`, `_timestamps.csv`, or `_frame_timing.csv`. Recoverable source
files may remain locally for debugging, but are not silently represented as synchronized.

This proves camera/encoder/index integrity against the available Android clocks. It does not prove
physical synchronization without an external visual timing reference, and must not claim Pixel 10 Pro
fidelity until that device is tested.

## Device capability and fallback

- Camera2 and `SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME` are required for synchronized mode.
- Gyroscope and accelerometer must both exist and be enabled.
- Requested sensor delay may target 100 Hz, but the manifest reports the measured rate and gaps.
- Video stabilization/EIS and video OIS are disabled for synchronized capture when controllable.
  The manifest records the actual setting and any inability to control it.
- 3D-orbit capture locks (v1.1) apply only to video recordings with IMU timestamps when the setting
  "Lock exposure, focus, white balance and 1x lens" is on (default on).
  - The preview meters normally. At record start, the last preview result is frozen.
  - Exposure:
    - With `MANUAL_SENSOR`, AE is turned off. The metered exposure is capped at the configured maximum
      (default 1/250 s = 4 000 000 ns; 1/125, 1/500, 1/1000 s or no cap are selectable). ISO, then
      post-RAW boost, is raised to keep the metered brightness. The frame duration is requested at
      the profile capture rate; the sensor may run slower (the Pixel 10 Pro 1080p profile requests
      16.67 ms but runs at 33.34 ms, 30 fps). `locked.frame_duration_ns` is the request and
      `observed.frame_duration_ns` is what happened.
    - Timing markers are added as described under `capture_controls.timing_markers`.
    - Without `MANUAL_SENSOR`, AE lock is used and the exposure is not capped.
  - Focus uses AF off at the metered distance. White balance uses AWB lock.
  - The zoom ratio is 1.0 (API 30+). Distortion correction is off, with a full pre-correction crop.
  - OIS and video stabilization are off.
  - If the metered scene is too dark for the cap, the shortfall is recorded and the user gets an
    on-screen warning. The app never silently lengthens the shutter.
  - Manual AE disables anti-banding, so flicker under mains-powered lights is possible at short
    shutters.
  - Everything refused or unsupported is listed in `capture_controls.lock_notes` and visible per frame.
- Any video resolution the camera offers, including 3840×2160 at 30 fps where supported, can be used.
  `encoded_frame_mapping` is computed for the recorded size.
- The optional on-screen blur indicator shows `exposure × (focal_px × |pitch/yaw rate| + half-diagonal_px
  × |roll rate|)`. It uses the peak-held gyroscope rate and warns above 1 px. It is advisory only and not
  recorded.
- Failure to establish verified synchronization does not stop recording; it produces a conspicuous
  on-screen video-only warning and a video-only ZIP.

## ComfyUI import behavior

- `capture_status: synchronized`:
  strict manifest timing verification; exact encoded/camera sample mapping; monotonic sensor overlap;
  reject rather than synthesize or infer missing timing.
- `capture_status: video_only`: import MP4 as `rgb_only_sequence`, use ordinal/decoded-media timing,
  set `classification_status: not_classified`, emit `predicted_regime: null`, and run only the
  explicitly warned RGB dense fallback when coverage permits.
- A plain MP4 without this manifest is also RGB-only and warning-bearing, never synchronized.
- v1.1 fields are optional for importers. When `encoded_frame_mapping.valid` is `true`, its
  `video_intrinsics` (or `display_intrinsics` if frames are decoded with rotation applied) and the
  OpenCV distortion are suitable initial or fixed intrinsics for SfM. When it is `false`, fall back to
  self-calibration. `_frame_metadata.csv` gives per-frame exposure, which is useful for blur-aware
  keyframe selection: blur ≈ gyro rate × `exposure_time_ns` × `fx`.

Failure codes are versioned strings: `sync_not_requested`,
`camera_timestamp_source_not_realtime`, `sensor_missing_or_unavailable`, `sensor_registration_failed`,
`sensor_nonmonotonic`, `sensor_overlap_failed`, `sensor_rate_below_profile`, `sensor_gap_above_profile`,
`frame_export_incomplete`, `frame_stream_nonmonotonic`, `frame_count_mismatch`,
`alignment_ambiguous`, `alignment_match_ratio_low`, `alignment_residual_high`,
`mp4_unreadable`, `mp4_unordered_pts`, `zip_publication_failed`.

## v1 compatibility note

OpenCamera Sensors upstream outputs `_imu_timestamps.csv`; the app emits a normalized
`_timestamps.csv` and includes the capture manifest. The Python importer accepts both naming styles,
but new exports use this v1 canonical name.

Revision 0 packages (no `schema_minor_version`, no `calibration`, `capture_controls`,
`encoded_frame_mapping` or `frame_metadata`, no `_frame_metadata.csv`) remain valid v1 packages.

See [CAPTURE_GUIDE_ORBIT.md](CAPTURE_GUIDE_ORBIT.md) for how to record an orbit that reconstructs well.

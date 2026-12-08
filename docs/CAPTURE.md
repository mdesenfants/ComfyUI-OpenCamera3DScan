# Capturing

## Which input should I use?

| Input | Timing | Route |
| --- | --- | --- |
| **OpenCamera3D Capture** ZIP, `capture_status = synchronized` | Per-frame sensor timestamps on the same clock as gyro/accel (REALTIME), verified one-to-one | Classified. Turntable/orbit → Pixal3D; sweep/walk → dense. Also the input for the full-suite and fidelity lanes. |
| OpenCamera3D ZIP, `capture_status = video_only` | No trustworthy sensor alignment | Dense RGB fallback only (≥ 8 frames) |
| Sensor Logger ZIP/folder with IMU | Sensor Logger timestamps | Classified, as above |
| Plain MP4/MOV or image folder | Frame order only | Dense RGB fallback only (≥ 8 frames) |

The package is never assumed to be synchronized. The app's exporter writes `synchronized` only when the camera
timestamp source is REALTIME, the encoded-frame mapping covers at least 95% of frames with unique half-frame
matches, presentation times are monotonic, and gyro and accelerometer cover the video at a usable rate. Anything
weaker becomes `video_only` with a written reason, and the importer checks the same rules again. The full contract
is in [android/docs/CAPTURE_PACKAGE_SPEC.md](../android/docs/CAPTURE_PACKAGE_SPEC.md).

## Android app

The app in [`android/`](../android/) (GPL-3.0-or-later; see [android/README.md](../android/README.md)) is a modified
OpenCamera Sensors. It records video with synchronized gyroscope, accelerometer, per-frame metadata and camera
calibration, then packs them into one ZIP under `Android/data/org.opencamera3d.capture/files/capture_packages/`.
Copy that ZIP into ComfyUI's `input/` folder and set `capture_path` to it. No APK is published; build it yourself as
described in [android/README.md](../android/README.md#building-this-fork). The public build has no Remote RPC listener.
RecSync multi-phone sync stays off unless you enable it and accept its warning that it is unauthenticated.

Recording an object: follow [android/docs/CAPTURE_GUIDE_ORBIT.md](../android/docs/CAPTURE_GUIDE_ORBIT.md). In short:

1. Turn on **Settings → IMU settings → Enable sync video IMU recording**. Keep exposure, focus, white balance and
   the 1x lens locked, with a short shutter (1/250 s).
2. Put the object on a matte, non-repeating print in bright, diffuse light.
3. Walk slow rings at a low, a middle and a high elevation, keeping the whole object in frame. Stay under the
   on-screen blur limit (about 10°/s at 1080p).
4. Check that the result says **synchronized**.

## Getting detail, not blobs

The duck study measured what limits fine detail. These matter most:

- **Resolution on the object.** The duck's bill was about 51×34 px in a 1080p frame, and fitting crops shrank it to
  2–24 px. Record at **3840×2160** if your phone can, and add a **closer pass** so small features cover many pixels.
- **Elevation coverage.** Angles you never recorded can't be verified. Record low and high rings as well as the
  middle one.
- **Locked exposure and short shutter.** Exposure drift and motion blur average out edges.
- **Matte subjects where possible.** Glare moves with the camera. The fidelity lane masks highlights, but they
  still cost detail.
- **A physical size reference** (calipers or a ruler in the scene, measured separately) if you need metric scale.
  Otherwise outputs are in unscaled SfM units.

## Other phones and apps

- **Sensor Logger** (iOS/Android) ZIPs and folders are accepted. Timestamped `Camera/*.jpg|png|webp` images work in
  place of a video.
- Any **plain video** works, but only through the dense RGB route. The capture is never relabelled as synchronized.
- Development builds of the app were tested on a Pixel 10 Pro and the Android emulator. The published source was built
  and unit-tested but has not been run on a device. Other devices must report a REALTIME camera timestamp source to
  produce synchronized packages; otherwise the app writes `video_only` and says why.

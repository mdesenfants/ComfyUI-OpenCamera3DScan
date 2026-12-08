# OpenCamera3D Android Public-Export Notes

## Source and upstream attribution

- This export is a sanitized fork of OpenCamera-Sensors / Open Camera.
- Upstream: <https://github.com/prime-slam/OpenCamera-Sensors>
- The root source archive retains `LICENSE.md`, `gpl-3.0.txt`,
  `androidx_LICENSE-2.0.txt`, and `google_material_design_icons_LICENSE-2.0.txt`.
- The Android implementation remains GPL-3.0-or-later. Third-party notices are
  retained for AndroidX and Google Material Design icons.
- Google Research capture-sync Java sources retain their source-level Apache
  notice headers. No claim is made that notices for all third-party files were
  independently relabeled or rewritten.
- Project additions include the OpenCamera3D capture package exporter,
  orbit locks, frame metadata, calibration/mapping classes, unit tests,
  `docs/CAPTURE_PACKAGE_SPEC.md`, and `docs/CAPTURE_GUIDE_ORBIT.md`.

## Relevant source changes included

Tracked files with local modifications include the app Gradle configuration,
README, manifest, application classes, Camera2 controller, preview, sensor
logging, preferences, resources, and Gradle wrapper.

Relevant untracked additions include:

- `app/src/main/assets/orbit_capture_guide.txt`
- `app/src/main/java/net/sourceforge/opencamera/OrbitBlurIndicator.java`
- `app/src/main/java/net/sourceforge/opencamera/cameracontroller/OrbitCamera2Support.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/CaptureCalibration.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/CaptureFailureCodes.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/CaptureIntegrity.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/CaptureJson.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/CapturePackageAssembler.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/CapturePackageExporter.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/CaptureSessionSnapshot.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/EncodedFrameMapping.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/FrameMetadataCsv.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/FrameMetadataStats.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/OrbitCaptureMath.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/OrbitLockReport.java`
- `app/src/main/java/net/sourceforge/opencamera/sensorlogging/SensorStreamCheck.java`
- `app/src/main/res/xml/file_paths.xml`
- `app/src/test/java/net/sourceforge/opencamera/sensorlogging/`

## Privacy and artifact inventory

Excluded:

- nested Git metadata;
- Gradle/IDE build caches and IDE configuration;
- `app/build`, APK/AAB outputs, test scratch ZIP/media/CSV files;
- `.jks`, `.jks.gpg`, `.keystore`, `.p12`, `.pem`, and private-key files;
- `local.properties`;
- capture packages, MP4/ZIP/CSV captures, sensor logs, and private device data;
- absolute local paths and device metadata originating from build output.

## Network and capture privacy behavior

For the public build, the optional unauthenticated Remote RPC listener is
disabled at the application wiring level; it cannot be started by the legacy
switch or a persisted preference. This conservative choice prevents remote
shutdown cleanup from interfering with unrelated local video or sensor capture.

The public export does not expose the optional unauthenticated Remote RPC
listener. The preference is disabled and the application wiring gate never
starts that listener, regardless of legacy preference or persisted state.
There is no Remote RPC opt-in, trusted-network mode or public-build
shutdown-cleanup guarantee for this feature.

- RecSync is a separate optional feature. It defaults off and requires explicit
  acknowledgment before it starts.
  RecSync is implemented with unauthenticated UDP RPC and SNTP sockets bound
  on its network interfaces/ports, including port 8244 for RPC and 8245 for
  SNTP in the retained implementation. It provides synchronization, not
  authenticated or encrypted peer security, and may allow reachable peers to
  interfere with synchronization.
- Turning the RecSync switch off clears its public acknowledgement.
  Persisted acknowledgements are versioned; an old installation has no
  valid acknowledgement for the public build and remains listener-off until
  the user explicitly confirms the warning.
- Before a capture ZIP is exported, the app shows a one-time disclosure
  explaining that the package may contain sensor streams, device and camera
  identifiers, calibration values, frame timestamps and per-frame camera
  metadata. After the first acknowledgement, later exports remain local to
  normal app behavior but continue to use the explicit share step.

Exported capture ZIPs can contain manufacturer/model, camera/calibration,
timestamps, IMU streams, and frame metadata. Review and sharing remain
explicit actions.

## Build and target-SDK validation

- clean export target: compile SDK 34;
- `minSdkVersion`: 19;
- `targetSdkVersion`: 29;
- Java source/target compatibility: Java 8;
- clean Gradle build: `BUILD SUCCESSFUL`;
- requested JDK path was unavailable in the build environment; installed JDK
  17.0.103 was used for the successful build;
- Android SDK: use the SDK referenced by the local Gradle/Android environment;
- command:
  `./gradlew testDebugUnitTest assembleDebug --no-daemon`;
- test suites: 9;
- tests: 78;
- failures: 0;
- errors: 0;
- skipped: 0;
- compiler errors: none.

No APK was signed as a release, no APK was installed, no adb UI automation was
run, and no real-device capture was produced for this export. A Pixel 10 Pro
or other named device is therefore not a validated target in this record.

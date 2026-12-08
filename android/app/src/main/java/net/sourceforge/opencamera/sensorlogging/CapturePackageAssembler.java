/*
 * OpenCamera3D capture additions to OpenCamera Sensors
 * (https://github.com/prime-slam/OpenCamera-Sensors), which is derived from
 * Open Camera by Mark Harman (https://opencamera.org.uk/).
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of
 * the GNU General Public License as published by the Free Software Foundation, either version 3
 * of the License, or (at your option) any later version. See LICENSE.md / gpl-3.0.txt.
 */

package net.sourceforge.opencamera.sensorlogging;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;
import java.util.zip.ZipOutputStream;

/**
 * Pure (JVM-testable) assembly of the capture package ZIP (spec v1). Given an immutable session
 * snapshot, the staged MP4 and its encoded presentation timestamps, it decides between a verified
 * synchronized package and a video-only package that contains no telemetry files.
 */
public final class CapturePackageAssembler {
    public static final String MANIFEST_NAME = "opencamera3d_manifest.json";
    /** Additive manifest revision within schema_version 1 (1 = calibration/controls/frame metadata). */
    public static final int SCHEMA_MINOR_VERSION = 1;
    public static final String UPSTREAM_REPOSITORY = "https://github.com/prime-slam/OpenCamera-Sensors";
    public static final String UPSTREAM_REVISION = "1e28b2bc6bae53f0b51d5f39169045d3ad074822";
    public static final String[] TELEMETRY_SUFFIXES = {
            "_accel.csv", "_gyro.csv", "_timestamps.csv", "_frame_timing.csv", FrameMetadataCsv.FILE_SUFFIX
    };

    /** Encoded MP4 presentation timestamps, or the failure code explaining why they are unavailable. */
    public static final class EncodedTiming {
        public final long[] presentationTimeUs;
        public final String failureCode;
        /** Coded video track size from the MP4 (frames are stored unrotated), or -1 when unknown. */
        public final int width;
        public final int height;
        /** MP4 rotation metadata (clockwise display rotation), or null when unknown. */
        public final Integer rotationDegrees;

        private EncodedTiming(long[] presentationTimeUs, String failureCode, int width, int height,
                Integer rotationDegrees) {
            this.presentationTimeUs = presentationTimeUs;
            this.failureCode = failureCode;
            this.width = width;
            this.height = height;
            this.rotationDegrees = rotationDegrees;
        }

        public static EncodedTiming of(long[] presentationTimeUs) {
            return new EncodedTiming(presentationTimeUs.clone(), null, -1, -1, null);
        }

        public static EncodedTiming failed(String failureCode) {
            return new EncodedTiming(null, failureCode, -1, -1, null);
        }

        public EncodedTiming withVideoFormat(int width, int height, Integer rotationDegrees) {
            return new EncodedTiming(presentationTimeUs, failureCode, width, height, rotationDegrees);
        }
    }

    public static final class PackageResult {
        public final File zipFile;
        public final boolean synchronizedCapture;
        public final List<String> warnings;
        public final List<String> files;
        public final String manifestJson;

        PackageResult(File zipFile, boolean synchronizedCapture, List<String> warnings,
                List<String> files, String manifestJson) {
            this.zipFile = zipFile;
            this.synchronizedCapture = synchronizedCapture;
            this.warnings = Collections.unmodifiableList(new ArrayList<>(warnings));
            this.files = Collections.unmodifiableList(new ArrayList<>(files));
            this.manifestJson = manifestJson;
        }
    }

    /** Result of evaluating a session, before anything is written. */
    static final class Evaluation {
        final Set<String> warnings = new LinkedHashSet<>();
        long[] cameraTimestampNs;
        CaptureIntegrity.Result timing;
        SensorStreamCheck.Stats accel;
        SensorStreamCheck.Stats gyro;
        boolean synchronizedCapture;
    }

    private CapturePackageAssembler() {
    }

    public static PackageResult assemble(CaptureSessionSnapshot session, File stagedVideo,
            EncodedTiming encoded, File outputDirectory, String baseName) throws IOException {
        if (stagedVideo == null || !stagedVideo.isFile() || stagedVideo.length() == 0) {
            throw new IOException("Staged video is missing or empty");
        }
        if (!outputDirectory.isDirectory() && !outputDirectory.mkdirs()) {
            throw new IOException("Could not create " + outputDirectory);
        }
        Evaluation evaluation = evaluate(session, encoded);
        if (evaluation.synchronizedCapture) {
            try {
                return publish(session, stagedVideo, encoded, evaluation, outputDirectory, baseName, true);
            } catch (IOException e) {
                evaluation.synchronizedCapture = false;
                evaluation.warnings.add(CaptureFailureCodes.ZIP_PUBLICATION_FAILED);
            }
        }
        return publish(session, stagedVideo, encoded, evaluation, outputDirectory, baseName, false);
    }

    static Evaluation evaluate(CaptureSessionSnapshot s, EncodedTiming encoded) {
        Evaluation ev = new Evaluation();
        if (!s.requestedSynchronized) ev.warnings.add(CaptureFailureCodes.SYNC_NOT_REQUESTED);
        ev.warnings.addAll(s.startWarnings);
        if (s.requestedSynchronized && !Boolean.TRUE.equals(s.cameraTimestampSourceRealtime)) {
            ev.warnings.add(CaptureFailureCodes.CAMERA_TIMESTAMP_SOURCE_NOT_REALTIME);
        }
        if (encoded == null) {
            ev.warnings.add(CaptureFailureCodes.MP4_UNREADABLE);
        } else if (encoded.failureCode != null) {
            ev.warnings.add(encoded.failureCode);
        }
        if (s.requestedSynchronized && s.telemetryRecorded) {
            if (!s.frameExportComplete) ev.warnings.add(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
            if (s.cameraTimestampFile == null || !s.cameraTimestampFile.isFile()) {
                ev.warnings.add(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
            } else {
                try {
                    ev.cameraTimestampNs = SensorStreamCheck.parseCameraTimestamps(s.cameraTimestampFile);
                } catch (IOException | NumberFormatException e) {
                    ev.warnings.add(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
                }
            }
            if (ev.cameraTimestampNs != null && encoded != null && encoded.presentationTimeUs != null) {
                ev.timing = CaptureIntegrity.align(ev.cameraTimestampNs, encoded.presentationTimeUs);
                ev.warnings.addAll(ev.timing.failureCodes);
                if (ev.timing.verified && !ev.timing.isCompleteMap()) {
                    // The frame map must cover every encoded sample to be authoritative.
                    ev.warnings.add(CaptureFailureCodes.FRAME_COUNT_MISMATCH);
                }
            }
            long windowStart;
            long windowEnd;
            if (ev.timing != null && ev.timing.matchedCount > 0) {
                windowStart = ev.timing.firstMatchedCameraNs();
                windowEnd = ev.timing.lastMatchedCameraNs();
            } else if (ev.cameraTimestampNs != null && ev.cameraTimestampNs.length > 0) {
                windowStart = ev.cameraTimestampNs[0];
                windowEnd = ev.cameraTimestampNs[ev.cameraTimestampNs.length - 1];
            } else {
                // No camera window: only intrinsic stream checks (count/monotonic/rate) are possible.
                windowStart = Long.MIN_VALUE;
                windowEnd = Long.MIN_VALUE;
            }
            ev.accel = checkSensor(s, CaptureSessionSnapshot.ACCELEROMETER, windowStart, windowEnd, ev.warnings);
            ev.gyro = checkSensor(s, CaptureSessionSnapshot.GYROSCOPE, windowStart, windowEnd, ev.warnings);
        } else if (s.requestedSynchronized && ev.warnings.isEmpty()) {
            ev.warnings.add(CaptureFailureCodes.SENSOR_MISSING_OR_UNAVAILABLE);
        }
        ev.synchronizedCapture = s.requestedSynchronized && s.telemetryRecorded
                && ev.warnings.isEmpty()
                && ev.timing != null && ev.timing.verified && ev.timing.isCompleteMap()
                && ev.accel != null && ev.accel.valid && ev.gyro != null && ev.gyro.valid;
        if (!ev.synchronizedCapture && ev.warnings.isEmpty()) {
            ev.warnings.add(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
        }
        return ev;
    }

    private static SensorStreamCheck.Stats checkSensor(CaptureSessionSnapshot s, String key,
            long windowStart, long windowEnd, Set<String> warnings) {
        CaptureSessionSnapshot.SensorDescriptor descriptor = s.sensor(key);
        if (!descriptor.available || !descriptor.enabled || descriptor.writerFailed) {
            warnings.add(CaptureFailureCodes.SENSOR_MISSING_OR_UNAVAILABLE);
        } else if (!descriptor.registered) {
            warnings.add(CaptureFailureCodes.SENSOR_REGISTRATION_FAILED);
        }
        SensorStreamCheck.Stats stats = SensorStreamCheck.check(s.sensorFiles.get(key), windowStart, windowEnd);
        warnings.addAll(stats.failureCodes);
        return stats;
    }

    private static PackageResult publish(CaptureSessionSnapshot s, File stagedVideo,
            EncodedTiming encoded, Evaluation ev, File outputDirectory, String baseName,
            boolean synchronizedCapture) throws IOException {
        // The importer derives telemetry names from the video stem, so the video is renamed to baseName.
        String sourceName = stagedVideo.getName();
        int dot = sourceName.lastIndexOf('.');
        String videoName = baseName + (dot >= 0 ? sourceName.substring(dot) : ".mp4");
        Map<String, Object> entries = new LinkedHashMap<>();
        entries.put(videoName, stagedVideo);
        if (synchronizedCapture) {
            entries.put(baseName + "_frame_timing.csv", ev.timing.frameTimingCsv());
            StringBuilder timestamps = new StringBuilder();
            for (long t : ev.cameraTimestampNs) timestamps.append(t).append('\n');
            entries.put(baseName + "_timestamps.csv", timestamps.toString());
            entries.put(baseName + "_accel.csv", s.sensorFiles.get(CaptureSessionSnapshot.ACCELEROMETER));
            entries.put(baseName + "_gyro.csv", s.sensorFiles.get(CaptureSessionSnapshot.GYROSCOPE));
            if (frameMetadataPackagable(s)) {
                entries.put(baseName + FrameMetadataCsv.FILE_SUFFIX, s.frameMetadataFile);
            }
        }
        List<String> files = new ArrayList<>(entries.keySet());
        files.add(MANIFEST_NAME);
        List<String> warnings = new ArrayList<>(ev.warnings);
        Map<String, Object> manifest = buildManifest(s, encoded, ev, synchronizedCapture, warnings,
                files, baseName);
        String manifestJson = CaptureJson.write(manifest);
        entries.put(MANIFEST_NAME, manifestJson);

        File zipFile = new File(outputDirectory, baseName + ".zip");
        File partial = new File(outputDirectory, baseName + ".zip.partial");
        if (partial.exists() && !partial.delete()) throw new IOException("Cannot clear " + partial);
        String root = baseName + "/";
        try {
            try (ZipOutputStream zip = new ZipOutputStream(new FileOutputStream(partial))) {
                for (Map.Entry<String, Object> entry : entries.entrySet()) {
                    zip.putNextEntry(new ZipEntry(root + entry.getKey()));
                    Object content = entry.getValue();
                    if (content instanceof File) {
                        File file = (File) content;
                        if (!file.isFile()) throw new IOException("Missing package file " + entry.getKey());
                        try (InputStream in = new FileInputStream(file)) {
                            copy(in, zip);
                        }
                    } else {
                        zip.write(((String) content).getBytes(StandardCharsets.UTF_8));
                    }
                    zip.closeEntry();
                }
            }
            verifyZip(partial, root, entries.keySet(), synchronizedCapture);
            if (zipFile.exists() && !zipFile.delete()) throw new IOException("Cannot replace " + zipFile);
            if (!partial.renameTo(zipFile)) throw new IOException("Cannot publish " + zipFile);
        } catch (IOException | RuntimeException e) {
            //noinspection ResultOfMethodCallIgnored
            partial.delete();
            throw e instanceof IOException ? (IOException) e : new IOException(e);
        }
        return new PackageResult(zipFile, synchronizedCapture, warnings, files, manifestJson);
    }

    private static void verifyZip(File zipFile, String root, Set<String> expectedNames,
            boolean synchronizedCapture) throws IOException {
        Set<String> found = new LinkedHashSet<>();
        try (ZipFile zip = new ZipFile(zipFile)) {
            Enumeration<? extends ZipEntry> it = zip.entries();
            while (it.hasMoreElements()) {
                ZipEntry entry = it.nextElement();
                String name = entry.getName();
                if (!name.startsWith(root)) throw new IOException("Unexpected entry " + name);
                found.add(name.substring(root.length()));
            }
        }
        if (!found.equals(new LinkedHashSet<>(expectedNames))) {
            throw new IOException("ZIP entries " + found + " differ from " + expectedNames);
        }
        if (!synchronizedCapture) {
            for (String name : found) {
                for (String suffix : TELEMETRY_SUFFIXES) {
                    if (name.endsWith(suffix)) throw new IOException("Video-only ZIP contains " + name);
                }
            }
        }
    }

    static Map<String, Object> buildManifest(CaptureSessionSnapshot s, EncodedTiming encoded,
            Evaluation ev, boolean synchronizedCapture, List<String> warnings, List<String> files,
            String baseName) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("schema_version", 1);
        m.put("schema_minor_version", SCHEMA_MINOR_VERSION);
        m.put("app", s.appName);
        m.put("app_version", s.appVersion);
        m.put("android_version", s.androidVersion);
        m.put("api_level", s.apiLevel);
        m.put("device_manufacturer", s.deviceManufacturer);
        m.put("device_model", s.deviceModel);
        Map<String, Object> upstream = new LinkedHashMap<>();
        upstream.put("project", "OpenCamera Sensors (derived from Open Camera by Mark Harman)");
        upstream.put("repository", UPSTREAM_REPOSITORY);
        upstream.put("revision", UPSTREAM_REVISION);
        upstream.put("license", "GPL-3.0-or-later");
        m.put("upstream", upstream);
        m.put("created_unix_ms", s.createdUnixMs);
        m.put("capture_status", synchronizedCapture ? "synchronized" : "video_only");
        m.put("requested_synchronized", s.requestedSynchronized);
        m.put("camera_timestamp_source", s.cameraTimestampSourceRealtime == null ? "UNAVAILABLE"
                : s.cameraTimestampSourceRealtime ? "SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME"
                : "SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN");
        m.put("timing_basis", synchronizedCapture
                ? "camera2_image_timestamp_realtime_matched_to_mp4_pts"
                : "mp4_presentation_order_only");
        m.put("warnings", warnings);
        m.put("contains_telemetry", synchronizedCapture);
        m.put("files", files);

        long[] pts = encoded == null ? null : encoded.presentationTimeUs;
        Map<String, Object> camera = new LinkedHashMap<>();
        camera.put("camera_id", s.cameraId);
        camera.put("api", s.camera2Api ? "camera2" : "camera1");
        Map<String, Object> resolution = new LinkedHashMap<>();
        resolution.put("width", s.videoWidth);
        resolution.put("height", s.videoHeight);
        camera.put("resolution", resolution);
        camera.put("nominal_fps", s.nominalFps);
        camera.put("requested_fps", s.requestedFps);
        camera.put("capture_rate_fps", s.captureRateFps);
        camera.put("encoded_frame_count", pts == null ? 0 : pts.length);
        camera.put("encoded_average_fps", pts == null || pts.length < 2 || pts[pts.length - 1] <= pts[0]
                ? null : (pts.length - 1) * 1e6 / (double) (pts[pts.length - 1] - pts[0]));
        Map<String, Object> stabilization = new LinkedHashMap<>();
        stabilization.put("disabled_for_capture", s.stabilizationDisabledForCapture);
        stabilization.put("video_stabilization_requested", s.videoStabilizationRequested);
        stabilization.put("video_stabilization_controllable", s.videoStabilizationControllable);
        stabilization.put("video_stabilization_mode", s.videoStabilizationMode);
        stabilization.put("optical_stabilization_controllable", s.opticalStabilizationControllable);
        stabilization.put("optical_stabilization_mode", s.opticalStabilizationMode);
        camera.put("stabilization", stabilization);
        m.put("camera", camera);

        Map<String, Object> profile = new LinkedHashMap<>();
        profile.put("id", SensorStreamCheck.PROFILE_ID);
        profile.put("min_rate_hz", SensorStreamCheck.MIN_RATE_HZ);
        profile.put("max_gap_ns", SensorStreamCheck.MAX_GAP_NS);
        m.put("sensor_profile", profile);
        Map<String, Object> sensors = new LinkedHashMap<>();
        sensors.put(CaptureSessionSnapshot.ACCELEROMETER, sensorJson(s, CaptureSessionSnapshot.ACCELEROMETER,
                ev.accel, synchronizedCapture ? baseName + "_accel.csv" : null));
        sensors.put(CaptureSessionSnapshot.GYROSCOPE, sensorJson(s, CaptureSessionSnapshot.GYROSCOPE,
                ev.gyro, synchronizedCapture ? baseName + "_gyro.csv" : null));
        m.put("sensors", sensors);

        Map<String, Object> timing = new LinkedHashMap<>();
        CaptureIntegrity.Result t = ev.timing;
        timing.put("verified", synchronizedCapture && t != null && t.verified);
        timing.put("failure_codes", t == null ? Collections.emptyList() : t.failureCodes);
        timing.put("camera_frame_count", ev.cameraTimestampNs == null ? 0 : ev.cameraTimestampNs.length);
        timing.put("encoded_frame_count", pts == null ? 0 : pts.length);
        if (t != null) {
            timing.put("matched_count", t.matchedCount);
            timing.put("dropped_camera_count", t.droppedCameraCount);
            timing.put("extra_encoded_count", t.extraEncodedCount);
            timing.put("pre_roll_camera_count", t.preRollCount);
            timing.put("post_roll_camera_count", t.postRollCount);
            timing.put("match_ratio", t.matchRatio);
            timing.put("camera_match_ratio", t.cameraMatchRatio);
            timing.put("camera_accounted_ratio", t.cameraAccountedRatio);
            timing.put("estimated_offset_ns", t.hasOffset ? t.estimatedOffsetNs : null);
            timing.put("median_residual_ns", t.medianResidualNs);
            timing.put("p95_residual_ns", t.p95ResidualNs);
            timing.put("max_residual_ns", t.maxResidualNs);
            timing.put("max_relative_error_ns", t.maxRelativeErrorNs);
            timing.put("half_frame_tolerance_ns", t.halfFrameToleranceNs);
            timing.put("encoded_frame_duration_ns", t.encodedFrameDurationNs);
        }
        timing.put("min_match_ratio", CaptureIntegrity.MIN_ENCODED_MATCH_RATIO);
        m.put("timing", timing);

        Map<String, Object> frameExport = new LinkedHashMap<>();
        frameExport.put("complete", s.frameExportComplete);
        frameExport.put("detail", s.frameExportDetail);
        m.put("frame_export", frameExport);

        m.put("calibration", s.calibration.toMap());
        Map<String, Object> controls = s.orbitLock.toMap();
        controls.put("observed", s.frameStats.toMap());
        m.put("capture_controls", controls);
        int encodedWidth = encoded != null && encoded.width > 0 ? encoded.width : s.videoWidth;
        int encodedHeight = encoded != null && encoded.height > 0 ? encoded.height : s.videoHeight;
        Integer rotation = encoded != null && encoded.rotationDegrees != null
                ? encoded.rotationDegrees : s.orientationHintDegrees;
        Map<String, Object> mapping = EncodedFrameMapping.build(s.calibration, s.frameStats,
                encodedWidth, encodedHeight, rotation);
        mapping.put("encoded_size_source", encoded != null && encoded.width > 0 ? "mp4_track_format" : "video_profile");
        mapping.put("mp4_rotation_source", encoded != null && encoded.rotationDegrees != null ? "mp4_track_format"
                : s.orientationHintDegrees != null ? "media_recorder_orientation_hint" : null);
        m.put("encoded_frame_mapping", mapping);
        m.put("frame_metadata", frameMetadataJson(s, ev, synchronizedCapture, baseName));

        m.put("physical_sync_note", "Verifies camera/encoder/index integrity against Android clocks; "
                + "physical synchronization requires an external visual timing reference.");
        return m;
    }

    private static boolean frameMetadataPackagable(CaptureSessionSnapshot s) {
        return s.frameMetadataComplete && s.frameMetadataFile != null && s.frameMetadataFile.isFile();
    }

    /** Matched camera timestamps (one per encoded frame that has a camera frame). */
    static long[] matchedCameraTimestamps(CaptureIntegrity.Result t) {
        if (t == null) return new long[0];
        long[] camera = t.cameraTimestampsNs();
        List<Long> matched = new ArrayList<>();
        for (int i = 0; i < t.encodedFrameCount; ++i) {
            int index = t.cameraIndexForEncoded(i);
            if (index >= 0 && index < camera.length) matched.add(camera[index]);
        }
        long[] out = new long[matched.size()];
        for (int i = 0; i < out.length; ++i) out[i] = matched.get(i);
        return out;
    }

    private static Map<String, Object> frameMetadataJson(CaptureSessionSnapshot s, Evaluation ev,
            boolean synchronizedCapture, String baseName) {
        Map<String, Object> json = new LinkedHashMap<>();
        List<String> notes = new ArrayList<>();
        boolean packaged = synchronizedCapture && frameMetadataPackagable(s);
        json.put("file", packaged ? baseName + FrameMetadataCsv.FILE_SUFFIX : null);
        json.put("join_key", "camera_timestamp_ns = frame_timing.camera_timestamp_ns (CaptureResult.SENSOR_TIMESTAMP)");
        json.put("missing_value", FrameMetadataCsv.NA);
        json.put("columns", new ArrayList<>(FrameMetadataCsv.COLUMNS));
        json.put("writer_complete", s.frameMetadataComplete);
        json.put("writer_detail", s.frameMetadataDetail);
        Integer rows = null;
        Integer covered = null;
        Integer expected = null;
        Double ratio = null;
        Boolean headerValid = null;
        if (!synchronizedCapture) {
            notes.add("not_packaged_video_only");
        } else if (!packaged) {
            notes.add("not_packaged_writer_incomplete");
        } else {
            try {
                FrameMetadataCsv.Coverage c = FrameMetadataCsv.coverage(s.frameMetadataFile,
                        matchedCameraTimestamps(ev.timing));
                rows = c.rowCount;
                covered = c.coveredFrames;
                expected = c.expectedFrames;
                ratio = c.ratio();
                headerValid = c.headerValid;
                if (!c.headerValid) notes.add("header_mismatch");
                if (c.coveredFrames < c.expectedFrames) notes.add("some_encoded_frames_without_metadata");
            } catch (IOException | RuntimeException e) {
                notes.add("coverage_unreadable");
            }
        }
        json.put("header_valid", headerValid);
        json.put("row_count", rows);
        json.put("matched_frames_covered", covered);
        json.put("matched_frame_count", expected);
        json.put("matched_frame_coverage_ratio", ratio);
        json.put("notes", notes);
        return json;
    }

    private static Map<String, Object> sensorJson(CaptureSessionSnapshot s, String key,
            SensorStreamCheck.Stats stats, String file) {
        CaptureSessionSnapshot.SensorDescriptor d = s.sensor(key);
        Map<String, Object> json = new LinkedHashMap<>();
        json.put("file", file);
        json.put("valid", stats != null && stats.valid);
        json.put("failure_codes", stats == null ? Collections.emptyList() : stats.failureCodes);
        json.put("sample_count", stats == null ? 0 : stats.sampleCount);
        json.put("first_timestamp_ns", stats == null ? -1 : stats.firstTimestampNs);
        json.put("last_timestamp_ns", stats == null ? -1 : stats.lastTimestampNs);
        json.put("measured_rate_hz", stats == null ? 0.0 : stats.measuredRateHz);
        json.put("max_gap_ns", stats == null ? -1 : stats.maxGapNs);
        json.put("name", d.name);
        json.put("vendor", d.vendor);
        json.put("max_sampling_rate_hz", d.maxSamplingRateHz);
        json.put("requested_sampling_period_us", d.requestedSamplingPeriodUs);
        json.put("requested_rate", d.requestedSamplingPeriodUs == 0 ? "fastest"
                : d.requestedSamplingPeriodUs > 0 ? (1e6 / d.requestedSamplingPeriodUs) + " Hz" : "none");
        json.put("available", d.available);
        json.put("enabled", d.enabled);
        json.put("registered", d.registered);
        return json;
    }

    private static void copy(InputStream in, OutputStream out) throws IOException {
        byte[] buffer = new byte[65536];
        int read;
        while ((read = in.read(buffer)) >= 0) out.write(buffer, 0, read);
    }

    /** Copies a file, used by the Android exporter to stage the finished video. */
    public static void copyFile(InputStream in, File output) throws IOException {
        try (OutputStream out = new FileOutputStream(output)) {
            copy(in, out);
        }
    }
}

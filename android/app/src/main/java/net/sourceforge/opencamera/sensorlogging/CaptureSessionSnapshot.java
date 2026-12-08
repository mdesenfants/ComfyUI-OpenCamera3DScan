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
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Immutable description of one finished recording session. It is frozen on the UI thread when
 * recording finishes so a later recording cannot mutate what the background exporter packages.
 */
public final class CaptureSessionSnapshot {
    public static final String ACCELEROMETER = "accelerometer";
    public static final String GYROSCOPE = "gyroscope";

    /** Immutable per-sensor descriptor. */
    public static final class SensorDescriptor {
        public final boolean available;
        public final boolean enabled;
        public final boolean registered;
        public final boolean writerFailed;
        public final String name;
        public final String vendor;
        public final double maxSamplingRateHz;
        public final int requestedSamplingPeriodUs;

        public SensorDescriptor(boolean available, boolean enabled, boolean registered,
                boolean writerFailed, String name, String vendor, double maxSamplingRateHz,
                int requestedSamplingPeriodUs) {
            this.available = available;
            this.enabled = enabled;
            this.registered = registered;
            this.writerFailed = writerFailed;
            this.name = name;
            this.vendor = vendor;
            this.maxSamplingRateHz = maxSamplingRateHz;
            this.requestedSamplingPeriodUs = requestedSamplingPeriodUs;
        }

        public static SensorDescriptor unavailable() {
            return new SensorDescriptor(false, false, false, false, null, null, 0.0, -1);
        }
    }

    public final String appName;
    public final String appVersion;
    public final String androidVersion;
    public final int apiLevel;
    public final String deviceManufacturer;
    public final String deviceModel;
    public final long createdUnixMs;

    public final boolean requestedSynchronized;
    public final boolean camera2Api;
    /** True/False when known; null when the camera timestamp source could not be queried. */
    public final Boolean cameraTimestampSourceRealtime;
    /** True when the session actually recorded camera timestamps and IMU for synchronization. */
    public final boolean telemetryRecorded;
    public final List<String> startWarnings;

    public final int cameraId;
    public final int videoWidth;
    public final int videoHeight;
    public final int nominalFps;
    public final String requestedFps;
    public final double captureRateFps;

    public final boolean videoStabilizationRequested;
    public final boolean stabilizationDisabledForCapture;
    public final boolean videoStabilizationControllable;
    public final String videoStabilizationMode;
    public final boolean opticalStabilizationControllable;
    public final String opticalStabilizationMode;

    public final Map<String, SensorDescriptor> sensors;
    public final Map<String, File> sensorFiles;

    public final File cameraTimestampFile;
    public final boolean frameExportComplete;
    public final String frameExportDetail;

    /** Static Camera2 calibration of the recording camera (never null). */
    public final CaptureCalibration calibration;
    /** Orbit capture lock request and outcome (never null). */
    public final OrbitLockReport orbitLock;
    /** Statistics of the per-frame capture results (never null). */
    public final FrameMetadataStats.Summary frameStats;
    /** MediaRecorder orientation hint (clockwise degrees), or null when unknown. */
    public final Integer orientationHintDegrees;
    public final File frameMetadataFile;
    public final boolean frameMetadataComplete;
    public final String frameMetadataDetail;

    private CaptureSessionSnapshot(Builder b) {
        appName = b.appName;
        appVersion = b.appVersion;
        androidVersion = b.androidVersion;
        apiLevel = b.apiLevel;
        deviceManufacturer = b.deviceManufacturer;
        deviceModel = b.deviceModel;
        createdUnixMs = b.createdUnixMs;
        requestedSynchronized = b.requestedSynchronized;
        camera2Api = b.camera2Api;
        cameraTimestampSourceRealtime = b.cameraTimestampSourceRealtime;
        telemetryRecorded = b.telemetryRecorded;
        startWarnings = Collections.unmodifiableList(new ArrayList<>(b.startWarnings));
        cameraId = b.cameraId;
        videoWidth = b.videoWidth;
        videoHeight = b.videoHeight;
        nominalFps = b.nominalFps;
        requestedFps = b.requestedFps;
        captureRateFps = b.captureRateFps;
        videoStabilizationRequested = b.videoStabilizationRequested;
        stabilizationDisabledForCapture = b.stabilizationDisabledForCapture;
        videoStabilizationControllable = b.videoStabilizationControllable;
        videoStabilizationMode = b.videoStabilizationMode;
        opticalStabilizationControllable = b.opticalStabilizationControllable;
        opticalStabilizationMode = b.opticalStabilizationMode;
        sensors = Collections.unmodifiableMap(new LinkedHashMap<>(b.sensors));
        sensorFiles = Collections.unmodifiableMap(new LinkedHashMap<>(b.sensorFiles));
        cameraTimestampFile = b.cameraTimestampFile;
        frameExportComplete = b.frameExportComplete;
        frameExportDetail = b.frameExportDetail;
        calibration = b.calibration == null
                ? CaptureCalibration.unavailable("not_recorded") : b.calibration;
        orbitLock = b.orbitLock == null ? OrbitLockReport.notRequested() : b.orbitLock;
        frameStats = b.frameStats == null ? FrameMetadataStats.Summary.empty() : b.frameStats;
        orientationHintDegrees = b.orientationHintDegrees;
        frameMetadataFile = b.frameMetadataFile;
        frameMetadataComplete = b.frameMetadataComplete;
        frameMetadataDetail = b.frameMetadataDetail;
    }

    public SensorDescriptor sensor(String key) {
        SensorDescriptor descriptor = sensors.get(key);
        return descriptor == null ? SensorDescriptor.unavailable() : descriptor;
    }

    /** Returns a copy with the frame timestamp export result filled in after the writer closed. */
    public CaptureSessionSnapshot withFrameExport(File timestampFile, boolean complete, String detail) {
        Builder b = toBuilder();
        b.cameraTimestampFile = timestampFile;
        b.frameExportComplete = complete;
        b.frameExportDetail = detail;
        return b.build();
    }

    /**
     * Returns a copy with the per-frame metadata CSV result filled in after the writer closed.
     * {@code stats} replaces the frame statistics when not null.
     */
    public CaptureSessionSnapshot withFrameMetadata(File metadataFile, boolean complete, String detail,
            FrameMetadataStats.Summary stats) {
        Builder b = toBuilder();
        b.frameMetadataFile = metadataFile;
        b.frameMetadataComplete = complete;
        b.frameMetadataDetail = detail;
        if (stats != null) b.frameStats = stats;
        return b.build();
    }

    public Builder toBuilder() {
        Builder b = new Builder();
        b.appName = appName;
        b.appVersion = appVersion;
        b.androidVersion = androidVersion;
        b.apiLevel = apiLevel;
        b.deviceManufacturer = deviceManufacturer;
        b.deviceModel = deviceModel;
        b.createdUnixMs = createdUnixMs;
        b.requestedSynchronized = requestedSynchronized;
        b.camera2Api = camera2Api;
        b.cameraTimestampSourceRealtime = cameraTimestampSourceRealtime;
        b.telemetryRecorded = telemetryRecorded;
        b.startWarnings.addAll(startWarnings);
        b.cameraId = cameraId;
        b.videoWidth = videoWidth;
        b.videoHeight = videoHeight;
        b.nominalFps = nominalFps;
        b.requestedFps = requestedFps;
        b.captureRateFps = captureRateFps;
        b.videoStabilizationRequested = videoStabilizationRequested;
        b.stabilizationDisabledForCapture = stabilizationDisabledForCapture;
        b.videoStabilizationControllable = videoStabilizationControllable;
        b.videoStabilizationMode = videoStabilizationMode;
        b.opticalStabilizationControllable = opticalStabilizationControllable;
        b.opticalStabilizationMode = opticalStabilizationMode;
        b.sensors.putAll(sensors);
        b.sensorFiles.putAll(sensorFiles);
        b.cameraTimestampFile = cameraTimestampFile;
        b.frameExportComplete = frameExportComplete;
        b.frameExportDetail = frameExportDetail;
        b.calibration = calibration;
        b.orbitLock = orbitLock;
        b.frameStats = frameStats;
        b.orientationHintDegrees = orientationHintDegrees;
        b.frameMetadataFile = frameMetadataFile;
        b.frameMetadataComplete = frameMetadataComplete;
        b.frameMetadataDetail = frameMetadataDetail;
        return b;
    }

    /** Mutable builder, confined to the thread that records the session. */
    public static final class Builder {
        public String appName = "OpenCamera3D Capture";
        public String appVersion = "unknown";
        public String androidVersion = "unknown";
        public int apiLevel = -1;
        public String deviceManufacturer = "unknown";
        public String deviceModel = "unknown";
        public long createdUnixMs = System.currentTimeMillis();
        public boolean requestedSynchronized;
        public boolean camera2Api;
        public Boolean cameraTimestampSourceRealtime;
        public boolean telemetryRecorded;
        public final List<String> startWarnings = new ArrayList<>();
        public int cameraId = -1;
        public int videoWidth = -1;
        public int videoHeight = -1;
        public int nominalFps = -1;
        public String requestedFps = "default";
        public double captureRateFps = -1;
        public boolean videoStabilizationRequested;
        public boolean stabilizationDisabledForCapture;
        public boolean videoStabilizationControllable;
        public String videoStabilizationMode = "unknown";
        public boolean opticalStabilizationControllable;
        public String opticalStabilizationMode = "unknown";
        public final Map<String, SensorDescriptor> sensors = new LinkedHashMap<>();
        public final Map<String, File> sensorFiles = new LinkedHashMap<>();
        public File cameraTimestampFile;
        public boolean frameExportComplete;
        public String frameExportDetail = "not_recorded";
        public CaptureCalibration calibration;
        public OrbitLockReport orbitLock;
        public FrameMetadataStats.Summary frameStats;
        public Integer orientationHintDegrees;
        public File frameMetadataFile;
        public boolean frameMetadataComplete;
        public String frameMetadataDetail = "not_recorded";

        public Builder addStartWarning(String code) {
            if (!startWarnings.contains(code)) startWarnings.add(code);
            return this;
        }

        public CaptureSessionSnapshot build() {
            return new CaptureSessionSnapshot(this);
        }
    }
}

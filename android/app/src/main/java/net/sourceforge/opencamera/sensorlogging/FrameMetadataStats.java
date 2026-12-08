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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Thread-safe running summary of the per-frame capture results of one recording session. The
 * camera thread calls {@link #add}; the UI thread takes an immutable {@link Summary}.
 */
public final class FrameMetadataStats {
    /** One frame's values; null means the capture result did not report the key. */
    public static final class Frame {
        public long timestampNs;
        public Long frameNumber;
        public Long exposureTimeNs;
        public Integer sensitivity;
        public Integer postRawBoost;
        public Long frameDurationNs;
        public Long rollingShutterSkewNs;
        public Float focusDistanceDiopters;
        public Integer lensState;
        public Float focalLengthMm;
        public Float aperture;
        public Integer oisMode;
        public Integer videoStabilizationMode;
        public Integer distortionCorrectionMode;
        public Float zoomRatio;
        public int[] cropRegion;
        public String activePhysicalId;
        public Integer aeMode;
        public Integer aeState;
        public Boolean aeLock;
        public Integer afMode;
        public Integer afState;
        public Integer awbMode;
        public Integer awbState;
        public Boolean awbLock;
        public float[] intrinsics;

        /** The CSV row for this frame, in {@link FrameMetadataCsv#COLUMNS} order. */
        public String toCsvRow() {
            int[] crop = cropRegion;
            float[] k = intrinsics != null && intrinsics.length >= 5 ? intrinsics : null;
            return FrameMetadataCsv.row(timestampNs, frameNumber, exposureTimeNs, sensitivity,
                    postRawBoost, frameDurationNs, rollingShutterSkewNs, focusDistanceDiopters,
                    lensState, focalLengthMm, aperture, oisMode, videoStabilizationMode,
                    distortionCorrectionMode, zoomRatio,
                    crop == null ? null : crop[0], crop == null ? null : crop[1],
                    crop == null ? null : crop[2], crop == null ? null : crop[3],
                    activePhysicalId, aeMode, aeState, aeLock, afMode, afState, awbMode, awbState,
                    awbLock,
                    k == null ? null : k[0], k == null ? null : k[1], k == null ? null : k[2],
                    k == null ? null : k[3], k == null ? null : k[4]);
        }
    }

    private long frameCount;
    private long firstTimestampNs = -1;
    private long lastTimestampNs = -1;
    private final Range exposure = new Range();
    private final Range sensitivity = new Range();
    private final Range boost = new Range();
    private final Range frameDuration = new Range();
    private final Range skew = new Range();
    private final Range focus = new Range();
    private final Range focalLength = new Range();
    private final Map<String, Long> physicalIdCounts = new LinkedHashMap<>();
    private int[] firstCrop;
    private boolean cropVaried;
    private Float firstZoom;
    private boolean zoomVaried;
    private float[] firstIntrinsics;
    private boolean intrinsicsVaried;
    private long lensMovingFrames;
    private final Set<Integer> dcModes = new LinkedHashSet<>();
    private final Set<Integer> oisModes = new LinkedHashSet<>();
    private final Set<Integer> eisModes = new LinkedHashSet<>();
    private final Set<Integer> aeModes = new LinkedHashSet<>();
    private final Set<Integer> aeStates = new LinkedHashSet<>();
    private final Set<Integer> afModes = new LinkedHashSet<>();
    private final Set<Integer> awbStates = new LinkedHashSet<>();
    private final Set<Boolean> awbLocks = new LinkedHashSet<>();

    public synchronized void reset() {
        frameCount = 0;
        firstTimestampNs = -1;
        lastTimestampNs = -1;
        exposure.clear();
        sensitivity.clear();
        boost.clear();
        frameDuration.clear();
        skew.clear();
        focus.clear();
        focalLength.clear();
        physicalIdCounts.clear();
        firstCrop = null;
        cropVaried = false;
        firstZoom = null;
        zoomVaried = false;
        firstIntrinsics = null;
        intrinsicsVaried = false;
        lensMovingFrames = 0;
        dcModes.clear();
        oisModes.clear();
        eisModes.clear();
        aeModes.clear();
        aeStates.clear();
        afModes.clear();
        awbStates.clear();
        awbLocks.clear();
    }

    public synchronized void add(Frame f) {
        frameCount++;
        if (firstTimestampNs < 0) firstTimestampNs = f.timestampNs;
        lastTimestampNs = f.timestampNs;
        exposure.add(f.exposureTimeNs);
        sensitivity.add(f.sensitivity);
        boost.add(f.postRawBoost);
        frameDuration.add(f.frameDurationNs);
        skew.add(f.rollingShutterSkewNs);
        focus.add(f.focusDistanceDiopters);
        focalLength.add(f.focalLengthMm);
        String id = f.activePhysicalId == null ? FrameMetadataCsv.NA : f.activePhysicalId;
        Long count = physicalIdCounts.get(id);
        physicalIdCounts.put(id, count == null ? 1L : count + 1L);
        if (f.cropRegion != null) {
            if (firstCrop == null) firstCrop = f.cropRegion.clone();
            else if (!Arrays.equals(firstCrop, f.cropRegion)) cropVaried = true;
        }
        if (f.zoomRatio != null) {
            if (firstZoom == null) firstZoom = f.zoomRatio;
            else if (Math.abs(firstZoom - f.zoomRatio) > 1e-4f) zoomVaried = true;
        }
        if (f.intrinsics != null && f.intrinsics.length >= 5) {
            if (firstIntrinsics == null) firstIntrinsics = f.intrinsics.clone();
            else if (maxAbsDiff(firstIntrinsics, f.intrinsics) > 0.5f) intrinsicsVaried = true;
        }
        if (f.lensState != null && f.lensState != 0) lensMovingFrames++;
        addIfPresent(dcModes, f.distortionCorrectionMode);
        addIfPresent(oisModes, f.oisMode);
        addIfPresent(eisModes, f.videoStabilizationMode);
        addIfPresent(aeModes, f.aeMode);
        addIfPresent(aeStates, f.aeState);
        addIfPresent(afModes, f.afMode);
        addIfPresent(awbStates, f.awbState);
        if (f.awbLock != null) awbLocks.add(f.awbLock);
    }

    public synchronized Summary summary() {
        return new Summary(this);
    }

    /** Immutable view of the statistics at one instant. */
    public static final class Summary {
        public final long frameCount;
        public final long firstTimestampNs;
        public final long lastTimestampNs;
        public final Double exposureMinNs, exposureMaxNs;
        public final Double sensitivityMin, sensitivityMax;
        public final Double boostMin, boostMax;
        public final Double frameDurationMinNs, frameDurationMaxNs;
        public final Double skewMinNs, skewMaxNs;
        public final Double focusMin, focusMax;
        public final Double focalLengthMinMm, focalLengthMaxMm;
        public final Map<String, Long> physicalIdCounts;
        public final int[] firstCrop;
        public final boolean cropVaried;
        public final Float firstZoom;
        public final boolean zoomVaried;
        public final float[] firstIntrinsics;
        public final boolean intrinsicsVaried;
        public final long lensMovingFrames;
        public final List<Integer> dcModes, oisModes, eisModes, aeModes, aeStates, afModes, awbStates;
        public final List<Boolean> awbLocks;

        private Summary(FrameMetadataStats s) {
            frameCount = s.frameCount;
            firstTimestampNs = s.firstTimestampNs;
            lastTimestampNs = s.lastTimestampNs;
            exposureMinNs = s.exposure.min();
            exposureMaxNs = s.exposure.max();
            sensitivityMin = s.sensitivity.min();
            sensitivityMax = s.sensitivity.max();
            boostMin = s.boost.min();
            boostMax = s.boost.max();
            frameDurationMinNs = s.frameDuration.min();
            frameDurationMaxNs = s.frameDuration.max();
            skewMinNs = s.skew.min();
            skewMaxNs = s.skew.max();
            focusMin = s.focus.min();
            focusMax = s.focus.max();
            focalLengthMinMm = s.focalLength.min();
            focalLengthMaxMm = s.focalLength.max();
            physicalIdCounts = Collections.unmodifiableMap(new LinkedHashMap<>(s.physicalIdCounts));
            firstCrop = s.firstCrop == null ? null : s.firstCrop.clone();
            cropVaried = s.cropVaried;
            firstZoom = s.firstZoom;
            zoomVaried = s.zoomVaried;
            firstIntrinsics = s.firstIntrinsics == null ? null : s.firstIntrinsics.clone();
            intrinsicsVaried = s.intrinsicsVaried;
            lensMovingFrames = s.lensMovingFrames;
            dcModes = copy(s.dcModes);
            oisModes = copy(s.oisModes);
            eisModes = copy(s.eisModes);
            aeModes = copy(s.aeModes);
            aeStates = copy(s.aeStates);
            afModes = copy(s.afModes);
            awbStates = copy(s.awbStates);
            awbLocks = Collections.unmodifiableList(new ArrayList<>(s.awbLocks));
        }

        public static Summary empty() {
            return new FrameMetadataStats().summary();
        }

        /** The only active physical camera ID seen, or null when none or several were seen. */
        public String singlePhysicalId() {
            if (physicalIdCounts.size() != 1) return null;
            String id = physicalIdCounts.keySet().iterator().next();
            return FrameMetadataCsv.NA.equals(id) ? null : id;
        }

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("frame_count", frameCount);
            m.put("first_camera_timestamp_ns", frameCount > 0 ? firstTimestampNs : null);
            m.put("last_camera_timestamp_ns", frameCount > 0 ? lastTimestampNs : null);
            m.put("exposure_time_ns", range(exposureMinNs, exposureMaxNs));
            m.put("sensitivity_iso", range(sensitivityMin, sensitivityMax));
            m.put("post_raw_sensitivity_boost", range(boostMin, boostMax));
            m.put("frame_duration_ns", range(frameDurationMinNs, frameDurationMaxNs));
            m.put("rolling_shutter_skew_ns", range(skewMinNs, skewMaxNs));
            m.put("focus_distance_diopters", range(focusMin, focusMax));
            m.put("focal_length_mm", range(focalLengthMinMm, focalLengthMaxMm));
            m.put("active_physical_id_frame_counts", new LinkedHashMap<>(physicalIdCounts));
            m.put("crop_region_first", firstCrop == null ? null : OrbitLockReport.rect(firstCrop));
            m.put("crop_region_varied", cropVaried);
            m.put("zoom_ratio_first", CaptureCalibration.toDouble(firstZoom));
            m.put("zoom_ratio_varied", zoomVaried);
            m.put("intrinsics_first", CaptureCalibration.floats(firstIntrinsics));
            m.put("intrinsics_varied", intrinsicsVaried);
            m.put("lens_moving_frames", lensMovingFrames);
            m.put("distortion_correction_modes_seen", new ArrayList<>(dcModes));
            m.put("ois_modes_seen", new ArrayList<>(oisModes));
            m.put("video_stabilization_modes_seen", new ArrayList<>(eisModes));
            m.put("ae_modes_seen", new ArrayList<>(aeModes));
            m.put("ae_states_seen", new ArrayList<>(aeStates));
            m.put("af_modes_seen", new ArrayList<>(afModes));
            m.put("awb_states_seen", new ArrayList<>(awbStates));
            m.put("awb_lock_seen", new ArrayList<>(awbLocks));
            return m;
        }

        private static Map<String, Object> range(Double min, Double max) {
            if (min == null) return null;
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("min", min);
            m.put("max", max);
            return m;
        }

        private static <T> List<T> copy(Set<T> set) {
            return Collections.unmodifiableList(new ArrayList<>(set));
        }
    }

    private static final class Range {
        private double min = Double.NaN;
        private double max = Double.NaN;

        void add(Number value) {
            if (value == null) return;
            double v = value instanceof Float ? Double.parseDouble(value.toString()) : value.doubleValue();
            if (Double.isNaN(v)) return;
            if (Double.isNaN(min) || v < min) min = v;
            if (Double.isNaN(max) || v > max) max = v;
        }

        void clear() {
            min = Double.NaN;
            max = Double.NaN;
        }

        Double min() {
            return Double.isNaN(min) ? null : min;
        }

        Double max() {
            return Double.isNaN(max) ? null : max;
        }
    }

    private static void addIfPresent(Set<Integer> set, Integer value) {
        if (value != null) set.add(value);
    }

    private static float maxAbsDiff(float[] a, float[] b) {
        float max = 0f;
        for (int i = 0; i < Math.min(a.length, b.length); i++) max = Math.max(max, Math.abs(a[i] - b[i]));
        return max;
    }
}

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

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Pure (JVM-testable) validation of one headerless {@code x,y,z,timestamp_ns} sensor CSV against
 * the versioned IMU profile. Samples are never synthesized: the file is either accepted as-is or
 * rejected with failure codes.
 */
public final class SensorStreamCheck {
    public static final String PROFILE_ID = "opencamera3d-imu-v1";
    /** Measured rate must reach this (requested rate targets >= 100 Hz; fastest by default). */
    public static final double MIN_RATE_HZ = 80.0;
    /** Largest tolerated gap between consecutive samples around the matched camera window. */
    public static final long MAX_GAP_NS = 40_000_000L;

    public static final class Stats {
        public final boolean valid;
        public final List<String> failureCodes;
        public final String detail;
        public final int sampleCount;
        public final long firstTimestampNs;
        public final long lastTimestampNs;
        public final double measuredRateHz;
        public final long maxGapNs;

        Stats(List<String> failureCodes, String detail, int sampleCount, long firstTimestampNs,
                long lastTimestampNs, double measuredRateHz, long maxGapNs) {
            this.failureCodes = Collections.unmodifiableList(new ArrayList<>(failureCodes));
            this.valid = this.failureCodes.isEmpty();
            this.detail = detail;
            this.sampleCount = sampleCount;
            this.firstTimestampNs = firstTimestampNs;
            this.lastTimestampNs = lastTimestampNs;
            this.measuredRateHz = measuredRateHz;
            this.maxGapNs = maxGapNs;
        }
    }

    private SensorStreamCheck() {
    }

    /**
     * @param windowStartNs first camera timestamp that must be bracketed
     * @param windowEndNs last camera timestamp that must be bracketed
     */
    public static Stats check(File csv, long windowStartNs, long windowEndNs) {
        List<String> codes = new ArrayList<>();
        if (csv == null || !csv.isFile()) {
            codes.add(CaptureFailureCodes.SENSOR_MISSING_OR_UNAVAILABLE);
            return new Stats(codes, "file_missing", 0, -1, -1, 0.0, -1);
        }
        long[] timestamps;
        try {
            timestamps = parseTimestamps(csv);
        } catch (IOException | IllegalArgumentException e) {
            codes.add(CaptureFailureCodes.SENSOR_MISSING_OR_UNAVAILABLE);
            return new Stats(codes, "malformed_or_nonfinite: " + e.getMessage(), 0, -1, -1, 0.0, -1);
        }
        return evaluate(timestamps, windowStartNs, windowEndNs);
    }

    public static Stats evaluate(long[] timestamps, long windowStartNs, long windowEndNs) {
        List<String> codes = new ArrayList<>();
        if (timestamps == null || timestamps.length < 2) {
            codes.add(CaptureFailureCodes.SENSOR_MISSING_OR_UNAVAILABLE);
            return new Stats(codes, "fewer_than_two_samples",
                    timestamps == null ? 0 : timestamps.length, -1, -1, 0.0, -1);
        }
        int count = timestamps.length;
        long first = timestamps[0];
        long last = timestamps[count - 1];
        for (int i = 1; i < count; ++i) {
            if (timestamps[i] <= timestamps[i - 1]) {
                codes.add(CaptureFailureCodes.SENSOR_NONMONOTONIC);
                return new Stats(codes, "nonmonotonic_at_row_" + i, count, first, last, 0.0, -1);
            }
        }
        double rate = (count - 1) * 1e9 / (double) (last - first);
        long maxGap = 0;
        for (int i = 1; i < count; ++i) {
            // Gaps that overlap the bracketed camera window.
            if (timestamps[i] >= windowStartNs && timestamps[i - 1] <= windowEndNs) {
                maxGap = Math.max(maxGap, timestamps[i] - timestamps[i - 1]);
            }
        }
        if (first > windowStartNs || last < windowEndNs) {
            codes.add(CaptureFailureCodes.SENSOR_OVERLAP_FAILED);
        }
        if (rate < MIN_RATE_HZ) codes.add(CaptureFailureCodes.SENSOR_RATE_BELOW_PROFILE);
        if (maxGap > MAX_GAP_NS) codes.add(CaptureFailureCodes.SENSOR_GAP_ABOVE_PROFILE);
        StringBuilder detail = new StringBuilder();
        for (String code : codes) {
            if (detail.length() > 0) detail.append(',');
            detail.append(code);
        }
        return new Stats(codes, detail.toString(), count, first, last, rate, maxGap);
    }

    /** Parses strictly: exactly four columns, finite x/y/z and integer nanosecond timestamps. */
    static long[] parseTimestamps(File csv) throws IOException {
        List<Long> values = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(csv), StandardCharsets.UTF_8))) {
            String line;
            int row = 0;
            while ((line = reader.readLine()) != null) {
                String[] columns = line.split(",", -1);
                if (columns.length != 4) {
                    throw new IllegalArgumentException("row " + row + " has " + columns.length + " columns");
                }
                for (int c = 0; c < 3; ++c) {
                    double value = Double.parseDouble(columns[c].trim());
                    if (Double.isNaN(value) || Double.isInfinite(value)) {
                        throw new IllegalArgumentException("row " + row + " is not finite");
                    }
                }
                values.add(Long.parseLong(columns[3].trim()));
                row++;
            }
        }
        long[] result = new long[values.size()];
        for (int i = 0; i < result.length; ++i) result[i] = values.get(i);
        return result;
    }

    /** Parses a one-timestamp-per-line camera file strictly. */
    public static long[] parseCameraTimestamps(File file) throws IOException {
        List<Long> values = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(file), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                values.add(Long.parseLong(line.trim()));
            }
        }
        long[] result = new long[values.size()];
        for (int i = 0; i < result.length; ++i) result[i] = values.get(i);
        return result;
    }
}

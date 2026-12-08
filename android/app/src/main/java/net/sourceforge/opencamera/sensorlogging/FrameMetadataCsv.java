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
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Per-frame Camera2 capture-result metadata CSV ({@code <base>_frame_metadata.csv}). Rows are keyed
 * by {@code camera_timestamp_ns} (CaptureResult.SENSOR_TIMESTAMP), the same value written to
 * {@code <base>_frame_timing.csv}. Values the device did not report are written as {@link #NA}.
 */
public final class FrameMetadataCsv {
    public static final String FILE_SUFFIX = "_frame_metadata.csv";
    public static final String NA = "NA";
    public static final List<String> COLUMNS = Collections.unmodifiableList(Arrays.asList(
            "camera_timestamp_ns",
            "frame_number",
            "exposure_time_ns",
            "sensitivity_iso",
            "post_raw_sensitivity_boost",
            "frame_duration_ns",
            "rolling_shutter_skew_ns",
            "focus_distance_diopters",
            "lens_state",
            "focal_length_mm",
            "aperture_f_number",
            "ois_mode",
            "video_stabilization_mode",
            "distortion_correction_mode",
            "zoom_ratio",
            "crop_left",
            "crop_top",
            "crop_width",
            "crop_height",
            "active_physical_id",
            "ae_mode",
            "ae_state",
            "ae_lock",
            "af_mode",
            "af_state",
            "awb_mode",
            "awb_state",
            "awb_lock",
            "intrinsic_fx",
            "intrinsic_fy",
            "intrinsic_cx",
            "intrinsic_cy",
            "intrinsic_s"
    ));

    private FrameMetadataCsv() {
    }

    public static String header() {
        return join(COLUMNS.toArray()) + "\n";
    }

    /**
     * Formats one row. {@code values} must follow {@link #COLUMNS}; null becomes NA, booleans 1/0,
     * floating point is written in plain decimal notation.
     */
    public static String row(Object... values) {
        if (values.length != COLUMNS.size()) {
            throw new IllegalArgumentException("expected " + COLUMNS.size() + " values, got " + values.length);
        }
        if (values[0] == null) throw new IllegalArgumentException("camera_timestamp_ns is required");
        return join(values) + "\n";
    }

    private static String join(Object[] values) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < values.length; ++i) {
            if (i > 0) out.append(',');
            out.append(format(values[i]));
        }
        return out.toString();
    }

    static String format(Object value) {
        if (value == null) return NA;
        if (value instanceof Boolean) return ((Boolean) value) ? "1" : "0";
        if (value instanceof Float || value instanceof Double) {
            double d = ((Number) value).doubleValue();
            if (Double.isNaN(d) || Double.isInfinite(d)) return NA;
            String text = value instanceof Float ? Float.toString((Float) value) : Double.toString(d);
            String plain = new BigDecimal(text).stripTrailingZeros().toPlainString();
            return plain.equals("-0") ? "0" : plain;
        }
        if (value instanceof Number) return Long.toString(((Number) value).longValue());
        String text = value.toString();
        if (text.isEmpty()) return NA;
        if (text.indexOf(',') >= 0 || text.indexOf('\n') >= 0 || text.indexOf('"') >= 0) {
            throw new IllegalArgumentException("CSV value must not contain separators: " + text);
        }
        return text;
    }

    /** Coverage of a written metadata CSV against the matched camera frames. */
    public static final class Coverage {
        public final boolean headerValid;
        public final int rowCount;
        public final int coveredFrames;
        public final int expectedFrames;

        Coverage(boolean headerValid, int rowCount, int coveredFrames, int expectedFrames) {
            this.headerValid = headerValid;
            this.rowCount = rowCount;
            this.coveredFrames = coveredFrames;
            this.expectedFrames = expectedFrames;
        }

        public double ratio() {
            return expectedFrames == 0 ? 0.0 : coveredFrames / (double) expectedFrames;
        }
    }

    /** Counts how many of {@code frameTimestampsNs} have a metadata row with the same timestamp. */
    public static Coverage coverage(File csv, long[] frameTimestampsNs) throws IOException {
        Set<Long> rows = new HashSet<>();
        int rowCount = 0;
        boolean headerValid;
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                new FileInputStream(csv), StandardCharsets.UTF_8))) {
            String header = reader.readLine();
            headerValid = header != null && header.equals(join(COLUMNS.toArray()));
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isEmpty()) continue;
                int comma = line.indexOf(',');
                rows.add(Long.parseLong(comma < 0 ? line : line.substring(0, comma)));
                rowCount++;
            }
        }
        int covered = 0;
        int expected = frameTimestampsNs == null ? 0 : frameTimestampsNs.length;
        for (int i = 0; i < expected; ++i) {
            if (rows.contains(frameTimestampsNs[i])) covered++;
        }
        return new Coverage(headerValid, rowCount, covered, expected);
    }
}

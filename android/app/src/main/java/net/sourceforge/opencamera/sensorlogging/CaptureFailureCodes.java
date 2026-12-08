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

/** Versioned (capture package spec v1) failure codes recorded in the manifest "warnings" array. */
public final class CaptureFailureCodes {
    public static final String SYNC_NOT_REQUESTED = "sync_not_requested";
    public static final String CAMERA_TIMESTAMP_SOURCE_NOT_REALTIME = "camera_timestamp_source_not_realtime";
    public static final String SENSOR_MISSING_OR_UNAVAILABLE = "sensor_missing_or_unavailable";
    public static final String SENSOR_REGISTRATION_FAILED = "sensor_registration_failed";
    public static final String SENSOR_NONMONOTONIC = "sensor_nonmonotonic";
    public static final String SENSOR_OVERLAP_FAILED = "sensor_overlap_failed";
    public static final String SENSOR_RATE_BELOW_PROFILE = "sensor_rate_below_profile";
    public static final String SENSOR_GAP_ABOVE_PROFILE = "sensor_gap_above_profile";
    public static final String FRAME_EXPORT_INCOMPLETE = "frame_export_incomplete";
    public static final String FRAME_STREAM_NONMONOTONIC = "frame_stream_nonmonotonic";
    public static final String FRAME_COUNT_MISMATCH = "frame_count_mismatch";
    public static final String ALIGNMENT_AMBIGUOUS = "alignment_ambiguous";
    public static final String ALIGNMENT_MATCH_RATIO_LOW = "alignment_match_ratio_low";
    public static final String ALIGNMENT_RESIDUAL_HIGH = "alignment_residual_high";
    public static final String MP4_UNREADABLE = "mp4_unreadable";
    public static final String MP4_UNORDERED_PTS = "mp4_unordered_pts";
    public static final String ZIP_PUBLICATION_FAILED = "zip_publication_failed";

    private CaptureFailureCodes() {
    }
}

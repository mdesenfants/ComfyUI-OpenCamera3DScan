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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Builds the manifest {@code encoded_frame_mapping}: how Camera2 intrinsics (pre-correction
 * active array pixels) map to pixels of the encoded MP4 frames, as stored and as displayed after
 * the MP4 rotation. It is marked invalid, with reasons, whenever an assumption of the mapping
 * does not hold for the recorded frames; values are then still reported for diagnosis.
 */
public final class EncodedFrameMapping {
    public static final String PIXEL_CENTER_CONVENTION =
            "camera2: pixel (i,j) covers [i,i+1)x[j,j+1), centre at (i+0.5,j+0.5); opencv = camera2 - 0.5";

    private EncodedFrameMapping() {
    }

    public static Map<String, Object> build(CaptureCalibration cal, FrameMetadataStats.Summary stats,
            int encodedWidth, int encodedHeight, Integer rotationDegrees) {
        Map<String, Object> m = new LinkedHashMap<>();
        List<String> invalid = new ArrayList<>();
        List<String> notes = new ArrayList<>();
        if (stats == null) stats = FrameMetadataStats.Summary.empty();
        boolean calibrated = cal != null && cal.unavailableReason == null;

        float[] k = null;
        String intrinsicsSource = null;
        if (stats.firstIntrinsics != null && stats.firstIntrinsics.length >= 5 && stats.firstIntrinsics[0] > 0) {
            k = stats.firstIntrinsics;
            intrinsicsSource = "capture_result_first_frame";
        } else if (calibrated && cal.intrinsics != null && cal.intrinsics.length >= 5 && cal.intrinsics[0] > 0) {
            k = cal.intrinsics;
            intrinsicsSource = "camera_characteristics";
        } else {
            invalid.add("intrinsics_unavailable");
        }
        if (stats.intrinsicsVaried) notes.add("intrinsics_varied_use_per_frame_columns");
        if (k != null && calibrated && cal.intrinsics != null && "capture_result_first_frame".equals(intrinsicsSource)
                && maxAbsDiff(k, cal.intrinsics) > 0.5f) {
            notes.add("capture_result_intrinsics_differ_from_static");
        }

        // Coordinate system of the crop region (SCALER_CROP_REGION doc): pre-correction array when
        // DISTORTION_CORRECTION_MODE is OFF, else the active array. Intrinsics use the former.
        boolean dcSupported = calibrated && cal.availableDistortionCorrectionModes != null
                && cal.availableDistortionCorrectionModes.length > 0;
        boolean dcOff;
        if (stats.dcModes.isEmpty()) {
            dcOff = !dcSupported;
            if (dcSupported) invalid.add("distortion_correction_mode_not_reported");
        } else {
            dcOff = stats.dcModes.size() == 1 && stats.dcModes.get(0) == 0;
            if (!dcOff) invalid.add("distortion_correction_active_frames_are_undistorted");
        }
        String cropSystem = dcOff && dcSupported ? "pre_correction_active_array" : "active_array";

        int[] crop = stats.firstCrop;
        double cropShiftX = 0;
        double cropShiftY = 0;
        if (crop == null) {
            invalid.add("crop_region_not_reported");
        } else if ("active_array".equals(cropSystem) && calibrated && cal.activeArray != null
                && cal.preCorrectionActiveArray != null) {
            // Same pixel-array origin offset; ignores the geometric correction itself.
            cropShiftX = cal.activeArray[0] - cal.preCorrectionActiveArray[0];
            cropShiftY = cal.activeArray[1] - cal.preCorrectionActiveArray[1];
            if (cropShiftX != 0 || cropShiftY != 0) notes.add("crop_shifted_from_active_to_pre_correction_array");
        }
        if (stats.cropVaried) invalid.add("crop_region_varied");
        if (stats.firstZoom != null && Math.abs(stats.firstZoom - 1.0f) > 1e-3f) invalid.add("zoom_ratio_not_1");
        if (stats.zoomVaried) invalid.add("zoom_ratio_varied");
        if (stats.physicalIdCounts.size() > 1) invalid.add("active_physical_camera_switched");
        if (encodedWidth <= 0 || encodedHeight <= 0) invalid.add("encoded_size_unknown");
        int rotation = rotationDegrees == null ? 0 : ((rotationDegrees % 360) + 360) % 360;
        if (rotationDegrees == null) notes.add("mp4_rotation_unknown_assumed_0");
        if (rotation % 90 != 0) {
            invalid.add("mp4_rotation_not_multiple_of_90");
            rotation = 0;
        }

        m.put("valid", invalid.isEmpty());
        m.put("invalid_reasons", invalid);
        m.put("notes", notes);
        m.put("pixel_center_convention", PIXEL_CENTER_CONVENTION);
        m.put("model", "sensor window = centred max-area crop of the crop region with the encoded "
                + "aspect ratio; encoded = (sensor - window_origin) * scale; frames stored unrotated "
                + "in sensor orientation, mp4 rotation applies clockwise on display");
        m.put("encoded_width", encodedWidth > 0 ? encodedWidth : null);
        m.put("encoded_height", encodedHeight > 0 ? encodedHeight : null);
        m.put("mp4_rotation_degrees", rotationDegrees);
        m.put("intrinsics_source", intrinsicsSource);
        m.put("crop_coordinate_system", cropSystem);
        m.put("sensor_crop_region", crop == null ? null : OrbitLockReport.rect(crop));
        m.put("active_physical_id", stats.singlePhysicalId());

        List<Object> distortionCv = null;
        double k1 = 0, k2 = 0, k3 = 0, p1 = 0, p2 = 0;
        if (calibrated && cal.distortion != null && cal.distortion.length >= 5) {
            k1 = f(cal.distortion[0]);
            k2 = f(cal.distortion[1]);
            k3 = f(cal.distortion[2]);
            p1 = f(cal.distortion[3]);
            p2 = f(cal.distortion[4]);
            distortionCv = Arrays.<Object>asList(k1, k2, p1, p2, k3);
        } else {
            notes.add("lens_distortion_unavailable");
        }
        m.put("distortion_model", "brown_conrady_normalized_by_focal_length");
        m.put("distortion_opencv_k1_k2_p1_p2_k3", distortionCv);

        if (k == null || crop == null || encodedWidth <= 0 || encodedHeight <= 0) {
            m.put("encoded_window_in_sensor", null);
            m.put("scale_encoded_px_per_sensor_px", null);
            m.put("video_intrinsics", null);
            m.put("display_intrinsics", null);
            m.put("rolling_shutter_window_fraction", null);
            return m;
        }
        OrbitCaptureMath.VideoIntrinsics v = OrbitCaptureMath.mapIntrinsicsToVideo(
                f(k[0]), f(k[1]), f(k[2]), f(k[3]), f(k[4]),
                crop[0] + cropShiftX, crop[1] + cropShiftY, crop[2], crop[3], encodedWidth, encodedHeight);
        Map<String, Object> window = new LinkedHashMap<>();
        window.put("left", v.windowLeft);
        window.put("top", v.windowTop);
        window.put("width", v.windowWidth);
        window.put("height", v.windowHeight);
        m.put("encoded_window_in_sensor", window);
        m.put("scale_encoded_px_per_sensor_px", v.scale);
        m.put("video_intrinsics", intrinsics(encodedWidth, encodedHeight, 0, v.fx, v.fy, v.cx, v.cy, v.skew,
                distortionCv));

        double[] r = OrbitCaptureMath.rotateIntrinsics(v.fx, v.fy, v.cx, v.cy, encodedWidth, encodedHeight, rotation);
        boolean swap = rotation == 90 || rotation == 270;
        Double skew = Math.abs(v.skew) < 1e-9 ? 0.0 : (swap ? null : v.skew);
        if (skew == null) notes.add("display_skew_not_derived");
        List<Object> displayDistortion = null;
        if (distortionCv != null) {
            double[] p = OrbitCaptureMath.rotateTangential(p1, p2, rotation);
            displayDistortion = Arrays.<Object>asList(k1, k2, p[0], p[1], k3);
        }
        m.put("display_intrinsics", intrinsics(swap ? encodedHeight : encodedWidth,
                swap ? encodedWidth : encodedHeight, rotation, r[0], r[1], r[2], r[3], skew, displayDistortion));
        double sensorHeight = calibrated && cal.preCorrectionActiveArray != null
                ? cal.preCorrectionActiveArray[3] : Double.NaN;
        m.put("rolling_shutter_window_fraction", Double.isNaN(sensorHeight) || sensorHeight <= 0
                ? null : v.windowHeight / sensorHeight);
        return m;
    }

    private static Map<String, Object> intrinsics(int width, int height, int rotation, double fx,
            double fy, double cx, double cy, Double skew, List<Object> distortionCv) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("width", width);
        m.put("height", height);
        m.put("rotation_applied_degrees", rotation);
        m.put("fx", fx);
        m.put("fy", fy);
        m.put("cx", cx);
        m.put("cy", cy);
        m.put("s", skew);
        m.put("opencv_cx", cx - 0.5);
        m.put("opencv_cy", cy - 0.5);
        m.put("opencv_distortion_k1_k2_p1_p2_k3", distortionCv);
        return m;
    }

    private static double f(float value) {
        return Double.parseDouble(Float.toString(value));
    }

    private static float maxAbsDiff(float[] a, float[] b) {
        float max = 0f;
        for (int i = 0; i < Math.min(a.length, b.length); i++) max = Math.max(max, Math.abs(a[i] - b[i]));
        return max;
    }
}

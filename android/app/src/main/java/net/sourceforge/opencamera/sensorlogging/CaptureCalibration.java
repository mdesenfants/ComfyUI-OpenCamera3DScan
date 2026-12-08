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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Static Camera2 calibration of the recording camera (manifest {@code calibration}). Values are
 * copied verbatim from CameraCharacteristics; a null field means the device did not report it
 * (it is listed in {@code unavailable_fields}) and is never estimated.
 */
public final class CaptureCalibration {
    public String cameraId;
    public String lensFacing;
    /** LENS_INTRINSIC_CALIBRATION [fx, fy, cx, cy, s], pre-correction active array pixels. */
    public float[] intrinsics;
    /** LENS_DISTORTION [k1, k2, k3, p1, p2] (API 28+; the inconsistently defined LENS_RADIAL_DISTORTION is not used). */
    public float[] distortion;
    public String distortionSource;
    /** LENS_POSE_ROTATION quaternion [x, y, z, w]. */
    public float[] poseRotation;
    /** LENS_POSE_TRANSLATION [x, y, z] meters. */
    public float[] poseTranslation;
    public String poseReference;
    public float[] focalLengthsMm;
    public float[] apertures;
    public Float minimumFocusDistanceDiopters;
    public Float hyperfocalDistanceDiopters;
    public String focusDistanceCalibration;
    /** SENSOR_INFO_PHYSICAL_SIZE [width, height] mm. */
    public float[] physicalSizeMm;
    /** SENSOR_INFO_PIXEL_ARRAY_SIZE [width, height]. */
    public int[] pixelArraySize;
    /** SENSOR_INFO_ACTIVE_ARRAY_SIZE [left, top, width, height] in pixel-array coordinates. */
    public int[] activeArray;
    /** SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE [left, top, width, height]. */
    public int[] preCorrectionActiveArray;
    public Integer sensorOrientationDegrees;
    public String timestampSource;
    public int[] availableDistortionCorrectionModes;
    public int[] availableOpticalStabilizationModes;
    public int[] availableVideoStabilizationModes;
    public float[] zoomRatioRange;
    public long[] exposureTimeRangeNs;
    public int[] sensitivityRange;
    public int[] postRawSensitivityBoostRange;
    public Long maxFrameDurationNs;
    public Boolean logicalMultiCamera;
    public final List<String> physicalCameraIds = new ArrayList<>();
    public final Map<String, CaptureCalibration> physicalCameras = new LinkedHashMap<>();
    public final List<String> capabilities = new ArrayList<>();
    /** Set when the whole calibration could not be read (e.g. Camera1 API). */
    public String unavailableReason;

    public static CaptureCalibration unavailable(String reason) {
        CaptureCalibration c = new CaptureCalibration();
        c.unavailableReason = reason;
        return c;
    }

    /**
     * Focal length in pre-correction pixels: fx from the intrinsics when reported, else
     * f_mm x pixel_array_width / physical_width (flagged by the caller as an estimate). NaN when neither.
     */
    public double focalLengthPx() {
        if (intrinsics != null && intrinsics.length >= 2 && intrinsics[0] > 0) return intrinsics[0];
        return estimatedFocalLengthPx();
    }

    public double estimatedFocalLengthPx() {
        if (focalLengthsMm != null && focalLengthsMm.length > 0 && physicalSizeMm != null
                && physicalSizeMm[0] > 0 && pixelArraySize != null && pixelArraySize[0] > 0) {
            return focalLengthsMm[0] * pixelArraySize[0] / physicalSizeMm[0];
        }
        return Double.NaN;
    }

    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("available", unavailableReason == null);
        m.put("unavailable_reason", unavailableReason);
        m.put("source", "android.hardware.camera2.CameraCharacteristics");
        m.put("camera_id", cameraId);
        m.put("lens_facing", lensFacing);
        putCameraFields(m);
        m.put("sensor_info_timestamp_source", timestampSource);
        m.put("available_distortion_correction_modes", ints(availableDistortionCorrectionModes));
        m.put("available_optical_stabilization_modes", ints(availableOpticalStabilizationModes));
        m.put("available_video_stabilization_modes", ints(availableVideoStabilizationModes));
        m.put("zoom_ratio_range", floats(zoomRatioRange));
        m.put("exposure_time_range_ns", longs(exposureTimeRangeNs));
        m.put("sensitivity_range", ints(sensitivityRange));
        m.put("post_raw_sensitivity_boost_range", ints(postRawSensitivityBoostRange));
        m.put("max_frame_duration_ns", maxFrameDurationNs);
        m.put("capabilities", new ArrayList<>(capabilities));
        m.put("logical_multi_camera", logicalMultiCamera);
        m.put("physical_camera_ids", new ArrayList<>(physicalCameraIds));
        Map<String, Object> physical = new LinkedHashMap<>();
        for (Map.Entry<String, CaptureCalibration> e : physicalCameras.entrySet()) {
            Map<String, Object> p = new LinkedHashMap<>();
            e.getValue().putCameraFields(p);
            physical.put(e.getKey(), p);
        }
        m.put("physical_cameras", physical);
        m.put("unavailable_fields", unavailableFields());
        return m;
    }

    private void putCameraFields(Map<String, Object> m) {
        m.put("lens_intrinsic_calibration", floats(intrinsics));
        m.put("lens_intrinsic_calibration_units", "pixels_of_pre_correction_active_array_[fx,fy,cx,cy,s]");
        m.put("lens_distortion", floats(distortion));
        m.put("lens_distortion_source", distortionSource);
        m.put("lens_distortion_order", "[k1,k2,k3,p1,p2]");
        m.put("lens_pose_rotation", floats(poseRotation));
        m.put("lens_pose_translation_m", floats(poseTranslation));
        m.put("lens_pose_reference", poseReference);
        m.put("lens_info_available_focal_lengths_mm", floats(focalLengthsMm));
        m.put("lens_info_available_apertures", floats(apertures));
        m.put("lens_info_minimum_focus_distance_diopters", toDouble(minimumFocusDistanceDiopters));
        m.put("lens_info_hyperfocal_distance_diopters", toDouble(hyperfocalDistanceDiopters));
        m.put("lens_info_focus_distance_calibration", focusDistanceCalibration);
        m.put("sensor_info_physical_size_mm", size(physicalSizeMm));
        m.put("sensor_info_pixel_array_size", size(pixelArraySize));
        m.put("sensor_info_active_array_size", rect(activeArray));
        m.put("sensor_info_pre_correction_active_array_size", rect(preCorrectionActiveArray));
        m.put("sensor_orientation_degrees", sensorOrientationDegrees);
        double estimate = estimatedFocalLengthPx();
        m.put("focal_length_px_estimate_from_physical_size", Double.isNaN(estimate) ? null : estimate);
    }

    List<String> unavailableFields() {
        List<String> missing = new ArrayList<>();
        if (unavailableReason != null) {
            missing.add("all");
            return missing;
        }
        if (intrinsics == null) missing.add("lens_intrinsic_calibration");
        if (distortion == null) missing.add("lens_distortion");
        if (poseRotation == null) missing.add("lens_pose_rotation");
        if (poseTranslation == null) missing.add("lens_pose_translation_m");
        if (poseReference == null) missing.add("lens_pose_reference");
        if (focalLengthsMm == null) missing.add("lens_info_available_focal_lengths_mm");
        if (physicalSizeMm == null) missing.add("sensor_info_physical_size_mm");
        if (pixelArraySize == null) missing.add("sensor_info_pixel_array_size");
        if (activeArray == null) missing.add("sensor_info_active_array_size");
        if (preCorrectionActiveArray == null) missing.add("sensor_info_pre_correction_active_array_size");
        if (zoomRatioRange == null) missing.add("zoom_ratio_range");
        if (availableDistortionCorrectionModes == null) missing.add("available_distortion_correction_modes");
        return missing;
    }

    static List<Object> floats(float[] values) {
        if (values == null) return null;
        List<Object> list = new ArrayList<>(values.length);
        for (float v : values) list.add(Float.isNaN(v) ? null : (Object) Double.valueOf(Float.toString(v)));
        return list;
    }

    static List<Object> ints(int[] values) {
        if (values == null) return null;
        List<Object> list = new ArrayList<>(values.length);
        for (int v : values) list.add(v);
        return list;
    }

    static List<Object> longs(long[] values) {
        if (values == null) return null;
        List<Object> list = new ArrayList<>(values.length);
        for (long v : values) list.add(v);
        return list;
    }

    static Double toDouble(Float value) {
        return value == null || value.isNaN() ? null : Double.valueOf(Float.toString(value));
    }

    static Map<String, Object> size(float[] wh) {
        if (wh == null) return null;
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("width", Double.valueOf(Float.toString(wh[0])));
        m.put("height", Double.valueOf(Float.toString(wh[1])));
        return m;
    }

    static Map<String, Object> size(int[] wh) {
        if (wh == null) return null;
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("width", wh[0]);
        m.put("height", wh[1]);
        return m;
    }

    static Map<String, Object> rect(int[] ltwh) {
        return ltwh == null ? null : OrbitLockReport.rect(ltwh);
    }
}

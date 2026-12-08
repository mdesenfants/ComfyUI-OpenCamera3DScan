/*
 * OpenCamera3D capture additions to OpenCamera Sensors
 * (https://github.com/prime-slam/OpenCamera-Sensors), which is derived from
 * Open Camera by Mark Harman (https://opencamera.org.uk/).
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of
 * the GNU General Public License as published by the Free Software Foundation, either version 3
 * of the License, or (at your option) any later version. See LICENSE.md / gpl-3.0.txt.
 */

package net.sourceforge.opencamera.cameracontroller;

import android.content.Context;
import android.graphics.Rect;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.params.RggbChannelVector;
import android.os.Build;
import android.util.Log;
import android.util.Range;
import android.util.Size;
import android.util.SizeF;

import androidx.annotation.RequiresApi;

import net.sourceforge.opencamera.sensorlogging.CaptureCalibration;
import net.sourceforge.opencamera.sensorlogging.FrameMetadataStats;

import java.util.Set;

/** OpenCamera3D: reads Camera2 calibration and per-frame capture results without estimating values. */
@RequiresApi(api = Build.VERSION_CODES.LOLLIPOP)
final class OrbitCamera2Support {
    private static final String TAG = "OrbitCamera2Support";

    private OrbitCamera2Support() {
    }

    static boolean hasCapability(CameraCharacteristics characteristics, int capability) {
        int[] capabilities = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
        if( capabilities == null )
            return false;
        for(int c : capabilities) {
            if( c == capability )
                return true;
        }
        return false;
    }

    static boolean contains(int[] values, int value) {
        if( values == null )
            return false;
        for(int v : values) {
            if( v == value )
                return true;
        }
        return false;
    }

    static int[] ltwh(Rect rect) {
        return rect == null ? null : new int[]{rect.left, rect.top, rect.width(), rect.height()};
    }

    static float[] rggb(RggbChannelVector gains) {
        return gains == null ? null : new float[]{gains.getRed(), gains.getGreenEven(), gains.getGreenOdd(), gains.getBlue()};
    }

    static CaptureCalibration readCalibration(Context context, String cameraId, CameraCharacteristics ch) {
        if( ch == null )
            return CaptureCalibration.unavailable("camera_not_open");
        CaptureCalibration c = new CaptureCalibration();
        c.cameraId = cameraId;
        Integer facing = ch.get(CameraCharacteristics.LENS_FACING);
        c.lensFacing = facing == null ? null
                : facing == CameraCharacteristics.LENS_FACING_BACK ? "back"
                : facing == CameraCharacteristics.LENS_FACING_FRONT ? "front" : "external";
        fillCameraFields(c, ch);
        Integer timestampSource = ch.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
        c.timestampSource = timestampSource == null ? null
                : timestampSource == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME ? "REALTIME" : "UNKNOWN";
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.P ) {
            c.availableDistortionCorrectionModes = ch.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES);
        }
        c.availableOpticalStabilizationModes = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION);
        c.availableVideoStabilizationModes = ch.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES);
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.R ) {
            Range<Float> zoom = ch.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE);
            if( zoom != null )
                c.zoomRatioRange = new float[]{zoom.getLower(), zoom.getUpper()};
        }
        Range<Long> exposure = ch.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        if( exposure != null )
            c.exposureTimeRangeNs = new long[]{exposure.getLower(), exposure.getUpper()};
        Range<Integer> iso = ch.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        if( iso != null )
            c.sensitivityRange = new int[]{iso.getLower(), iso.getUpper()};
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.N ) {
            Range<Integer> boost = ch.get(CameraCharacteristics.CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE);
            if( boost != null )
                c.postRawSensitivityBoostRange = new int[]{boost.getLower(), boost.getUpper()};
        }
        c.maxFrameDurationNs = ch.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION);
        int[] capabilities = ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
        if( capabilities != null ) {
            for(int capability : capabilities)
                c.capabilities.add(capabilityName(capability));
        }
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.P ) {
            c.logicalMultiCamera = hasCapability(ch, CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA);
            if( c.logicalMultiCamera ) {
                Set<String> ids = ch.getPhysicalCameraIds();
                CameraManager manager = (CameraManager)context.getSystemService(Context.CAMERA_SERVICE);
                for(String id : ids) {
                    c.physicalCameraIds.add(id);
                    try {
                        CaptureCalibration physical = new CaptureCalibration();
                        physical.cameraId = id;
                        fillCameraFields(physical, manager.getCameraCharacteristics(id));
                        c.physicalCameras.put(id, physical);
                    }
                    catch(Exception e) {
                        Log.e(TAG, "Unable to read physical camera " + id, e);
                    }
                }
            }
        }
        else {
            c.logicalMultiCamera = false;
        }
        return c;
    }

    private static void fillCameraFields(CaptureCalibration c, CameraCharacteristics ch) {
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.M ) {
            c.intrinsics = ch.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION);
            c.poseRotation = ch.get(CameraCharacteristics.LENS_POSE_ROTATION);
            c.poseTranslation = ch.get(CameraCharacteristics.LENS_POSE_TRANSLATION);
            c.preCorrectionActiveArray = ltwh(ch.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE));
        }
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.P ) {
            c.distortion = ch.get(CameraCharacteristics.LENS_DISTORTION);
            c.distortionSource = c.distortion == null ? null : "LENS_DISTORTION";
            Integer reference = ch.get(CameraCharacteristics.LENS_POSE_REFERENCE);
            c.poseReference = reference == null ? null : poseReferenceName(reference);
        }
        c.focalLengthsMm = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
        c.apertures = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES);
        c.minimumFocusDistanceDiopters = ch.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
        c.hyperfocalDistanceDiopters = ch.get(CameraCharacteristics.LENS_INFO_HYPERFOCAL_DISTANCE);
        Integer calibration = ch.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION);
        c.focusDistanceCalibration = calibration == null ? null
                : calibration == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED ? "CALIBRATED"
                : calibration == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE ? "APPROXIMATE"
                : "UNCALIBRATED";
        SizeF physical = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
        if( physical != null )
            c.physicalSizeMm = new float[]{physical.getWidth(), physical.getHeight()};
        Size pixels = ch.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE);
        if( pixels != null )
            c.pixelArraySize = new int[]{pixels.getWidth(), pixels.getHeight()};
        c.activeArray = ltwh(ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE));
        c.sensorOrientationDegrees = ch.get(CameraCharacteristics.SENSOR_ORIENTATION);
    }

    static String poseReferenceName(int reference) {
        switch( reference ) {
            case 0: return "PRIMARY_CAMERA";
            case 1: return "GYROSCOPE";
            case 2: return "UNDEFINED";
            case 3: return "AUTOMOTIVE";
            default: return "UNKNOWN_" + reference;
        }
    }

    static String capabilityName(int capability) {
        final String[] names = {"BACKWARD_COMPATIBLE", "MANUAL_SENSOR", "MANUAL_POST_PROCESSING", "RAW",
                "PRIVATE_REPROCESSING", "READ_SENSOR_SETTINGS", "BURST_CAPTURE", "YUV_REPROCESSING",
                "DEPTH_OUTPUT", "CONSTRAINED_HIGH_SPEED_VIDEO", "MOTION_TRACKING", "LOGICAL_MULTI_CAMERA",
                "MONOCHROME", "SECURE_IMAGE_DATA", "SYSTEM_CAMERA", "OFFLINE_PROCESSING",
                "ULTRA_HIGH_RESOLUTION_SENSOR", "REMOSAIC_REPROCESSING", "DYNAMIC_RANGE_TEN_BIT",
                "STREAM_USE_CASE", "COLOR_SPACE_PROFILES"};
        return capability >= 0 && capability < names.length ? names[capability] : "UNKNOWN_" + capability;
    }

    /** Copies the per-frame fields of a completed capture result; unreported keys stay null. */
    static FrameMetadataStats.Frame frameFromResult(CaptureResult result) {
        Long timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP);
        if( timestamp == null )
            return null;
        FrameMetadataStats.Frame f = new FrameMetadataStats.Frame();
        f.timestampNs = timestamp;
        f.frameNumber = result.getFrameNumber();
        f.exposureTimeNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
        f.sensitivity = result.get(CaptureResult.SENSOR_SENSITIVITY);
        f.frameDurationNs = result.get(CaptureResult.SENSOR_FRAME_DURATION);
        f.rollingShutterSkewNs = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW);
        f.focusDistanceDiopters = result.get(CaptureResult.LENS_FOCUS_DISTANCE);
        f.lensState = result.get(CaptureResult.LENS_STATE);
        f.focalLengthMm = result.get(CaptureResult.LENS_FOCAL_LENGTH);
        f.aperture = result.get(CaptureResult.LENS_APERTURE);
        f.oisMode = result.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE);
        f.videoStabilizationMode = result.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE);
        f.cropRegion = ltwh(result.get(CaptureResult.SCALER_CROP_REGION));
        f.aeMode = result.get(CaptureResult.CONTROL_AE_MODE);
        f.aeState = result.get(CaptureResult.CONTROL_AE_STATE);
        f.aeLock = result.get(CaptureResult.CONTROL_AE_LOCK);
        f.afMode = result.get(CaptureResult.CONTROL_AF_MODE);
        f.afState = result.get(CaptureResult.CONTROL_AF_STATE);
        f.awbMode = result.get(CaptureResult.CONTROL_AWB_MODE);
        f.awbState = result.get(CaptureResult.CONTROL_AWB_STATE);
        f.awbLock = result.get(CaptureResult.CONTROL_AWB_LOCK);
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.M ) {
            f.intrinsics = result.get(CaptureResult.LENS_INTRINSIC_CALIBRATION);
        }
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.N ) {
            f.postRawBoost = result.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST);
        }
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.P ) {
            f.distortionCorrectionMode = result.get(CaptureResult.DISTORTION_CORRECTION_MODE);
        }
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q ) {
            f.activePhysicalId = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID);
        }
        if( Build.VERSION.SDK_INT >= Build.VERSION_CODES.R ) {
            f.zoomRatio = result.get(CaptureResult.CONTROL_ZOOM_RATIO);
        }
        return f;
    }
}

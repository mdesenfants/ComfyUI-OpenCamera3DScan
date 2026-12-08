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

/**
 * Pure (JVM-testable) math for the OpenCamera3D orbit capture mode: the short-shutter exposure
 * plan, the Camera2 sensor-to-encoded-frame intrinsics mapping and the predicted motion blur.
 */
public final class OrbitCaptureMath {
    /** Default maximum exposure for orbit capture (1/250 s). */
    public static final long DEFAULT_MAX_EXPOSURE_NS = 4_000_000L;
    /** Predicted blur (encoded pixels) above which the user is told to slow down. */
    public static final double BLUR_WARNING_PX = 1.0;

    private OrbitCaptureMath() {
    }

    /** Locked manual exposure derived from a metered auto-exposure result. */
    public static final class ExposurePlan {
        public final long exposureTimeNs;
        public final int sensitivity;
        /** Post-RAW boost (100 = none) or -1 when the device has no boost control. */
        public final int postRawSensitivityBoost;
        /** Total ISO (sensitivity x boost / 100) the metered brightness required at exposureTimeNs. */
        public final double requiredTotalIso;
        /** log2(required / achieved) total gain; > 0 means the locked frames will be darker. */
        public final double shortfallEv;
        /** True when the exposure cap shortened the metered exposure. */
        public final boolean capApplied;

        ExposurePlan(long exposureTimeNs, int sensitivity, int postRawSensitivityBoost,
                double requiredTotalIso, double shortfallEv, boolean capApplied) {
            this.exposureTimeNs = exposureTimeNs;
            this.sensitivity = sensitivity;
            this.postRawSensitivityBoost = postRawSensitivityBoost;
            this.requiredTotalIso = requiredTotalIso;
            this.shortfallEv = shortfallEv;
            this.capApplied = capApplied;
        }
    }

    /**
     * Keeps the metered exposure value (exposure time x total gain) while capping the exposure
     * time, compensating with sensor sensitivity first and post-RAW boost second.
     *
     * @param meteredBoost     metered post-RAW boost, or a value <= 0 when not reported (treated as 100).
     * @param maxExposureNs    exposure cap, or <= 0 for no cap.
     * @param maxFrameDurationNs the locked frame duration; exposure never exceeds it (<= 0: unknown).
     * @param maxBoost         upper boost bound, or <= 0 when boost is not controllable.
     */
    public static ExposurePlan planExposure(long meteredExposureNs, int meteredIso, int meteredBoost,
            long maxExposureNs, long minExposureNs, long maxExposureRangeNs,
            int minIso, int maxIso, int minBoost, int maxBoost, long maxFrameDurationNs) {
        if (meteredExposureNs <= 0 || meteredIso <= 0) {
            throw new IllegalArgumentException("metered exposure and ISO must be positive");
        }
        double boostIn = meteredBoost > 0 ? meteredBoost : 100;
        long exposure = meteredExposureNs;
        boolean capApplied = false;
        if (maxExposureNs > 0 && exposure > maxExposureNs) {
            exposure = maxExposureNs;
            capApplied = true;
        }
        if (maxFrameDurationNs > 0 && exposure > maxFrameDurationNs) {
            exposure = maxFrameDurationNs;
            capApplied = true;
        }
        if (maxExposureRangeNs > 0) exposure = Math.min(exposure, maxExposureRangeNs);
        if (minExposureNs > 0) exposure = Math.max(exposure, minExposureNs);

        double required = meteredIso * boostIn / 100.0 * meteredExposureNs / (double) exposure;
        int iso = (int) Math.round(clamp(required, minIso, maxIso));
        int boost;
        double achieved;
        if (maxBoost > 0) {
            int lo = minBoost > 0 ? minBoost : 100;
            boost = (int) Math.round(clamp(100.0 * required / iso, lo, maxBoost));
            achieved = iso * boost / 100.0;
        } else {
            boost = -1;
            achieved = iso;
        }
        double shortfall = log2(required / achieved);
        return new ExposurePlan(exposure, iso, boost, required, shortfall, capApplied);
    }

    /** Camera intrinsics expressed in encoded-frame pixels, plus the sensor window that was encoded. */
    public static final class VideoIntrinsics {
        /** Intrinsics in encoded pixels; pixel centers at +0.5 (Camera2 convention). */
        public final double fx, fy, cx, cy, skew;
        /** Encoded pixels per pre-correction-array pixel. */
        public final double scale;
        /** Sensor window (pre-correction-array pixels) that maps onto the full encoded frame. */
        public final double windowLeft, windowTop, windowWidth, windowHeight;

        VideoIntrinsics(double fx, double fy, double cx, double cy, double skew, double scale,
                double windowLeft, double windowTop, double windowWidth, double windowHeight) {
            this.fx = fx;
            this.fy = fy;
            this.cx = cx;
            this.cy = cy;
            this.skew = skew;
            this.scale = scale;
            this.windowLeft = windowLeft;
            this.windowTop = windowTop;
            this.windowWidth = windowWidth;
            this.windowHeight = windowHeight;
        }
    }

    /**
     * Maps LENS_INTRINSIC_CALIBRATION (pre-correction-array pixels) to an encoded stream of
     * outWidth x outHeight. The crop region must be in the same pre-correction coordinates (true
     * when DISTORTION_CORRECTION_MODE is OFF or unsupported). Per SCALER_CROP_REGION, each stream
     * takes the centered, area-maximising crop of the crop region with its own aspect ratio and
     * scales it uniformly; the frames are not rotated (rotation is MP4 metadata only).
     */
    public static VideoIntrinsics mapIntrinsicsToVideo(double fx, double fy, double cx, double cy,
            double skew, double cropLeft, double cropTop, double cropWidth, double cropHeight,
            int outWidth, int outHeight) {
        if (cropWidth <= 0 || cropHeight <= 0 || outWidth <= 0 || outHeight <= 0) {
            throw new IllegalArgumentException("crop and output sizes must be positive");
        }
        double outAspect = outWidth / (double) outHeight;
        double cropAspect = cropWidth / cropHeight;
        double windowWidth;
        double windowHeight;
        if (outAspect > cropAspect) {
            windowWidth = cropWidth;
            windowHeight = cropWidth / outAspect;
        } else {
            windowHeight = cropHeight;
            windowWidth = cropHeight * outAspect;
        }
        double windowLeft = cropLeft + (cropWidth - windowWidth) / 2.0;
        double windowTop = cropTop + (cropHeight - windowHeight) / 2.0;
        double scale = outWidth / windowWidth;
        return new VideoIntrinsics(fx * scale, fy * scale, (cx - windowLeft) * scale,
                (cy - windowTop) * scale, skew * scale, scale,
                windowLeft, windowTop, windowWidth, windowHeight);
    }

    /**
     * Intrinsics after a player applies the MP4 rotation (clockwise degrees) to a width x height
     * frame. Returned as {fx, fy, cx, cy} in the rotated frame, same +0.5 pixel-center convention.
     */
    public static double[] rotateIntrinsics(double fx, double fy, double cx, double cy,
            int width, int height, int rotationDegrees) {
        switch (((rotationDegrees % 360) + 360) % 360) {
            case 0:
                return new double[]{fx, fy, cx, cy};
            case 90:
                return new double[]{fy, fx, height - cy, cx};
            case 180:
                return new double[]{fx, fy, width - cx, height - cy};
            case 270:
                return new double[]{fy, fx, cy, width - cx};
            default:
                throw new IllegalArgumentException("rotation must be a multiple of 90");
        }
    }

    /**
     * Brown-Conrady tangential coefficients {p1, p2} after rotating the image clockwise by
     * {@code rotationDegrees} (radial coefficients are rotation invariant).
     */
    public static double[] rotateTangential(double p1, double p2, int rotationDegrees) {
        switch (((rotationDegrees % 360) + 360) % 360) {
            case 0:
                return new double[]{p1, p2};
            case 90:
                return new double[]{p2, -p1};
            case 180:
                return new double[]{-p1, -p2};
            case 270:
                return new double[]{-p2, p1};
            default:
                throw new IllegalArgumentException("rotation must be a multiple of 90");
        }
    }

    /**
     * Predicted motion blur in encoded pixels for a rotating camera:
     * exposure x (focal_px x |pitch/yaw rate| + half-diagonal_px x |roll rate|).
     * Gyro axes follow the Android device frame, whose z axis is parallel to the camera axis.
     */
    public static double predictedBlurPx(double exposureSeconds, double focalPx,
            double halfDiagonalPx, double gyroX, double gyroY, double gyroZ) {
        if (exposureSeconds <= 0 || focalPx <= 0) return 0.0;
        double tilt = Math.sqrt(gyroX * gyroX + gyroY * gyroY);
        return exposureSeconds * (focalPx * tilt + Math.max(0.0, halfDiagonalPx) * Math.abs(gyroZ));
    }

    /**
     * Frame duration for one timing-marker frame: 1.5x the steady frame period, so the marker is
     * clearly distinguishable from frame-to-frame jitter in both camera timestamps and MP4 PTS.
     * The steady period is the longer of the requested and the observed steady frame duration
     * (devices clamp requests below the stream minimum). Returns -1 when the period is unknown.
     */
    public static long timingMarkerFrameDurationNs(long requestedFrameDurationNs,
            long observedSteadyFrameDurationNs, long maxFrameDurationNs) {
        long period = Math.max(requestedFrameDurationNs, observedSteadyFrameDurationNs);
        if (observedSteadyFrameDurationNs <= 0 || period <= 0) return -1;
        long marker = period * 3 / 2;
        if (maxFrameDurationNs > 0) marker = Math.min(marker, maxFrameDurationNs);
        return marker > period ? marker : -1;
    }

    private static double clamp(double value, double lo, double hi) {
        if (hi > 0 && value > hi) value = hi;
        if (lo > 0 && value < lo) value = lo;
        return value;
    }

    private static double log2(double value) {
        return Math.log(value) / Math.log(2.0);
    }
}

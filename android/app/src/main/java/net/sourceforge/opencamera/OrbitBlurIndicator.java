/*
 * OpenCamera3D capture additions to OpenCamera Sensors
 * (https://github.com/prime-slam/OpenCamera-Sensors), which is derived from
 * Open Camera by Mark Harman (https://opencamera.org.uk/).
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of
 * the GNU General Public License as published by the Free Software Foundation, either version 3
 * of the License, or (at your option) any later version. See LICENSE.md / gpl-3.0.txt.
 */

package net.sourceforge.opencamera;

import android.graphics.Color;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.SystemClock;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.RelativeLayout;
import android.widget.TextView;

import net.sourceforge.opencamera.cameracontroller.CameraController;
import net.sourceforge.opencamera.preview.Preview;
import net.sourceforge.opencamera.preview.VideoProfile;
import net.sourceforge.opencamera.sensorlogging.OrbitCaptureMath;
import net.sourceforge.opencamera.sensorlogging.OrbitLockReport;

import java.util.Locale;

/**
 * OpenCamera3D live motion-blur predictor for video mode: gyro rate x exposure x focal length,
 * in encoded-video pixels. It assumes pure rotation, so it is exact for distant background and
 * hand shake, and an upper bound for points near the orbit centre.
 */
final class OrbitBlurIndicator implements SensorEventListener {
    private static final long UI_UPDATE_INTERVAL_MS = 150;
    private static final long FOCAL_REFRESH_INTERVAL_MS = 1000;
    /** Exponential decay of the peak-hold gyro rate per second, so brief jerks stay visible. */
    private static final double PEAK_DECAY_PER_S = 4.0;

    private final MainActivity mainActivity;
    private final SensorManager sensorManager;
    private TextView view;
    private boolean registered;
    private double peakTilt;
    private double peakRoll;
    private long lastEventNs;
    private long lastUiMs;
    private long lastFocalMs;
    private double focalPx = -1.0;
    private double halfDiagonalPx;

    OrbitBlurIndicator(MainActivity mainActivity, SensorManager sensorManager) {
        this.mainActivity = mainActivity;
        this.sensorManager = sensorManager;
    }

    void start() {
        PreferenceHandler prefs = mainActivity.getApplicationInterface().getPrefs();
        if (registered || !prefs.isOrbitBlurIndicatorEnabled()) return;
        Sensor gyro = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        if (gyro == null) return;
        registered = sensorManager.registerListener(this, gyro, SensorManager.SENSOR_DELAY_GAME);
        lastFocalMs = 0;
    }

    void stop() {
        if (registered) {
            sensorManager.unregisterListener(this);
            registered = false;
        }
        if (view != null) view.setVisibility(View.GONE);
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        double dt = lastEventNs == 0 ? 0 : (event.timestamp - lastEventNs) * 1.0e-9;
        lastEventNs = event.timestamp;
        double decay = Math.exp(-PEAK_DECAY_PER_S * Math.max(0.0, Math.min(dt, 1.0)));
        double tilt = Math.hypot(event.values[0], event.values[1]);
        double roll = Math.abs(event.values[2]);
        peakTilt = Math.max(tilt, peakTilt * decay);
        peakRoll = Math.max(roll, peakRoll * decay);
        long nowMs = SystemClock.elapsedRealtime();
        if (nowMs - lastUiMs < UI_UPDATE_INTERVAL_MS) return;
        lastUiMs = nowMs;
        update(nowMs);
    }

    private void update(long nowMs) {
        Preview preview = mainActivity.getPreview();
        CameraController controller = preview == null ? null : preview.getCameraController();
        if (controller == null || !preview.isVideo() || mainActivity.isAppPaused()
                || !mainActivity.getApplicationInterface().getPrefs().isOrbitBlurIndicatorEnabled()) {
            hide();
            return;
        }
        if (nowMs - lastFocalMs > FOCAL_REFRESH_INTERVAL_MS && !preview.isVideoRecording()) {
            lastFocalMs = nowMs;
            VideoProfile profile = preview.getVideoProfile();
            focalPx = preview.getVideoFocalLengthPx();
            halfDiagonalPx = 0.5 * Math.hypot(profile.videoFrameWidth, profile.videoFrameHeight);
        }
        double exposureNs = predictedExposureNs(preview, controller);
        if (focalPx <= 0 || exposureNs <= 0) {
            hide();
            return;
        }
        double blur = OrbitCaptureMath.predictedBlurPx(exposureNs * 1.0e-9, focalPx, halfDiagonalPx, peakTilt, 0.0, peakRoll);
        boolean warn = blur > OrbitCaptureMath.BLUR_WARNING_PX;
        TextView v = ensureView();
        v.setText(String.format(Locale.US, mainActivity.getString(warn ? R.string.orbit_blur_warning : R.string.orbit_blur_ok), blur));
        v.setBackgroundColor(warn ? 0xC0C62828 : 0x80000000);
        v.setRotation(preview.getUIRotation());
        v.setVisibility(View.VISIBLE);
    }

    /** Exposure the recording uses (or will use) when the orbit lock applies its cap. */
    private double predictedExposureNs(Preview preview, CameraController controller) {
        OrbitLockReport report = preview.getOrbitLockReport();
        if (preview.isVideoRecording() && report != null && report.applied && report.lockedExposureNs != null) {
            return report.lockedExposureNs;
        }
        if (!controller.captureResultHasExposureTime()) return -1;
        double exposure = controller.captureResultExposureTime();
        if (preview.isVideoRecording()) return exposure;
        PreferenceHandler prefs = mainActivity.getApplicationInterface().getPrefs();
        long cap = prefs.getOrbitMaxExposureNs();
        if (prefs.isIMURecordingEnabled() && prefs.isOrbitCaptureLockEnabled() && cap > 0) {
            exposure = Math.min(exposure, cap);
        }
        return exposure;
    }

    private void hide() {
        if (view != null && view.getVisibility() != View.GONE) view.setVisibility(View.GONE);
    }

    private TextView ensureView() {
        if (view != null) return view;
        View anchor = mainActivity.findViewById(R.id.preview);
        ViewGroup root = (ViewGroup) anchor.getParent();
        view = new TextView(mainActivity);
        view.setTextColor(Color.WHITE);
        view.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        view.setGravity(Gravity.CENTER);
        int pad = (int) (6 * mainActivity.getResources().getDisplayMetrics().density);
        view.setPadding(2 * pad, pad, 2 * pad, pad);
        RelativeLayout.LayoutParams lp = new RelativeLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.addRule(RelativeLayout.CENTER_HORIZONTAL);
        lp.addRule(RelativeLayout.ALIGN_PARENT_TOP);
        lp.topMargin = 4 * pad;
        root.addView(view, lp);
        return view;
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
    }
}

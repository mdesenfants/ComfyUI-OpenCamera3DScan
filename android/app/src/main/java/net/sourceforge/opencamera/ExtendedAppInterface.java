package net.sourceforge.opencamera;

import android.app.AlertDialog;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.hardware.Sensor;
import android.net.ConnectivityManager;
import android.net.NetworkInfo;
import android.net.Uri;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.util.Pair;
import android.view.View;
import android.widget.ImageButton;

import androidx.annotation.RequiresApi;

import com.googleresearch.capturesync.PhaseAlignController;
import com.googleresearch.capturesync.SoftwareSyncController;
import com.googleresearch.capturesync.softwaresync.phasealign.PeriodCalculator;
import com.googleresearch.capturesync.softwaresync.phasealign.PhaseConfig;

import net.sourceforge.opencamera.cameracontroller.CameraController;
import net.sourceforge.opencamera.cameracontroller.YuvImageUtils;
import net.sourceforge.opencamera.preview.Preview;
import net.sourceforge.opencamera.preview.VideoProfile;
import net.sourceforge.opencamera.recsync.SoftwareSyncHelper;
import net.sourceforge.opencamera.sensorlogging.FlashController;
import net.sourceforge.opencamera.sensorlogging.CaptureFailureCodes;
import net.sourceforge.opencamera.sensorlogging.CapturePackageExporter;
import net.sourceforge.opencamera.sensorlogging.CaptureSessionSnapshot;
import net.sourceforge.opencamera.sensorlogging.RawSensorInfo;
import net.sourceforge.opencamera.sensorlogging.VideoFrameInfo;
import net.sourceforge.opencamera.sensorlogging.VideoPhaseInfo;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.io.InputStream;
import java.io.File;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.Date;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.BlockingQueue;

/**
 * Extended implementation of ApplicationInterface, adds raw sensor recording layer and RecSync
 * controls to the interface.
 */
public class ExtendedAppInterface extends MyApplicationInterface {
    private static final String TAG = "ExtendedAppInterface";

    private final RawSensorInfo mRawSensorInfo;
    private final FlashController mFlashController;
    private final MainActivity mMainActivity;
    private final YuvImageUtils mYuvUtils;
    private final PreferenceHandler mPrefs;
    // OpenCamera3D capture session state, confined to the UI thread. The exporter only ever sees
    // the immutable snapshot frozen in stoppingVideo()/finishedVideo().
    private CaptureSessionSnapshot.Builder mSessionBuilder = null;
    private CaptureSessionSnapshot mPendingSnapshot = null;
    private VideoFrameInfo mSessionFrameInfo = null;

    private SoftwareSyncController mSoftwareSyncController;
    private SoftwareSyncHelper mSoftwareSyncHelper;
    private PhaseAlignController mPhaseAlignController;
    private PeriodCalculator mPeriodCalculator;
    private BroadcastReceiver mConnectionStatusChecker = null;

    ExtendedAppInterface(MainActivity mainActivity, Bundle savedInstanceState) {
        super(mainActivity, savedInstanceState);
        mRawSensorInfo = mainActivity.getRawSensorInfoManager();
        mMainActivity = mainActivity;
        mFlashController = new FlashController(mainActivity);
        // We create it only once here (not during the video) as it is a costly operation
        // (instantiates RenderScript object)
        mYuvUtils = new YuvImageUtils(mainActivity);
        mPrefs = new PreferenceHandler(mainActivity);
    }

    private PhaseConfig getDefaultPhaseConfig() {
        PhaseConfig phaseConfig;
        try {
            InputStream inputStream = mMainActivity.getResources().openRawResource(R.raw.default_phaseconfig);
            byte[] buffer = new byte[inputStream.available()];
            // noinspection ResultOfMethodCallIgnored
            inputStream.read(buffer);
            inputStream.close();
            JSONObject json = new JSONObject(new String(buffer, StandardCharsets.UTF_8));
            phaseConfig = PhaseConfig.parseFromJSON(json);
        } catch (JSONException | IOException e) {
            throw new IllegalArgumentException("Error parsing default phase config file: ", e);
        }
        return phaseConfig;
    }

    /**
     * Creates an unprepared {@link VideoFrameInfo} with the current preferences.
     *
     * @return the created {@link VideoFrameInfo}.
     */
    public VideoFrameInfo setupFrameInfo() {
        boolean synchronizedImu = canRecordSynchronizedImu();
        return new VideoFrameInfo(
                getLastVideoDate(),
                mMainActivity,
                synchronizedImu,
                mPrefs.isEnableRecSyncEnabled(),
                synchronizedImu && mPrefs.isSaveFramesEnabled(),
                getVideoPhaseInfoReporter()
        );
    }

    private boolean canRecordSynchronizedImu() {
        if (!mPrefs.isIMURecordingEnabled() || !mPrefs.isAccelEnabled()
                || !mPrefs.isGyroEnabled()) {
            return false;
        }
        if (!useCamera2() || mMainActivity.getPreview() == null
                || mMainActivity.getPreview().getCameraController() == null) {
            return false;
        }
        return mMainActivity.getPreview().getCameraController().supportsVideoImuSync()
                && mRawSensorInfo.isSensorAvailable(Sensor.TYPE_ACCELEROMETER)
                && mRawSensorInfo.isSensorAvailable(Sensor.TYPE_GYROSCOPE);
    }

    public FlashController getFlashController() {
        return mFlashController;
    }

    public SoftwareSyncController getSoftwareSyncController() {
        return mSoftwareSyncController;
    }

    public SoftwareSyncHelper getSoftwareSyncUtils() {
        return mSoftwareSyncHelper;
    }

    public YuvImageUtils getYuvUtils() {
        return mYuvUtils;
    }

    public BlockingQueue<VideoPhaseInfo> getVideoPhaseInfoReporter() {
        return mMainActivity.getPreview().getVideoPhaseInfoReporter();
    }

    /**
     * Provides the current leader-client status of RecSync.
     *
     * @return a string describing the current status.
     */
    public String getSyncStatusText() {
        return mSoftwareSyncController.getSyncStatus();
    }

    /**
     * Provides the current phase error from RecSync.
     *
     * @return a {@link Pair} describing the current phase error if RecSync is running, or null
     * otherwise.
     */
    public Pair<String, Boolean> getPhaseErrorText() {
        return isSoftwareSyncRunning() ? mPhaseAlignController.getPhaseError() : null;
    }

    public PreferenceHandler getPrefs() {
        return mPrefs;
    }

    @Override
    void onDestroy() {
        mYuvUtils.close();
        stopSoftwareSync();
        super.onDestroy();
    }

    public void cameraOpened() {
        if (isSoftwareSyncRunning()) {
            if (mSoftwareSyncController.isVideoPreparationNeeded()) {
                mSoftwareSyncHelper.prepareVideoRecording();
            }

            // Should be at the end of this method as it may close the camera
            final Runnable applySettingsRunnable = mSoftwareSyncHelper.getApplySettingsRunnable();
            if (applySettingsRunnable != null) {
                applySettingsRunnable.run();
            }
        }
    }

    @Override
    public void cameraClosed() {
        if (isSoftwareSyncRunning()) mPhaseAlignController.stopAlign();
        super.cameraClosed();
    }

    @Override
    public void startingVideo() {
        if (MyDebug.LOG) {
            Log.d(TAG, "starting video");
        }

        beginCaptureSession();

        if (mSessionBuilder.telemetryRecorded) {
            // Extracting sample rates from shared preferences
            try {
                mMainActivity.getPreview().showToast("Starting video with IMU recording...", true);
                startImu(mPrefs.isAccelEnabled(), mPrefs.isGyroEnabled(), mPrefs.isMagneticEnabled(), mLastVideoDate);
                // TODO: add message to strings.xml
            } catch (NumberFormatException e) {
                if (MyDebug.LOG) {
                    Log.e(TAG, "Failed to retrieve the sample rate preference value");
                    e.printStackTrace();
                }
            }
            if (!mRawSensorInfo.isRecording()) {
                mSessionBuilder.telemetryRecorded = false;
                mSessionBuilder.addStartWarning(CaptureFailureCodes.SENSOR_REGISTRATION_FAILED);
                mMainActivity.getPreview().showToast(null,
                        "IMU recording failed to start; this capture will be video-only.");
            }
        }

        if (getVideoFlashPref()) {
            try {
                mFlashController.startRecording(mLastVideoDate);
            } catch (IOException e) {
                Log.e(TAG, "Failed to start flash controller");
                e.printStackTrace();
            }
        }

        super.startingVideo();

        if (isSoftwareSyncRunning() && !mSoftwareSyncController.isLeader()) {
            ImageButton view = mMainActivity.findViewById(R.id.take_photo);
            view.setImageResource(R.drawable.ic_empty);
            view.setContentDescription(getContext().getResources().getString(R.string.do_nothing));
        }
    }

    @Override
    public void startedVideo() {
        super.startedVideo();
        if (isSoftwareSyncRunning()) {
            View pauseVideoButton = mMainActivity.findViewById(R.id.pause_video);
            pauseVideoButton.setVisibility(View.GONE);
            View takePhotoVideoButton = mMainActivity.findViewById(R.id.take_photo_when_video_recording);
            takePhotoVideoButton.setVisibility(View.GONE);
        }
    }

    @Override
    public void stoppingVideo() {
        if (MyDebug.LOG) {
            Log.d(TAG, "stopping video");
        }
        // Read the stabilization actually applied while the capture session is still open.
        captureStabilizationState();
        if (mRawSensorInfo.isRecording()) {
            mRawSensorInfo.stopRecording();
            freezeSensorState();
            mRawSensorInfo.disableSensors();

            // TODO: add message to strings.xml
            mMainActivity.getPreview().showToast("Stopping video with IMU recording...", true);
        } else {
            freezeSensorState();
        }
        if (mSessionBuilder != null) {
            mPendingSnapshot = mSessionBuilder.build();
            mSessionBuilder = null;
        }

        if (mFlashController.isRecording()) {
            mFlashController.stopRecording();
        }

        super.stoppingVideo();

        if (isSoftwareSyncRunning() && !mSoftwareSyncController.isLeader()) {
            ImageButton view = mMainActivity.findViewById(R.id.take_photo);
            view.setImageResource(R.drawable.ic_empty);
            view.setContentDescription(mMainActivity.getResources().getString(R.string.do_nothing));
            view.setTag(R.drawable.ic_empty); // for testing
        }
    }

    public void finishedVideo() {
        if (MyDebug.LOG) {
            Log.d(TAG, "finished video");
        }

        File completedVideo = getLastVideoFile();
        Uri completedVideoUri = getLastVideoUri();
        CaptureSessionSnapshot snapshot = mPendingSnapshot;
        if (snapshot == null) {
            // stoppingVideo() was skipped (e.g. recording error); freeze whatever is known.
            if (mSessionBuilder == null) beginCaptureSession();
            if (mRawSensorInfo.isRecording()) {
                mRawSensorInfo.stopRecording();
                mRawSensorInfo.disableSensors();
            }
            mSessionBuilder.telemetryRecorded = false;
            if (mSessionBuilder.requestedSynchronized) {
                mSessionBuilder.addStartWarning(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
            }
            snapshot = mSessionBuilder.build();
        }
        VideoFrameInfo frameInfo = mSessionFrameInfo;
        mPendingSnapshot = null;
        mSessionBuilder = null;
        mSessionFrameInfo = null;
        // Null for MediaStore/SAF output: the exporter resolves the provider display name.
        String filename = completedVideo != null ? completedVideo.getName() : null;
        CapturePackageExporter.exportAsync(
                mMainActivity,
                snapshot,
                frameInfo,
                completedVideo,
                completedVideoUri,
                filename
        );

        // Prepare to the next recording
        if (isSoftwareSyncRunning() && mSoftwareSyncController.isVideoPreparationNeeded()
                && !mMainActivity.isAppPaused() && !mMainActivity.isSettingsActive()) {
            mSoftwareSyncHelper.prepareVideoRecording();
        }
    }

    public void onFrameInfoRecordingFailed() {
        mMainActivity.getPreview().showToast(null, "Couldn't write frame timestamps");
    }

    /**
     * OpenCamera3D capture mode: electronic video stabilization warps frames relative to the IMU,
     * so it is never requested while synchronized IMU capture is enabled (OIS is also requested
     * OFF by CameraController2). The actual modes are recorded in the manifest.
     */
    @Override
    public boolean getVideoStabilizationPref() {
        if (mPrefs != null && mPrefs.isIMURecordingEnabled()) {
            return false;
        }
        return super.getVideoStabilizationPref();
    }

    /** Starts a new mutable session description; called on the UI thread when recording starts. */
    private void beginCaptureSession() {
        CaptureSessionSnapshot.Builder b = new CaptureSessionSnapshot.Builder();
        b.createdUnixMs = System.currentTimeMillis();
        b.androidVersion = Build.VERSION.RELEASE;
        b.apiLevel = Build.VERSION.SDK_INT;
        b.deviceManufacturer = Build.MANUFACTURER;
        b.deviceModel = Build.MODEL;
        try {
            b.appVersion = mMainActivity.getPackageManager()
                    .getPackageInfo(mMainActivity.getPackageName(), 0).versionName;
        } catch (Exception e) {
            Log.e(TAG, "Unable to read app version", e);
        }
        b.requestedSynchronized = mPrefs.isIMURecordingEnabled();
        b.camera2Api = useCamera2();
        Preview preview = mMainActivity.getPreview();
        CameraController controller = preview == null ? null : preview.getCameraController();
        b.cameraTimestampSourceRealtime = controller == null ? null : controller.supportsVideoImuSync();
        if (preview != null) {
            b.cameraId = preview.getCameraId();
            VideoProfile profile = preview.getVideoProfile();
            b.videoWidth = profile.videoFrameWidth;
            b.videoHeight = profile.videoFrameHeight;
            b.nominalFps = profile.videoFrameRate;
            b.captureRateFps = profile.videoCaptureRate;
            // The frame info writer for this recording is created before startingVideo().
            mSessionFrameInfo = preview.getVideoFrameInfoWriter();
            b.calibration = preview.getStaticCalibration();
            b.orbitLock = preview.getOrbitLockReport();
            b.orientationHintDegrees = preview.getVideoOrientationHintDegrees();
        }
        b.requestedFps = getVideoFPSPref();
        b.stabilizationDisabledForCapture = b.requestedSynchronized;
        b.videoStabilizationRequested = getVideoStabilizationPref();
        b.videoStabilizationControllable = controller != null && controller.canDisableVideoStabilization();
        b.opticalStabilizationControllable = controller != null && controller.canDisableOpticalStabilization();

        boolean synchronizedImu = canRecordSynchronizedImu();
        if (b.requestedSynchronized && !synchronizedImu) {
            if (!b.camera2Api || !Boolean.TRUE.equals(b.cameraTimestampSourceRealtime)) {
                b.addStartWarning(CaptureFailureCodes.CAMERA_TIMESTAMP_SOURCE_NOT_REALTIME);
            }
            if (!mPrefs.isAccelEnabled() || !mPrefs.isGyroEnabled()
                    || !mRawSensorInfo.isSensorAvailable(Sensor.TYPE_ACCELEROMETER)
                    || !mRawSensorInfo.isSensorAvailable(Sensor.TYPE_GYROSCOPE)) {
                b.addStartWarning(CaptureFailureCodes.SENSOR_MISSING_OR_UNAVAILABLE);
            }
            if (b.startWarnings.isEmpty()) {
                b.addStartWarning(CaptureFailureCodes.SENSOR_MISSING_OR_UNAVAILABLE);
            }
            if (preview != null) {
                preview.showToast(null,
                        "Synchronized IMU unavailable; continuing as video-only. No telemetry will be packaged.");
            }
        }
        if (b.requestedSynchronized && synchronizedImu && mSessionFrameInfo == null) {
            synchronizedImu = false;
            b.addStartWarning(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
        }
        b.telemetryRecorded = b.requestedSynchronized && synchronizedImu;
        mSessionBuilder = b;
        mPendingSnapshot = null;
    }

    private void captureStabilizationState() {
        if (mSessionBuilder == null) return;
        CameraController controller = mMainActivity.getPreview() == null
                ? null : mMainActivity.getPreview().getCameraController();
        if (controller == null) return;
        String video = controller.getCaptureResultVideoStabilizationMode();
        String optical = controller.getCaptureResultOpticalStabilizationMode();
        mSessionBuilder.videoStabilizationMode = video != null ? video
                : controller.getVideoStabilization() ? "requested_on" : "requested_off";
        mSessionBuilder.opticalStabilizationMode = optical != null ? optical : "unknown";
    }

    private void freezeSensorState() {
        if (mSessionBuilder == null) return;
        boolean recorded = mSessionBuilder.telemetryRecorded;
        mSessionBuilder.sensors.put(CaptureSessionSnapshot.ACCELEROMETER,
                mRawSensorInfo.describeSensor(Sensor.TYPE_ACCELEROMETER, recorded && mPrefs.isAccelEnabled()));
        mSessionBuilder.sensors.put(CaptureSessionSnapshot.GYROSCOPE,
                mRawSensorInfo.describeSensor(Sensor.TYPE_GYROSCOPE, recorded && mPrefs.isGyroEnabled()));
        if (recorded) {
            Map<Integer, File> files = mRawSensorInfo.getLastSensorFilesMap();
            File accel = files.get(Sensor.TYPE_ACCELEROMETER);
            File gyro = files.get(Sensor.TYPE_GYROSCOPE);
            if (accel != null) mSessionBuilder.sensorFiles.put(CaptureSessionSnapshot.ACCELEROMETER, accel);
            if (gyro != null) mSessionBuilder.sensorFiles.put(CaptureSessionSnapshot.GYROSCOPE, gyro);
        }
    }

    public void startImu(boolean wantAccel, boolean wantGyro, boolean wantMagnetic, Date currentDate) {
        if (wantAccel) {
            int accelSampleRate = mPrefs.getSensorSampleRate(PreferenceKeys.AccelSampleRatePreferenceKey);
            if (!mRawSensorInfo.enableSensor(Sensor.TYPE_ACCELEROMETER, accelSampleRate)) {
                mMainActivity.getPreview().showToast(null, "Accelerometer unavailable");
            }
        }
        if (wantGyro) {
            int gyroSampleRate = mPrefs.getSensorSampleRate(PreferenceKeys.GyroSampleRatePreferenceKey);
            if (!mRawSensorInfo.enableSensor(Sensor.TYPE_GYROSCOPE, gyroSampleRate)) {
                mMainActivity.getPreview().showToast(null, "Gyroscope unavailable");
            }
        }
        if (wantMagnetic) {
            int magneticSampleRate = mPrefs.getSensorSampleRate(PreferenceKeys.MagneticSampleRatePreferenceKey);
            if (!mRawSensorInfo.enableSensor(Sensor.TYPE_MAGNETIC_FIELD, magneticSampleRate)) {
                mMainActivity.getPreview().showToast(null, "Magnetometer unavailable");
            }
        }

        //mRawSensorInfo.startRecording(mMainActivity, mLastVideoDate, get Pref(), getAccelPref())
        Map<Integer, Boolean> wantSensorRecordingMap = new HashMap<>();
        wantSensorRecordingMap.put(Sensor.TYPE_ACCELEROMETER, mPrefs.isAccelEnabled());
        wantSensorRecordingMap.put(Sensor.TYPE_GYROSCOPE, mPrefs.isGyroEnabled());
        wantSensorRecordingMap.put(Sensor.TYPE_MAGNETIC_FIELD, mPrefs.isMagneticEnabled());
        mRawSensorInfo.startRecording(mMainActivity, currentDate, wantSensorRecordingMap);
    }

    /**
     * Starts RecSync by instantiating a {@link SoftwareSyncController}. If one is already running
     * then it is closed and a new one is initialized.
     * <p>
     * Starts pick Wi-Fi activity if neither Wi-Fi nor hotspot is enabled.
     */
    @RequiresApi(api = Build.VERSION_CODES.N)
    public void startSoftwareSync() {
        // Start softwaresync, close it first if it's already running.
        if (isSoftwareSyncRunning()) {
            stopSoftwareSync();
        } else {
            mPhaseAlignController = new PhaseAlignController(getDefaultPhaseConfig(), mMainActivity,
                    mMainActivity.getPreview(), mMainActivity.getRecSyncToastBoxer());
            mPeriodCalculator = new PeriodCalculator(mMainActivity, mMainActivity.getPreview(),
                    mMainActivity.getRecSyncToastBoxer());
        }

        try {
            mSoftwareSyncController =
                    new SoftwareSyncController(mMainActivity, mPhaseAlignController, mPeriodCalculator);
        } catch (IllegalStateException e) {
            // Wi-Fi and hotspot are disabled.
            Log.e(TAG, "Couldn't start SoftwareSync: Wi-Fi and hotspot are disabled.");
            disableRecSyncSetting();
            showSimpleAlert("Cannot start RecSync", "Enable either Wi-Fi or hotspot for RecSync to be able to start.");
            return;
        }

        // Listen for wifi or hotpot status changes.
        IntentFilter intentFilter = new IntentFilter();
        if (mSoftwareSyncController.isLeader()) {
            // Need to get WIFI_AP_STATE_CHANGED_ACTION hidden in WiFiManager.
            String action;
            WifiManager wifiManager = (WifiManager) mMainActivity.getApplicationContext().getSystemService(Context.WIFI_SERVICE);
            try {
                Field field = wifiManager.getClass().getDeclaredField("WIFI_AP_STATE_CHANGED_ACTION");
                action = (String) field.get(wifiManager);
            } catch (NoSuchFieldException | IllegalAccessException e) {
                throw new IllegalStateException("Cannot get WIFI_AP_STATE_CHANGED_ACTION value from WifiManager.", e);
            }
            intentFilter.addAction(action);
            mConnectionStatusChecker = new HotspotStatusChecker();
        } else {
            intentFilter.addAction(ConnectivityManager.CONNECTIVITY_ACTION);
            mConnectionStatusChecker = new WifiStatusChecker();
        }
        mMainActivity.registerReceiver(mConnectionStatusChecker, intentFilter);

        mSoftwareSyncHelper = mSoftwareSyncController.getSoftwareSyncUtils();
    }

    private class HotspotStatusChecker extends BroadcastReceiver {
        private static final String TAG = "HotspotStatusChecker";

        private final int WIFI_AP_STATE_ENABLED;

        HotspotStatusChecker() {
            // Need to get WIFI_AP_STATE_ENABLED hidden in WifiManager
            WifiManager wifiManager = (WifiManager) mMainActivity.getApplicationContext().getSystemService(Context.WIFI_SERVICE);
            try {
                Field field = wifiManager.getClass().getDeclaredField("WIFI_AP_STATE_ENABLED");
                WIFI_AP_STATE_ENABLED = (int) field.get(wifiManager);
            } catch (NoSuchFieldException | IllegalAccessException e) {
                throw new IllegalStateException("Cannot get WIFI_AP_STATE_ENABLED value from WifiManager.", e);
            }
        }

        @Override
        public void onReceive(Context context, Intent intent) {
            int state = intent.getIntExtra(WifiManager.EXTRA_WIFI_STATE, 0);
            if (state != WIFI_AP_STATE_ENABLED) {
                Log.e(TAG, "Hotspot has been stopped, disabling RecSync.");
                disableRecSyncSetting();
                showSimpleAlert("Hotspot was stopped", "Stopping RecSync. Enable either Wi-Fi or hotspot and re-enable RecSync in the settings.");
            }
        }
    }

    private class WifiStatusChecker extends BroadcastReceiver {
        private static final String TAG = "WifiStatusChecker";

        @Override
        public void onReceive(Context context, Intent intent) {
            ConnectivityManager connectivityManager = (ConnectivityManager) context.getApplicationContext().getSystemService(Context.CONNECTIVITY_SERVICE);
            NetworkInfo networkInfo = connectivityManager.getActiveNetworkInfo();
            if (networkInfo == null || networkInfo.getType() != ConnectivityManager.TYPE_WIFI) {
                Log.e(TAG, "Wi-Fi connection has been closed, disabling RecSync.");
                disableRecSyncSetting();
                showSimpleAlert("Wi-Fi was stopped", "Stopping RecSync. Enable either Wi-Fi or hotspot and re-enable RecSync in the settings.");
            }
        }
    }

    private void disableRecSyncSetting() {
        if (!mMainActivity.isCameraInBackground()) {
            mMainActivity.openSettings();
        }
        mPrefs.setEnableRecSync(false);
        stopSoftwareSync(); // Preference wasn't clicked so this won't be triggered
        getDrawPreview().updateSettings(); // Because we cache the enable RecSync setting
    }

    private void showSimpleAlert(String title, String message) {
        AlertDialog.Builder builder = new AlertDialog.Builder(mMainActivity);
        builder.setTitle(title);
        builder.setMessage(message);
        builder.setPositiveButton(android.R.string.ok, null);

        AlertDialog alert = builder.create();
        mMainActivity.showAlert(alert);
    }

    /**
     * Closes {@link SoftwareSyncController} if one is running.
     */
    public void stopSoftwareSync() {
        if (isSoftwareSyncRunning()) {
            mMainActivity.unregisterReceiver(mConnectionStatusChecker);
            mSoftwareSyncHelper = null;
            mConnectionStatusChecker = null;
            mSoftwareSyncController.close();
            mSoftwareSyncController = null;
        }
    }

    /**
     * Whether SoftwareSync is currently running (i.e. {@link SoftwareSyncController} is
     * initialized).
     *
     * @return true if SoftwareSync is currently running, false if it is not.
     */
    public boolean isSoftwareSyncRunning() {
        return mSoftwareSyncController != null;
    }
}

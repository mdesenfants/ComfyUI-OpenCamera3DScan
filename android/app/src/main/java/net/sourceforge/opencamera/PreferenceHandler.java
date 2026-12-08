package net.sourceforge.opencamera;

import android.content.Context;
import android.content.SharedPreferences;
import android.preference.PreferenceManager;
import android.util.Log;

import net.sourceforge.opencamera.sensorlogging.OrbitCaptureMath;

public class PreferenceHandler {
    private static final String TAG = "PreferenceHandler";

    private static final int SENSOR_FREQ_DEFAULT_PREF = 0;

    private final SharedPreferences mSharedPreferences;

    PreferenceHandler(Context context) {
        mSharedPreferences = PreferenceManager.getDefaultSharedPreferences(context);
        SharedPreferences.Editor remediation = mSharedPreferences.edit();
        boolean remediationChanged = false;
        NetworkPreferenceTransition.State remoteState = NetworkPreferenceTransition.remediatedLegacy(
                mSharedPreferences.getBoolean(PreferenceKeys.RemoteRecControlPreferenceKey, false),
                mSharedPreferences.getBoolean(PreferenceKeys.RemoteRecControlOptInPreferenceKey, false));
        if (!remoteState.switchEnabled
                && mSharedPreferences.getBoolean(PreferenceKeys.RemoteRecControlPreferenceKey, false)) {
            remediation.putBoolean(PreferenceKeys.RemoteRecControlPreferenceKey, remoteState.switchEnabled);
            remediation.putBoolean(PreferenceKeys.RemoteRecControlOptInPreferenceKey, remoteState.acknowledged);
            remediationChanged = true;
        }
        NetworkPreferenceTransition.State recSyncState = NetworkPreferenceTransition.remediatedLegacy(
                mSharedPreferences.getBoolean(PreferenceKeys.EnableRecSyncPreferenceKey, false),
                mSharedPreferences.getBoolean(PreferenceKeys.RecSyncOptInPreferenceKey, false));
        if (!recSyncState.switchEnabled
                && mSharedPreferences.getBoolean(PreferenceKeys.EnableRecSyncPreferenceKey, false)) {
            remediation.putBoolean(PreferenceKeys.EnableRecSyncPreferenceKey, recSyncState.switchEnabled);
            remediation.putBoolean(PreferenceKeys.RecSyncOptInPreferenceKey, recSyncState.acknowledged);
            remediationChanged = true;
        }
        if (remediationChanged) {
            remediation.apply();
        }
    }

    public boolean isIMURecordingEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.IMURecordingPreferenceKey, true);
    }

    public boolean isRemoteRecControlEnabled() {
        return NetworkFeatureSafety.remoteRecordingAllowed(
                mSharedPreferences.getBoolean(PreferenceKeys.RemoteRecControlPreferenceKey, false),
                mSharedPreferences.getBoolean(PreferenceKeys.RemoteRecControlOptInPreferenceKey, false));
    }

    public boolean isSaveFramesEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.saveFramesPreferenceKey, false);
    }

    /** OpenCamera3D: meter, then lock exposure/focus/white balance and the 1x lens for IMU video recordings. */
    public boolean isOrbitCaptureLockEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.OrbitCaptureLocksPreferenceKey, true);
    }

    /** OpenCamera3D: exposure-time cap for locked orbit recordings in ns; 0 means no cap. */
    public long getOrbitMaxExposureNs() {
        String value = mSharedPreferences.getString(PreferenceKeys.OrbitMaxExposurePreferenceKey,
                String.valueOf(OrbitCaptureMath.DEFAULT_MAX_EXPOSURE_NS));
        try {
            long ns = value == null ? OrbitCaptureMath.DEFAULT_MAX_EXPOSURE_NS : Long.parseLong(value);
            return Math.max(0L, ns);
        } catch (NumberFormatException exception) {
            return OrbitCaptureMath.DEFAULT_MAX_EXPOSURE_NS;
        }
    }

    public boolean isOrbitBlurIndicatorEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.OrbitBlurIndicatorPreferenceKey, true);
    }

    public boolean isEnableRecSyncEnabled() {
        return NetworkFeatureSafety.recSyncAllowed(
                mSharedPreferences.getBoolean(PreferenceKeys.EnableRecSyncPreferenceKey, false),
                mSharedPreferences.getBoolean(PreferenceKeys.RecSyncOptInPreferenceKey, false));
    }

    public boolean isEnablePhaseAlignmentEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.EnablePhaseAlignmentPreferenceKey, false);
    }

    public boolean isSyncIsoEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.SyncIsoPreferenceKey, false);
    }

    public boolean isSyncWbEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.SyncWbPreferenceKey, false);
    }

    public boolean isSyncFlashEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.SyncFlashPreferenceKey, false);
    }

    public boolean isSyncFormatEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.SyncFormatPreferenceKey, false);
    }

    public boolean isAccelEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.AccelPreferenceKey, true);
    }

    public boolean isGyroEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.GyroPreferenceKey, true);
    }

    public boolean isMagneticEnabled() {
        return mSharedPreferences.getBoolean(PreferenceKeys.MagnetometerPrefKey, true);
    }

    public String getVideoFormat() {
        return mSharedPreferences.getString(PreferenceKeys.VideoFormatPreferenceKey, PreferenceKeys.VideoOutputFormatDefaultPreferenceKey);
    }

    public String getImageFormat() {
        return mSharedPreferences.getString(PreferenceKeys.ImageFormatPreferenceKey, PreferenceKeys.ImageFormatJpegPreferenceKey);
    }

    /**
     * Retrieves gyroscope and accelerometer sample rate preference and converts it to number.
     */
    public int getSensorSampleRate(String prefKey) {
        String sensorSampleRateString = mSharedPreferences.getString(
                prefKey,
                String.valueOf(SENSOR_FREQ_DEFAULT_PREF)
        );
        int sensorSampleRate = SENSOR_FREQ_DEFAULT_PREF;
        try {
            if (sensorSampleRateString != null)
                sensorSampleRate = Integer.parseInt(sensorSampleRateString);
        } catch (NumberFormatException exception) {
            if (MyDebug.LOG)
                Log.e(TAG, "Sample rate invalid format: " + sensorSampleRateString);
        }
        return sensorSampleRate;
    }

    void setEnableRecSync(boolean value) {
        SharedPreferences.Editor editor = mSharedPreferences.edit();
        editor.putBoolean(PreferenceKeys.EnableRecSyncPreferenceKey, value);
        if (!value) {
            editor.putBoolean(PreferenceKeys.RecSyncOptInPreferenceKey, false);
        }
        editor.apply();
    }

    public void setRemoteRecControlAcknowledged(boolean acknowledged) {
        mSharedPreferences.edit()
                .putBoolean(PreferenceKeys.RemoteRecControlOptInPreferenceKey, acknowledged)
                .apply();
    }

    public void setRecSyncAcknowledged(boolean acknowledged) {
        mSharedPreferences.edit()
                .putBoolean(PreferenceKeys.RecSyncOptInPreferenceKey, acknowledged)
                .apply();
    }
}

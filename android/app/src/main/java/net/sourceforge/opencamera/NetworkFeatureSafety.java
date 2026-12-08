/*
 * Public-build network opt-in guards for OpenCamera3D.
 * These helpers ensure an old persisted switch alone cannot expose listeners.
 */
package net.sourceforge.opencamera;

public final class NetworkFeatureSafety {
    private NetworkFeatureSafety() {}

    public static boolean remoteRecordingAllowed(boolean legacySwitchEnabled,
                                                  boolean publicOptInAcknowledged) {
        return legacySwitchEnabled && publicOptInAcknowledged;
    }

    public static boolean recSyncAllowed(boolean legacySwitchEnabled,
                                         boolean publicOptInAcknowledged) {
        return legacySwitchEnabled && publicOptInAcknowledged;
    }

    public static boolean legacySwitchNeedsRemediation(boolean legacySwitchEnabled,
                                                       boolean publicOptInAcknowledged) {
        return legacySwitchEnabled && !publicOptInAcknowledged;
    }
}

package net.sourceforge.opencamera;

import org.junit.Test;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class NetworkFeatureSafetyTest {
    @Test
    public void legacyRemoteSwitchAloneIsNotAllowed() {
        assertFalse(NetworkFeatureSafety.remoteRecordingAllowed(true, false));
    }

    @Test
    public void remoteRecordingRequiresBothSwitchAndAck() {
        assertFalse(NetworkFeatureSafety.remoteRecordingAllowed(false, true));
        assertTrue(NetworkFeatureSafety.remoteRecordingAllowed(true, true));
    }

    @Test
    public void recSyncRequiresBothSwitchAndAck() {
        assertFalse(NetworkFeatureSafety.recSyncAllowed(true, false));
        assertFalse(NetworkFeatureSafety.recSyncAllowed(false, true));
        assertTrue(NetworkFeatureSafety.recSyncAllowed(true, true));
    }

    @Test
    public void persistedLegacySwitchesRequireRemediation() {
        assertTrue(NetworkFeatureSafety.legacySwitchNeedsRemediation(true, false));
        assertFalse(NetworkFeatureSafety.legacySwitchNeedsRemediation(true, true));
        assertFalse(NetworkFeatureSafety.legacySwitchNeedsRemediation(false, false));
    }

}

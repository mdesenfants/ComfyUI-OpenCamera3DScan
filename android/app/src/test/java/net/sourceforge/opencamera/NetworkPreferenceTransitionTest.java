package net.sourceforge.opencamera;

import org.junit.Test;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class NetworkPreferenceTransitionTest {
    @Test
    public void acceptedTransitionPersistSwitchAndAcknowledgement() {
        NetworkPreferenceTransition.State state = NetworkPreferenceTransition.accepted();
        assertTrue(state.switchEnabled);
        assertTrue(state.acknowledged);
    }

    @Test
    public void cancelledTransitionLeavesBothOff() {
        NetworkPreferenceTransition.State state = NetworkPreferenceTransition.cancelled();
        assertFalse(state.switchEnabled);
        assertFalse(state.acknowledged);
    }

    @Test
    public void disabledTransitionClearsSwitchAndAcknowledgement() {
        NetworkPreferenceTransition.State state = NetworkPreferenceTransition.disabled();
        assertFalse(state.switchEnabled);
        assertFalse(state.acknowledged);
    }

    @Test
    public void oldPersistedTrueWithoutAcknowledgementIsRemediatedOff() {
        NetworkPreferenceTransition.State state =
                NetworkPreferenceTransition.remediatedLegacy(true, false);
        assertFalse(state.switchEnabled);
        assertFalse(state.acknowledged);
    }

    @Test
    public void persistedTrueWithAcknowledgementRemainsEnabled() {
        NetworkPreferenceTransition.State state =
                NetworkPreferenceTransition.remediatedLegacy(true, true);
        assertTrue(state.switchEnabled);
        assertTrue(state.acknowledged);
    }
}

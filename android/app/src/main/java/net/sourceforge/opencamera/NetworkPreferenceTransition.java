package net.sourceforge.opencamera;

/** Pure state transitions for the public-build network consent switches. */
public final class NetworkPreferenceTransition {
    public static final class State {
        public final boolean switchEnabled;
        public final boolean acknowledged;

        private State(boolean switchEnabled, boolean acknowledged) {
            this.switchEnabled = switchEnabled;
            this.acknowledged = acknowledged;
        }
    }

    private NetworkPreferenceTransition() {}

    public static State accepted() {
        return new State(true, true);
    }

    public static State cancelled() {
        return new State(false, false);
    }

    public static State disabled() {
        return new State(false, false);
    }

    public static State remediatedLegacy(boolean switchEnabled, boolean acknowledged) {
        if (switchEnabled && !acknowledged) {
            return cancelled();
        }
        return new State(switchEnabled, acknowledged);
    }
}

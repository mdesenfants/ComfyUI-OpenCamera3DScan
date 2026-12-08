package net.sourceforge.opencamera;

/** Public-build network feature policy; remote RPC is disabled for safety. */
public final class PublicBuildNetworkGate {
    private PublicBuildNetworkGate() {}

    public static boolean isRemoteRpcEnabled() {
        return false;
    }
}

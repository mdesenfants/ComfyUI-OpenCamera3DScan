package net.sourceforge.opencamera;

import org.junit.Test;

import static org.junit.Assert.assertFalse;

public class PublicBuildNetworkGateTest {
    @Test
    public void publicBuildDoesNotAllowRemoteRpcListener() {
        assertFalse(PublicBuildNetworkGate.isRemoteRpcEnabled());
    }
}

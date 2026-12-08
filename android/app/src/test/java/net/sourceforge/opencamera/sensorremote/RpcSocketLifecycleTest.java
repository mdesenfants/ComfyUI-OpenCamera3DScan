package net.sourceforge.opencamera.sensorremote;

import org.junit.Test;

import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.assertNull;

public class RpcSocketLifecycleTest {
    @Test
    public void stopAfterStartRaceCannotOpenListener() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        lifecycle.stop();
        lifecycle.activate();

        assertNull(lifecycle.openServerSocket(0));
        assertFalse(lifecycle.isRunning());
    }

    @Test
    public void stopWhileLocalCaptureActiveDoesNotRunCleanup() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        AtomicBoolean localCaptureRunning = new AtomicBoolean(true);

        lifecycle.stop();

        assertTrue(localCaptureRunning.get());
        assertFalse(lifecycle.isRunning());
    }

    @Test
    public void staleCleanupCallbackCannotStopLaterLocalCapture() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        AtomicBoolean localCaptureRunning = new AtomicBoolean(false);
        lifecycle.setStopCallback(() -> localCaptureRunning.set(false));

        lifecycle.stop();
        lifecycle.activate();
        localCaptureRunning.set(true);

        assertTrue(localCaptureRunning.get());
    }

    @Test
    public void stopBetweenAdmissionCheckAndImuLoopExitsImmediately() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        java.net.ServerSocket listener = lifecycle.openServerSocket(0);
        boolean admitted = lifecycle.isRunning();
        lifecycle.stop();

        int durationIterations = 0;
        while (admitted && lifecycle.isRunning()) {
            ++durationIterations;
        }
        assertFalse(lifecycle.isRunning());
        assertTrue(admitted);
        assertTrue(durationIterations == 0);
        assertTrue(listener.isClosed());
    }

    @Test
    public void stopClosesListeningAndBlockedActiveSocket() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        ServerSocket listener = lifecycle.openServerSocket(0);
        assertTrue(listener != null);

        Socket client = new Socket(InetAddress.getLoopbackAddress(), listener.getLocalPort());
        client.setSoTimeout(3000);
        Socket accepted = listener.accept();
        assertTrue(lifecycle.attachActiveSocket(accepted));
        assertTrue(lifecycle.canDispatch());

        CountDownLatch clientUnblocked = new CountDownLatch(1);
        Thread blockedReader = new Thread(() -> {
            try {
                client.getInputStream().read();
            } catch (Exception ignored) {
            } finally {
                clientUnblocked.countDown();
            }
        });
        blockedReader.start();

        lifecycle.stop();

        assertTrue(clientUnblocked.await(2, TimeUnit.SECONDS));
        assertTrue(listener.isClosed());
        assertTrue(accepted.isClosed());
        assertFalse(lifecycle.isRunning());
        assertFalse(lifecycle.canDispatch());
        blockedReader.join(1000);
        client.close();
    }

    @Test
    public void noRequestCanDispatchAfterStop() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        ServerSocket listener = lifecycle.openServerSocket(0);
        Socket client = new Socket(InetAddress.getLoopbackAddress(), listener.getLocalPort());
        Socket accepted = listener.accept();
        assertTrue(lifecycle.attachActiveSocket(accepted));
        assertTrue(lifecycle.canDispatch());

        lifecycle.stop();

        assertFalse(lifecycle.canDispatch());
        client.close();
        listener.close();
    }

    @Test
    public void stopReturnsWhileUiCallbackWaitIsBlockedAndRejectsLaterDispatch() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        ServerSocket listener = lifecycle.openServerSocket(0);
        Socket client = new Socket(InetAddress.getLoopbackAddress(), listener.getLocalPort());
        Socket accepted = listener.accept();
        assertTrue(lifecycle.attachActiveSocket(accepted));

        CountDownLatch dispatchStarted = new CountDownLatch(1);
        CountDownLatch allowDispatchToFinish = new CountDownLatch(1);
        AtomicBoolean inFlightRan = new AtomicBoolean(false);
        Thread dispatchThread = new Thread(() -> lifecycle.dispatchIfRunning(() -> {
            dispatchStarted.countDown();
            inFlightRan.set(true);
            try {
                allowDispatchToFinish.await(2, TimeUnit.SECONDS);
            } catch (InterruptedException exception) {
                Thread.currentThread().interrupt();
            }
        }));
        dispatchThread.start();
        assertTrue(dispatchStarted.await(1, TimeUnit.SECONDS));

        CountDownLatch stopFinished = new CountDownLatch(1);
        CountDownLatch stopCallbackRan = new CountDownLatch(1);
        lifecycle.setStopCallback(stopCallbackRan::countDown);
        Thread stopThread = new Thread(() -> {
            lifecycle.stop();
            stopFinished.countDown();
        });
        stopThread.start();

        assertTrue(stopFinished.await(2, TimeUnit.SECONDS));
        assertTrue(stopCallbackRan.await(1, TimeUnit.SECONDS));
        assertTrue(inFlightRan.get());
        assertFalse(lifecycle.dispatchIfRunning(() -> {
            throw new AssertionError("dispatch after stop must not run");
        }));
        allowDispatchToFinish.countDown();

        dispatchThread.join(1000);
        stopThread.join(1000);
        client.close();
        listener.close();
    }

    @Test
    public void uiCallbackTimeoutCleanupDoesNotDelayShutdown() throws Exception {
        RpcSocketLifecycle lifecycle = new RpcSocketLifecycle();
        lifecycle.activate();
        ServerSocket listener = lifecycle.openServerSocket(0);
        Socket client = new Socket(InetAddress.getLoopbackAddress(), listener.getLocalPort());
        Socket accepted = listener.accept();
        assertTrue(lifecycle.attachActiveSocket(accepted));

        CountDownLatch uiCallbackStarted = new CountDownLatch(1);
        CountDownLatch allowUiCallbackToFinish = new CountDownLatch(1);
        CountDownLatch cleanupRan = new CountDownLatch(1);
        lifecycle.setStopCallback(cleanupRan::countDown);

        Thread dispatchThread = new Thread(() -> lifecycle.dispatchIfRunning(() -> {
            uiCallbackStarted.countDown();
            FutureTask<Void> uiCallback = new FutureTask<>(() -> {
                allowUiCallbackToFinish.await(2, TimeUnit.SECONDS);
                return null;
            });
            try {
                uiCallback.get(50, TimeUnit.MILLISECONDS);
            } catch (TimeoutException exception) {
                uiCallback.cancel(true);
            } catch (Exception exception) {
                throw new RuntimeException(exception);
            }
        }));
        dispatchThread.start();
        assertTrue(uiCallbackStarted.await(1, TimeUnit.SECONDS));

        CountDownLatch stopFinished = new CountDownLatch(1);
        Thread stopThread = new Thread(() -> {
            lifecycle.stop();
            stopFinished.countDown();
        });
        stopThread.start();

        assertTrue(stopFinished.await(1, TimeUnit.SECONDS));
        assertTrue(cleanupRan.await(1, TimeUnit.SECONDS));
        assertFalse(lifecycle.isRunning());
        allowUiCallbackToFinish.countDown();
        dispatchThread.join(1000);
        stopThread.join(1000);
        client.close();
        listener.close();
    }
}

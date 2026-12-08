package net.sourceforge.opencamera.sensorremote;

import java.io.IOException;
import java.net.ServerSocket;
import java.net.Socket;

/**
 * Owns RPC listening and active sockets so stop() closes them promptly and cannot race a start.
 */
public final class RpcSocketLifecycle {
    private volatile boolean mEnabled;
    private volatile boolean mRunning;
    private boolean mStopped;
    private ServerSocket mListeningSocket;
    private Socket mActiveSocket;
    private int mDispatchesInFlight;
    private Runnable mStopCallback;

    public synchronized void activate() {
        if (!mStopped) {
            mEnabled = true;
        }
    }

    public synchronized boolean isRunning() {
        return mEnabled && mRunning;
    }

    public synchronized boolean canDispatch() {
        return isRunning()
                && mActiveSocket != null
                && !mActiveSocket.isClosed()
                && mActiveSocket.isConnected();
    }

    public synchronized ServerSocket openServerSocket(int port) throws IOException {
        if (!mEnabled || mStopped) {
            return null;
        }
        ServerSocket socket = new ServerSocket(port);
        socket.setReuseAddress(true);
        mListeningSocket = socket;
        mRunning = true;
        return socket;
    }

    public synchronized boolean attachActiveSocket(Socket socket) {
        if (!isRunning()) {
            closeQuietly(socket);
            return false;
        }
        mActiveSocket = socket;
        return true;
    }

    public synchronized void detachActiveSocket(Socket socket) {
        if (mActiveSocket == socket) {
            mActiveSocket = null;
        }
    }

    public boolean dispatchIfRunning(Runnable dispatch) {
        synchronized (this) {
            if (!canDispatchInternal()) {
                return false;
            }
            ++mDispatchesInFlight;
        }
        try {
            dispatch.run();
            return true;
        } finally {
            synchronized (this) {
                --mDispatchesInFlight;
            }
        }
    }

    private boolean canDispatchInternal() {
        return mEnabled
                && mRunning
                && mActiveSocket != null
                && !mActiveSocket.isClosed()
                && mActiveSocket.isConnected();
    }

    public synchronized int getDispatchesInFlight() {
        return mDispatchesInFlight;
    }

    public synchronized void setStopCallback(Runnable stopCallback) {
        mStopCallback = stopCallback;
    }

    public void stop() {
        Runnable callback;
        synchronized (this) {
            mEnabled = false;
            mRunning = false;
            mStopped = true;
            closeQuietly(mActiveSocket);
            mActiveSocket = null;
            closeQuietly(mListeningSocket);
            mListeningSocket = null;
            callback = mStopCallback;
        }
        if (callback != null) {
            callback.run();
        }
    }

    private static void closeQuietly(ServerSocket socket) {
        if (socket != null) {
            try {
                socket.close();
            } catch (IOException ignored) {
            }
        }
    }

    private static void closeQuietly(Socket socket) {
        if (socket != null) {
            try {
                socket.close();
            } catch (IOException ignored) {
            }
        }
    }
}

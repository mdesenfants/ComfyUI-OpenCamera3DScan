package net.sourceforge.opencamera.sensorlogging;

import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.util.Log;

import com.googleresearch.capturesync.SoftwareSyncController;
import com.googleresearch.capturesync.softwaresync.SoftwareSyncBase;

import net.sourceforge.opencamera.ExtendedAppInterface;
import net.sourceforge.opencamera.MainActivity;
import net.sourceforge.opencamera.MyDebug;
import net.sourceforge.opencamera.StorageUtils;
import net.sourceforge.opencamera.StorageUtilsWrapper;
import net.sourceforge.opencamera.cameracontroller.YuvImageUtils;
import net.sourceforge.opencamera.preview.Preview;

import java.io.BufferedWriter;
import java.io.Closeable;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Handles frame images and timestamps saving during video recording,
 * sequential Executor is used to queue saving tasks in the background thread.
 * Images get saved every EVERY_N_FRAME-th time if shouldSaveFrame is true
 */
public class VideoFrameInfo implements Closeable {
    private final static String TAG = "FrameInfo";
    private final static String UNSYNCED_TIMESTAMP_FILE_SUFFIX = "_imu_timestamps";
    private final static String SYNCED_TIMESTAMP_FILE_SUFFIX = "_recsync";
    /*
    Value used to save frames for debugging and matching frames with video
    TODO: in future versions make sure this value is big enough not to cause frame rate drop / buffer allocation problems on devices other than already tested
    */
    private final static int EVERY_N_FRAME = 60;
    private final static int PHASE_CALC_N_FRAMES = 60;

    //Sequential executor for frame and timestamps saving queue
    private final ExecutorService frameProcessor = Executors.newSingleThreadExecutor();
    private final Date mVideoDate;
    private final StorageUtilsWrapper mStorageUtils;
    private final ExtendedAppInterface mAppInterface;
    private final boolean mShouldSaveUnsyncedTimestamps;
    private final boolean mShouldSaveSyncedTimestamps;
    private final boolean mShouldSaveFrames;
    private final MainActivity mContext;
    private final YuvImageUtils mYuvUtils;
    private final BlockingQueue<VideoPhaseInfo> mPhaseInfoReporter;
    private final List<Long> durationsNs;
    private BufferedWriter mUnsyncedFrameBufferedWriter = null;
    private BufferedWriter mSyncedFrameBufferedWriter = null;
    private SoftwareSyncBase softwareSync = null;
    private long mLastTimestamp = 0;

    private volatile int mFrameNumber = 0;
    private volatile File mUnsyncedTimestampFile = null;
    // OpenCamera3D: export integrity state. The exporter waits on mClosedLatch so it never reads a
    // timestamp file that is still being drained or written.
    private final CountDownLatch mClosedLatch = new CountDownLatch(1);
    private final AtomicBoolean mCloseStarted = new AtomicBoolean(false);
    private volatile boolean mPrepared = false;
    private volatile boolean mWriteFailed = false;
    private volatile boolean mDrainTimedOut = false;
    private volatile boolean mFrameSavingFailed = false;

    // OpenCamera3D: per-frame capture-result metadata. Failures here never affect timestamp export.
    private final FrameMetadataStats mFrameStats = new FrameMetadataStats();
    private BufferedWriter mMetadataWriter = null;
    private volatile File mMetadataFile = null;
    private volatile String mMetadataFailure = null;
    private volatile boolean mMetadataEnabled = false;

    public BlockingQueue<VideoPhaseInfo> getPhaseInfoReporter() {
        return mPhaseInfoReporter;
    }

    public VideoFrameInfo(
            Date videoDate,
            MainActivity context,
            boolean shouldSaveUnsyncedTimestamps,
            boolean shouldSaveSyncedTimestamps,
            boolean shouldSaveFrames,
            BlockingQueue<VideoPhaseInfo> videoPhaseInfoReporter
    ) {
        mVideoDate = videoDate;
        mStorageUtils = context.getStorageUtils();
        mAppInterface = context.getApplicationInterface();
        mShouldSaveUnsyncedTimestamps = shouldSaveUnsyncedTimestamps;
        mShouldSaveSyncedTimestamps = shouldSaveSyncedTimestamps;
        mShouldSaveFrames = shouldSaveFrames;
        mContext = context;
        mYuvUtils = mAppInterface.getYuvUtils();
        mPhaseInfoReporter = videoPhaseInfoReporter;
        mPhaseInfoReporter.clear();
        durationsNs = new ArrayList<>();
    }

    /**
     * Initializes writers. Frame submitting writes nothing until this method is called.
     *
     * @throws IOException if unable to create files for timestamps recording.
     */
    public void prepare() throws IOException {
        if (mShouldSaveUnsyncedTimestamps) {
            File unsyncedTimestampFile = mStorageUtils.createOutputCaptureInfo(
                    StorageUtils.MEDIA_TYPE_RAW_SENSOR_INFO, "csv", UNSYNCED_TIMESTAMP_FILE_SUFFIX, mVideoDate
            );
            mUnsyncedTimestampFile = unsyncedTimestampFile;
            mUnsyncedFrameBufferedWriter = openWriter(unsyncedTimestampFile);
            prepareFrameMetadata();
        }

        if (mShouldSaveSyncedTimestamps) {
            if (!mAppInterface.isSoftwareSyncRunning()) {
                throw new IllegalStateException("Cannot save synced timestamps without RecSync running");
            }
            final SoftwareSyncController softwareSyncController = mAppInterface.getSoftwareSyncController();
            softwareSync = softwareSyncController.getSoftwareSync();

            final String suffix = SYNCED_TIMESTAMP_FILE_SUFFIX +
                    (softwareSyncController.isLeader() ? "_leader_" : "_client_") +
                    softwareSync.getName();
            File syncedTimestampFile = mStorageUtils.createOutputCaptureInfo(
                    StorageUtils.MEDIA_TYPE_RAW_SENSOR_INFO, "csv", suffix, mVideoDate
            );
            mSyncedFrameBufferedWriter = openWriter(syncedTimestampFile);
        }
        mPrepared = true;
    }

    private static BufferedWriter openWriter(File file) throws IOException {
        // Unlike PrintWriter, this surfaces write errors so a truncated file is never trusted.
        return new BufferedWriter(new OutputStreamWriter(new FileOutputStream(file), StandardCharsets.UTF_8));
    }

    private void prepareFrameMetadata() {
        try {
            File file = mStorageUtils.createOutputCaptureInfo(
                    StorageUtils.MEDIA_TYPE_RAW_SENSOR_INFO, "csv",
                    FrameMetadataCsv.FILE_SUFFIX.substring(0, FrameMetadataCsv.FILE_SUFFIX.length() - 4),
                    mVideoDate
            );
            BufferedWriter writer = openWriter(file);
            writer.append(FrameMetadataCsv.header());
            mMetadataWriter = writer;
            mMetadataFile = file;
            mMetadataEnabled = true;
        } catch (IOException | RuntimeException e) {
            Log.e(TAG, "Unable to create frame metadata file", e);
            mMetadataFailure = "writer_open_failed";
        }
    }

    /**
     * Records one frame's capture-result metadata (camera callback thread). Rows are accepted from
     * {@link #prepare()} until {@link #close()} and joined to frame timing by camera timestamp.
     */
    public void submitFrameMetadata(final FrameMetadataStats.Frame frame) {
        if (!mMetadataEnabled || mCloseStarted.get() || frame == null) return;
        try {
            frameProcessor.execute(() -> writeFrameMetadata(frame));
        } catch (RuntimeException e) {
            // Rejected after close() (end of recording) is expected; after a timestamp write
            // failure the whole export is already incomplete.
            if (mWriteFailed && mMetadataFailure == null) mMetadataFailure = "timestamp_writer_failed";
            return;
        }
        mFrameStats.add(frame);
    }

    private void writeFrameMetadata(FrameMetadataStats.Frame frame) {
        BufferedWriter writer = mMetadataWriter;
        if (writer == null || mMetadataFailure != null) return;
        try {
            writer.append(frame.toCsvRow());
        } catch (IOException | RuntimeException e) {
            Log.e(TAG, "Failed to write frame metadata " + frame.timestampNs, e);
            mMetadataFailure = "write_failed";
        }
    }

    /** @return null when the frame metadata CSV is complete, otherwise the failure detail. */
    public String getFrameMetadataFailure() {
        if (!mShouldSaveUnsyncedTimestamps) return "timestamps_not_requested";
        if (mMetadataFailure != null) return mMetadataFailure;
        if (!mMetadataEnabled || mMetadataFile == null) return "writer_not_prepared";
        if (mClosedLatch.getCount() != 0) return "writer_not_closed";
        if (mDrainTimedOut) return "drain_timed_out";
        return null;
    }

    public File getFrameMetadataFile() {
        return mMetadataFile;
    }

    public FrameMetadataStats.Summary getFrameMetadataSummary() {
        return mFrameStats.summary();
    }

    public void submitProcessFrame(long timestamp) {
        if (!frameProcessor.isShutdown()) {
            frameProcessor.execute(
                    () -> {
                        // TODO: here we assume that video has more frames than PHASE_CALC_N_FRAMES
                        if (mFrameNumber < PHASE_CALC_N_FRAMES) {
                            // Should calculate phase
                            if (mLastTimestamp != 0) {
                                long duration = timestamp - mLastTimestamp;
                                // add frame duration
                                if (MyDebug.LOG) {
                                    Log.d(TAG, "new frame duration, value: " + duration);
                                }
                                durationsNs.add(duration);
                            }
                            mLastTimestamp = timestamp;
                        } else if (mFrameNumber == PHASE_CALC_N_FRAMES) {
                            // Should report phase
                            Preview preview = mContext.getPreview();

                            long exposureTime = 0;
                            if(preview.getCameraController().captureResultHasExposureTime() ) {
                                exposureTime = preview.getCameraController().captureResultExposureTime();
                            }
                            mPhaseInfoReporter.add(
                                    new VideoPhaseInfo(timestamp, durationsNs, exposureTime)
                            );
                        }

                        writeTimestamp(timestamp);
                        mFrameNumber++;
                    }
            );
        } else {
            Log.e(TAG, "Received new frame after frameProcessor executor shutdown");
        }
    }

    public void submitProcessFrame(long timestamp, byte[] imageData, int width, int height, int rotation) {
        // Submit image data (only if needed)
        if (!frameProcessor.isShutdown()) {
            frameProcessor.execute(
                    () -> {
                        try {
                            if (mShouldSaveFrames && !mFrameSavingFailed && mFrameNumber % EVERY_N_FRAME == 0) {
                                Bitmap bitmap = mYuvUtils.yuv420ToBitmap(imageData, width, height, mContext);

                                if (MyDebug.LOG) {
                                    Log.d(TAG, "Should save frame, timestamp: " + timestamp);
                                }
                                File frameFile = mStorageUtils.createOutputCaptureInfo(
                                        StorageUtils.MEDIA_TYPE_VIDEO_FRAME, "jpg", String.valueOf(timestamp), mVideoDate
                                );
                                writeFrameJpeg(bitmap, frameFile, rotation);
                            }
                        } catch (IOException e) {
                            mAppInterface.onFrameInfoRecordingFailed();
                            Log.e(TAG, "Failed to write frame info, timestamp: " + timestamp);
                            e.printStackTrace();
                            // Debug frame images are optional; never close() from the executor thread
                            // (it would wait on itself). Timestamp recording continues.
                            mFrameSavingFailed = true;
                        }
                    }
            );
        } else {
            Log.e(TAG, "Received new frame after frameProcessor executor shutdown");
        }

        // Submit timestamp info (should be used for every frame)
        submitProcessFrame(timestamp);
    }

    private void writeTimestamp(long timestamp) {
        if (mWriteFailed) return;
        if (mUnsyncedFrameBufferedWriter != null) writeTimestamp(mUnsyncedFrameBufferedWriter, timestamp);
        if (mSyncedFrameBufferedWriter != null) writeTimestamp(mSyncedFrameBufferedWriter,
                softwareSync.leaderTimeForLocalTimeNs(timestamp));
    }

    private void writeTimestamp(BufferedWriter writer, long timestamp) {
        try {
            writer.append(Long.toString(timestamp)).append("\n");
        } catch (IOException e) {
            mAppInterface.onFrameInfoRecordingFailed();
            Log.e(TAG, "Failed to write timestamp " + timestamp + " using " + writer.toString());
            e.printStackTrace();
            // Mark the export as incomplete and stop accepting work without waiting on this thread.
            mWriteFailed = true;
            frameProcessor.shutdown();
        }
    }

    private void writeFrameJpeg(Bitmap bitmap, File frameFile, int rotation) throws IOException {
        FileOutputStream fos = new FileOutputStream(frameFile);
        // Apply rotation
        Matrix matrix = new Matrix();
        matrix.postRotate(rotation);
        bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
        bitmap.compress(Bitmap.CompressFormat.JPEG, 100, fos);
        fos.close();
    }

    @Override
    public void close() {
        if (!mCloseStarted.compareAndSet(false, true)) return;
        // Clear current phase info to avoid it being reported in the next recordings
        mPhaseInfoReporter.clear();

        if (frameProcessor != null) {
            if (MyDebug.LOG) {
                Log.d(TAG, "Attempting to shutdown frame processor");
            }
            // should let all assigned tasks finish execution
            frameProcessor.shutdown();
            try {
                if (!frameProcessor.awaitTermination(30, TimeUnit.SECONDS)) {
                    mDrainTimedOut = true;
                    Log.e(TAG, "Timed out draining frame timestamp queue");
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                mDrainTimedOut = true;
                Log.e(TAG, "Interrupted while draining frame timestamp queue");
            }
        }

        if (MyDebug.LOG) {
            Log.d(TAG, "Closing frame info, frame number: " + mFrameNumber);
        }

        if (mUnsyncedFrameBufferedWriter != null) closeWriter(mUnsyncedFrameBufferedWriter);
        if (mSyncedFrameBufferedWriter != null) closeWriter(mSyncedFrameBufferedWriter);
        if (mMetadataWriter != null) {
            try {
                mMetadataWriter.close();
            } catch (IOException e) {
                Log.e(TAG, "Failed to close frame metadata file", e);
                if (mMetadataFailure == null) mMetadataFailure = "close_failed";
            }
        }
        mClosedLatch.countDown();
    }

    /**
     * Blocks until {@link #close()} drained the queue and closed the timestamp files.
     *
     * @return false on timeout.
     */
    public boolean awaitClosed(long timeout, TimeUnit unit) throws InterruptedException {
        return mClosedLatch.await(timeout, unit);
    }

    /** @return null when the unsynced timestamp file is complete, otherwise the failure detail. */
    public String getTimestampExportFailure() {
        if (!mShouldSaveUnsyncedTimestamps) return "timestamps_not_requested";
        if (!mPrepared || mUnsyncedTimestampFile == null) return "writer_not_prepared";
        if (mClosedLatch.getCount() != 0) return "writer_not_closed";
        if (mDrainTimedOut) return "drain_timed_out";
        if (mWriteFailed) return "write_failed";
        return null;
    }

    public File getUnsyncedTimestampFile() {
        return mUnsyncedTimestampFile;
    }

    public int getFrameCount() {
        return mFrameNumber;
    }

    private void closeWriter(BufferedWriter writer) {
        final String writerName = writer.toString();
        try {
            Log.d(TAG, "Before " + writerName + " close()");
            writer.close();
            Log.d(TAG, "After " + writerName + " close()");
        } catch (IOException e) {
            mWriteFailed = true;
            Log.d(TAG, "Exception occurred when attempting to close " + writerName);
            e.printStackTrace();
        }
    }
}

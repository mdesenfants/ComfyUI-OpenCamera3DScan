/*
 * OpenCamera3D capture additions to OpenCamera Sensors
 * (https://github.com/prime-slam/OpenCamera-Sensors), which is derived from
 * Open Camera by Mark Harman (https://opencamera.org.uk/).
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of
 * the GNU General Public License as published by the Free Software Foundation, either version 3
 * of the License, or (at your option) any later version. See LICENSE.md / gpl-3.0.txt.
 */

package net.sourceforge.opencamera.sensorlogging;

import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.provider.OpenableColumns;
import android.util.Log;
import android.widget.Toast;
import android.preference.PreferenceManager;

import androidx.core.content.FileProvider;

import net.sourceforge.opencamera.MainActivity;
import net.sourceforge.opencamera.PreferenceKeys;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/**
 * Android glue that packages one finished recording (spec: CAPTURE_PACKAGE_SPEC.md v1).
 *
 * The UI thread hands over an immutable {@link CaptureSessionSnapshot}; on a background thread
 * this class waits for the frame timestamp writer to drain and close, stages the MP4, reads its
 * presentation timestamps and delegates every integrity decision to the pure
 * {@link CapturePackageAssembler}. Any synchronization failure yields a video-only ZIP that
 * contains no telemetry.
 */
public final class CapturePackageExporter {
    private static final String TAG = "CapturePkg";
    /** MediaFormat.KEY_ROTATION (API 23); literal so the minSdk build does not need the constant. */
    private static final String KEY_ROTATION = "rotation-degrees";
    private static final String EXPORT_DIRECTORY = "capture_packages";
    private static final long FRAME_WRITER_CLOSE_TIMEOUT_S = 45;
    private static final ExecutorService EXECUTOR = Executors.newSingleThreadExecutor();

    private CapturePackageExporter() {
    }

    public static void exportAsync(
            final MainActivity activity,
            final CaptureSessionSnapshot snapshot,
            final VideoFrameInfo frameInfo,
            final File videoFile,
            final Uri videoUri,
            final String videoFilename
    ) {
        SharedPreferences preferences = PreferenceManager.getDefaultSharedPreferences(activity);
        if (preferences.getBoolean(PreferenceKeys.CaptureExportPrivacyAcknowledgementKey, false)) {
            exportAsyncAcknowledged(activity, snapshot, frameInfo, videoFile, videoUri, videoFilename);
            return;
        }
        new AlertDialog.Builder(activity)
                .setTitle("Export capture package?")
                .setMessage("This package may include sensor streams, device and camera identifiers, calibration values, frame timestamps and per-frame camera metadata. The MP4 and synchronized package can reveal where and when the capture was made. Sharing is explicit: review the package before sending it.")
                .setPositiveButton("Export", (dialog, which) -> {
                    preferences.edit()
                            .putBoolean(PreferenceKeys.CaptureExportPrivacyAcknowledgementKey, true)
                            .apply();
                    exportAsyncAcknowledged(activity, snapshot, frameInfo, videoFile, videoUri, videoFilename);
                })
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    private static void exportAsyncAcknowledged(
            final MainActivity activity,
            final CaptureSessionSnapshot snapshot,
            final VideoFrameInfo frameInfo,
            final File videoFile,
            final Uri videoUri,
            final String videoFilename
    ) {
        final Context appContext = activity.getApplicationContext();
        EXECUTOR.execute(() -> {
            try {
                CapturePackageAssembler.PackageResult result = export(appContext, snapshot,
                        frameInfo, videoFile, videoUri, videoFilename);
                activity.runOnUiThread(() -> presentResult(activity, result));
            } catch (Exception e) {
                Log.e(TAG, "Failed to export capture package", e);
                activity.runOnUiThread(() -> Toast.makeText(activity,
                        "Capture package failed: " + e.getMessage(),
                        Toast.LENGTH_LONG).show());
            }
        });
    }

    static CapturePackageAssembler.PackageResult export(
            Context context,
            CaptureSessionSnapshot snapshot,
            VideoFrameInfo frameInfo,
            File videoFile,
            Uri videoUri,
            String videoFilename
    ) throws IOException {
        CaptureSessionSnapshot session = snapshot;
        if (session.requestedSynchronized && session.telemetryRecorded) {
            session = awaitFrameExport(session, frameInfo);
        } else if (frameInfo != null) {
            session = session.withFrameMetadata(null, false, "not_packaged_video_only",
                    frameInfo.getFrameMetadataSummary());
        }

        File exportDirectory = new File(context.getExternalFilesDir(null), EXPORT_DIRECTORY);
        File stagingDirectory = new File(exportDirectory, ".staging");
        if (!stagingDirectory.isDirectory() && !stagingDirectory.mkdirs()) {
            throw new IOException("Could not create capture package directory");
        }
        if (videoFilename == null) {
            videoFilename = queryDisplayName(context, videoUri);
        }
        String baseName = videoFilename == null || videoFilename.lastIndexOf('.') <= 0
                ? new SimpleDateFormat("'capture'_yyyyMMdd_HHmmss", Locale.US).format(new Date())
                : videoFilename.substring(0, videoFilename.lastIndexOf('.'));
        String extension = videoFilename != null && videoFilename.toLowerCase(Locale.US).endsWith(".webm")
                ? "webm" : "mp4";
        File stagedVideo = new File(stagingDirectory, baseName + "." + extension);
        try {
            copyVideo(context, videoFile, videoUri, stagedVideo);
            CapturePackageAssembler.EncodedTiming encoded;
            try {
                encoded = readEncodedPresentationTimes(stagedVideo);
            } catch (IOException | RuntimeException e) {
                Log.e(TAG, "Unable to read encoded presentation timestamps", e);
                encoded = CapturePackageAssembler.EncodedTiming.failed(CaptureFailureCodes.MP4_UNREADABLE);
            }
            return CapturePackageAssembler.assemble(session, stagedVideo, encoded, exportDirectory, baseName);
        } finally {
            //noinspection ResultOfMethodCallIgnored
            stagedVideo.delete();
        }
    }

    /** MediaStore/SAF recordings have no File; use the provider's display name (e.g. VID_*.mp4). */
    private static String queryDisplayName(Context context, Uri uri) {
        if (uri == null) {
            return null;
        }
        try (Cursor cursor = context.getContentResolver().query(uri,
                new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                String name = cursor.getString(0);
                if (name != null && !name.isEmpty() && name.indexOf('/') < 0) {
                    return name;
                }
            }
        } catch (RuntimeException e) {
            Log.w(TAG, "Unable to resolve video display name", e);
        }
        return null;
    }

    /** Waits for the frame timestamp writer to drain and close before anything reads its file. */
    private static CaptureSessionSnapshot awaitFrameExport(CaptureSessionSnapshot session,
            VideoFrameInfo frameInfo) {
        if (frameInfo == null) {
            return session.withFrameExport(null, false, "writer_missing");
        }
        boolean closed;
        try {
            closed = frameInfo.awaitClosed(FRAME_WRITER_CLOSE_TIMEOUT_S, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            closed = false;
        }
        if (!closed) {
            return session.withFrameExport(frameInfo.getUnsyncedTimestampFile(), false, "writer_close_timeout")
                    .withFrameMetadata(frameInfo.getFrameMetadataFile(), false, "writer_close_timeout",
                            frameInfo.getFrameMetadataSummary());
        }
        String failure = frameInfo.getTimestampExportFailure();
        String metadataFailure = frameInfo.getFrameMetadataFailure();
        return session.withFrameExport(frameInfo.getUnsyncedTimestampFile(), failure == null,
                failure == null ? "complete" : failure)
                .withFrameMetadata(frameInfo.getFrameMetadataFile(), metadataFailure == null,
                        metadataFailure == null ? "complete" : metadataFailure,
                        frameInfo.getFrameMetadataSummary());
    }

    /**
     * Reads every video sample time. MediaExtractor yields decode order, so the values are sorted
     * into presentation order; duplicates are kept so alignment rejects them (mp4_unordered_pts).
     */
    private static CapturePackageAssembler.EncodedTiming readEncodedPresentationTimes(File video)
            throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(video.getAbsolutePath());
            int videoTrack = -1;
            for (int index = 0; index < extractor.getTrackCount(); ++index) {
                MediaFormat format = extractor.getTrackFormat(index);
                String mime = format.getString(MediaFormat.KEY_MIME);
                if (mime != null && mime.startsWith("video/")) {
                    videoTrack = index;
                    break;
                }
            }
            if (videoTrack < 0) {
                return CapturePackageAssembler.EncodedTiming.failed(CaptureFailureCodes.MP4_UNREADABLE);
            }
            extractor.selectTrack(videoTrack);
            MediaFormat format = extractor.getTrackFormat(videoTrack);
            int width = format.containsKey(MediaFormat.KEY_WIDTH) ? format.getInteger(MediaFormat.KEY_WIDTH) : -1;
            int height = format.containsKey(MediaFormat.KEY_HEIGHT) ? format.getInteger(MediaFormat.KEY_HEIGHT) : -1;
            Integer rotation = format.containsKey(KEY_ROTATION) ? format.getInteger(KEY_ROTATION) : null;
            if (rotation == null) rotation = readRotationMetadata(video);
            List<Long> times = new ArrayList<>();
            while (true) {
                long sampleTime = extractor.getSampleTime();
                if (sampleTime < 0) break;
                times.add(sampleTime);
                if (!extractor.advance()) break;
            }
            long[] result = new long[times.size()];
            for (int i = 0; i < result.length; ++i) result[i] = times.get(i);
            Arrays.sort(result);
            return CapturePackageAssembler.EncodedTiming.of(result).withVideoFormat(width, height, rotation);
        } finally {
            extractor.release();
        }
    }

    /** MP4 rotation from the container metadata, or null when unavailable. */
    private static Integer readRotationMetadata(File video) {
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        try {
            retriever.setDataSource(video.getAbsolutePath());
            String value = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION);
            return value == null ? null : Integer.valueOf(value.trim());
        } catch (RuntimeException e) {
            Log.e(TAG, "Unable to read MP4 rotation", e);
            return null;
        } finally {
            try {
                retriever.release();
            } catch (Exception ignored) {
                // release() declares IOException on newer SDKs
            }
        }
    }

    private static void copyVideo(Context context, File videoFile, Uri videoUri, File output)
            throws IOException {
        if (videoFile != null && videoFile.isFile()) {
            try (InputStream in = new BufferedInputStream(new FileInputStream(videoFile))) {
                CapturePackageAssembler.copyFile(in, output);
            }
            return;
        }
        if (videoUri == null) throw new IOException("Completed video file/URI is unavailable");
        try (InputStream in = context.getContentResolver().openInputStream(videoUri)) {
            if (in == null) throw new IOException("Could not open completed video URI");
            CapturePackageAssembler.copyFile(in, output);
        }
    }

    private static void presentResult(MainActivity activity, CapturePackageAssembler.PackageResult result) {
        if (activity.isFinishing()) return;
        if (result.synchronizedCapture) {
            Toast.makeText(activity, "Synchronized capture package ready: " + result.zipFile.getName(),
                    Toast.LENGTH_LONG).show();
            share(activity, result.zipFile);
            return;
        }
        StringBuilder message = new StringBuilder(
                "This package is VIDEO-ONLY and contains no camera/IMU telemetry.\n\nReasons:\n");
        for (String warning : result.warnings) message.append("\u2022 ").append(warning).append('\n');
        new AlertDialog.Builder(activity)
                .setTitle("Video-only capture")
                .setMessage(message.toString())
                .setPositiveButton("Share video-only ZIP", (dialog, which) -> share(activity, result.zipFile))
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    private static void share(MainActivity activity, File packageFile) {
        Uri uri = FileProvider.getUriForFile(activity,
                activity.getPackageName() + ".fileprovider", packageFile);
        Intent intent = new Intent(Intent.ACTION_SEND);
        intent.setType("application/zip");
        intent.putExtra(Intent.EXTRA_STREAM, uri);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        activity.startActivity(Intent.createChooser(intent, "Share 3D capture package"));
    }
}

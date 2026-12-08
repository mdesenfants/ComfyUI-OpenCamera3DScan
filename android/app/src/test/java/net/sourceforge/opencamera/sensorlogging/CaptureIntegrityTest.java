package net.sourceforge.opencamera.sensorlogging;

import org.junit.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class CaptureIntegrityTest {
    static final long PERIOD_NS = 33_333_333L;
    static final long BASE_NS = 1_000_000_000_000L;

    /** Camera timestamps with tens of microseconds of deterministic jitter. */
    static long[] jitteredCamera(int count, long seed) {
        Random random = new Random(seed);
        long[] camera = new long[count];
        for (int i = 0; i < count; ++i) {
            camera[i] = BASE_NS + i * PERIOD_NS + (long) ((random.nextDouble() - 0.5) * 60_000.0);
        }
        return camera;
    }

    /** MediaRecorder-style PTS: camera timestamps re-based to the first encoded frame, in microseconds. */
    static long[] encodedFrom(long[] camera, int from, int to) {
        long[] pts = new long[to - from];
        for (int i = from; i < to; ++i) pts[i - from] = (camera[i] - camera[from]) / 1000L;
        return pts;
    }

    @Test
    public void matchesWithPreRollAndPostRoll() {
        long[] camera = jitteredCamera(120, 1);
        long[] pts = encodedFrom(camera, 5, 117);
        CaptureIntegrity.Result r = CaptureIntegrity.align(camera, pts);
        assertTrue(r.failureCodes.toString(), r.verified);
        assertTrue(r.isCompleteMap());
        assertEquals(112, r.matchedCount);
        assertEquals(0, r.extraEncodedCount);
        assertEquals(0, r.droppedCameraCount);
        assertEquals(5, r.preRollCount);
        assertEquals(3, r.postRollCount);
        assertEquals(1.0, r.matchRatio, 0.0);
        assertEquals(5, r.cameraIndexForEncoded(0));
        assertEquals(116, r.cameraIndexForEncoded(111));
        assertTrue(Math.abs(r.estimatedOffsetNs - camera[5]) < 1_000L);
        assertTrue(r.maxResidualNs < r.halfFrameToleranceNs);
        assertTrue(r.halfFrameToleranceNs > 0);
    }

    @Test
    public void encoderDroppedCameraFrameIsCountedNotFatal() {
        long[] camera = jitteredCamera(100, 2);
        long[] all = encodedFrom(camera, 0, 100);
        long[] pts = new long[99];
        System.arraycopy(all, 0, pts, 0, 50);
        System.arraycopy(all, 51, pts, 50, 49);
        CaptureIntegrity.Result r = CaptureIntegrity.align(camera, pts);
        assertTrue(r.failureCodes.toString(), r.verified);
        assertTrue(r.isCompleteMap());
        assertEquals(99, r.matchedCount);
        assertEquals(1, r.droppedCameraCount);
        assertEquals(51, r.cameraIndexForEncoded(50));
    }

    @Test
    public void singleExtraEncodedFrameIsVerifiedButNotCompleteMap() {
        long[] camera = jitteredCamera(100, 3);
        long[] all = encodedFrom(camera, 0, 100);
        long[] pts = new long[101];
        System.arraycopy(all, 0, pts, 0, 50);
        pts[50] = all[49] + (all[50] - all[49]) / 2;
        System.arraycopy(all, 50, pts, 51, 50);
        CaptureIntegrity.Result r = CaptureIntegrity.align(camera, pts);
        assertTrue(r.failureCodes.toString(), r.verified);
        assertFalse(r.isCompleteMap());
        assertEquals(100, r.matchedCount);
        assertEquals(1, r.extraEncodedCount);
        assertEquals(-1, r.cameraIndexForEncoded(50));
    }

    @Test
    public void encodedFramesWithoutCameraBelowCoverageAreRejected() {
        long[] camera = jitteredCamera(110, 4);
        long[] pts = encodedFrom(camera, 0, 110);
        long[] cameraStoppedEarly = Arrays.copyOf(camera, 90);
        CaptureIntegrity.Result r = CaptureIntegrity.align(cameraStoppedEarly, pts);
        assertFalse(r.verified);
        assertTrue(r.failureCodes.contains(CaptureFailureCodes.ALIGNMENT_MATCH_RATIO_LOW));
        assertEquals(90, r.matchedCount);
        assertEquals(20, r.extraEncodedCount);
    }

    @Test
    public void perfectlyPeriodicTimelineIsAmbiguous() {
        long period = 33_333_000L;
        long[] camera = new long[60];
        for (int i = 0; i < camera.length; ++i) camera[i] = BASE_NS + i * period;
        long[] pts = new long[50];
        for (int i = 0; i < pts.length; ++i) pts[i] = i * period / 1000L;
        CaptureIntegrity.Result r = CaptureIntegrity.align(camera, pts);
        assertFalse(r.verified);
        assertTrue(r.failureCodes.contains(CaptureFailureCodes.ALIGNMENT_AMBIGUOUS));
    }

    /**
     * Manual exposure on the Pixel 10 Pro yields a perfectly periodic sensor clock; the orbit lock
     * inserts one 1.5x frame-duration timing marker every ~30 frames so a whole-frame shift no longer fits.
     */
    @Test
    public void timingMarkersDisambiguatePeriodicManualExposureClock() {
        final long devicePeriod = 33_336_250L;
        long[] camera = new long[160];
        camera[0] = BASE_NS;
        for (int i = 1; i < camera.length; ++i) {
            camera[i] = camera[i - 1] + (i % 30 == 15 ? devicePeriod * 3 / 2 : devicePeriod);
        }
        // MediaRecorder writes PTS on a 90 kHz MP4 timescale; the extractor reports microseconds.
        long[] pts = new long[155];
        for (int i = 0; i < pts.length; ++i) {
            long ticks = Math.round((camera[i + 2] - camera[2]) * 90_000.0 / 1e9);
            pts[i] = ticks * 1_000_000L / 90_000L;
        }
        CaptureIntegrity.Result r = CaptureIntegrity.align(camera, pts);
        assertTrue(r.failureCodes.toString(), r.verified);
        assertTrue(r.isCompleteMap());
        assertEquals(155, r.matchedCount);
        assertEquals(2, r.preRollCount);
        assertEquals(3, r.postRollCount);
        assertEquals(2, r.cameraIndexForEncoded(0));
        assertTrue(Math.abs(r.estimatedOffsetNs - camera[2]) < 20_000L);
    }

    @Test
    public void unorderedOrDuplicatePtsAreRejected() {
        long[] camera = jitteredCamera(10, 5);
        long[] pts = encodedFrom(camera, 0, 10);
        long[] swapped = pts.clone();
        swapped[3] = pts[4];
        swapped[4] = pts[3];
        assertTrue(CaptureIntegrity.align(camera, swapped).failureCodes
                .contains(CaptureFailureCodes.MP4_UNORDERED_PTS));
        long[] duplicate = pts.clone();
        duplicate[5] = duplicate[4];
        assertTrue(CaptureIntegrity.align(camera, duplicate).failureCodes
                .contains(CaptureFailureCodes.MP4_UNORDERED_PTS));
    }

    @Test
    public void nonmonotonicCameraAndShortExportAreRejected() {
        long[] camera = jitteredCamera(10, 6);
        long[] pts = encodedFrom(camera, 0, 10);
        long[] bad = camera.clone();
        bad[6] = bad[5];
        assertEquals(Arrays.asList(CaptureFailureCodes.FRAME_STREAM_NONMONOTONIC),
                CaptureIntegrity.align(bad, pts).failureCodes);
        CaptureIntegrity.Result shortExport = CaptureIntegrity.align(new long[]{BASE_NS}, pts);
        assertFalse(shortExport.verified);
        assertEquals(Arrays.asList(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE), shortExport.failureCodes);
    }

    @Test
    public void accumulatedClockDriftIsResidualHigh() {
        long[] camera = jitteredCamera(100, 7);
        long[] pts = new long[100];
        for (int i = 0; i < pts.length; ++i) {
            pts[i] = (long) ((camera[i] - camera[0]) * 1.006 / 1000.0);
        }
        CaptureIntegrity.Result r = CaptureIntegrity.align(camera, pts);
        assertFalse(r.verified);
        assertTrue(r.failureCodes.toString(),
                r.failureCodes.contains(CaptureFailureCodes.ALIGNMENT_RESIDUAL_HIGH));
    }

    @Test
    public void frameTimingCsvSatisfiesImporterRules() {
        long[] camera = jitteredCamera(40, 8);
        long[] pts = encodedFrom(camera, 2, 38);
        CaptureIntegrity.Result r = CaptureIntegrity.align(camera, pts);
        assertTrue(r.verified);
        String[] lines = r.frameTimingCsv().split("\n");
        assertEquals("encoded_index,presentation_timestamp_us,camera_timestamp_ns,camera_relative_ns,relative_error_ns",
                lines[0]);
        assertEquals(37, lines.length);
        assertEquals("0,0," + camera[2] + ",0,0", lines[1]);
        long maxError = 0;
        long maxResidual = 0;
        for (int row = 1; row < lines.length; ++row) {
            String[] c = lines[row].split(",");
            int index = Integer.parseInt(c[0]);
            long pt = Long.parseLong(c[1]);
            long cam = Long.parseLong(c[2]);
            long relative = Long.parseLong(c[3]);
            long error = Long.parseLong(c[4]);
            assertEquals(row - 1, index);
            assertEquals(cam - camera[2], relative);
            assertEquals(relative - pt * 1000L, error);
            long residual = Math.abs(cam - pt * 1000L - r.estimatedOffsetNs);
            assertTrue(Math.abs(error) * 2 < PERIOD_NS - 100_000L);
            assertTrue(residual * 2 < PERIOD_NS - 100_000L);
            maxError = Math.max(maxError, Math.abs(error));
            maxResidual = Math.max(maxResidual, residual);
        }
        assertEquals(maxError, r.maxRelativeErrorNs);
        assertEquals(maxResidual, r.maxResidualNs);
        assertTrue(r.halfFrameToleranceNs > r.maxResidualNs);
    }
}

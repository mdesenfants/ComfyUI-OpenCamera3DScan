package net.sourceforge.opencamera.sensorlogging;

import org.junit.Test;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

public class FrameMetadataTest {
    static CaptureCalibration pixelMainCalibration() {
        CaptureCalibration c = new CaptureCalibration();
        c.cameraId = "0";
        c.intrinsics = new float[]{2849.42f, 2849.42f, 2044.05f, 1546.95f, 0f};
        c.distortion = new float[]{0.0898f, -0.155f, 0.1057f, 0.001f, -0.002f};
        c.activeArray = new int[]{0, 0, 4080, 3072};
        c.preCorrectionActiveArray = new int[]{0, 0, 4080, 3072};
        c.pixelArraySize = new int[]{4080, 3072};
        c.availableDistortionCorrectionModes = new int[]{0, 1};
        return c;
    }

    static FrameMetadataStats.Frame lockedFrame(long t, String physicalId) {
        FrameMetadataStats.Frame f = new FrameMetadataStats.Frame();
        f.timestampNs = t;
        f.frameNumber = t / 1000L;
        f.exposureTimeNs = 4_000_000L;
        f.sensitivity = 500;
        f.postRawBoost = 100;
        f.frameDurationNs = 33_333_333L;
        f.rollingShutterSkewNs = 8_000_000L;
        f.focusDistanceDiopters = 2.5f;
        f.lensState = 0;
        f.focalLengthMm = 6.9f;
        f.oisMode = 0;
        f.videoStabilizationMode = 0;
        f.distortionCorrectionMode = 0;
        f.zoomRatio = 1.0f;
        f.cropRegion = new int[]{0, 0, 4080, 3072};
        f.activePhysicalId = physicalId;
        f.aeMode = 0;
        f.aeLock = false;
        f.awbLock = true;
        f.intrinsics = new float[]{2849.42f, 2849.42f, 2044.05f, 1546.95f, 0f};
        return f;
    }

    private static Map<String, Object> mapping(FrameMetadataStats stats, Integer rotation) {
        return EncodedFrameMapping.build(pixelMainCalibration(), stats.summary(), 1920, 1080, rotation);
    }

    @SuppressWarnings("unchecked")
    private static List<String> reasons(Map<String, Object> m) {
        return (List<String>) m.get("invalid_reasons");
    }

    @Test
    public void csvRowWritesMissingAsNaAndPlainNumbers() {
        assertEquals(33, FrameMetadataCsv.COLUMNS.size());
        assertTrue(FrameMetadataCsv.header().startsWith("camera_timestamp_ns,frame_number,exposure_time_ns,"));

        FrameMetadataStats.Frame empty = new FrameMetadataStats.Frame();
        empty.timestampNs = 123L;
        String[] cells = empty.toCsvRow().trim().split(",", -1);
        assertEquals(33, cells.length);
        assertEquals("123", cells[0]);
        for (int i = 1; i < cells.length; ++i) assertEquals(FrameMetadataCsv.COLUMNS.get(i), "NA", cells[i]);

        String[] full = lockedFrame(1_000_000_000L, "2").toCsvRow().trim().split(",", -1);
        assertEquals("4000000", full[FrameMetadataCsv.COLUMNS.indexOf("exposure_time_ns")]);
        assertEquals("2.5", full[FrameMetadataCsv.COLUMNS.indexOf("focus_distance_diopters")]);
        assertEquals("1", full[FrameMetadataCsv.COLUMNS.indexOf("zoom_ratio")]);
        assertEquals("0", full[FrameMetadataCsv.COLUMNS.indexOf("ae_lock")]);
        assertEquals("1", full[FrameMetadataCsv.COLUMNS.indexOf("awb_lock")]);
        assertEquals("2", full[FrameMetadataCsv.COLUMNS.indexOf("active_physical_id")]);
        assertEquals("2849.42", full[FrameMetadataCsv.COLUMNS.indexOf("intrinsic_fx")]);
        assertEquals("4080", full[FrameMetadataCsv.COLUMNS.indexOf("crop_width")]);

        assertEquals("NA", FrameMetadataCsv.format(Float.NaN));
        assertEquals("0", FrameMetadataCsv.format(-0.0f));
        assertEquals("NA", FrameMetadataCsv.format(""));
        try {
            FrameMetadataCsv.row(1L);
            fail("row with too few values must be rejected");
        } catch (IllegalArgumentException expected) {
            // expected
        }
    }

    @Test
    public void coverageCountsRowsJoinedByCameraTimestamp() throws IOException {
        File dir = new File("build/test-scratch/metadata-" + System.nanoTime());
        assertTrue(dir.mkdirs());
        File csv = new File(dir, "m.csv");
        try (Writer w = new OutputStreamWriter(new FileOutputStream(csv), StandardCharsets.UTF_8)) {
            w.write(FrameMetadataCsv.header());
            for (long t : new long[]{100L, 200L, 300L}) w.write(lockedFrame(t, "2").toCsvRow());
        }
        FrameMetadataCsv.Coverage c = FrameMetadataCsv.coverage(csv, new long[]{100L, 200L, 400L});
        assertTrue(c.headerValid);
        assertEquals(3, c.rowCount);
        assertEquals(2, c.coveredFrames);
        assertEquals(3, c.expectedFrames);
        assertEquals(2.0 / 3.0, c.ratio(), 1e-12);
    }

    @Test
    public void statsTrackRangesAndChanges() {
        FrameMetadataStats stats = new FrameMetadataStats();
        stats.add(lockedFrame(1_000L, "2"));
        FrameMetadataStats.Frame second = lockedFrame(2_000L, "2");
        second.exposureTimeNs = 3_000_000L;
        second.lensState = 1;
        stats.add(second);
        FrameMetadataStats.Summary s = stats.summary();
        assertEquals(2, s.frameCount);
        assertEquals(3_000_000.0, s.exposureMinNs, 0.0);
        assertEquals(4_000_000.0, s.exposureMaxNs, 0.0);
        assertEquals("2", s.singlePhysicalId());
        assertEquals(1, s.lensMovingFrames);
        assertFalse(s.cropVaried);
        assertFalse(s.zoomVaried);

        FrameMetadataStats.Frame switched = lockedFrame(3_000L, "3");
        switched.cropRegion = new int[]{10, 10, 4060, 3052};
        switched.zoomRatio = 2.0f;
        stats.add(switched);
        s = stats.summary();
        assertNull(s.singlePhysicalId());
        assertEquals(2, s.physicalIdCounts.size());
        assertTrue(s.cropVaried);
        assertTrue(s.zoomVaried);
        assertNull(FrameMetadataStats.Summary.empty().singlePhysicalId());
    }

    @Test
    @SuppressWarnings("unchecked")
    public void pixelMappingProducesVideoAndDisplayIntrinsics() {
        FrameMetadataStats stats = new FrameMetadataStats();
        for (long t = 1; t <= 3; ++t) stats.add(lockedFrame(t * 33_333_333L, "2"));
        Map<String, Object> m = mapping(stats, 90);
        assertEquals(reasons(m).toString(), true, m.get("valid"));
        assertEquals("capture_result_first_frame", m.get("intrinsics_source"));
        assertEquals("pre_correction_active_array", m.get("crop_coordinate_system"));
        assertEquals("2", m.get("active_physical_id"));
        assertEquals(1920.0 / 4080.0, (Double) m.get("scale_encoded_px_per_sensor_px"), 1e-12);
        assertEquals(2295.0 / 3072.0, (Double) m.get("rolling_shutter_window_fraction"), 1e-12);

        Map<String, Object> window = (Map<String, Object>) m.get("encoded_window_in_sensor");
        assertEquals(388.5, (Double) window.get("top"), 1e-9);
        assertEquals(2295.0, (Double) window.get("height"), 1e-9);

        Map<String, Object> video = (Map<String, Object>) m.get("video_intrinsics");
        assertEquals(1920, video.get("width"));
        assertEquals(1340.904, (Double) video.get("fx"), 1e-3);
        assertEquals(961.906, (Double) video.get("cx"), 1e-3);
        assertEquals(545.153, (Double) video.get("cy"), 1e-3);
        assertEquals(961.406, (Double) video.get("opencv_cx"), 1e-3);
        assertEquals(Arrays.<Object>asList(0.0898, -0.155, 0.001, -0.002, 0.1057),
                video.get("opencv_distortion_k1_k2_p1_p2_k3"));

        Map<String, Object> display = (Map<String, Object>) m.get("display_intrinsics");
        assertEquals(1080, display.get("width"));
        assertEquals(1920, display.get("height"));
        assertEquals(90, display.get("rotation_applied_degrees"));
        assertEquals(1080.0 - 545.153, (Double) display.get("cx"), 1e-3);
        assertEquals(961.906, (Double) display.get("cy"), 1e-3);
        // 90 degree clockwise rotation: p1' = p2, p2' = -p1.
        assertEquals(Arrays.<Object>asList(0.0898, -0.155, -0.002, -0.001, 0.1057),
                display.get("opencv_distortion_k1_k2_p1_p2_k3"));
    }

    @Test
    public void mappingIsInvalidWhenAssumptionsBreak() {
        FrameMetadataStats switched = new FrameMetadataStats();
        switched.add(lockedFrame(1L, "2"));
        switched.add(lockedFrame(2L, "3"));
        assertEquals(false, mapping(switched, 0).get("valid"));
        assertTrue(reasons(mapping(switched, 0)).contains("active_physical_camera_switched"));

        FrameMetadataStats zoomed = new FrameMetadataStats();
        FrameMetadataStats.Frame z = lockedFrame(1L, "2");
        z.zoomRatio = 2.0f;
        zoomed.add(z);
        assertTrue(reasons(mapping(zoomed, 0)).contains("zoom_ratio_not_1"));

        FrameMetadataStats corrected = new FrameMetadataStats();
        FrameMetadataStats.Frame dc = lockedFrame(1L, "2");
        dc.distortionCorrectionMode = 1;
        corrected.add(dc);
        Map<String, Object> dcMap = mapping(corrected, 0);
        assertTrue(reasons(dcMap).contains("distortion_correction_active_frames_are_undistorted"));
        assertEquals("active_array", dcMap.get("crop_coordinate_system"));

        // No capture results: the static calibration is still reported, but nothing is mapped.
        Map<String, Object> none = mapping(new FrameMetadataStats(), null);
        assertEquals(false, none.get("valid"));
        assertEquals("camera_characteristics", none.get("intrinsics_source"));
        assertTrue(reasons(none).contains("distortion_correction_mode_not_reported"));
        assertTrue(reasons(none).contains("crop_region_not_reported"));
        assertNull(none.get("video_intrinsics"));

        Map<String, Object> uncalibrated = EncodedFrameMapping.build(CaptureCalibration.unavailable("camera1_api"),
                FrameMetadataStats.Summary.empty(), 1920, 1080, 0);
        assertTrue(reasons(uncalibrated).contains("intrinsics_unavailable"));
    }
}

package net.sourceforge.opencamera.sensorlogging;

import org.junit.Before;
import org.junit.Test;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Enumeration;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class CapturePackageAssemblerTest {
    private static final String BASE = "OC3D_20240101_120000";
    private File dir;
    private long[] camera;
    private long[] pts;

    @Before
    public void setUp() throws IOException {
        dir = new File("build/test-scratch/assembler-" + System.nanoTime());
        assertTrue(dir.mkdirs());
        camera = CaptureIntegrityTest.jitteredCamera(90, 11);
        pts = CaptureIntegrityTest.encodedFrom(camera, 3, 88);
    }

    private File write(String name, String content) throws IOException {
        File file = new File(dir, name);
        try (Writer w = new OutputStreamWriter(new FileOutputStream(file), StandardCharsets.UTF_8)) {
            w.write(content);
        }
        return file;
    }

    private File sensorCsv(String name, long periodNs, long gapAtNs, long gapNs) throws IOException {
        StringBuilder text = new StringBuilder();
        long t = camera[0] - 200_000_000L;
        long end = camera[camera.length - 1] + 200_000_000L;
        while (t <= end) {
            text.append("0.1,-0.2,9.8,").append(t).append('\n');
            t += periodNs;
            if (gapAtNs > 0 && t >= gapAtNs && t < gapAtNs + periodNs) t += gapNs;
        }
        return write(name, text.toString());
    }

    private CaptureSessionSnapshot.Builder syncSession() throws IOException {
        StringBuilder timestamps = new StringBuilder();
        for (long t : camera) timestamps.append(t).append('\n');
        CaptureSessionSnapshot.Builder b = new CaptureSessionSnapshot.Builder();
        b.appVersion = "test";
        b.androidVersion = "14";
        b.apiLevel = 34;
        b.deviceManufacturer = "Acme";
        b.deviceModel = "Phone \"X\"";
        b.requestedSynchronized = true;
        b.camera2Api = true;
        b.cameraTimestampSourceRealtime = true;
        b.telemetryRecorded = true;
        b.cameraId = 0;
        b.videoWidth = 1920;
        b.videoHeight = 1080;
        b.nominalFps = 30;
        b.captureRateFps = 30.0;
        b.stabilizationDisabledForCapture = true;
        b.videoStabilizationMode = "off";
        b.opticalStabilizationMode = "off";
        b.sensors.put(CaptureSessionSnapshot.ACCELEROMETER, new CaptureSessionSnapshot.SensorDescriptor(
                true, true, true, false, "accel", "vendor", 400.0, 0));
        b.sensors.put(CaptureSessionSnapshot.GYROSCOPE, new CaptureSessionSnapshot.SensorDescriptor(
                true, true, true, false, "gyro", "vendor", 400.0, 0));
        b.sensorFiles.put(CaptureSessionSnapshot.ACCELEROMETER, sensorCsv("a.csv", 5_000_000L, 0, 0));
        b.sensorFiles.put(CaptureSessionSnapshot.GYROSCOPE, sensorCsv("g.csv", 5_000_000L, 0, 0));
        b.cameraTimestampFile = write("ts.csv", timestamps.toString());
        b.frameExportComplete = true;
        b.frameExportDetail = "ok";
        return b;
    }

    private CapturePackageAssembler.PackageResult assemble(CaptureSessionSnapshot.Builder b,
            CapturePackageAssembler.EncodedTiming timing) throws IOException {
        File video = write("VID_1.mp4", "not-really-mp4");
        return CapturePackageAssembler.assemble(b.build(), video, timing, new File(dir, "out"), BASE);
    }

    private static Set<String> entries(File zip) throws IOException {
        Set<String> names = new HashSet<>();
        try (ZipFile z = new ZipFile(zip)) {
            Enumeration<? extends ZipEntry> it = z.entries();
            while (it.hasMoreElements()) names.add(it.nextElement().getName());
        }
        return names;
    }

    private void assertVideoOnly(CapturePackageAssembler.PackageResult r, String expectedWarning)
            throws IOException {
        assertFalse(r.synchronizedCapture);
        assertTrue(r.warnings.toString(), r.warnings.contains(expectedWarning));
        assertEquals(new HashSet<>(Arrays.asList(BASE + "/" + BASE + ".mp4",
                BASE + "/" + CapturePackageAssembler.MANIFEST_NAME)), entries(r.zipFile));
        assertTrue(r.manifestJson.contains("\"capture_status\": \"video_only\""));
        assertTrue(r.manifestJson.contains("\"contains_telemetry\": false"));
        assertTrue(r.manifestJson.contains("\"" + expectedWarning + "\""));
    }

    @Test
    public void synchronizedPackageContainsRenamedVideoTelemetryAndManifest() throws IOException {
        CapturePackageAssembler.PackageResult r = assemble(syncSession(),
                CapturePackageAssembler.EncodedTiming.of(pts));
        assertTrue(r.warnings.toString(), r.synchronizedCapture);
        assertEquals(new File(new File(dir, "out"), BASE + ".zip").getAbsolutePath(),
                r.zipFile.getAbsolutePath());
        assertFalse(new File(new File(dir, "out"), BASE + ".zip.partial").exists());
        Set<String> expected = new HashSet<>();
        for (String name : Arrays.asList(".mp4", "_frame_timing.csv", "_timestamps.csv", "_accel.csv",
                "_gyro.csv")) {
            expected.add(BASE + "/" + BASE + name);
        }
        expected.add(BASE + "/" + CapturePackageAssembler.MANIFEST_NAME);
        assertEquals(expected, entries(r.zipFile));
        String m = r.manifestJson;
        assertTrue(m, m.contains("\"capture_status\": \"synchronized\""));
        assertTrue(m.contains("\"contains_telemetry\": true"));
        assertTrue(m.contains("\"warnings\": []"));
        assertTrue(m.contains("\"camera_timestamp_source\": \"SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME\""));
        assertTrue(m.contains("\"matched_count\": 85"));
        assertTrue(m.contains("\"camera_frame_count\": 90"));
        assertTrue(m.contains("\"encoded_frame_count\": 85"));
        assertTrue(m.contains("\"match_ratio\": 1.0"));
        assertTrue(m.contains("\"device_model\": \"Phone \\\"X\\\"\""));
        assertTrue(m.contains("\"license\": \"GPL-3.0-or-later\""));
    }

    @Test
    public void sensorGapFallsBackToVideoOnlyWithoutTelemetry() throws IOException {
        CaptureSessionSnapshot.Builder b = syncSession();
        b.sensorFiles.put(CaptureSessionSnapshot.GYROSCOPE,
                sensorCsv("g_gap.csv", 5_000_000L, camera[40], 100_000_000L));
        assertVideoOnly(assemble(b, CapturePackageAssembler.EncodedTiming.of(pts)),
                CaptureFailureCodes.SENSOR_GAP_ABOVE_PROFILE);
    }

    @Test
    public void lowRateSensorFallsBackToVideoOnly() throws IOException {
        CaptureSessionSnapshot.Builder b = syncSession();
        b.sensorFiles.put(CaptureSessionSnapshot.ACCELEROMETER, sensorCsv("a_slow.csv", 20_000_000L, 0, 0));
        assertVideoOnly(assemble(b, CapturePackageAssembler.EncodedTiming.of(pts)),
                CaptureFailureCodes.SENSOR_RATE_BELOW_PROFILE);
    }

    @Test
    public void unregisteredSensorFallsBackToVideoOnly() throws IOException {
        CaptureSessionSnapshot.Builder b = syncSession();
        b.sensors.put(CaptureSessionSnapshot.GYROSCOPE, new CaptureSessionSnapshot.SensorDescriptor(
                true, true, false, false, "gyro", "vendor", 400.0, 0));
        assertVideoOnly(assemble(b, CapturePackageAssembler.EncodedTiming.of(pts)),
                CaptureFailureCodes.SENSOR_REGISTRATION_FAILED);
    }

    @Test
    public void syncNotRequestedIsVideoOnly() throws IOException {
        CaptureSessionSnapshot.Builder b = syncSession();
        b.requestedSynchronized = false;
        b.telemetryRecorded = false;
        CapturePackageAssembler.PackageResult r = assemble(b, CapturePackageAssembler.EncodedTiming.of(pts));
        assertVideoOnly(r, CaptureFailureCodes.SYNC_NOT_REQUESTED);
        assertEquals(Arrays.asList(CaptureFailureCodes.SYNC_NOT_REQUESTED), r.warnings);
    }

    @Test
    public void incompleteFrameExportIsVideoOnly() throws IOException {
        CaptureSessionSnapshot.Builder b = syncSession();
        b.frameExportComplete = false;
        b.frameExportDetail = "drain_timed_out";
        assertVideoOnly(assemble(b, CapturePackageAssembler.EncodedTiming.of(pts)),
                CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
    }

    @Test
    public void unreadableMp4IsVideoOnly() throws IOException {
        assertVideoOnly(assemble(syncSession(),
                CapturePackageAssembler.EncodedTiming.failed(CaptureFailureCodes.MP4_UNREADABLE)),
                CaptureFailureCodes.MP4_UNREADABLE);
    }

    @Test
    public void extraEncodedFrameIsNotPublishedAsSynchronized() throws IOException {
        long[] withExtra = new long[pts.length + 1];
        System.arraycopy(pts, 0, withExtra, 0, 40);
        withExtra[40] = pts[39] + (pts[40] - pts[39]) / 2;
        System.arraycopy(pts, 40, withExtra, 41, pts.length - 40);
        assertVideoOnly(assemble(syncSession(), CapturePackageAssembler.EncodedTiming.of(withExtra)),
                CaptureFailureCodes.FRAME_COUNT_MISMATCH);
    }

    @Test
    public void synchronizedPackageIncludesFrameMetadataAndV11Manifest() throws IOException {
        CaptureSessionSnapshot.Builder b = syncSession();
        FrameMetadataStats stats = new FrameMetadataStats();
        StringBuilder csv = new StringBuilder(FrameMetadataCsv.header());
        for (long t : camera) {
            FrameMetadataStats.Frame f = FrameMetadataTest.lockedFrame(t, "2");
            stats.add(f);
            csv.append(f.toCsvRow());
        }
        b.calibration = FrameMetadataTest.pixelMainCalibration();
        b.frameStats = stats.summary();
        b.frameMetadataFile = write("meta.csv", csv.toString());
        b.frameMetadataComplete = true;
        b.frameMetadataDetail = "ok";
        b.orientationHintDegrees = 90;

        CapturePackageAssembler.PackageResult r = assemble(b, CapturePackageAssembler.EncodedTiming.of(pts));
        assertTrue(r.warnings.toString(), r.synchronizedCapture);
        assertTrue(entries(r.zipFile).contains(BASE + "/" + BASE + FrameMetadataCsv.FILE_SUFFIX));
        String m = r.manifestJson;
        assertTrue(m, m.contains("\"schema_version\": 1,"));
        assertTrue(m.contains("\"schema_minor_version\": 1,"));
        assertTrue(m.contains("\"file\": \"" + BASE + FrameMetadataCsv.FILE_SUFFIX + "\""));
        assertTrue(m.contains("\"matched_frames_covered\": 85"));
        assertTrue(m.contains("\"matched_frame_coverage_ratio\": 1.0"));
        assertTrue(m.contains("\"lens_intrinsic_calibration\": ["));
        assertTrue(m.contains("\"valid\": true"));
        assertTrue(m.contains("\"mp4_rotation_source\": \"media_recorder_orientation_hint\""));

        // Video-only packages never carry telemetry, including the frame metadata CSV.
        b.requestedSynchronized = false;
        b.telemetryRecorded = false;
        CapturePackageAssembler.PackageResult videoOnly = assemble(b,
                CapturePackageAssembler.EncodedTiming.of(pts));
        assertFalse(videoOnly.synchronizedCapture);
        assertFalse(entries(videoOnly.zipFile).contains(BASE + "/" + BASE + FrameMetadataCsv.FILE_SUFFIX));
        assertTrue(videoOnly.manifestJson.contains("\"not_packaged_video_only\""));
    }

    @Test
    public void sensorStreamCheckReportsOverlapRateAndGap() {
        List<Long> values = new ArrayList<>();
        for (long t = 1_000_000_000L; t <= 2_000_000_000L; t += 20_000_000L) values.add(t);
        long[] slow = new long[values.size()];
        for (int i = 0; i < slow.length; ++i) slow[i] = values.get(i);
        SensorStreamCheck.Stats stats = SensorStreamCheck.evaluate(slow, 900_000_000L, 1_500_000_000L);
        assertFalse(stats.valid);
        assertTrue(stats.failureCodes.contains(CaptureFailureCodes.SENSOR_RATE_BELOW_PROFILE));
        assertTrue(stats.failureCodes.contains(CaptureFailureCodes.SENSOR_OVERLAP_FAILED));
        assertEquals(50.0, stats.measuredRateHz, 1e-6);

        long[] gap = {0L, 5_000_000L, 10_000_000L, 60_000_000L, 65_000_000L};
        SensorStreamCheck.Stats gapStats = SensorStreamCheck.evaluate(gap, 0L, 65_000_000L);
        assertTrue(gapStats.failureCodes.contains(CaptureFailureCodes.SENSOR_GAP_ABOVE_PROFILE));
        assertEquals(50_000_000L, gapStats.maxGapNs);

        assertEquals(Arrays.asList(CaptureFailureCodes.SENSOR_NONMONOTONIC),
                SensorStreamCheck.evaluate(new long[]{0L, 5L, 5L}, 0L, 5L).failureCodes);
    }

    @Test
    public void captureJsonEscapesAndFormatsNumbers() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("s", "a\"b\\c\n\u0001");
        map.put("d", 1.0);
        map.put("f", 0.5);
        map.put("n", 42L);
        map.put("nan", Double.NaN);
        map.put("b", true);
        map.put("empty", new ArrayList<>());
        map.put("nul", null);
        assertEquals("{\n"
                + "  \"s\": \"a\\\"b\\\\c\\n\\u0001\",\n"
                + "  \"d\": 1.0,\n"
                + "  \"f\": 0.5,\n"
                + "  \"n\": 42,\n"
                + "  \"nan\": null,\n"
                + "  \"b\": true,\n"
                + "  \"empty\": [],\n"
                + "  \"nul\": null\n"
                + "}\n", CaptureJson.write(map));
    }
}

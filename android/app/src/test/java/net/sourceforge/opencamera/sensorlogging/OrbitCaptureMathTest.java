package net.sourceforge.opencamera.sensorlogging;

import org.junit.Test;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class OrbitCaptureMathTest {
    // Pixel 10 Pro main lens (physical camera 2): LENS_INTRINSIC_CALIBRATION, 4080x3072 pre-correction array.
    static final double FX = 2849.42, FY = 2849.42, CX = 2044.05, CY = 1546.95;
    static final int SENSOR_W = 4080, SENSOR_H = 3072;

    private static OrbitCaptureMath.ExposurePlan plan(long exposureNs, int iso, long capNs, int maxBoost) {
        return OrbitCaptureMath.planExposure(exposureNs, iso, 100, capNs, 26_345L, 16_000_000_000L,
                21, 5333, 100, maxBoost, 33_333_333L);
    }

    @Test
    public void capShortensExposureAndRaisesIsoToKeepBrightness() {
        OrbitCaptureMath.ExposurePlan p = plan(20_000_000L, 100, 4_000_000L, 1599);
        assertEquals(4_000_000L, p.exposureTimeNs);
        assertEquals(500, p.sensitivity);
        assertEquals(100, p.postRawSensitivityBoost);
        assertEquals(500.0, p.requiredTotalIso, 1e-9);
        assertEquals(0.0, p.shortfallEv, 1e-9);
        assertTrue(p.capApplied);
    }

    @Test
    public void exposureBelowCapIsKept() {
        OrbitCaptureMath.ExposurePlan p = plan(2_000_000L, 64, 4_000_000L, 1599);
        assertEquals(2_000_000L, p.exposureTimeNs);
        assertEquals(64, p.sensitivity);
        assertFalse(p.capApplied);
        assertEquals(0.0, p.shortfallEv, 1e-9);
    }

    @Test
    public void darkSceneUsesBoostThenReportsShortfall() {
        OrbitCaptureMath.ExposurePlan boosted = plan(33_000_000L, 3000, 4_000_000L, 1599);
        assertEquals(5333, boosted.sensitivity);
        assertEquals(24750.0, boosted.requiredTotalIso, 1e-6);
        assertEquals(464, boosted.postRawSensitivityBoost);
        assertEquals(0.0, boosted.shortfallEv, 0.01);

        OrbitCaptureMath.ExposurePlan noBoost = plan(33_000_000L, 3000, 4_000_000L, 0);
        assertEquals(5333, noBoost.sensitivity);
        assertEquals(-1, noBoost.postRawSensitivityBoost);
        assertEquals(Math.log(24750.0 / 5333.0) / Math.log(2.0), noBoost.shortfallEv, 1e-9);
    }

    @Test
    public void frameDurationBoundsExposureWithoutCap() {
        OrbitCaptureMath.ExposurePlan p = plan(50_000_000L, 100, 0L, 1599);
        assertEquals(33_333_333L, p.exposureTimeNs);
        assertTrue(p.capApplied);
        assertEquals(150.0, p.requiredTotalIso, 1e-3);
    }

    @Test
    public void mapsPixelMainLensIntrinsicsTo1080p() {
        OrbitCaptureMath.VideoIntrinsics v = OrbitCaptureMath.mapIntrinsicsToVideo(FX, FY, CX, CY, 0.0,
                0, 0, SENSOR_W, SENSOR_H, 1920, 1080);
        assertEquals(1920.0 / 4080.0, v.scale, 1e-12);
        assertEquals(0.0, v.windowLeft, 1e-9);
        assertEquals(4080.0, v.windowWidth, 1e-9);
        assertEquals(2295.0, v.windowHeight, 1e-9);
        assertEquals(388.5, v.windowTop, 1e-9);
        assertEquals(1340.904, v.fx, 1e-3);
        assertEquals(1340.904, v.fy, 1e-3);
        assertEquals(961.906, v.cx, 1e-3);
        assertEquals((CY - 388.5) * 1920.0 / 4080.0, v.cy, 1e-9);
    }

    @Test
    public void mapsTo4kAndFourByThreeWindows() {
        OrbitCaptureMath.VideoIntrinsics uhd = OrbitCaptureMath.mapIntrinsicsToVideo(FX, FY, CX, CY, 0.0,
                0, 0, SENSOR_W, SENSOR_H, 3840, 2160);
        assertEquals(3840.0 / 4080.0, uhd.scale, 1e-12);
        assertEquals(2681.807, uhd.fx, 1e-3);

        // 4:3 (1.333) output is wider than the 4080x3072 (1.328) array: full width, cropped height.
        OrbitCaptureMath.VideoIntrinsics vga = OrbitCaptureMath.mapIntrinsicsToVideo(FX, FY, CX, CY, 0.0,
                0, 0, SENSOR_W, SENSOR_H, 640, 480);
        assertEquals(4080.0, vga.windowWidth, 1e-9);
        assertEquals(3060.0, vga.windowHeight, 1e-9);
        assertEquals(6.0, vga.windowTop, 1e-9);

        // A crop region offset in the sensor shifts the principal point.
        OrbitCaptureMath.VideoIntrinsics cropped = OrbitCaptureMath.mapIntrinsicsToVideo(FX, FY, CX, CY, 0.0,
                1020, 768, 2040, 1536, 1920, 1080);
        assertEquals(1920.0 / 2040.0, cropped.scale, 1e-12);
        assertEquals((CX - 1020) * 1920.0 / 2040.0, cropped.cx, 1e-9);
    }

    /** Rotating the displayed frame must agree with projecting through the rotated intrinsics. */
    @Test
    public void rotatedIntrinsicsMatchRotatedPixels() {
        double fx = 1300, fy = 1310, cx = 950, cy = 560;
        int w = 1920, h = 1080;
        double x = 0.21, y = -0.13; // normalized camera ray X/Z, Y/Z
        double u = fx * x + cx, v = fy * y + cy;
        double[][] expected = {
                {u, v},
                {h - v, u},
                {w - u, h - v},
                {v, w - u},
        };
        double[][] rays = {{x, y}, {-y, x}, {-x, -y}, {y, -x}};
        for (int i = 0; i < 4; ++i) {
            double[] r = OrbitCaptureMath.rotateIntrinsics(fx, fy, cx, cy, w, h, 90 * i);
            double u2 = r[0] * rays[i][0] + r[2];
            double v2 = r[1] * rays[i][1] + r[3];
            assertArrayEquals("rotation " + 90 * i, expected[i], new double[]{u2, v2}, 1e-9);
        }
    }

    private static double[] tangential(double p1, double p2, double x, double y) {
        double r2 = x * x + y * y;
        return new double[]{2 * p1 * x * y + p2 * (r2 + 2 * x * x), p1 * (r2 + 2 * y * y) + 2 * p2 * x * y};
    }

    @Test
    public void rotatedTangentialDistortionMatchesRotatedDisplacement() {
        double p1 = 0.0013, p2 = -0.0021, x = 0.31, y = -0.17;
        double[] d = tangential(p1, p2, x, y);
        // Clockwise display rotation maps a normalized point (x, y) to (-y, x) for 90 degrees.
        double[][] point = {{x, y}, {-y, x}, {-x, -y}, {y, -x}};
        double[][] displacement = {{d[0], d[1]}, {-d[1], d[0]}, {-d[0], -d[1]}, {d[1], -d[0]}};
        for (int i = 0; i < 4; ++i) {
            double[] p = OrbitCaptureMath.rotateTangential(p1, p2, 90 * i);
            assertArrayEquals("rotation " + 90 * i, displacement[i],
                    tangential(p[0], p[1], point[i][0], point[i][1]), 1e-12);
        }
    }

    @Test
    public void predictedBlurMatchesDuckDiagnosis() {
        double fx1080 = FX * 1920.0 / 4080.0;
        double yaw = Math.toRadians(19.0);
        double blur = OrbitCaptureMath.predictedBlurPx(1.0 / 250.0, fx1080, 1101.45, 0.0, yaw, 0.0);
        assertEquals(1.78, blur, 0.01);
        assertTrue(blur > OrbitCaptureMath.BLUR_WARNING_PX);
        // ~10 deg/s is the 1 px threshold at 1/250 s on 1080p.
        assertTrue(OrbitCaptureMath.predictedBlurPx(1.0 / 250.0, fx1080, 1101.45,
                Math.toRadians(10.0), 0.0, 0.0) < OrbitCaptureMath.BLUR_WARNING_PX);
        // Roll blurs the frame corners: half-diagonal x rate.
        assertEquals(0.004 * 1101.45 * 0.5,
                OrbitCaptureMath.predictedBlurPx(0.004, fx1080, 1101.45, 0.0, 0.0, -0.5), 1e-9);
        assertEquals(0.0, OrbitCaptureMath.predictedBlurPx(0.0, fx1080, 1101.45, 1, 1, 1), 0.0);
    }

    @Test
    public void timingMarkerUsesObservedPeriodAndRespectsSensorMaximum() {
        // Pixel 10 Pro: lock requested 60 fps but the sensor ran at the observed 30 fps period.
        assertEquals(50_004_375L, OrbitCaptureMath.timingMarkerFrameDurationNs(16_666_667L, 33_336_250L, -1));
        assertEquals(50_004_375L,
                OrbitCaptureMath.timingMarkerFrameDurationNs(16_666_667L, 33_336_250L, 1_000_000_000L));
        assertEquals(40_000_000L, OrbitCaptureMath.timingMarkerFrameDurationNs(16_666_667L, 33_336_250L, 40_000_000L));
        // No steady observation yet, or the sensor cannot run any longer than the steady period.
        assertEquals(-1L, OrbitCaptureMath.timingMarkerFrameDurationNs(33_333_333L, 0L, -1));
        assertEquals(-1L, OrbitCaptureMath.timingMarkerFrameDurationNs(16_666_667L, 33_336_250L, 33_336_250L));
    }
}

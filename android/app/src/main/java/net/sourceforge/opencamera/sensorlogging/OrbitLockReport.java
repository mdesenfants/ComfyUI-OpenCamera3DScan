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

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * What the orbit capture lock requested for one recording (manifest {@code capture_controls}).
 * Filled in by the camera controller before recording starts; afterwards only the timing-marker
 * counters change, on the UI thread, until the recording stops.
 */
public final class OrbitLockReport {
    public static final String MODE_LOCKED = "orbit_locked";
    public static final String MODE_AUTO = "auto";
    public static final String EXPOSURE_MANUAL_CAPPED = "manual_capped_iso_compensated";

    public boolean requested;
    public boolean applied;
    /** Why the lock was not (fully) applied; null when applied. */
    public String unavailableReason;
    public long maxExposureNs;
    public Double captureFps;

    public Long meteredExposureNs;
    public Integer meteredIso;
    public Integer meteredPostRawBoost;
    public Long meteredFrameDurationNs;
    public Float meteredFocusDistanceDiopters;
    public Integer meteredAeState;
    public Integer meteredAfState;
    public Integer meteredAwbState;
    public String meteredActivePhysicalId;
    public Long meteredResultAgeMs;

    public String exposureMethod;
    public Long lockedExposureNs;
    public Integer lockedIso;
    public Integer lockedPostRawBoost;
    public Long lockedFrameDurationNs;
    public Double requiredTotalIso;
    public Double isoShortfallEv;
    public boolean exposureCapApplied;

    public String focusMethod;
    public Float lockedFocusDistanceDiopters;
    public String whiteBalanceMethod;
    public float[] lockedColorCorrectionGains;
    public Float zoomRatioRequested;
    public int[] cropRegionRequested;
    public Integer distortionCorrectionModeRequested;
    public String expectedPhysicalId;
    public final List<String> notes = new ArrayList<>();

    /** Timing markers (UI thread writes while recording; read after the recording stops). */
    public volatile String timingMarkerStatus = "not_scheduled";
    public volatile long timingMarkerIntervalMs;
    public volatile long timingMarkerFrameDurationNs;
    public volatile int timingMarkersSubmitted;
    public volatile int timingMarkersSkipped;

    public static OrbitLockReport notRequested() {
        OrbitLockReport r = new OrbitLockReport();
        r.unavailableReason = "not_requested";
        return r;
    }

    public OrbitLockReport addNote(String note) {
        if (!notes.contains(note)) notes.add(note);
        return this;
    }

    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("mode", applied ? MODE_LOCKED : MODE_AUTO);
        m.put("requested", requested);
        m.put("applied", applied);
        m.put("unavailable_reason", unavailableReason);
        m.put("max_exposure_ns", maxExposureNs > 0 ? maxExposureNs : null);
        m.put("capture_fps", captureFps);
        Map<String, Object> metered = new LinkedHashMap<>();
        metered.put("exposure_time_ns", meteredExposureNs);
        metered.put("sensitivity_iso", meteredIso);
        metered.put("post_raw_sensitivity_boost", meteredPostRawBoost);
        metered.put("frame_duration_ns", meteredFrameDurationNs);
        metered.put("focus_distance_diopters", CaptureCalibration.toDouble(meteredFocusDistanceDiopters));
        metered.put("ae_state", meteredAeState);
        metered.put("af_state", meteredAfState);
        metered.put("awb_state", meteredAwbState);
        metered.put("active_physical_id", meteredActivePhysicalId);
        metered.put("result_age_ms", meteredResultAgeMs);
        m.put("metered", metered);
        Map<String, Object> locked = new LinkedHashMap<>();
        locked.put("exposure_method", exposureMethod);
        locked.put("exposure_time_ns", lockedExposureNs);
        locked.put("sensitivity_iso", lockedIso);
        locked.put("post_raw_sensitivity_boost", lockedPostRawBoost);
        locked.put("frame_duration_ns", lockedFrameDurationNs);
        locked.put("required_total_iso", requiredTotalIso);
        locked.put("iso_shortfall_ev", isoShortfallEv);
        locked.put("exposure_cap_applied", exposureCapApplied);
        locked.put("focus_method", focusMethod);
        locked.put("focus_distance_diopters", CaptureCalibration.toDouble(lockedFocusDistanceDiopters));
        locked.put("white_balance_method", whiteBalanceMethod);
        locked.put("color_correction_gains_rggb", CaptureCalibration.floats(lockedColorCorrectionGains));
        locked.put("zoom_ratio", CaptureCalibration.toDouble(zoomRatioRequested));
        locked.put("crop_region", cropRegionRequested == null ? null : rect(cropRegionRequested));
        locked.put("distortion_correction_mode", distortionCorrectionModeRequested);
        locked.put("ois_requested", "off");
        locked.put("video_stabilization_requested", "off");
        locked.put("expected_active_physical_id", expectedPhysicalId);
        m.put("locked", locked);
        Map<String, Object> markers = new LinkedHashMap<>();
        markers.put("status", timingMarkerStatus);
        markers.put("interval_ms", timingMarkerIntervalMs > 0 ? timingMarkerIntervalMs : null);
        markers.put("frame_duration_ns", timingMarkerFrameDurationNs > 0 ? timingMarkerFrameDurationNs : null);
        markers.put("submitted_count", timingMarkersSubmitted);
        markers.put("skipped_count", timingMarkersSkipped);
        m.put("timing_markers", markers);
        m.put("lock_notes", Collections.unmodifiableList(new ArrayList<>(notes)));
        return m;
    }

    static Map<String, Object> rect(int[] ltwh) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("left", ltwh[0]);
        m.put("top", ltwh[1]);
        m.put("width", ltwh[2]);
        m.put("height", ltwh[3]);
        return m;
    }
}

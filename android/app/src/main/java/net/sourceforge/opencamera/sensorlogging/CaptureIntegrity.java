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
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Pure (JVM-testable) alignment of Camera2 {@code Image.getTimestamp()} callbacks with encoded MP4
 * presentation timestamps, following capture package spec v1:
 * <ol>
 *   <li>one offset between the presentation and camera timelines is estimated by anchoring the
 *   first encoded PTS to nearby camera timestamps (and the first camera timestamp to nearby
 *   encoded PTS), never assuming callback 0 equals encoded sample 0;</li>
 *   <li>each encoded PTS is matched, in presentation order and one-to-one, to the nearest camera
 *   timestamp; a match is valid only when its residual is strictly below one half of the smaller
 *   adjacent spacing in the camera and presentation streams (which also guarantees uniqueness);</li>
 *   <li>competing offsets with materially equal scores are rejected as ambiguous.</li>
 * </ol>
 */
public final class CaptureIntegrity {
    public static final double MIN_ENCODED_MATCH_RATIO = 0.95;
    public static final double MIN_CAMERA_ACCOUNTED_RATIO = 0.95;
    /** Number of anchor candidates evaluated on each side of the timelines. */
    public static final int MAX_ANCHOR_CANDIDATES = 240;
    /** MP4 timestamps are microsecond-quantized; cost differences below this are not material. */
    public static final long AMBIGUITY_FLOOR_NS = 1_000L;
    /**
     * A runner-up offset is ambiguous unless its cost exceeds the best by at least this fraction of
     * the best offset's mean matched residual.
     */
    public static final double AMBIGUITY_RELATIVE_MARGIN = 0.5;

    public static final class Result {
        public final boolean verified;
        public final List<String> failureCodes;
        public final int cameraFrameCount;
        public final int encodedFrameCount;
        public final int matchedCount;
        public final int droppedCameraCount;
        public final int extraEncodedCount;
        public final int preRollCount;
        public final int postRollCount;
        public final double matchRatio;
        public final double cameraAccountedRatio;
        public final double cameraMatchRatio;
        public final boolean hasOffset;
        public final long estimatedOffsetNs;
        public final long medianResidualNs;
        public final long p95ResidualNs;
        public final long maxResidualNs;
        public final long maxRelativeErrorNs;
        public final long encodedFrameDurationNs;
        public final long halfFrameToleranceNs;
        public final double encodedAverageFps;
        private final long[] cameraTimestampNs;
        private final long[] presentationTimeUs;
        private final int[] cameraIndexForEncoded;

        private Result(Builder b) {
            this.failureCodes = Collections.unmodifiableList(new ArrayList<>(b.failureCodes));
            this.verified = failureCodes.isEmpty();
            this.cameraFrameCount = b.cameraTimestampNs == null ? 0 : b.cameraTimestampNs.length;
            this.encodedFrameCount = b.presentationTimeUs == null ? 0 : b.presentationTimeUs.length;
            this.matchedCount = b.matchedCount;
            this.droppedCameraCount = b.droppedCameraCount;
            this.extraEncodedCount = b.extraEncodedCount;
            this.preRollCount = b.preRollCount;
            this.postRollCount = b.postRollCount;
            this.matchRatio = b.matchRatio;
            this.cameraAccountedRatio = b.cameraAccountedRatio;
            this.cameraMatchRatio = b.cameraMatchRatio;
            this.hasOffset = b.hasOffset;
            this.estimatedOffsetNs = b.estimatedOffsetNs;
            this.medianResidualNs = b.medianResidualNs;
            this.p95ResidualNs = b.p95ResidualNs;
            this.maxResidualNs = b.maxResidualNs;
            this.maxRelativeErrorNs = b.maxRelativeErrorNs;
            this.encodedFrameDurationNs = b.encodedFrameDurationNs;
            this.halfFrameToleranceNs = b.halfFrameToleranceNs;
            this.encodedAverageFps = b.encodedAverageFps;
            this.cameraTimestampNs = b.cameraTimestampNs == null ? new long[0] : b.cameraTimestampNs.clone();
            this.presentationTimeUs = b.presentationTimeUs == null ? new long[0] : b.presentationTimeUs.clone();
            this.cameraIndexForEncoded = b.cameraIndexForEncoded == null
                    ? new int[0] : b.cameraIndexForEncoded.clone();
        }

        /** True when every encoded sample has exactly one camera timestamp. */
        public boolean isCompleteMap() {
            return encodedFrameCount > 0 && matchedCount == encodedFrameCount
                    && cameraIndexForEncoded.length == encodedFrameCount;
        }

        /** @return the matched camera index for an encoded index, or -1. */
        public int cameraIndexForEncoded(int encodedIndex) {
            if (encodedIndex < 0 || encodedIndex >= cameraIndexForEncoded.length) return -1;
            return cameraIndexForEncoded[encodedIndex];
        }

        public long[] cameraTimestampsNs() {
            return cameraTimestampNs.clone();
        }

        public long[] presentationTimesUs() {
            return presentationTimeUs.clone();
        }

        public long firstMatchedCameraNs() {
            for (int index : cameraIndexForEncoded) if (index >= 0) return cameraTimestampNs[index];
            return cameraTimestampNs.length > 0 ? cameraTimestampNs[0] : -1;
        }

        public long lastMatchedCameraNs() {
            for (int i = cameraIndexForEncoded.length - 1; i >= 0; --i) {
                if (cameraIndexForEncoded[i] >= 0) return cameraTimestampNs[cameraIndexForEncoded[i]];
            }
            return cameraTimestampNs.length > 0 ? cameraTimestampNs[cameraTimestampNs.length - 1] : -1;
        }

        /**
         * Authoritative frame map, one row per matched encoded sample. Relative values use the first
         * matched row as origin.
         */
        public String frameTimingCsv() {
            StringBuilder text = new StringBuilder(
                    "encoded_index,presentation_timestamp_us,camera_timestamp_ns,camera_relative_ns,relative_error_ns\n");
            int origin = -1;
            for (int i = 0; i < cameraIndexForEncoded.length; ++i) {
                int cameraIndex = cameraIndexForEncoded[i];
                if (cameraIndex < 0) continue;
                if (origin < 0) origin = i;
                long cameraNs = cameraTimestampNs[cameraIndex];
                long relative = cameraNs - cameraTimestampNs[cameraIndexForEncoded[origin]];
                long error = relative - (presentationTimeUs[i] - presentationTimeUs[origin]) * 1000L;
                text.append(i).append(',')
                        .append(presentationTimeUs[i]).append(',')
                        .append(cameraNs).append(',')
                        .append(relative).append(',')
                        .append(error).append('\n');
            }
            return text.toString();
        }
    }

    private static final class Builder {
        final List<String> failureCodes = new ArrayList<>();
        long[] cameraTimestampNs;
        long[] presentationTimeUs;
        int[] cameraIndexForEncoded;
        int matchedCount;
        int droppedCameraCount;
        int extraEncodedCount;
        int preRollCount;
        int postRollCount;
        double matchRatio;
        double cameraAccountedRatio;
        double cameraMatchRatio;
        boolean hasOffset;
        long estimatedOffsetNs;
        long medianResidualNs = -1;
        long p95ResidualNs = -1;
        long maxResidualNs = -1;
        long maxRelativeErrorNs = -1;
        long encodedFrameDurationNs = -1;
        long halfFrameToleranceNs = -1;
        double encodedAverageFps;

        Result fail(String code) {
            if (!failureCodes.contains(code)) failureCodes.add(code);
            return new Result(this);
        }

        void addFailure(String code) {
            if (!failureCodes.contains(code)) failureCodes.add(code);
        }
    }

    /**
     * Score of one candidate offset. The cost charges every unmatched encoded sample the full
     * half-frame tolerance, so a partial alignment with small residuals cannot beat a complete one.
     */
    private static final class Candidate {
        final long offsetNs;
        final int matched;
        final double costNs;
        final double meanResidualNs;

        Candidate(long offsetNs, int matched, double costNs, double meanResidualNs) {
            this.offsetNs = offsetNs;
            this.matched = matched;
            this.costNs = costNs;
            this.meanResidualNs = meanResidualNs;
        }
    }

    private CaptureIntegrity() {
    }

    public static Result align(long[] cameraTimestampNs, long[] presentationTimeUs) {
        Builder b = new Builder();
        b.cameraTimestampNs = cameraTimestampNs == null ? null : cameraTimestampNs.clone();
        b.presentationTimeUs = presentationTimeUs == null ? null : presentationTimeUs.clone();
        if (cameraTimestampNs == null || cameraTimestampNs.length < 2) {
            return b.fail(CaptureFailureCodes.FRAME_EXPORT_INCOMPLETE);
        }
        if (presentationTimeUs == null || presentationTimeUs.length < 2) {
            return b.fail(CaptureFailureCodes.FRAME_COUNT_MISMATCH);
        }
        final long[] camera = b.cameraTimestampNs;
        final long[] pts = b.presentationTimeUs;
        for (int i = 1; i < camera.length; ++i) {
            if (camera[i] <= camera[i - 1]) return b.fail(CaptureFailureCodes.FRAME_STREAM_NONMONOTONIC);
        }
        for (int i = 1; i < pts.length; ++i) {
            if (pts[i] <= pts[i - 1]) return b.fail(CaptureFailureCodes.MP4_UNORDERED_PTS);
        }
        final int n = camera.length;
        final int e = pts.length;
        final long[] encoded = new long[e];
        for (int i = 0; i < e; ++i) encoded[i] = pts[i] * 1000L;
        final long[] cameraSpacing = adjacentMinSpacing(camera);
        final long[] encodedSpacing = adjacentMinSpacing(encoded);

        long[] encodedDeltas = new long[e - 1];
        for (int i = 1; i < e; ++i) encodedDeltas[i - 1] = encoded[i] - encoded[i - 1];
        b.encodedFrameDurationNs = median(encodedDeltas);
        b.halfFrameToleranceNs = b.encodedFrameDurationNs / 2;
        b.encodedAverageFps = (e - 1) * 1e9 / (double) (encoded[e - 1] - encoded[0]);

        // Offset candidates: first encoded anchored to camera[k], and camera[0] anchored to encoded[m].
        List<Candidate> candidates = new ArrayList<>();
        int minEligible = Math.max(2, (int) Math.ceil(e * 0.5));
        final long penalty = Math.max(1, b.halfFrameToleranceNs);
        for (int k = 0; k < Math.min(n, MAX_ANCHOR_CANDIDATES); ++k) {
            Candidate c = refinedCandidate(camera[k] - encoded[0], camera, encoded,
                    cameraSpacing, encodedSpacing, penalty);
            if (c.matched >= minEligible) candidates.add(c);
        }
        for (int m = 1; m < Math.min(e, MAX_ANCHOR_CANDIDATES); ++m) {
            Candidate c = refinedCandidate(camera[0] - encoded[m], camera, encoded,
                    cameraSpacing, encodedSpacing, penalty);
            if (c.matched >= minEligible) candidates.add(c);
        }
        if (candidates.isEmpty()) {
            b.matchRatio = 0.0;
            b.extraEncodedCount = e;
            return b.fail(CaptureFailureCodes.ALIGNMENT_MATCH_RATIO_LOW);
        }
        Candidate best = null;
        for (Candidate c : candidates) {
            if (best == null || c.costNs < best.costNs
                    || (c.costNs == best.costNs && c.matched > best.matched)) {
                best = c;
            }
        }
        Candidate runnerUp = null;
        for (Candidate c : candidates) {
            if (Math.abs(c.offsetNs - best.offsetNs) < penalty) continue;
            if (runnerUp == null || c.costNs < runnerUp.costNs) runnerUp = c;
        }
        if (runnerUp != null) {
            double margin = Math.max(AMBIGUITY_FLOOR_NS, AMBIGUITY_RELATIVE_MARGIN * best.meanResidualNs);
            if (runnerUp.costNs - best.costNs < margin) {
                b.addFailure(CaptureFailureCodes.ALIGNMENT_AMBIGUOUS);
            }
        }

        // Refine to a single robust offset (median of matched camera - encoded differences).
        int[] assignment = new int[e];
        match(best.offsetNs, camera, encoded, cameraSpacing, encodedSpacing, assignment);
        long[] differences = new long[best.matched];
        int d = 0;
        for (int i = 0; i < e; ++i) {
            if (assignment[i] >= 0) differences[d++] = camera[assignment[i]] - encoded[i];
        }
        long offset = best.offsetNs;
        long refined = median(differences);
        int[] refinedAssignment = new int[e];
        if (match(refined, camera, encoded, cameraSpacing, encodedSpacing, refinedAssignment) >= best.matched) {
            offset = refined;
            assignment = refinedAssignment;
        }
        b.hasOffset = true;
        b.estimatedOffsetNs = offset;
        b.cameraIndexForEncoded = assignment;

        int matched = 0;
        int firstMatched = -1;
        List<Long> residuals = new ArrayList<>();
        long maxRelative = 0;
        boolean relativeWithinTolerance = true;
        for (int i = 0; i < e; ++i) {
            int j = assignment[i];
            if (j < 0) continue;
            matched++;
            if (firstMatched < 0) firstMatched = i;
            residuals.add(Math.abs(camera[j] - encoded[i] - offset));
            long relativeError = (camera[j] - camera[assignment[firstMatched]])
                    - (encoded[i] - encoded[firstMatched]);
            maxRelative = Math.max(maxRelative, Math.abs(relativeError));
            if (Math.abs(relativeError) * 2 >= Math.min(cameraSpacing[j], encodedSpacing[i])) {
                relativeWithinTolerance = false;
            }
        }
        b.matchedCount = matched;
        b.extraEncodedCount = e - matched;
        b.matchRatio = matched / (double) e;

        long windowStart = encoded[0] + offset - encodedSpacing[0] / 2;
        long windowEnd = encoded[e - 1] + offset + encodedSpacing[e - 1] / 2;
        int pre = 0;
        int post = 0;
        for (long t : camera) {
            if (t < windowStart) pre++;
            else if (t > windowEnd) post++;
        }
        int inWindow = n - pre - post;
        b.preRollCount = pre;
        b.postRollCount = post;
        b.droppedCameraCount = Math.max(0, inWindow - matched);
        b.cameraAccountedRatio = inWindow == 0 ? 0.0
                : Math.min(1.0, (matched + b.droppedCameraCount) / (double) inWindow);
        b.cameraMatchRatio = inWindow == 0 ? 0.0 : matched / (double) inWindow;

        long[] sorted = new long[residuals.size()];
        for (int i = 0; i < sorted.length; ++i) sorted[i] = residuals.get(i);
        Arrays.sort(sorted);
        b.medianResidualNs = sorted[sorted.length / 2];
        b.p95ResidualNs = sorted[Math.max(0, (int) Math.ceil(0.95 * sorted.length) - 1)];
        b.maxResidualNs = sorted[sorted.length - 1];
        b.maxRelativeErrorNs = maxRelative;

        if (matched < 2) b.addFailure(CaptureFailureCodes.FRAME_COUNT_MISMATCH);
        if (b.matchRatio < MIN_ENCODED_MATCH_RATIO) b.addFailure(CaptureFailureCodes.ALIGNMENT_MATCH_RATIO_LOW);
        if (b.cameraAccountedRatio < MIN_CAMERA_ACCOUNTED_RATIO) {
            b.addFailure(CaptureFailureCodes.FRAME_COUNT_MISMATCH);
        }
        // Every matched residual must stay strictly inside half a frame so each match is unique.
        if (b.p95ResidualNs >= b.halfFrameToleranceNs || b.maxResidualNs >= b.halfFrameToleranceNs
                || !relativeWithinTolerance) {
            b.addFailure(CaptureFailureCodes.ALIGNMENT_RESIDUAL_HIGH);
        }
        return new Result(b);
    }

    /** Scores an anchor offset and its median-refined offset; returns the cheaper one. */
    private static Candidate refinedCandidate(long anchorOffset, long[] camera, long[] encoded,
            long[] cameraSpacing, long[] encodedSpacing, long penalty) {
        Candidate anchor = evaluate(anchorOffset, camera, encoded, cameraSpacing, encodedSpacing, penalty);
        if (anchor.matched == 0) return anchor;
        int[] assignment = new int[encoded.length];
        match(anchorOffset, camera, encoded, cameraSpacing, encodedSpacing, assignment);
        long[] differences = new long[anchor.matched];
        int d = 0;
        for (int i = 0; i < encoded.length; ++i) {
            if (assignment[i] >= 0) differences[d++] = camera[assignment[i]] - encoded[i];
        }
        long refinedOffset = median(differences);
        if (refinedOffset == anchorOffset) return anchor;
        Candidate refined = evaluate(refinedOffset, camera, encoded, cameraSpacing, encodedSpacing, penalty);
        return refined.costNs < anchor.costNs ? refined : anchor;
    }

    private static Candidate evaluate(long offset, long[] camera, long[] encoded,
            long[] cameraSpacing, long[] encodedSpacing, long penalty) {
        int j = 0;
        int lastCamera = -1;
        int matched = 0;
        double sum = 0.0;
        for (int i = 0; i < encoded.length; ++i) {
            long target = encoded[i] + offset;
            while (j + 1 < camera.length && camera[j + 1] <= target) j++;
            int nearest = (j + 1 < camera.length && camera[j + 1] - target < Math.abs(target - camera[j]))
                    ? j + 1 : j;
            long residual = Math.abs(camera[nearest] - target);
            if (nearest > lastCamera
                    && residual * 2 < Math.min(cameraSpacing[nearest], encodedSpacing[i])) {
                lastCamera = nearest;
                matched++;
                sum += residual;
            }
        }
        double cost = (sum + (encoded.length - matched) * (double) penalty) / encoded.length;
        return new Candidate(offset, matched, cost, matched == 0 ? penalty : sum / matched);
    }

    private static int match(long offset, long[] camera, long[] encoded,
            long[] cameraSpacing, long[] encodedSpacing, int[] assignment) {
        int j = 0;
        int lastCamera = -1;
        int matched = 0;
        for (int i = 0; i < encoded.length; ++i) {
            assignment[i] = -1;
            long target = encoded[i] + offset;
            while (j + 1 < camera.length && camera[j + 1] <= target) j++;
            int nearest = (j + 1 < camera.length && camera[j + 1] - target < Math.abs(target - camera[j]))
                    ? j + 1 : j;
            long residual = Math.abs(camera[nearest] - target);
            if (nearest > lastCamera
                    && residual * 2 < Math.min(cameraSpacing[nearest], encodedSpacing[i])) {
                assignment[i] = nearest;
                lastCamera = nearest;
                matched++;
            }
        }
        return matched;
    }

    private static long[] adjacentMinSpacing(long[] values) {
        long[] spacing = new long[values.length];
        for (int i = 0; i < values.length; ++i) {
            long s = Long.MAX_VALUE;
            if (i > 0) s = Math.min(s, values[i] - values[i - 1]);
            if (i + 1 < values.length) s = Math.min(s, values[i + 1] - values[i]);
            spacing[i] = s;
        }
        return spacing;
    }

    private static long median(long[] values) {
        if (values.length == 0) return 0;
        long[] sorted = values.clone();
        Arrays.sort(sorted);
        return sorted[sorted.length / 2];
    }
}

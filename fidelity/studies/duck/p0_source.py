"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Phase 0.1: what detail does the source footage actually contain?

Per-frame native-resolution sharpness inside the object mask, gyro-implied motion blur,
silhouette edge-spread width, orange-bill native footprint, and codec/GOP effects.
Read-only on all prior artifacts.
"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from _duck import CON, FRAMES  # noqa: E402
from fid_common import FID  # noqa: E402

OUT = FID / "phase0"  # the reproduction work_dir, never the historical study directory
SRC = _duck.FID / "source"  # historical inputs: original video, gyro and frame-timing CSVs (read only)
FFPROBE = shutil.which("ffprobe") or "ffprobe"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
VID = SRC / "VID_20261127_093325.mp4"
FOCAL_NATIVE_PX = 1450.397  # fit K, 1085x1956 frame; native is 1080x1920 (<0.5% different)


def load_gyro():
    a = np.loadtxt(SRC / "VID_20261127_093325_gyro.csv", delimiter=",")
    return a[:, 3].astype(np.int64), a[:, :3]


def frame_types():
    out = json.loads(subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pict_type,pkt_size",
         "-of", "json", str(VID)], capture_output=True, text=True, check=True).stdout)["frames"]
    return [f["pict_type"] for f in out], [int(f["pkt_size"]) for f in out]


def edge_width(gray, mask):
    """Median 10-90 style edge spread (px) along the silhouette from contrast/peak-gradient."""
    m = (mask > 127).astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    g = cv2.GaussianBlur(gray, (0, 0), 0.7)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gm = np.hypot(gx, gy)
    inner = cv2.erode(m, np.ones((9, 9), np.uint8)).astype(bool)
    outer = ~cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(bool)
    k = np.ones((15, 15), np.float32) / 225.0
    f_in = cv2.filter2D(np.where(inner, gray, 0).astype(np.float32), -1, k) / np.maximum(
        cv2.filter2D(inner.astype(np.float32), -1, k), 1e-4)
    f_out = cv2.filter2D(np.where(outer, gray, 0).astype(np.float32), -1, k) / np.maximum(
        cv2.filter2D(outer.astype(np.float32), -1, k), 1e-4)
    contrast = np.abs(f_in - f_out)
    # peak gradient within 3 px of the edge pixel
    peak = cv2.dilate(gm, np.ones((5, 5), np.uint8))
    sel = edge & (contrast > 25)
    if sel.sum() < 200:
        return None
    w = contrast[sel] / np.maximum(peak[sel], 1e-3)
    return float(np.median(np.clip(w, 0.5, 20)))


def bill_footprint(bgr, mask):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    orange = ((hsv[..., 0] <= 16) & (hsv[..., 1] > 145) & (hsv[..., 2] > 90) & (mask > 127)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[i]
    if area < 180:
        return None
    ys, xs = np.nonzero(lab == i)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    return dict(bbox=[int(x), int(y), int(x + w), int(y + h)], area=int(area), short_px=float(min(rw, rh)),
                long_px=float(max(rw, rh)))


def hf_fraction(gray_crop):
    g = gray_crop - gray_crop.mean()
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)
    F = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    h, w = F.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot((yy - h / 2) / (h / 2), (xx - w / 2) / (w / 2))
    tot = F.sum() + 1e-9
    return float(F[r > 0.25].sum() / tot), float(F[r > 0.5].sum() / tot)


def main():
    masks = json.load(open(CON / "masks/masks.json"))["rows"]
    poses = json.load(open(CON / "poses/poses.json"))
    bias = np.array(poses["gyro_bias_rad_s"], float)
    gt, gv = load_gyro()
    gv = gv - bias
    timing = list(csv.DictReader(open(SRC / "VID_20261127_093325_frame_timing.csv")))
    types, sizes = frame_types()
    rows = []
    for i in range(906):
        bgr = cv2.imread(str(FRAMES / f"image_{i:06d}.jpg"))
        mk = cv2.imread(str(CON / "masks" / masks[i]["mask"]), cv2.IMREAD_GRAYSCALE)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inner = cv2.erode((mk > 127).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ys, xs = np.nonzero(mk > 127)
        if len(xs) < 500:
            rows.append(dict(i=i, ok=False))
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8
        gm = np.hypot(gx, gy)
        # texture-free duck body: use gradient energy in the 90th percentile as a detail index
        vals = gm[inner]
        t = int(timing[i]["camera_timestamp_ns"])
        lo, hi = t, t + 16_666_000
        sel = (gt >= lo) & (gt <= hi)
        w = gv[sel] if sel.any() else gv[np.searchsorted(gt, t):np.searchsorted(gt, t) + 1]
        wperp = np.hypot(w[:, 0], w[:, 1])
        wmean, wmax = float(wperp.mean()), float(wperp.max())
        crop = gray[y0:y1, x0:x1]
        hf1, hf2 = hf_fraction(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA))
        bill = bill_footprint(bgr, mk)
        row = dict(
            i=i, ok=True, pict=types[i], pkt_bytes=sizes[i], status=masks[i]["status"],
            registered=bool(poses["frames"][i]["registered"]), bbox=[int(x0), int(y0), int(x1), int(y1)],
            obj_px=int(inner.sum()), lap_var=float(lap[inner].var()), grad_p90=float(np.percentile(vals, 90)),
            grad_p99=float(np.percentile(vals, 99)), edge_width_px=edge_width(gray, mk),
            hf_frac_0p25=hf1, hf_frac_0p5=hf2, gyro_perp_mean=wmean, gyro_perp_max=wmax,
            blur_px_60=wmean * (1 / 60) * FOCAL_NATIVE_PX, blur_px_120=wmean * (1 / 120) * FOCAL_NATIVE_PX,
            shift_px_per_frame=wmean * (1 / 30) * FOCAL_NATIVE_PX, bill=bill,
        )
        rows.append(row)
        if i % 100 == 0:
            print(i, row["lap_var"], row["edge_width_px"], flush=True)
    ok = [r for r in rows if r.get("ok")]
    a = lambda k: np.array([r[k] for r in ok if r.get(k) is not None], float)
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    lv, gp, bp, ew = a("lap_var"), a("grad_p90"), a("blur_px_60"), a("edge_width_px")
    by_type = {}
    for t in sorted(set(r["pict"] for r in ok)):
        s = [r for r in ok if r["pict"] == t]
        by_type[t] = dict(n=len(s), mean_pkt_kB=float(np.mean([r["pkt_bytes"] for r in s]) / 1024),
                          median_grad_p90=float(np.median([r["grad_p90"] for r in s])),
                          median_lap_var=float(np.median([r["lap_var"] for r in s])))
    # bill
    bills = [r["bill"] for r in ok if r["bill"]]
    bshort = np.array([b["short_px"] for b in bills]); blong = np.array([b["long_px"] for b in bills])
    reg_bill = [r["bill"]["short_px"] for r in ok if r["bill"] and r["registered"]]
    # JPEG-vs-video decode check on frame 300
    tmp = OUT / "ffmpeg_f300.png"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(VID), "-vf", "select=eq(n\\,300)", "-vframes", "1", str(tmp)], check=True)
    d = cv2.imread(str(tmp)); j = cv2.imread(str(FRAMES / "image_000300.jpg"))
    d = cv2.rotate(d, cv2.ROTATE_90_CLOCKWISE) if d.shape[0] < d.shape[1] else d
    psnr = float(cv2.PSNR(d, j)) if d.shape == j.shape else None
    lap_d = float(cv2.Laplacian(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    lap_j = float(cv2.Laplacian(cv2.cvtColor(j, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    # frames ranked by detail: normalized grad_p90 penalised by gyro blur
    detail = gp / np.median(gp)
    order = np.argsort(-detail)
    ids = np.array([r["i"] for r in ok if r.get("grad_p90") is not None])
    summary = dict(
        source=dict(path=str(VID), sha256=hashlib.sha256(VID.read_bytes()).hexdigest() if False else None,
                    codec="h264 High L4.2", width=1920, height=1080, display="1080x1920 portrait (rotate 90 cw)",
                    bit_rate_mbps=33.198, frames=906, encoded_fps=29.973, color="bt709 tv-range 8-bit 4:2:0",
                    note="H.264 (not HEVC) at 33 Mb/s; ~139 kB/frame average"),
        ingest_jpeg_vs_video=dict(psnr_db=psnr, laplacian_var_video=lap_d, laplacian_var_jpeg=lap_j),
        pixels_in_fit_dataset=dict(dataset_image="336x606", scale_vs_native=336 / 1080,
                                   note="descriptive/fold datasets are 0.311x downscales of the 1080x1920 frames; fitter then works at 80-160 px crops"),
        object_extent_native_px=dict(median_bbox_w=float(np.median([r["bbox"][2] - r["bbox"][0] for r in ok])),
                                     median_bbox_h=float(np.median([r["bbox"][3] - r["bbox"][1] for r in ok]))),
        sharpness=dict(lap_var_median=float(np.median(lv)), lap_var_p10_p90=[float(np.percentile(lv, 10)), float(np.percentile(lv, 90))],
                       grad_p90_median=float(np.median(gp)), grad_p90_p10_p90=[float(np.percentile(gp, 10)), float(np.percentile(gp, 90))]),
        edge_spread_px=dict(median=float(np.median(ew)), p10=float(np.percentile(ew, 10)), p90=float(np.percentile(ew, 90))),
        hf_energy_frac_above_quarter_nyquist_median=float(np.median(a("hf_frac_0p25"))),
        gyro_blur=dict(
            perp_rate_rad_s_median=float(np.median(a("gyro_perp_mean"))), perp_rate_rad_s_p95=float(np.percentile(a("gyro_perp_mean"), 95)),
            implied_blur_px_if_exposure_1_60=dict(median=float(np.median(bp)), p95=float(np.percentile(bp, 95)), max=float(bp.max())),
            implied_blur_px_if_exposure_1_120=dict(median=float(np.median(a("blur_px_120"))), p95=float(np.percentile(a("blur_px_120"), 95))),
            inter_frame_shift_px=dict(median=float(np.median(a("shift_px_per_frame"))), p95=float(np.percentile(a("shift_px_per_frame"), 95))),
            corr_gradp90_vs_gyro=corr(gp, bp), corr_lapvar_vs_gyro=corr(lv, bp),
            note="exposure time is not recorded in the capture package; blur bounds are for an assumed 1/60 and 1/120 s exposure; correlations of measured sharpness with gyro rate test whether motion blur is the dominant limiter"),
        codec_by_picture_type=by_type,
        bill_native_px=dict(detected=len(bills), of=len(ok), short_axis_median=float(np.median(bshort)), short_axis_p05_p95=[float(np.percentile(bshort, 5)), float(np.percentile(bshort, 95))],
                            long_axis_median=float(np.median(blong)), registered_short_axis_median=float(np.median(reg_bill))),
        detail_rank=dict(best_20=[int(ids[k]) for k in order[:20]], worst_20=[int(ids[k]) for k in order[-20:]]),
    )
    json.dump(summary, open(OUT / "source_stats.json", "w"), indent=1)
    json.dump(rows, open(OUT / "per_frame.json", "w"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()

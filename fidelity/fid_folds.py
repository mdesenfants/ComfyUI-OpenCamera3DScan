"""Per-capture held-out folds in VIEW space (not frame order), generated from the manifest's own cameras.

Azimuth folds A0..A{n-1}: the orbit is cut into contiguous arcs of ARC_DEG (30-45 degrees, chosen so the arcs tile
360 and divide evenly into the folds); each fold holds out every n-th arc. Elevation folds E0 (lowest viewing band)
and E1 (highest) are generated only when the capture spans enough elevation. Training = every usable frame outside
the held-out region AND its angular buffer. Test = every usable frame inside it (test_frames_all_stride1); the
estimator-cached subset test_frames is every STRIDE-th of those. Small captures (tens of frames) still get folds;
folds left with too few test or train frames are dropped and listed under "dropped" with the reason.

Up axis: manifest up_hint, else ground_plane normal, else estimated from the cameras (mean camera "up" vector,
replaced by the orbit-plane normal when the camera centres are clearly planar), so any world convention works.
Object centre: least-squares point closest to the rays through the mask centroids of all usable frames.

Poses come from one global SfM/dataset over all frames (documented pose-only leakage); masks, priors, hulls and fits
of a fold never see its held-out frames.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, MANIFEST, Rig, crop_box, jdump  # noqa: E402

ARC_CHOICES = (40.0, 30.0, 45.0)  # preference order; 40 x 9 arcs = 3 folds of 3 arcs (historical layout)
N_AZ_FOLDS = 3
AZ_BUFFER, EL_BUFFER = 10.0, 4.0
MIN_TEST, MIN_TRAIN = 3, 6
MIN_EL_SPAN = 15.0  # degrees between the 10th and 90th elevation percentiles needed for elevation folds
EL_QUANTILES = (0.3, 0.7)
EL_TIE = 1e-6  # degrees; cameras on one exact ring (synthetic orbits) fall wholly inside or outside a band


def object_centre(rig, ids):
    """Least-squares point nearest to the rays through each usable frame's mask centroid."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    used = 0
    for i in ids:
        ys, xs = np.nonzero(rig.mask(i))
        if not len(xs):
            continue
        d_cam = np.array([(xs.mean() - rig.K[0, 2]) / rig.K[0, 0], (ys.mean() - rig.K[1, 2]) / rig.K[1, 1], 1.0])
        R = rig.E[i][:3, :3]
        d = R.T @ d_cam
        d /= np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ rig.center(i)
        used += 1
    if used < 2:
        raise ValueError("need at least two usable frames with non-empty masks to locate the object")
    return np.linalg.solve(A, b), used


def estimate_up(rig, ids, c0):
    if MANIFEST.up_hint is not None:
        u = MANIFEST.up_hint / np.linalg.norm(MANIFEST.up_hint)
        return u, "manifest up_hint"
    if MANIFEST.ground_plane is not None:
        return np.asarray(MANIFEST.ground_plane["normal"], float), "manifest ground_plane normal"
    cam_up = np.array([-rig.E[i][1, :3] for i in ids])  # image -y axis in world coordinates
    u = cam_up.mean(0)
    u /= np.linalg.norm(u)
    C = np.array([rig.center(i) for i in ids]) - c0
    w, V = np.linalg.eigh(np.cov(C.T))
    n = V[:, 0]
    if w[1] > 0 and w[0] / w[1] < 0.3 and abs(n @ u) > 0.7:
        return n * np.sign(n @ u), "orbit-plane normal of the camera centres (signed by mean camera up)"
    return u, "mean camera up vector"


def view_angles(rig, ids, c0, up):
    C = np.array([rig.center(i) for i in ids])
    ref = np.eye(3)[int(np.argmin(np.abs(up)))]
    e1 = np.cross(up, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    v = C - c0
    az = np.degrees(np.arctan2(v @ e2, v @ e1)) % 360
    el = np.degrees(np.arcsin(np.clip((v @ up) / np.linalg.norm(v, axis=1), -1, 1)))
    return az, el


def adist(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def az_in_arc(az, start, width):
    return ((az - start) % 360) < width


def az_dist_to_arc(az, start, width):
    d = np.minimum(adist(az, start), adist(az, start + width))
    return np.where(az_in_arc(az, start, width), 0.0, d)


def choose_arcs(az, n_folds=N_AZ_FOLDS):
    """(arc_deg, phase, starts): the layout whose smallest fold holds the most frames."""
    best = None
    for arc in ARC_CHOICES:
        n_arcs = int(round(360 / arc))
        if n_arcs % n_folds:
            continue
        for phase in np.arange(0, arc, 2.5):
            starts = phase + arc * np.arange(n_arcs)
            counts = np.array([az_in_arc(az, s, arc).sum() for s in starts])
            key = min(counts[f::n_folds].sum() for f in range(n_folds))
            if best is None or key > best[0]:
                best = (key, arc, float(phase), starts)
    return best[1], best[2], best[3]


def build(stride=None):
    rig = Rig()
    ids = np.array(rig.usable())
    if len(ids) < MIN_TEST + MIN_TRAIN:
        raise ValueError(f"only {len(ids)} usable frames; folds need at least {MIN_TEST + MIN_TRAIN}")
    c0, n_rays = object_centre(rig, ids)
    up, up_source = estimate_up(rig, ids, c0)
    az, el = view_angles(rig, ids, c0, up)
    arc, phase, starts = choose_arcs(az)
    folds, dropped = {}, {}
    for f in range(N_AZ_FOLDS):
        arcs = [float(s) for s in starts[f::N_AZ_FOLDS]]
        region = np.zeros(len(ids), bool)
        near = np.full(len(ids), 1e9)
        for s in arcs:
            region |= az_in_arc(az, s, arc)
            near = np.minimum(near, az_dist_to_arc(az, s, arc))
        folds[f"A{f}"] = dict(kind="azimuth_arcs", arcs_start_deg=arcs, arc_width_deg=arc, buffer_deg=AZ_BUFFER,
                              region=region, buffer=(~region) & (near < AZ_BUFFER))
    lo_q, hi_q = np.quantile(el, EL_QUANTILES)
    span = float(np.quantile(el, 0.9) - np.quantile(el, 0.1))
    if span >= MIN_EL_SPAN:
        for name, region, near, band in (
                ("E0", el <= lo_q + EL_TIE, np.abs(el - lo_q), [float(el.min()), float(lo_q)]),
                ("E1", el >= hi_q - EL_TIE, np.abs(el - hi_q), [float(hi_q), float(el.max())])):
            folds[name] = dict(kind="elevation_band", band_deg=band, buffer_deg=EL_BUFFER, region=region,
                               buffer=(~region) & (near < EL_BUFFER))
    else:
        dropped["E*"] = f"elevation span p10-p90 = {span:.1f} deg < {MIN_EL_SPAN} deg"
    test_all_counts = [int(fd["region"].sum()) for fd in folds.values()]
    if stride is None:
        stride = 2 if np.median(test_all_counts) >= 120 else 1
    out = dict(schema="fidelity_folds_v1", generator="fid_folds generic v1", capture_id=MANIFEST.capture_id,
               capture_sha256=MANIFEST.capture_sha256, manifest_sha256=MANIFEST.sha256, arc_deg=arc,
               az_buffer_deg=AZ_BUFFER, el_buffer_deg=EL_BUFFER, test_stride=int(stride), arc_phase_deg=phase,
               up_world=up, up_source=up_source, orbit_center_world=c0, centre_rays=n_rays,
               elevation_span_p10_p90_deg=span, frames={}, folds={}, dropped=dropped, caveats=[
                   "poses come from one global solve over all frames (" + MANIFEST.data["pose_source"] + "); "
                   "held-out frames shaped the poses (pose-only leakage); shapes are fit on training frames only",
                   f"capture elevation spans {float(el.min()):.0f} to {float(el.max()):.0f} degrees; "
                   "angles outside the captured range are untested",
                   "arc phase chosen to maximise the smallest azimuth fold"])
    boxes = {int(i): crop_box(rig, int(i)) for i in ids}
    for k, i in enumerate(ids):
        out["frames"][str(int(i))] = dict(az=round(float(az[k]), 2), el=round(float(el[k]), 2), crop=boxes[int(i)])
    for name, fd in folds.items():
        region, buf = fd.pop("region"), fd.pop("buffer")
        test_all = ids[region]
        test = [int(i) for i in test_all[::stride]]
        train = [int(i) for i in ids[~region & ~buf]]
        fd.update(test_frames=test, test_frames_all_stride1=[int(i) for i in test_all], train_frames=train,
                  buffer_frames=[int(i) for i in ids[buf]],
                  counts=dict(test_stride=len(test), test_all=int(region.sum()), train=len(train), buffer=int(buf.sum())))
        if len(test_all) < MIN_TEST or len(train) < MIN_TRAIN:
            dropped[name] = f"too few frames (test {len(test_all)} < {MIN_TEST} or train {len(train)} < {MIN_TRAIN})"
            continue
        if set(train) & (set(fd["test_frames_all_stride1"]) | set(fd["buffer_frames"])):
            raise AssertionError(f"{name}: train overlaps held-out frames")
        out["folds"][name] = fd
    if not out["folds"]:
        raise ValueError(f"no fold survived: {dropped}")
    out["usable_frames"] = [int(i) for i in ids]
    out["bench_frames"] = sorted({i for f in out["folds"].values() for i in f["test_frames"]})
    return out


def fold_names(folds):
    return list(folds["folds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BENCH / "folds.json"))
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="overwrite an existing folds.json (never once frozen)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists; folds are fixed once generated (use --force only before freezing)")
    if out.exists() and (out.parent / "FROZEN.json").exists():
        raise SystemExit(f"{out.parent / 'FROZEN.json'} exists; frozen folds are never rewritten")
    o = build(a.stride)
    jdump(o, out)
    for k, f in o["folds"].items():
        print(k, f["kind"], f["counts"], f.get("arcs_start_deg", f.get("band_deg")))
    print("up", o["up_source"], "stride", o["test_stride"], "bench frames", len(o["bench_frames"]),
          "dropped", o["dropped"])

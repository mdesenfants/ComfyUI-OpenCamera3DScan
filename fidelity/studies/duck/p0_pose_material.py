"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Phase 0.2 + 0.3: pose accuracy, shape-vs-prior movement, specular share of residual.

Everything is measured through the posterior mesh as a geometric scaffold at native pinhole resolution.
Read-only on prior artifacts.  Writes fidelity/phase0/pose_material.json
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from _duck import CON, POSTERIOR, PRIOR  # noqa: E402
from fid_common import FID, H, W, Caster, Rig, jdump, load_mesh  # noqa: E402

OUT = FID / "phase0"
OFFS = [-8, -4, -2, -1, 1, 2, 4, 8]


def gray_f(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)


def highlight_mask(im, mask):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    g = gray_f(im)
    hl = ((hsv[..., 2] > 235) & (hsv[..., 1] < 110)) | (g > 245)
    hl &= cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return cv2.dilate(hl.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def bandpass(g, s1=1.0, s2=6.0):
    return cv2.GaussianBlur(g, (0, 0), s1) - cv2.GaussianBlur(g, (0, 0), s2)


def grad_energy(g, roi):
    b = cv2.GaussianBlur(g, (0, 0), 1.5)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) / 8
    return float(np.hypot(gx, gy)[roi].mean())


def warp_to_ref(rig, caster, depth_r, pts_xy, X, j, depth_j):
    uv, z = rig.project(X, j)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
    ui = np.clip(np.rint(uv).astype(int), [0, 0], [W - 1, H - 1])
    dj = depth_j[ui[:, 1], ui[:, 0]]
    ok &= np.isfinite(dj) & (np.abs(dj - z) < 0.02 * z)
    mx = np.full((H, W), -1, np.float32)
    my = np.full((H, W), -1, np.float32)
    mx[pts_xy[:, 1], pts_xy[:, 0]] = np.where(ok, uv[:, 0], -1)
    my[pts_xy[:, 1], pts_xy[:, 0]] = np.where(ok, uv[:, 1], -1)
    return mx, my


def contour_stats(sil, mask):
    """Symmetric boundary distances (native-pinhole px) between mesh silhouette and image mask."""
    def edge(m):
        m = m.astype(np.uint8)
        return cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    es, em = edge(sil), edge(mask)
    d_to_m = cv2.distanceTransform((~em).astype(np.uint8), cv2.DIST_L2, 3)
    d_to_s = cv2.distanceTransform((~es).astype(np.uint8), cv2.DIST_L2, 3)
    a, b = d_to_m[es], d_to_s[em]
    both = np.concatenate([a, b])
    return dict(mean=float(both.mean()), p95=float(np.percentile(both, 95)), hausdorff=float(both.max()))


def main():
    rig = Rig()
    mesh = load_mesh(POSTERIOR)
    prior = load_mesh(PRIOR)
    cast = Caster(mesh)
    t00 = time.time()
    res = {}

    # ---- 1. how far did the shape move from its initialization? -----------------------------
    disp = np.linalg.norm(mesh.vertices - prior.vertices, axis=1)
    diag = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    edge_len = np.linalg.norm(mesh.vertices[mesh.edges_unique[:, 0]] - mesh.vertices[mesh.edges_unique[:, 1]], axis=1)
    res["shape_vs_init"] = dict(
        bbox_diagonal_sfm=diag, disp_mean=float(disp.mean()), disp_p50=float(np.median(disp)), disp_p95=float(np.percentile(disp, 95)),
        disp_max=float(disp.max()), disp_mean_over_diag=float(disp.mean() / diag), disp_p95_over_diag=float(np.percentile(disp, 95) / diag),
        median_edge_len_sfm=float(np.median(edge_len)),
        note="posterior and its approved prior share topology; displacement is vertex-to-vertex in SfM units")

    # ---- 2. projected mesh resolution at native -------------------------------------------
    ref = [i for i in sorted(rig.E) if rig.status(i) in ("ok", "uncertain")]
    cen = np.median([rig.project(mesh.vertices.mean(0, keepdims=True), i)[1][0] for i in ref])
    res["mesh_resolution"] = dict(
        median_edge_native_px=float(np.median(edge_len) * rig.K[0, 0] / cen), vertices=len(mesh.vertices),
        median_object_depth_sfm=float(cen))

    # ---- 3. per-vertex highlight frequency and visibility over all usable frames -----------
    V = np.asarray(mesh.vertices)
    hl_hits = np.zeros(len(V)); vis_cnt = np.zeros(len(V)); tot_cnt = 0
    contour = {}
    frame_ids = ref[::2]  # every other usable frame; ~300 views
    for n, i in enumerate(frame_ids):
        im = rig.image(i); m = rig.mask(i)
        hl = highlight_mask(im, m)
        o = rig.center(i)
        d = V - o
        dist = np.linalg.norm(d, axis=1)
        rays = np.concatenate([np.broadcast_to(o, V.shape), d / dist[:, None]], 1).astype(np.float32)
        t = cast.scene.cast_rays(cast.o3d.core.Tensor(rays))["t_hit"].numpy()
        vis = t > dist * (1 - 3e-3)
        uv, z = rig.project(V, i)
        ui = np.clip(np.rint(uv).astype(int), [0, 0], [W - 1, H - 1])
        vis &= (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        # require the vertex to be seen on a mask pixel
        vis &= m[ui[:, 1], ui[:, 0]]
        vis_cnt += vis
        hl_hits += vis & hl[ui[:, 1], ui[:, 0]]
        if n % 3 == 0:
            dmap, _ = cast.depth(rig, i, 1)
            contour[i] = contour_stats(np.isfinite(dmap), m)
    hf = np.where(vis_cnt > 0, hl_hits / np.maximum(vis_cnt, 1), np.nan)
    ok = np.isfinite(hf) & (vis_cnt >= 5)
    q90 = np.nanpercentile(hf[ok], 90)
    hi, lo = ok & (hf >= q90), ok & (hf < q90)
    corr = float(np.corrcoef(hf[ok], disp[ok])[0, 1])
    res["highlight_shape_coupling"] = dict(
        frames_used=len(frame_ids), vertices_with_views=int(ok.sum()),
        mean_highlight_frequency=float(np.nanmean(hf[ok])), p90_highlight_frequency=float(q90),
        disp_mean_high_highlight=float(disp[hi].mean()), disp_mean_other=float(disp[lo].mean()),
        disp_ratio_high_over_other=float(disp[hi].mean() / disp[lo].mean()), pearson_disp_vs_highlight_freq=corr,
        note="if the shape were bending to explain glare, displacement would be enriched where highlights are frequent")
    cs = np.array([[v["mean"], v["p95"], v["hausdorff"]] for v in contour.values()])
    res["contour_error_native_px"] = dict(frames=len(contour), mean_of_means=float(cs[:, 0].mean()), median_p95=float(np.median(cs[:, 1])),
                                          p95_of_p95=float(np.percentile(cs[:, 1], 95)), median_hausdorff=float(np.median(cs[:, 2])))
    print("part 1-3 done", time.time() - t00, flush=True)

    # ---- 4. photometric consistency across neighbouring frames ------------------------------
    refs = [i for i in ref if i % 12 == 0][:60]
    shifts = {k: [] for k in OFFS}
    shifts_bill = {k: [] for k in OFFS}
    ratio_raw, ratio_ref, ratio_raw_b, ratio_ref_b = [], [], [], []
    res_hl_share, res_hl_area = [], []
    resp = []
    depth_cache = {}

    def depth_of(i):
        if i not in depth_cache:
            if len(depth_cache) > 40:
                depth_cache.pop(next(iter(depth_cache)))
            depth_cache[i] = cast.depth(rig, i, 1)[0]
        return depth_cache[i]

    for n, r in enumerate(refs):
        im_r = rig.image(r); m_r = rig.mask(r)
        g_r = gray_f(im_r)
        d_r = depth_of(r)
        inner = cv2.erode(m_r.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        hit = np.isfinite(d_r) & inner
        ys, xs = np.nonzero(hit)
        if len(xs) < 5000:
            continue
        xy = np.stack([xs, ys], 1)
        Kx, Ky = rig.K[0, 0], rig.K[1, 1]
        Xc = np.stack([(xs - rig.K[0, 2]) / Kx, (ys - rig.K[1, 2]) / Ky, np.ones(len(xs))], 1) * d_r[ys, xs][:, None]
        E = rig.E[r]
        Xw = (Xc - E[:3, 3]) @ E[:3, :3]
        hsv = cv2.cvtColor(im_r, cv2.COLOR_BGR2HSV)
        orange = (hsv[..., 0] <= 16) & (hsv[..., 1] > 145) & (hsv[..., 2] > 90) & inner
        if orange.sum() < 600:
            continue
        oy, ox = np.nonzero(orange)
        bx0, bx1, by0, by1 = max(ox.min() - 16, 0), min(ox.max() + 17, W), max(oy.min() - 16, 0), min(oy.max() + 17, H)
        px0, px1, py0, py1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        hl_r = highlight_mask(im_r, m_r)
        bp_r = bandpass(g_r)
        warped, wvalid = {}, {}
        for k in OFFS:
            j = r + k
            if j not in rig.E or rig.status(j) == "never":
                continue
            mx, my = warp_to_ref(rig, cast, d_r, xy, Xw, j, depth_of(j))
            vmask = mx >= 0
            g_j = gray_f(rig.image(j))
            w = cv2.remap(g_j, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            warped[k], wvalid[k] = w, vmask & hit
            ok_px = vmask & hit & ~hl_r
            for tag, (x0, x1, y0, y1), store in (("obj", (px0, px1, py0, py1), shifts), ("bill", (bx0, bx1, by0, by1), shifts_bill)):
                sel = ok_px[y0:y1, x0:x1]
                if sel.sum() < 0.3 * sel.size * (0.5 if tag == "obj" else 0.4):
                    continue
                a = bandpass(g_r)[y0:y1, x0:x1] * sel
                b = bandpass(w)[y0:y1, x0:x1] * sel
                win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
                (dx, dy), rr = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
                if rr > 0.05:
                    store[k].append((float(np.hypot(dx, dy)), float(dx), float(dy), float(rr)))
                    if tag == "bill":
                        warped[(k, "shift")] = (dx, dy)
            # residual energy in highlights vs elsewhere (after raw warp; bandpassed L1)
            e = np.abs(bandpass(w) - bp_r) * (vmask & hit)
            area = (vmask & hit).sum()
            if area > 5000:
                res_hl_share.append(float(e[hl_r].sum() / max(e.sum(), 1e-6)))
                res_hl_area.append(float((hl_r & vmask & hit).sum() / area))
        # fused sharpness in the bill ROI (non-highlight pixels)
        roi = np.zeros((H, W), bool); roi[by0:by1, bx0:bx1] = True
        roi &= hit & ~hl_r
        if roi.sum() < 2000:
            continue
        ks = [k for k in (-4, -2, -1, 1, 2, 4) if k in warped]
        if len(ks) < 4:
            continue
        stack_raw, stack_ref, singles = [g_r], [g_r], []
        for k in ks:
            w = warped[k]
            sh = warped.get((k, "shift"))
            stack_raw.append(w)
            if sh is None:
                stack_ref.append(w)
            else:
                M = np.float32([[1, 0, sh[0]], [0, 1, sh[1]]])
                stack_ref.append(cv2.warpAffine(w, M, (W, H), flags=cv2.INTER_LINEAR))
        fused_raw, fused_ref = np.mean(stack_raw, 0), np.mean(stack_ref, 0)
        s_ref = grad_energy(g_r, roi)
        ratio_raw_b.append(grad_energy(fused_raw, roi) / s_ref)
        ratio_ref_b.append(grad_energy(fused_ref, roi) / s_ref)
        # control: average the ref with itself shifted by the *same* pixel amounts is not meaningful; use noise-only control
        if n % 5 == 0:
            print(n, len(refs), len(ratio_raw_b), time.time() - t00, flush=True)

    def summarize(store):
        out = {}
        for k, v in store.items():
            if v:
                a = np.array(v)
                out[str(k)] = dict(n=len(v), median_px=float(np.median(a[:, 0])), p90_px=float(np.percentile(a[:, 0], 90)),
                                   median_dx=float(np.median(a[:, 1])), median_dy=float(np.median(a[:, 2])), median_response=float(np.median(a[:, 3])))
        return out

    res["photometric_alignment_native_px"] = dict(
        refs_used=len(ratio_raw_b), offsets_frames=OFFS, object_roi=summarize(shifts), bill_roi=summarize(shifts_bill),
        note="phase-correlation shift of neighbour frames reprojected through the posterior surface, band-passed, highlights excluded. Shift growing ~linearly with frame offset = surface (parallax) error; non-zero intercept at |offset|=1 = per-frame pose error.")
    rr, rf = np.array(ratio_raw_b), np.array(ratio_ref_b)
    res["fused_sharpness_bill_roi"] = dict(
        raw_ratio_median=float(np.median(rr)), refined_ratio_median=float(np.median(rf)),
        raw_ratio_p10_p90=[float(np.percentile(rr, 10)), float(np.percentile(rr, 90))],
        refined_ratio_p10_p90=[float(np.percentile(rf, 10)), float(np.percentile(rf, 90))],
        note="gradient energy of the mean of 7 reprojected frames / gradient energy of the single reference frame (sigma 1.5 smoothed). refined = after per-frame bill-ROI translation correction")
    hs, ha = np.array(res_hl_share), np.array(res_hl_area)
    res["specular_residual_share"] = dict(
        pairs=len(hs), median_residual_share_in_highlights=float(np.median(hs)), median_highlight_area_fraction=float(np.median(ha)),
        enrichment=float(np.median(hs) / max(np.median(ha), 1e-9)),
        note="share of band-passed cross-view photometric residual falling inside the (dilated) highlight mask vs the area fraction that mask occupies")
    res["seconds"] = time.time() - t00
    jdump(res, OUT / "pose_material.json")
    print(json.dumps(res, indent=1) if False else "done", res["seconds"])


if __name__ == "__main__":
    import json  # noqa: F401
    main()

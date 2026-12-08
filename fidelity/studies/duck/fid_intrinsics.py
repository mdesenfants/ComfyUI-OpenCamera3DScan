"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Mesh-intrinsic anti-blob diagnostics (CPU): sharp-feature length, surface-variation histogram, bill-tip curvature.

These are descriptive companions to the photo-based benchmark: they are not ranked against estimators and cannot be
validated against real ground truth, so they never enter the winner decision. The bill centre is triangulated from the
per-frame bill boxes (independent of any candidate mesh).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from fid_baselines import BASELINES  # noqa: E402
from _duck import CON  # noqa: E402
from fid_common import FID, W, Rig, jdump, load_mesh  # noqa: E402
from fid_render import mesh_intrinsics  # noqa: E402

BENCH = FID / "benchmark"
VARIANTS = ["sharp", "dec300k", "dec60k", "dec15k", "dec15k_smooth8", "dec15k_smooth30",
            "dec60k_noise0p15", "dec60k_noise0p4", "voxel64", "voxel96"]


def bill_centre(rig):
    ds = json.load(open(CON / "descriptive_ok_uncertain/bound/dataset.json"))
    sx = W / ds["width"]
    A, b, n = np.zeros((3, 3)), np.zeros(3), 0
    rays = []
    for f in ds["frames"]:
        i = f["encoded_index"]
        bb = f.get("bill_bbox_xyxy")
        if not bb or i not in rig.E:
            continue
        u, v = (bb[0] + bb[2]) / 2 * sx, (bb[1] + bb[3]) / 2 * sx
        E = rig.E[i]
        d = E[:3, :3].T @ np.array([(u - rig.K[0, 2]) / rig.K[0, 0], (v - rig.K[1, 2]) / rig.K[1, 1], 1.0])
        rays.append((rig.center(i), d / np.linalg.norm(d)))
    p = None
    for _ in range(4):  # iteratively re-weighted: drop the worst 20% of rays by perpendicular distance
        keep = rays if p is None else sorted(rays, key=lambda r: np.linalg.norm(np.cross(p - r[0], r[1])))[:int(len(rays) * 0.8)]
        A, b = np.zeros((3, 3)), np.zeros(3)
        for o, d in keep:
            P = np.eye(3) - np.outer(d, d)
            A += P
            b += P @ o
        p = np.linalg.solve(A, b)
    resid = [float(np.linalg.norm(np.cross(p - o, d))) for o, d in rays]
    return p, dict(rays=len(rays), median_ray_residual=float(np.median(resid)))


def main():
    rig = Rig()
    centre, info = bill_centre(rig)
    post = load_mesh(BASELINES["posterior_595"][0])
    diag = float(np.linalg.norm(post.bounds[1] - post.bounds[0]))
    radius = 0.12 * diag
    # the triangulated centre is the bill's visual centroid, which can sit slightly off the surface: snap to the nearest posterior surface point
    import trimesh
    snap, _, _ = trimesh.proximity.closest_point(post, centre[None])
    out = dict(schema="fid_mesh_intrinsics_v1", bill_centre_triangulated=centre, bill_centre_snapped=snap[0],
               bill_radius=radius, triangulation=info, ref_diag=diag, meshes={})
    targets = {f"validation:{v}": str(BENCH / "validation" / f"{v}.ply") for v in VARIANTS}
    for n, (p, scope, _) in BASELINES.items():
        targets[f"baseline:{n}"] = p.replace("{fold}", "A0")
    for name, path in targets.items():
        try:
            m = load_mesh(path) if path.endswith(".glb") else trimesh.load(path, process=False)
            r = mesh_intrinsics(m, feature_center=snap[0], feature_radius=radius, feature_name="bill")
            out["meshes"][name] = r
            print(name, r["vertices"], "sharp30=%.3f" % r["sharp_len_30deg"], "sv2=%.4f" % r["surface_var_r2pct"]["p90"],
                  "tip2=%s" % r.get("bill_tip_surface_var_r2pct"), flush=True)
        except Exception as e:  # noqa: BLE001
            out["meshes"][name] = dict(error=repr(e))
            print(name, "ERR", e, flush=True)
    jdump(out, BENCH / "mesh_intrinsics.json")


if __name__ == "__main__":
    main()

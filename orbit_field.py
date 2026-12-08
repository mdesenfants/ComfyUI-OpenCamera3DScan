"""Fit signed-distance observers in a common SfM frame; distances use SfM units."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import trimesh
from scipy import ndimage as ndi
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from orbit_batch import write_json


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project(x, row):
    E, K = np.asarray(row["extrinsic"]), np.asarray(row["intrinsic"])
    xyz = x @ E[:3, :3].T + E[:3, 3]
    homogeneous = xyz @ K.T
    return homogeneous[:, :2] / np.maximum(xyz[:, 2:], 1.e-7), xyz[:, 2]


def sample(image, uv):
    xy = np.floor(uv).astype(np.int32)
    h, w = image.shape[:2]
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    return image[xy[:, 1].clip(0, h-1), xy[:, 0].clip(0, w-1)], valid


def sdf(binary, step):
    if not binary.any() or binary.all():
        raise ValueError("Degenerate observer volume; cannot claim a surface")
    return (ndi.distance_transform_edt(binary) - ndi.distance_transform_edt(~binary)) * step


def surface(field, origin, step):
    padded = np.pad(field, 1, constant_values=-2 * step)
    v, f, _, _ = marching_cubes(padded.astype("f"), 0, allow_degenerate=False)
    mesh = trimesh.Trimesh(origin + (v - 1) * step, f, process=True)
    mesh = max(mesh.split(only_watertight=False), key=lambda m: m.area)
    mesh.fix_normals()
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("Consensus is not a closed oriented component")
    if len(mesh.faces) > 16000:
        small = mesh.simplify_quadric_decimation(face_count=16000)
        if small.is_watertight and small.volume > 0:
            mesh = small
    # split/fix_normals can leave an inward cached vertex normal after flipping faces.
    return trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)


def ray_scene(mesh):
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(np.array(mesh.vertices, dtype="f")),
                        o3d.core.Tensor(np.array(mesh.faces, dtype=np.uint32)))
    return scene


def trace(scene, row, w, h):
    rays = scene.create_rays_pinhole(np.asarray(row["intrinsic"]),
                                    np.asarray(row["extrinsic"]), w, h)
    return scene.cast_rays(rays, nthreads=4)


def colour(mesh, frames, plane, step):
    v, n = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    scene = ray_scene(mesh)
    # Store only visible vertex samples, not all source images.
    rgb = np.full((len(frames), len(v), 3), np.nan, np.float32)
    for i, row in enumerate(frames):
        source = cv2.imread(row["image"])
        mask = cv2.imread(row["mask"], 0)
        E = np.asarray(row["extrinsic"])
        center = -E[:3, :3].T @ E[:3, 3]
        delta = v - center
        rays = np.column_stack((np.broadcast_to(center, v.shape), delta)).astype("f")
        hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)["t_hit"].numpy()
        uv, z = project(v, row)
        cm, inside = sample(mask, uv)
        c, _ = sample(source[:, :, ::-1], uv)
        cos = np.sum(-delta*n, axis=1) / np.maximum(np.linalg.norm(delta, axis=1), 1.e-6)
        use = inside & (cm > 127) & (z > 0) & (cos > .20) & (np.abs(hit-1) < .008)
        rgb[i, use] = c[use] / 255.
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        rgb_median = np.nanmedian(rgb, axis=0)
        mad = np.nanmedian(np.abs(rgb-rgb_median), axis=0)
    views = np.isfinite(rgb[:, :, 0]).sum(0)
    rgb_median[views == 0] = [.5, .5, .5]
    encoded = np.clip(np.round(rgb_median * 255), 0, 255).astype("B")
    pn, pd = np.array(plane["plane_normal"]), plane["plane_distance"]
    cap = v@pn + pd <= plane["clip_margin"] + step*2
    labels = ((views >= 3) & ~cap).astype("f")
    return encoded, views, labels, np.nan_to_num(mad, nan=1).mean(axis=1)


def export(mesh, path, color, attrs, roughness=.48):
    # glTF vertex colors are linear; source measurements are display sRGB.
    s = np.asarray(color) / 255.
    linear = np.where(s <= .04045, s/12.92, ((s+.055)/1.055)**2.4)
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.rint(255*linear).astype("B"))
    for name, value in attrs.items():
        mesh.vertex_attributes[name] = np.asarray(value, dtype="f").reshape(-1, 1)

    def material(tree):
        tree["materials"] = [{"name": "regularized rubber (inferred roughness)",
                              "pbrMetallicRoughness": {"metallicFactor": 0., "roughnessFactor": roughness}}]
        tree["meshes"][0]["primitives"][0]["material"] = 0
        tree["extras"] = {"uncertainty_units": "sfm_world_units", "metric_scale": None,
                          "provenance": "0 regularized/inferred, "
                          "1 image-supported appearance on regularized geometry, 2 generated",
                          "uncertainty": "cross-observer signed distance standard deviation, not calibrated"}
    path.write_bytes(trimesh.exchange.gltf.export_glb(mesh, include_normals=True, tree_postprocessor=material))


def extract_fields(data, hull, samples, dense_depth=None, observations=None):
    plane = data["ground_plane"]
    bounds = np.asarray(hull.bounds)
    step = float(np.ptp(bounds, axis=0).max() / (samples-8))
    origin = bounds[0] - 4*step
    axes = tuple(np.arange(lo, hi+4.5*step, step) for lo, hi in zip(origin, bounds[1]))
    shape = tuple(map(len, axes))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3).astype("f")
    seen = np.zeros(len(grid), "f")
    hits = np.zeros_like(seen)
    ds, dw = np.zeros_like(seen), np.zeros_like(seen)
    rec = pycolmap.Reconstruction(data["fit_model"])
    sparse = {int(Path(i.name).stem.split("_")[-1]): i for i in rec.images.values()}
    pack = np.load(data["depth_prior"]) if data.get("depth_prior") else None
    windows, landmarks = {}, {}
    if dense_depth:
        manifest = load(dense_depth)
        windows = {r["encoded_index"]: r for r in manifest["records"]}
        if observations is not None:
            arr = np.load(observations)["observations"]
            for i in np.unique(arr[:, 0]).astype(int):
                rows = arr[(arr[:, 0] == i) & np.isin(arr[:, 6], [0, 1])]
                landmarks[i] = np.unique(rows[:, 1].astype(np.int64))
        elif data.get("raw_radial"):
            landmarks={i:np.unique([p.point3D_id for p in im.points2D if p.has_point3D()]) for i,im in sparse.items()}
        else:
            raise ValueError("Frozen-map camera extensions require their audited landmark observations")
    if pack is not None:
        depths, indices, extrinsics = pack["depth"], pack["encoded_indices"], pack["extrinsics"]
        lookup = {int(j): k for k, j in enumerate(indices)}
    alignment = []
    tracks = {}
    for row in data["frames"]:
        i = row["encoded_index"]
        mask = cv2.imread(row["mask"], 0)
        uv, z = project(grid, row)
        values, inside = sample(mask, uv)
        inside &= z > 0
        use = inside & (values >= 128)
        if i in sparse:
            image = sparse[i]
            camera = rec.cameras[image.camera_id]
            E, K = np.asarray(row["extrinsic"]), np.asarray(row["intrinsic"])
            scale_xy = np.array([mask.shape[1]/camera.width, mask.shape[0]/camera.height])
            eroded = cv2.erode(mask, np.ones((5, 5), np.uint8))
            for pt in image.points2D:
                if not pt.has_point3D():
                    continue
                if data.get("raw_radial"):
                    ray = camera.cam_from_img(pt.xy)
                    if ray is None:
                        continue
                    xy = (K @ np.r_[ray,1.])[:2]
                else:
                    xy = pt.xy * scale_xy
                xpix, ypix = np.floor(xy).astype(int)
                if 0 <= xpix < mask.shape[1] and 0 <= ypix < mask.shape[0] and eroded[ypix,xpix]:
                    tracks.setdefault(pt.point3D_id, []).append((xy, K@E[:3], -E[:3,:3].T@E[:3,3]))
        # Many nearly adjacent frames do not constitute independent evidence.
        weight = 1. / (1 + row.get("gyro_rate_rad_s", 0.))
        seen[inside] += weight
        hits[use] += weight
        if i in windows and len(landmarks.get(i, [])) >= 24:
            window = windows[i]
            with np.load(window["path"], allow_pickle=False) as block:
                j = window["slot"]
                if int(block["encoded_indices"][j]) != i or not np.allclose(
                        block["extrinsics"][j], row["extrinsic"], rtol=0, atol=3.e-5):
                    raise ValueError(f"Dense depth camera mismatch at {i}")
                d = block["depth"][j]
            xyz = np.asarray([rec.points3D[int(k)].xyz for k in landmarks[i] if int(k) in rec.points3D])
        elif pack is not None and i in lookup and i in sparse:
            j = lookup[i]
            if not np.allclose(row["extrinsic"], extrinsics[j], rtol=0, atol=3.e-5):
                raise ValueError(f"DA3 pose mismatch at {i}")
            d = depths[j]
            xyz = np.asarray([rec.points3D[p.point3D_id].xyz for p in sparse[i].points2D if p.has_point3D()])
        else:
            continue
        if len(xyz) < 24:
            continue
        xy, zz = project(xyz, row)
        d = cv2.resize(d, mask.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        dd, ok = sample(d, xy)
        ok &= (zz > 0) & np.isfinite(dd) & (dd > .01)
        if ok.sum() < 24:
            continue
        scale = np.median(zz[ok]/dd[ok])
        residual = np.median(np.abs(scale * dd[ok] / zz[ok] - 1))
        accept = residual < .12 and .05 < scale < 20
        alignment.append({"index": i, "scale": float(scale), "relative_median_error": float(residual),
                          "sparse_correspondences": int(ok.sum()), "accepted": bool(accept)})
        if accept:
            sampled, _ = sample(d, uv)
            valid = use & np.isfinite(sampled) & (sampled > .01)
            trunc = 5 * step
            signed = z - scale * sampled
            # Do not let a distant occluded voxel count as a measured surface.
            valid &= signed < trunc
            ds[valid] += weight * np.clip(signed[valid] / trunc, -1, 1)
            dw[valid] += weight
    if pack is not None:
        pack.close()
    above = grid @ np.array(plane["plane_normal"]) + plane["plane_distance"] >= plane["clip_margin"]
    sil = (hits >= .8*np.maximum(seen, 1)) & (seen >= 5) & above
    hybrid = sil & ((dw < 2) | (ds >= 0))
    fields = {"silhouette": sdf(sil.reshape(shape), step)}
    if np.any(dw >= 2) and hybrid.any():
        fields["depth_carved"] = sdf(hybrid.reshape(shape), step)
    points = []
    for track in tracks.values():
        if len(track) < 4:
            continue
        A = np.stack([a for (x,y),P,_ in track for a in (x*P[2]-P[0], y*P[2]-P[1])])
        _,_,vt = np.linalg.svd(A, full_matrices=False)
        if abs(vt[-1,3]) < 1.e-8:
            continue
        point = vt[-1] / vt[-1,3]
        pix = np.array([P@point for _,P,_ in track])
        if np.any(pix[:,2] <= 0):
            continue
        errors = np.linalg.norm(pix[:,:2]/pix[:,2:] - [p[0] for p in track], axis=1)
        directions = np.array([c-point[:3] for _,_,c in track])
        directions /= np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1.e-6)
        if np.percentile(errors, 90) < 1.5 and np.min(directions@directions.T) < np.cos(np.radians(8)):
            points.append(point[:3])
    if len(points) >= 8:
        points = np.array(points)
        offsets = RegularGridInterpolator(axes,fields["silhouette"],bounds_error=False,
                                          fill_value=np.nan)(points)
        ok = np.abs(offsets) < 4 * step
        if ok.sum() >= 8:
            distances, indices = cKDTree(points[ok]).query(grid,k=4)
            weight = np.exp(-.5 * (distances/(2*step))**2)
            displacement = (weight*offsets[ok][indices]).sum(1)/np.maximum(weight.sum(1),1)
            fields["triangulated_track_pull"] = fields["silhouette"] - displacement.reshape(shape)
    return axes, origin, step, fields, alignment, (dw.reshape(shape) >= 2)


def metrics(ref, prediction):
    r, p = ref > 0, prediction > 0
    intersection, union = np.count_nonzero(r & p), np.count_nonzero(r | p)
    edge = lambda a: a ^ ndi.binary_erosion(a)
    er, ep = edge(r), edge(p)
    distance = np.hypot(*r.shape) if not er.any() or not ep.any() else np.percentile(
        np.r_[ndi.distance_transform_edt(~er)[ep], ndi.distance_transform_edt(~ep)[er]], 95)
    return float(intersection/max(1, union)), float(distance)


def evaluate(mesh, dataset, rgb=None):
    scene = ray_scene(mesh)
    w, h = dataset["width"], dataset["height"]
    rows = []
    for row in dataset["frames"]:
        if row.get("status", "ok") != "ok":
            continue
        hit = trace(scene, row, w, h)
        pred = np.isfinite(hit["t_hit"].numpy())
        mask = cv2.imread(row["mask"], 0)
        iou, contour = metrics(mask, pred)
        item = {"index": row["encoded_index"], "block": row["block"], "iou": iou, "contour_p95_px": contour}
        if rgb is not None:
            photo = cv2.imread(row["image"])[:, :, ::-1].astype(float)/255.
            rendered = np.zeros_like(photo)
            ids = hit["primitive_ids"].numpy()[pred]
            uv = hit["primitive_uvs"].numpy()[pred]
            bary = np.column_stack((1-uv.sum(1), uv))
            rendered[pred] = (rgb[mesh.faces[ids]] / 255. * bary[:, :, None]).sum(1)
            item["masked_srgb_l1"] = float(np.abs(photo-rendered)[mask > 127].mean())
            hsv = cv2.cvtColor((photo*255).round().astype("B"), cv2.COLOR_RGB2HSV)
            orange = (mask > 127) & (hsv[:, :, 0] <= 16) & (hsv[:, :, 1] > 145) & (hsv[:, :, 2] > 90)
            if orange.sum() >= 18:
                item["orange_region_srgb_l1"] = float(np.abs(photo-rendered)[orange].mean())
        rows.append(item)
    return rows


def weights(rows_by_model, excluded=None):
    scores = []
    for rows in rows_by_model.values():
        by_block = {}
        for r in rows:
            if r["block"] != excluded:
                by_block.setdefault(r["block"], []).append(1-r["iou"])
        if not by_block:
            raise ValueError("No non-held-out calibration blocks")
        scores.append(1/max(.02, np.mean([np.mean(a) for a in by_block.values()]))**2)
    return np.asarray(scores)/sum(scores)


def generator_group(manifest, fit_ids, axes, fields, step):
    """Open/unoriented generators are surface attractions, never signed occupancy observations."""
    meta = manifest
    points = np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
    base = fields["silhouette"]
    band = np.abs(base.ravel()) <= 5*step
    src = points[band]
    interp = RegularGridInterpolator(axes, base, bounds_error=False, fill_value=np.nan)
    pulls, records = [], []
    for r in meta["proposals"]:
        if not (r.get("fusion_eligible") and r["status"]=="aligned_train_only"):
            continue
        if not set(r["source_ids"])<=fit_ids or not set(r["registration"]["fit_ids"])<=fit_ids:
            raise ValueError(f"{r['id']} has non-training conditioning or registration")
        path=Path(r["aligned_mesh_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r["export_sha256"]:
            raise ValueError(f"{r['id']} aligned geometry hash mismatch")
        mesh=trimesh.load_mesh(path)
        scene=ray_scene(mesh)
        near=scene.compute_closest_points(o3d.core.Tensor(src.astype("f")),nthreads=4)["points"].numpy()
        shift=interp(near)
        distance=np.linalg.norm(near-src,axis=1)
        influence=np.exp(-.5*(distance/(2*step))**2)
        pull=np.zeros_like(base)
        pull.ravel()[band]=np.nan_to_num(shift).clip(-3*step,3*step)*influence
        pulls.append(pull.astype("f"))
        records.append({"id":r["id"],"sha256":r["export_sha256"],"source_ids":r["source_ids"],
                        "watertight":bool(mesh.is_watertight),"family":r["family"],
                        "asset_terms":{k:x["terms"] for k,x in r["assets"].items()}})
    if not pulls:
        return records,None
    group=np.stack(pulls)
    fields["generated_group"]=base-np.mean(group,axis=0)
    return records,np.var(group,axis=0)


def main(train, validation, hull_path, out, resolution, dense=None, dense_depth=None, observations=None, generators=None):
    data, val = load(train), load(validation)
    if data["role"] != "fit-only" or set(r["encoded_index"] for r in data["frames"]) & \
            set(r["encoded_index"] for r in val["frames"]):
        raise ValueError("Calibration roles or fit/validation separation invalid")
    hull = trimesh.load_mesh(hull_path)
    axes, origin, step, fields, align, support = extract_fields(data, hull, resolution)
    fit_ids={r["encoded_index"] for r in data["frames"]}
    if generators:
        generators=load(generators)
    proposals,gen_var=generator_group(generators,fit_ids,axes,fields,step) if generators else ([],None)
    candidates = {name: surface(field, origin, step) for name, field in fields.items()}
    scores = {name: evaluate(mesh, val) for name, mesh in candidates.items()}
    base = evaluate(hull, val)
    if not base:
        raise ValueError("No scorable validation frames")
    stack = np.stack(list(fields.values()))
    calibration = []
    for b in sorted({r["block"] for r in base}):
        wb = weights(scores, b)
        mesh = surface(np.average(stack, axis=0, weights=wb), origin, step)
        block = {**val, "frames": [r for r in val["frames"] if r["block"] == b]}
        calibration.append({"block": b, "weights_from_other_blocks": wb.tolist(),
                            "rows": evaluate(mesh, block)})
    w = weights(scores)
    calibration_data = data
    settings = {"resolution": resolution, "observer_weights": dict(zip(fields, w.tolist())),
                "algorithm_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "calibration_source_sha256": hashlib.sha256(Path(train).read_bytes()).hexdigest(),
                "validation_source_sha256": hashlib.sha256(Path(validation).read_bytes()).hexdigest()}
    frozen_sha = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if dense is not None:
        data = load(dense)
        if data.get("role") != "all accepted; not validation" or data["capture_sha256"] != val["capture_sha256"]:
            raise ValueError("Wrong provenance for descriptive refit")
        axes, origin, step, dense_fields, align, support = extract_fields(
            data, hull, resolution, dense_depth, observations)
        if generators:
            proposals,gen_var=generator_group(generators,fit_ids,axes,dense_fields,step)
        if set(dense_fields) != set(fields):
            raise ValueError("Descriptive observers differ from calibrated observers")
        stack = np.stack([dense_fields[name] for name in fields])
    mean = np.average(stack, axis=0, weights=w)
    variance = np.average((stack-mean)**2, axis=0, weights=w)
    if gen_var is not None:
        variance += w[list(fields).index("generated_group")] * gen_var
    std = np.sqrt(variance)
    mesh = surface(mean, origin, step)
    v = np.asarray(mesh.vertices)
    disagreement = RegularGridInterpolator(axes, std, bounds_error=False, fill_value=0)(v)
    depth_support = RegularGridInterpolator(axes, support.astype("f"), bounds_error=False, fill_value=0)(v)
    colors, count, labels, color_mad = colour(mesh, data["frames"], data["ground_plane"], step)
    attrs = {"_UNCERTAINTY": disagreement, "_DEPTH_SUPPORT": depth_support,
             "_VIEW_COUNT": count, "_PROVENANCE": labels, "_COLOR_MAD": color_mad}
    if proposals:
        g=list(fields).index("generated_group")
        raw=stack[g]-stack[list(fields).index("silhouette")]
        effect=RegularGridInterpolator(axes,raw*w[g],bounds_error=False,fill_value=0)(v)
        attrs["_GENERATOR_SHIFT"]=effect
        labels[(count==0)&(np.abs(effect)>.2*step)]=2
    out.mkdir(parents=True, exist_ok=True)
    export(mesh, out / "consensus.glb", colors, attrs)
    np.savez_compressed(out / "field.npz", mean=mean, variance=std**2, axes_origin=origin, pitch=step,
                        xyz=v, faces=mesh.faces, srgb=colors, **attrs)
    val_coloured = None if dense else evaluate(mesh, val, colors)
    report = {"scope": "all accepted descriptive refit" if dense else "calibration pilot",
              "fit_scope": "final_descriptive_all" if dense else "training_pilot",
              "settings": settings, "frozen_settings_sha256": frozen_sha,
              "uncertainty_units": "sfm_world_units", "metric_scale": None,
              "observers": list(fields), "weights_from_calibration": w.tolist(), "depth_alignment": align,
              "generated_proposals":proposals,"generator_policy":"All related priors share one reliability "
                      "weight. Open mesh influence is bounded relative to a measured hull sign. "
                      "Per-subset disagreement contributes within-group variance.",
              "scope_note": "Calibration leave-one-validation-block-out for weights, conditional on frozen "
                            "train-only camera map and fixed observer geometry. Not full k-fold map rebuilding, "
                            "not an independent final test. Depth carving shares silhouette support.",
              "hull_validation": base, "observer_validation": scores, "calibration": calibration,
              "colour_validation": val_coloured, "all_validation_count": len(val["frames"]),
              "fit_frames": len(calibration_data["frames"]), "export_frames": len(data["frames"]),
              "vertices": len(v), "faces": len(mesh.faces), "watertight": bool(mesh.is_watertight),
              "depth_supported_vertices": int((depth_support >= .5).sum()),
              "uncertainty_rms_sfm_units": float(np.sqrt(np.mean(disagreement**2))),
              "unsupported_variance": "Zero spread is NOT certainty where fewer than two observers have support.",
              "unsupported_colour": int((count == 0).sum()), "glb": str((out / "consensus.glb").resolve())}
    write_json(out / "consensus.json", report)
    print(json.dumps({k:report[k] for k in ("scope","weights_from_calibration","export_frames","vertices",
                                            "watertight","uncertainty_rms_sfm_units","glb")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("train", "validation", "hull", "stage-dir", "dense", "depth-manifest", "observations","generators"):
        p.add_argument("--"+k, type=Path, required=k in {"train","validation","hull","stage-dir"})
    p.add_argument("--resolution", type=int, choices=range(32, 113), default=72)
    a = p.parse_args()
    if bool(a.depth_manifest) != bool(a.observations):
        p.error("--depth-manifest and --observations must be supplied together")
    main(a.train, a.validation, a.hull, a.stage_dir, a.resolution, a.dense, a.depth_manifest,a.observations,a.generators)

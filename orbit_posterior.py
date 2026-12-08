"""Fit one explicitly scoped, calibrated orbit dataset; never construct or tune splits here."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import trimesh

from orbit_batch import digest, exclusive, gpu_mib, write_json


TERMS = {
    "visibility": "Second direct_projective pass: unit-radiance area mesh on black, foreground-normalized silhouette MSE; primary boundary derivatives only.",
    "photo": "Charbonnier linear-RGB on valid target/object intersection; sRGB transfer, no camera response calibration. Highlight pixels get 0.35x ordinary RGB weight.",
    "shading": "Within-mask spatial luminance differences compared per view; vertex albedo, specular, roughness and illumination shared across views.",
    "specular_motion": "Soft bright-luminance centroid position + successive accepted-view displacement in native sensor-normalized coordinates. Brightness proxy, NOT isolated specular radiance, dense optical flow or 3D highlight tracks.",
    "shape": "LargeSteps differential positions (lambda=12), prior displacement scaled by empirical uncertainty rank/scale, hard differential trust region. No remeshing or secondary visibility gradients.",
    "appearance": "Bounded regularized frame log-exposure and zero-sum log-white-balance from robust log-RGB residual; neutral prior; angular-speed downweight, not exposure-time motion-blur integration.",
    "camera": "Alternating silhouette moments: bounded two-axis rotation about optical center and shared focal scale, identity-shrunk; roll and translation fixed. Gyro speed bounds the update, not an absolute gravity measurement.",
    "lighting": "Shared optimized constant environment intensity plus world-fixed directional emitter intensity. Direction initialized from training cameras (and recorded); no HDR environment or indirect illumination.",
    "posterior": "Equal-weight finite multi-start mean and vertex RMS distance in SfM units, NOT Bayesian credible intervals. Inherited uncertainty and provenance are not recalibrated or promoted from render visibility.",
}


def _holdout(row):
    roles = [str(row.get(k, "")).lower().replace("-", "_") for k in ("split", "role")]
    held = ("test", "val", "spent", "buffer", "holdout", "heldout", "oof")
    return any(s.startswith(held) or any(t in s for t in ("validation", "spent", "test", "buffer",
                                                          "held_out", "heldout", "holdout", "out_of_fold"))
               for s in roles) or any(bool(row.get(k)) for k in
                                       ("spent", "spent_or_buffer", "is_spent", "is_validation", "is_test", "buffer"))


def load_frames(path, settings_hash, evaluation=False):
    data = json.loads(path.read_bytes())
    scope = data.get("fit_scope", "train_only")
    if scope not in ("train_only", "final_descriptive_all"):
        raise ValueError(f"Unknown fit_scope {scope!r}")
    final = scope == "final_descriptive_all"
    if final and (not re.fullmatch(r"[a-f0-9]{64}", str(data.get("frozen_settings_sha256")))
                  or data["frozen_settings_sha256"] != settings_hash):
        raise ValueError("Descriptive all-frame fit requires matching frozen_settings_sha256 from pilot settings.json")
    role=str(data.get("role","")).lower()
    if not evaluation and not final and (_holdout(data) or "descriptive" in role or role.startswith("all")):
        raise ValueError("Refusing to optimize a validation/test/buffer dataset")
    if evaluation and (final or not _holdout(data) or "descriptive" in role or role.startswith("all")):
        raise ValueError("Evaluation-only dataset must explicitly declare a validation/test/OOF role")
    convention = data.get("K_convention", "OpenCV integer pixel centers")
    text = convention.lower()
    if "corner" in text or "colmap" in text:
        corner = True
    elif "opencv" in text or "integer" in text:
        corner = False
    else:
        raise ValueError(f"Unrecognized K_convention {convention!r}")
    rows, skipped, seen = [], [], set()
    for row in data["frames"]:
        i = row["encoded_index"]
        if type(i) is not int or i < 0 or i in seen:
            raise ValueError(f"Invalid or duplicate encoded_index {i}")
        seen.add(i)
        if (row.get("accepted") is False or row.get("registered") is False or row.get("status", "ok") != "ok"
                or (not evaluation and not final and _holdout(row))):
            skipped.append(i)
            continue
        k = np.array(row["intrinsic"], np.float64)
        e = np.array(row["extrinsic"], np.float64)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) + abs(k[1, 0]) > 1e-6):
            raise ValueError(f"Frame {i}: expected undistorted positive-focal, zero-skew pinhole K")
        if (e.shape != (4, 4) or not np.isfinite(e).all() or not np.allclose(e[3], [0, 0, 0, 1])
                or not np.allclose(e[:3, :3].T @ e[:3, :3], np.eye(3), atol=2e-4)
                or abs(np.linalg.det(e[:3, :3]) - 1) > 2e-4):
            raise ValueError(f"Frame {i}: expected right-handed rigid world-to-OpenCV-camera transform")
        if corner:
            k[:2, 2] -= .5
        gyro = np.linalg.norm(np.asarray(row["gyro_rate_rad_s"], float))
        if not np.isfinite(gyro):
            raise ValueError(f"Nonfinite gyro frame {i}")
        r = dict(i=i, k=k, e=e, gyro=gyro, **{key: path.parent / row[key] for key in ("image", "mask")})
        if "bill_bbox_xyxy" in row:
            r["bill"] = row["bill_bbox_xyxy"]
        rows.append(r)
    if not rows:
        raise ValueError("No accepted fit frames")
    return sorted(rows, key=lambda x: x["i"]), skipped, scope, convention


def crop_reference(rows,v):
    for r in rows:
        q=v@r["e"][:3,:3].T+r["e"][:3,3]
        if q[:,2].min()<=0:
            raise ValueError(f"Mesh is not fully in front of camera {r['i']}; check pose and world contract")
        uv=q[:,:2]/q[:,2:]*r["k"][[0,1],[0,1]]+r["k"][:2,2]
        r["prior_extent"]=(uv.min(axis=0),uv.max(axis=0))


def read_mesh(path):
    scene = trimesh.load_scene(path, process=False)
    nodes = scene.graph.nodes_geometry
    if len(nodes) != 1:
        raise ValueError("Expected one indexed consensus mesh instance")
    transform, name = scene.graph[nodes[0]]
    # TextureVisuals.copy() in some trimesh releases drops COLOR_0; this is a private fresh scene.
    mesh = scene.geometry[name]
    mesh.apply_transform(transform)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if (not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0
            or not np.isfinite(v).all() or np.any(mesh.area_faces <= 0)
            or len(np.unique(f)) != len(v)):
        raise ValueError("Expected finite, closed, consistently outward-wound nondegenerate indexed triangles")
    for a in ("_UNCERTAINTY", "_PROVENANCE"):
        x = np.asarray(mesh.vertex_attributes[a]).reshape(-1)
        if x.size != len(v) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {a}")
        if a == "_UNCERTAINTY" and np.any(x < 0) or a == "_PROVENANCE" and not np.isin(x, [0, 1, 2]).all():
            raise ValueError(f"Invalid {a} values")
    if mesh.visual.kind == "vertex":
        rgb = mesh.visual.vertex_colors[:, :3] / 255.
    elif hasattr(mesh.visual, "vertex_attributes") and "color" in mesh.visual.vertex_attributes:
        rgb = np.asarray(mesh.visual.vertex_attributes["color"])[:, :3] / 255.
    else:
        rgb = np.ones_like(v)
    mat = getattr(mesh.visual, "material", None)
    if getattr(mat, "baseColorTexture", None) is not None:
        raise ValueError("UV textures are not silently replaced; bake consensus base color to vertices first")
    factor = getattr(mat, "baseColorFactor", None)
    if factor is not None:
        rgb *= np.asarray(factor)[:3] / 255.
    return mesh, np.clip(rgb, .008, .98).astype("f")


def fetch(row, n):
    im = cv2.imread(str(row["image"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    m = cv2.imread(str(row["mask"]), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None or m is None or im.shape[:2] != m.shape:
        raise ValueError(f"Frame {row['i']}: missing input or image/mask shape mismatch")
    m = m >= (1 if m.max() <= 1 else 128)
    yy, xx = np.where(m)
    if not len(xx):
        raise ValueError(f"Frame {row['i']}: empty accepted mask")
    k = row["k"]
    # Affine in OpenCV pixel-center coordinates; anisotropic input K becomes a square-pixel crop.
    low, high = np.array([xx.min(), yy.min()]), np.array([xx.max(), yy.max()])
    if "prior_extent" in row:
        # A bad mask/pose is a measurement, not permission to crop all predicted evidence away.
        l, h = row["prior_extent"]
        low, high = np.minimum(low, l), np.maximum(high, h)
    cx, cy = .5 * (low + high)
    focal = n / (1.55 * max((high[0]-low[0]+1) / k[0, 0], (high[1]-low[1]+1) / k[1, 1]))
    sx, sy = focal / k[[0, 1], [0, 1]]
    a = np.array([[sx, 0, (n - 1) / 2 - sx * cx], [0, sy, (n - 1) / 2 - sy * cy]])
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    # Prefilter shrinking images before bilinear remapping.
    sigma = .45 * max(0., 1 / min(sx, sy) - 1)
    if sigma > .2:
        rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
    warp = lambda arr: cv2.warpAffine(arr.astype("f"), a, (n, n), flags=cv2.INTER_LINEAR)
    y, x = np.indices((n, n), dtype="f")
    xy = np.stack([((x - a[0, 2]) / sx + .5) / im.shape[1],
                   ((y - a[1, 2]) / sy + .5) / im.shape[0]], axis=2)
    valid = np.all((xy >= 0) & (xy < 1), axis=2)
    mask = warp(m)
    if mask.sum() < 4:
        raise ValueError(f"Frame {row['i']}: accepted mask too small for selected resolution")
    k2 = np.array([[focal, 0, sx * k[0, 2] + a[0, 2]],
                   [0, focal, sy * k[1, 2] + a[1, 2]], [0, 0, 1.]])
    bill = None
    if "bill" in row:
        x0, y0, x1, y1 = row["bill"]
        bill = min((x1-x0)*sx, (y1-y0)*sy)
        if not np.isfinite(bill) or bill <= 0:
            raise ValueError("Invalid source-image bill_bbox_xyxy")
    return warp(rgb), mask, valid, xy, k2, bill


def sensor_for(mi, row, k, n, camera, scale, diameter):
    # E maps right/down/forward. Mitsuba perspective camera is left/up/forward.
    d = cv2.Rodrigues(np.array([camera[0], camera[1], 0.]))[0]
    correction = np.eye(4)
    correction[:3, :3] = d
    e = correction @ row["e"]
    pose = np.linalg.inv(e) @ np.diag([-1., -1., 1., 1.])
    f = k[0, 0] * scale
    return mi.load_dict({"type": "perspective", "to_world": mi.ScalarTransform4f(pose),
                         "fov": math.degrees(2 * math.atan(n / (2 * f))), "fov_axis": "x",
                         "near_clip": 1e-5 * diameter, "far_clip": 1e5 * diameter,
                         "principal_point_offset_x": .5 - (k[0, 2] + .5) / n,
                         "principal_point_offset_y": .5 - (k[1, 2] + .5) / n,
                         "film": {"type": "hdrfilm", "width": n, "height": n, "pixel_format": "rgb",
                                  "rfilter": {"type": "tent"}, "sample_border": True},
                         "sampler": {"type": "independent"}}), e


def projection_check(mi, sensor, e, k, v, n, scale):
    q = v @ e[:3, :3].T + e[:3, 3]
    uv = q[:, :2] / q[:, 2:] * k[0, 0] * scale + k[:2, 2] + .5
    good = np.flatnonzero((q[:, 2] > 0) & np.all((uv > 1) & (uv < n-1), axis=1))
    if not len(good):
        raise ValueError("Projected mesh has no vertices inside target film; check camera/world coordinate contract")
    ids = good[np.linspace(0, len(good)-1, min(32, len(good)), dtype=int)]
    it = mi.Interaction3f()
    it.p = mi.Point3f(np.ascontiguousarray(v[ids].T, dtype="f"))
    ds, _ = sensor.sample_direction(it, mi.Point2f(.5))
    err = float(np.max(np.linalg.norm(ds.uv.numpy().T - uv[ids], axis=1)))
    if not np.isfinite(err) or err > .025:
        raise ValueError(f"CPU vs Mitsuba pinhole mismatch: {err} px")
    return err


def scenes(mi, mesh, rgb, direction):
    v, f = np.array(mesh.vertices, "f"), np.array(mesh.faces, "I").flatten()
    def obj(mask):
        props = mi.Properties()
        if mask:
            props["bsdf"] = mi.load_dict({"type": "diffuse", "reflectance": 0.})
            props["emitter"] = mi.load_dict({"type": "area", "radiance": 1.})
        else:
            props["bsdf"] = mi.load_dict({"type": "principled", "roughness": .4, "specular": .5,
                                         "base_color": {"type": "mesh_attribute", "name": "vertex_color"}})
        shape = mi.Mesh("object", len(v), len(f)//3, props, has_vertex_normals=not mask)
        p = mi.traverse(shape)
        p["faces"] = mi.UInt(f)
        p["vertex_positions"] = mi.Float(v.flatten())
        p.update()
        if not mask:
            shape.add_attribute("vertex_color", 3, rgb.flatten())
        return shape
    base = {"type": "direct_projective", "sppi": 0, "guiding": "none"}
    scene = mi.load_dict({"type": "scene", "object": obj(False), "integrator": {**base, "hide_emitters": True},
                          "ambient": {"type": "constant", "radiance": {"type": "rgb", "value": [.6]*3}},
                          "key": {"type": "directional", "direction": direction.tolist(),
                                  "irradiance": {"type": "rgb", "value": [1.4]*3}}})
    mask = mi.load_dict({"type": "scene", "object": obj(True), "integrator": {**base, "sppc": 0}})
    return scene, mi.traverse(scene), mask, mi.traverse(mask)


def moments(image):
    m = cv2.moments(np.asarray(image, dtype="f"))
    return m["m00"], np.array([m["m10"], m["m01"]]) / max(m["m00"], 1e-8)


def correct_camera(mask, pred, k, cur, focal, speed):
    a, c = moments(mask)
    b, d = moments(pred)
    if min(a, b) < 4:
        return cur, focal
    dx, dy = np.clip((c-d) / k[0, 0], -.014, .014)
    # A pitch about camera x moves the projected centroid up; yaw moves it right.
    bound = math.radians(.45 + .30 * min(speed, 2.))
    return (np.clip(.85 * cur + .35 * np.array([-dy, dx]), -bound, bound),
            float(np.clip(.995 * focal + .005 + .001 * np.clip(np.log(a/b), -.2, .2), .98, 1.02)))


def gains(cur, pred, rgb, mask):
    keep = (mask > .75) & (pred.max(2) > .015) & (rgb.max(2) < .96)
    if np.count_nonzero(keep) < 8:
        return cur
    logs = np.median(np.log(np.maximum(rgb[keep], .01) / np.maximum(pred[keep], .01)), axis=0)
    ev = logs.mean()
    wb = logs - ev
    # Bound zero-mean log-white-balance, rather than duplicating exposure in three channels.
    wb *= min(1., .16 / max(np.abs(wb).max(), .0001))
    return .35 * cur + .65 * np.r_[np.clip(.80 * ev, -.4, .4), .75 * wb]


def photo_terms(mi, dr, pred, sil, data, gain, prev):
    rgb, mask, valid, xy, _, _ = data
    asvec = lambda x: mi.Float(np.ascontiguousarray(x, dtype="f").ravel())
    visible = np.clip(sil.numpy().reshape(mask.shape), 0, 1)
    weight = (mask * valid * (visible > .5)).astype("f")
    p = [pred[:, :, c].array * float(np.exp(gain[0] + gain[1+c])) for c in range(3)]
    t = [asvec(rgb[:, :, c]) for c in range(3)]
    lum = .2126 * p[0] + .7152 * p[1] + .0722 * p[2]
    tl = rgb @ np.array([.2126, .7152, .0722], dtype="f")
    interior = (mask > .8) & valid
    threshold = max(.08, float(np.quantile(tl[interior], .87))) if interior.any() else 1.
    w = asvec(weight * np.where(tl > threshold, .35, 1.))
    charb = lambda x: dr.sqrt(x*x + .0001) - .01
    photo = sum(dr.sum(w * charb(a-b)) for a, b in zip(p, t)) / (3 * dr.maximum(1., dr.sum(w)))
    lgrid = mi.TensorXf(lum, mask.shape)
    shade = mi.Float(0)
    for left, right in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                        ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        w2 = asvec(weight[left] * weight[right])
        diff = (lgrid[left] - lgrid[right]).array - asvec(tl[left] - tl[right])
        shade += .5 * dr.sum(w2 * charb(diff)) / dr.maximum(1., dr.sum(w2))
    # Proxy centroid is computed only on foreground intersection; do not score absent peaks as flow.
    ht = weight * np.maximum(0., tl-threshold)
    hp = asvec(weight) * dr.maximum(0., lum-threshold)
    hp_sum = dr.sum(hp)
    motion, center, delta = mi.Float(0), None, None
    if ht.sum() > .02 and float(hp_sum[0]) > .02:
        tc = np.sum(ht[:, :, None] * xy, axis=(0, 1)) / ht.sum()
        pc = [dr.sum(hp * asvec(xy[:, :, i])) / hp_sum for i in range(2)]
        error = [x - y for x, y in zip(pc, tc)]
        center = np.array([float(x[0]) for x in error])
        motion = sum(charb(x) for x in error)
        if prev is not None:
            delta = float(np.linalg.norm(center-prev))
            motion += sum(charb(x-y) for x, y in zip(error, prev))
    maskloss = dr.sum(asvec(valid) * dr.square(sil - asvec(mask))) / max(1., float(mask.sum()))
    mse_rgb = sum(dr.sum(asvec(weight)*dr.square(a-b)) for a,b in zip(p,t)) / max(1., 3.*weight.sum())
    hard_p, hard_t = (visible > .5) & valid, (mask > .5) & valid
    info = {"iou": np.count_nonzero(hard_p & hard_t)/max(1, np.count_nonzero(hard_p | hard_t)),
            "linear_rgb_rmse": math.sqrt(float(mse_rgb[0])) if weight.sum() > 0 else None,
            "mask_mse_fg_normalized": float(maskloss[0]), "robust_photo": float(photo[0]),
            "shading_gradient": float(shade[0]), "highlight_motion_term": float(motion[0]),
            "highlight_displacement_residual": delta, "intersection_weight": float(weight.sum())}
    return .8*maskloss + photo + .35*shade + .3*motion, center, info


def atomic_npz(path, **items):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as s:
        np.savez_compressed(s, **items)
        s.flush()
        os.fsync(s.fileno())
    os.replace(tmp, path)


def aggregate(rows):
    fields = rows[0].keys() - {"encoded_index"}
    return {k: {"mean": float(np.mean(xs)), "p95": float(np.quantile(xs, .95)), "count": len(xs)}
            for k in sorted(fields) if (xs := [r[k] for r in rows if r.get(k) is not None])}


def visible_vertices(mi, scene, sensor, mask, valid, faces):
    h, w = mask.shape
    y, x = np.where((mask > .75) & valid)
    if not len(y):
        return []
    ray, _ = sensor.sample_ray(0, 0, mi.Point2f((x+.5)/w, (y+.5)/h), mi.Point2f(.5))
    si = scene.ray_intersect(ray)
    ids = si.prim_index.numpy()[si.is_valid().numpy()]
    return np.unique(faces[np.unique(ids)])


def export_glb(path, mesh, vertices, albedo, material, spread, support):
    m = trimesh.Trimesh(vertices=vertices, faces=mesh.faces.copy(), process=False)
    if not m.is_watertight or not m.is_winding_consistent or m.volume <= 0 or np.min(m.area_faces) <= 0:
        raise ValueError("Posterior mean not an outward closed nondegenerate surface")
    if np.min(np.einsum("ij,ij->i", m.face_normals, mesh.face_normals)) <= 0:
        raise ValueError("Posterior inverted a triangle relative to frozen consensus")
    m.visual = trimesh.visual.texture.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name="orbit shared dielectric", baseColorFactor=[255]*4, roughnessFactor=float(material[0]), metallicFactor=0.))
    m.visual.vertex_attributes["color"] = np.c_[np.rint(albedo*255), np.full(len(vertices), 255)].astype("B")
    for key, value in mesh.vertex_attributes.items():
        m.vertex_attributes[key] = value.copy()
    m.vertex_attributes["_ENSEMBLE_RMS"] = spread.astype("f")[:, None]
    m.vertex_attributes["_FIT_VIEWS"] = support.astype("f")[:, None]
    # Disney dielectric F0=0.08*specular; KHR default IOR=1.5 gives F0=.04.
    # Export an equivalent IOR instead of attempting specularFactor > 1.
    r = math.sqrt(.08 * float(material[1]))
    ior = (1+r)/(1-r)
    def extend(tree):
        tree.setdefault("extensionsUsed", []).append("KHR_materials_ior")
        tree["materials"][0].setdefault("extensions", {})["KHR_materials_ior"] = {"ior": ior}
    raw = trimesh.exchange.gltf.export_glb(m.scene(), include_normals=True, tree_postprocessor=extend)
    tmp = path.with_suffix(".part.glb")
    tmp.write_bytes(raw)
    restored, colors = read_mesh(tmp)
    if (not np.array_equal(restored.faces, mesh.faces) or not np.allclose(restored.vertices, vertices, atol=1e-5)
            or not all(np.array_equal(restored.vertex_attributes[k], v) for k,v in m.vertex_attributes.items())
            or not np.allclose(colors, albedo, atol=.003)
            or not np.isclose(restored.visual.material.roughnessFactor, material[0])):
        raise RuntimeError("GLB reload changed geometry/material/evidence")
    os.replace(tmp, path)
    return ior


def schedule(args):
    vals = (args.base_resolution, args.resolution, args.base_spp, args.spp)
    if (not 1 <= args.epochs <= 500 or not 12 <= vals[0] <= vals[1] <= 2048
            or not 1 <= vals[2] <= vals[3] <= 256 or not args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= s <= 2**31-1 for s in args.seeds)):
        raise ValueError("Invalid epoch/seed/coarse-to-fine schedule")
    levels = np.linspace([vals[0], vals[2]], [vals[1], vals[3]], args.epochs) if args.epochs>1 else [[vals[1],vals[3]]]
    return [tuple(map(int, np.rint(level))) for level in levels]


def freeze(args):
    out = args.stage_dir
    out.mkdir(parents=True, exist_ok=True)
    levels = schedule(args)
    settings = {"implementation_sha256": digest(Path(__file__)), "variant": args.variant, "mitsuba": version("mitsuba"),
                "drjit": version("drjit"), "epochs": args.epochs, "seeds": args.seeds, "levels_crop_px_spp": levels}
    settings_bytes = (json.dumps(settings, indent=2, sort_keys=True) + "\n").encode()
    frozen = hashlib.sha256(settings_bytes).hexdigest()
    rows, excluded, scope, convention = load_frames(args.dataset, frozen)
    input_hash = hashlib.sha256()
    for p in (args.mesh, args.dataset, *[r[k] for r in rows for k in ("image","mask")]):
        input_hash.update(bytes.fromhex(digest(p)))
    key = hashlib.sha256((input_hash.hexdigest()+frozen).encode()).hexdigest()
    statepath = out/"fit_inputs.json"
    if statepath.exists() and json.loads(statepath.read_bytes())["key"] != key:
        raise ValueError("Stage inputs or settings changed; use a new --stage-dir")
    if not statepath.exists() and (list(out.glob("seed-*")) or (out/"posterior.json").exists()):
        raise ValueError("Refusing to reuse orphaned checkpoints")
    declared=json.loads(args.dataset.read_bytes())
    write_json(statepath, {"key":key, "input_sha256":input_hash.hexdigest(),"settings_sha256":frozen,
                           "capture_sha256":declared.get("capture_sha256"),"mesh_sha256":digest(args.mesh),
                           "dataset_sha256":digest(args.dataset),
                           "dataset":str(args.dataset.resolve()),"mesh":str(args.mesh.resolve()),
                           "accepted_indices":[r["i"] for r in rows],"excluded_indices":excluded})
    (out/"settings.json").write_bytes(settings_bytes)
    return levels,frozen,rows,excluded,scope,convention,key,declared


def run(args):
    start = time.monotonic()
    levels,frozen,rows,excluded,scope,convention,key,declared = freeze(args)
    import mitsuba as mi
    import drjit as dr
    mi.set_variant(args.variant)
    if args.variant == "llvm_ad_rgb":
        dr.set_thread_count(4)
    out = args.stage_dir
    mesh, initial_color = read_mesh(args.mesh)
    v0 = np.asarray(mesh.vertices, dtype="f")
    diameter = float(np.linalg.norm(np.ptp(v0,axis=0)))
    vflat = v0.ravel()
    faces = np.array(mesh.faces, np.uint32)
    crop_reference(rows,v0)
    # The key light is anchored using the earliest fit camera's viewing and image-up axes, not a presumed world up.
    cam = np.linalg.inv(rows[0]["e"])[:3,:3]
    direction = cam @ np.array([.45, .75, .65]); direction /= np.linalg.norm(direction)
    scene, params, maskscene, mp = scenes(mi, mesh, initial_color, direction)
    vk, ck = "object.vertex_positions", "object.vertex_color"
    ambient = "ambient.radiance.value"
    keylight = "key.irradiance.value"
    rk, sk = "object.bsdf.roughness.value", "object.bsdf.specular"
    ls = mi.ad.LargeSteps(mi.Float(vflat), mi.UInt(faces.ravel()), lambda_=12.)
    u0 = ls.to_differential(mi.Float(vflat)).numpy().copy()
    uncertainty = mesh.vertex_attributes["_UNCERTAINTY"].reshape(-1)
    q = max(float(np.quantile(uncertainty,.9)), 1e-8)
    prior = mi.Float(np.repeat(1/(.3 + np.clip(uncertainty/q,0,3)),3).astype("f"))
    max_disp = .008 * diameter
    # Subtracting the exact reconstructed base cancels finite-precision sparse solver offsets.
    base_recon = ls.from_differential(mi.Float(u0)).numpy().copy()
    tri = v0[faces].astype("d")
    longest = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    alt = 2*np.asarray(mesh.area_faces)/longest
    radii = np.full(len(v0),max_disp)
    np.minimum.at(radii, faces.ravel(), np.repeat(.15*alt,3))
    radius = mi.Float(radii.astype("f"))
    def cart(u):
        diff = dr.unravel(mi.Point3f, ls.from_differential(u) - mi.Float(base_recon))
        # Stay within an incident-altitude trust ball so thin triangles cannot fold through the prior.
        bounded = diff * dr.minimum(1.,radius*dr.rsqrt(dr.maximum(dr.squared_norm(diff),1e-18)))
        return mi.Float(vflat) + dr.ravel(bounded)
    def apply(v, color, mat):
        params[vk], mp[vk] = v, v
        params[ck] = color
        params[rk], params[sk] = mat[0], mat[1]
        params[ambient], params[keylight] = mi.Color3f(mat[2]), mi.Color3f(mat[3])
        params.update(); mp.update()
    def render(sensor, seed, spp):
        img = mi.render(scene, params=params, sensor=sensor, seed=seed, spp=spp)
        sil = mi.render(maskscene, params=mp, sensor=sensor, seed=seed, spp=spp)
        return img, sil[:,:,0].array
    def update(x, grad, lr, bounds, hist, step):
        if not np.isfinite(grad).all():
            raise FloatingPointError("Nonfinite inverse-rendering gradient")
        a,b = hist
        a *= .9; a += .1*grad
        b *= .99; b += .01*np.square(grad)
        return np.clip(x-lr*(a/(1-.9**step))/(np.sqrt(b/(1-.99**step))+1e-8), *bounds).astype("f")
    baseline_path = out/"baseline_fit_frames.json"
    if not baseline_path.is_file():
        apply(mi.Float(vflat), mi.Float(initial_color.ravel()), [mi.Float(x) for x in [.4,.5,.6,1.4]])
        baseline, prev = [], None
        n,spp=levels[-1]
        for j,row in enumerate(rows):
            data=fetch(row,n)
            sensor,e=sensor_for(mi,row,data[4],n,np.zeros(2),1.,diameter)
            projection_check(mi,sensor,e,data[4],v0,n,1.)
            pred,sil=render(sensor,11473+j,spp)
            _,prev,info=photo_terms(mi,dr,pred,sil,data,np.zeros(4),prev)
            baseline.append({"encoded_index":row["i"],**info})
        write_json(baseline_path,{"key":key,"scope":"Unrefined mesh and fixed neutral nuisance at final resolution/spp",
                                  "aggregate":aggregate(baseline),"frames":baseline})
    baseline=json.loads(baseline_path.read_bytes())
    if baseline["key"]!=key:
        raise ValueError("Stale baseline readout")
    seed_summaries, members = [], []
    projection_max = 0.
    for seed in args.seeds:
        folder = out/f"seed-{seed}"; folder.mkdir(exist_ok=True)
        rng = np.random.default_rng(seed)
        u, color = u0.copy(), initial_color.ravel().copy()
        mat = rng.uniform([.28,.32,.38,.9],[.55,.65,.82,1.8]).astype("f")
        focal = float(rng.uniform(.993,1.007))
        nuisance = np.zeros((len(rows),6), np.float32)
        hu,hc,hm = [np.zeros((2,len(z)),"f") for z in (u,color,mat)]
        history = []
        for epoch,(n,spp) in enumerate(levels, 1):
            ckpt = folder/f"epoch-{epoch:03d}.npz"
            if ckpt.exists():
                with np.load(ckpt,allow_pickle=False) as cp:
                    if str(cp["key"]) != key:
                        raise ValueError("Checkpoint key mismatch")
                    u,color,mat,hu,hc,hm,nuisance = [cp[k] for k in ("u","color","mat","hu","hc","hm","nuisance")]
                    focal = float(cp["focal"])
                    history.append(json.loads(str(cp["metrics"])))
                    projection_max = max(projection_max,history[-1]["projection_max_px"])
                continue
            readouts, prev, grads, proj = [], None, [], 0.
            then = time.monotonic()
            for j,row in enumerate(rows):
                data = fetch(row,n)
                sensor,e = sensor_for(mi,row,data[4],n,nuisance[j,4:],focal,diameter)
                proj = max(proj,projection_check(mi,sensor,e,data[4],v0,n,focal))
                uf, cf = mi.Float(u), mi.Float(color)
                mf = [mi.Float(x) for x in mat]
                dr.enable_grad(uf,cf,*mf)
                vf = cart(uf)
                apply(vf,cf,mf)
                rs = (seed*997 + epoch*100003+j)%2**31
                pred,sil = render(sensor,rs,spp)
                nrgba = pred.numpy()
                nsil = sil.numpy().reshape((n,n))
                nuisance[j,:4] = gains(nuisance[j,:4],nrgba,data[0],data[1]*nsil)
                nuisance[j,4:],focal = correct_camera(data[1]*data[2], nsil*data[2], data[4],
                                                      nuisance[j,4:], focal, row["gyro"])
                loss,prev,info = photo_terms(mi,dr,pred,sil,data,nuisance[j,:4],prev)
                shape_reg = dr.mean(prior*dr.square((vf-mi.Float(vflat))/max_disp))
                color_reg = dr.mean(dr.square(cf-mi.Float(initial_color.ravel())))
                obj = loss/(1+.3*row["gyro"]) + .035*shape_reg + .08*color_reg
                dr.backward(obj)
                gu,gc = dr.grad(uf).numpy(),dr.grad(cf).numpy()
                gm = np.array([dr.grad(x)[0] for x in mf], "f")
                grads.append(float(np.linalg.norm(gu)))
                step=(epoch-1)*len(rows)+j+1
                rate=1/math.sqrt(max(1.,len(rows)/8))
                u = update(u,gu,diameter*.00022*rate,(u0-max_disp,u0+max_disp),hu,step)
                color = update(color,gc,.012*rate,(.008,.98),hc,step)
                mat = update(mat,gm,np.array([.005,.004,.008,.016])*rate,
                             (np.array([.12,.08,.08,.15]),np.array([.8,.92,1.7,3.8])),hm,step)
                readouts.append({"encoded_index":row["i"],**info})
                del obj, loss, vf, uf, cf, mf, pred, sil
            if not any(x > 0 for x in grads):
                raise RuntimeError("No nonzero differential shape gradient")
            metrics={"epoch":epoch,"fit_frames":len(rows),"crop_px":n,"spp":spp,
                     "seconds":time.monotonic()-then,"projection_max_px":proj,"shape_grad_l2_max":max(grads),
                     "shape_nonzero_steps":sum(x>0 for x in grads),"online_before_update":aggregate(readouts)}
            projection_max=max(projection_max,proj)
            write_json(folder/f"epoch-{epoch:03d}.json",{"summary":metrics,"frames":readouts})
            atomic_npz(ckpt,key=key,u=u,color=color,mat=mat,hu=hu,hc=hc,hm=hm,nuisance=nuisance,
                       focal=focal,metrics=json.dumps(metrics,allow_nan=False))
            history.append(metrics)
            print(f"seed {seed} epoch {epoch}/{args.epochs}: {len(rows)} fit frames, IoU {metrics['online_before_update']['iou']['mean']:.4f}",flush=True)
        members.append((cart(mi.Float(u)).numpy().reshape((-1,3)).copy(),color.copy(),mat.copy(),nuisance.copy(),focal))
        seed_summaries.append({"seed":seed,"epochs":history,"material":mat.tolist(),"focal_scale":focal})
    v,c,mat,nu,focal = [np.mean([member[i] for member in members],axis=0) for i in range(5)]
    spread = np.sqrt(np.mean([np.square(s[0]-v).sum(axis=1) for s in members],axis=0))
    apply(mi.Float(v.ravel()),mi.Float(c),[mi.Float(x) for x in mat])
    n,spp=levels[-1]
    evals,prev,bills = [],None,[]
    support = np.zeros(len(v),np.int32)
    for j,row in enumerate(rows):
        data=fetch(row,n)
        sensor,e=sensor_for(mi,row,data[4],n,nu[j,4:],focal,diameter)
        projection_max=max(projection_max,projection_check(mi,sensor,e,data[4],v,n,focal))
        pred,sil=render(sensor,11473+j,spp)
        _,prev,info=photo_terms(mi,dr,pred,sil,data,nu[j,:4],prev)
        evals.append({"encoded_index":row["i"],**info})
        support[visible_vertices(mi,scene,sensor,data[1],data[2],faces)]+=1
        if data[5] is not None:
            bills.append(float(data[5]))
    glb=out/"posterior.glb"
    ior=export_glb(glb,mesh,v,c.reshape((-1,3)),mat,spread,support)
    write_json(out/"mean_fit_frames.json",{"frozen_nuisance_columns":["log_exposure","log_wb_r","log_wb_g",
               "log_wb_b","rotation_x_rad","rotation_y_rad"],"nuisance":nu.tolist(),"frames":evals})
    report={"schema":"orbit-posterior-v1","fit_scope":scope,"settings_sha256":frozen,"inputs_key":key,
            "dataset":str(args.dataset.resolve()),"mesh_prior":str(args.mesh.resolve()),"K_convention":convention,
            "world":"Input SfM world, no absolute scale. Input winding checked, shading normals recomputed from triangle winding.",
            "uncertainty_units":declared.get("uncertainty_units","input consensus units; no metric reference"),
            "fit_frames":len(rows),"excluded_indices":excluded,"frame_stream_batch":1,"seed_count":len(members),
            "optimizer_frame_steps":len(rows)*len(members)*args.epochs,"mean_final_fit_evaluation":aggregate(evals),
            "initial_consensus_fit_evaluation":baseline["aggregate"],
            "evaluation_scope":"Same fit frames at frozen posterior mean; not held-out or OOF. Each angular fold needs independently scoped dataset AND training-only prior/poses.",
            "projection_max_error_px":projection_max,"terms_and_limits":TERMS,"members":seed_summaries,
            "material":{"linear_vertex_color":True,"roughness":float(mat[0]),"disney_specular":float(mat[1]),"gltf_ior":ior},
            "lights":{"direction_world":direction.tolist(),"ambient":float(mat[2]),"key_irradiance":float(mat[3])},
            "focal_scale":float(focal),"crop":"1.55x union of target mask and initial projected mesh extent, square-pixel window per frame; outside source pixels ignored; metrics at cropped film resolution.",
            "bill_short_axis_crop_px": {"count":len(bills),"min":min(bills) if bills else None,
                "note":"Only measured where source-image bill_bbox_xyxy supplied; no unmeasured resolution adequacy claim."},
            "shape_rms_spread_world":{"mean":float(np.mean(spread)),"p95":float(np.quantile(spread,.95)),"max":float(spread.max())},
            "attributes":{"_PROVENANCE":"Unchanged: 0 regularized, 1 photometric, 2 generated.",
                "_UNCERTAINTY":"Unchanged consensus uncertainty, in declared input units.",
                "_ENSEMBLE_RMS":"RMS vertex distance from member mean in SfM units; zero for a single seed.",
                "_FIT_VIEWS":"Distinct fit cameras with a foreground center ray hitting an incident face; not independent observation count."},
            "vertices":len(v),"faces":len(faces),"vertices_without_fit_rays":int(np.sum(support==0)),
            "watertight_reloaded":True,"glb_sha256":digest(glb),"wall_seconds_this_invocation":time.monotonic()-start}
    write_json(out/"posterior.json",report)
    return report


def evaluate_only(args):
    """Render a disjoint fold with the trained shared material/light/geometry; never fit a held-out nuisance."""
    import mitsuba as mi
    import drjit as dr
    ref=args.score_fit.resolve(); out=args.stage_dir.resolve()
    if out==ref:
        raise ValueError("Use a separate --stage-dir for held-out evidence")
    report=json.loads((ref/"posterior.json").read_bytes())
    spec=json.loads((ref/"fit_inputs.json").read_bytes())
    settings=json.loads((ref/"settings.json").read_bytes())
    if (report["fit_scope"]!="train_only" or digest(args.mesh)!=report["glb_sha256"]
            or digest(ref/"settings.json")!=report["settings_sha256"] or report["inputs_key"]!=spec["key"]
            or settings["implementation_sha256"]!=digest(Path(__file__)) or settings["variant"]!=args.variant):
        raise ValueError("Scoring requires the unchanged training-only posterior, implementation and variant")
    prior=Path(spec["mesh"])
    if digest(prior)!=spec["mesh_sha256"]:
        raise ValueError("Frozen training prior changed; cannot reproduce fit crop")
    rows,excluded,_,conv=load_frames(args.dataset,"",evaluation=True)
    if set(spec["accepted_indices"]).intersection(r["i"] for r in rows):
        raise ValueError("Held-out frame overlaps fit frame")
    if spec["capture_sha256"]!=json.loads(args.dataset.read_bytes()).get("capture_sha256"):
        raise ValueError("Training and held-out capture IDs differ")
    mi.set_variant(args.variant)
    if args.variant=="llvm_ad_rgb":
        dr.set_thread_count(4)
    mesh,color=read_mesh(args.mesh)
    v=np.asarray(mesh.vertices,"f")
    prior_mesh,_=read_mesh(prior)
    crop_reference(rows,np.asarray(prior_mesh.vertices,"f"))
    diameter=float(np.linalg.norm(np.ptp(v,axis=0)))
    scene,p,ms,mp=scenes(mi,mesh,color,np.array(report["lights"]["direction_world"]))
    p["object.bsdf.roughness.value"]=mi.Float(report["material"]["roughness"])
    p["object.bsdf.specular"]=mi.Float(report["material"]["disney_specular"])
    p["ambient.radiance.value"]=mi.Color3f(report["lights"]["ambient"])
    p["key.irradiance.value"]=mi.Color3f(report["lights"]["key_irradiance"])
    p.update()
    n,spp=settings["levels_crop_px_spp"][-1]
    prev,evals=None,[]
    for j,r in enumerate(rows):
        data=fetch(r,n)
        sensor,e=sensor_for(mi,r,data[4],n,np.zeros(2),report["focal_scale"],diameter)
        projection_check(mi,sensor,e,data[4],v,n,report["focal_scale"])
        pred=mi.render(scene,params=p,sensor=sensor,seed=11473+j,spp=spp)
        sil=mi.render(ms,params=mp,sensor=sensor,seed=11473+j,spp=spp)[:,:,0].array
        _,prev,info=photo_terms(mi,dr,pred,sil,data,np.zeros(4),prev)
        evals.append({"encoded_index":r["i"],**info})
    write_json(out/"heldout.json",{"scope":"Disjoint inference only. Fold map/observer independence remains an upstream requirement.",
        "fit_inputs_key":spec["key"],"settings_sha256":report["settings_sha256"],"mesh_sha256":report["glb_sha256"],
        "evaluation_dataset_sha256":digest(args.dataset),"K_convention":conv,"excluded_indices":excluded,
        "optimized_heldout_parameters":0,"nuisance":"Identity pose correction/exposure/WB; focal/material/lights fixed from training.",
        "frames":evals,"metrics":aggregate(evals)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","mesh","stage-dir"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--seeds",type=int,nargs="+",default=[17,41,73])
    p.add_argument("--base-resolution",type=int,default=48)
    p.add_argument("--resolution",type=int,default=64)
    p.add_argument("--base-spp",type=int,default=1)
    p.add_argument("--spp",type=int,default=2)
    p.add_argument("--variant",choices=["llvm_ad_rgb","cuda_ad_rgb"],default="cuda_ad_rgb")
    p.add_argument("--score-fit",type=Path,help="Inference only. Reference completed training stage; --mesh is its posterior.glb, --dataset must be disjoint/held out.")
    p.add_argument("--freeze-only",action="store_true",help="CPU only: seal settings.json and fit_inputs.json before fitting or inspecting evaluation data.")
    p.add_argument("--runner-owns-gpu",action="store_true",help="External orbit_batch.run_stage(gpu=True) owns lock and monitors 11776 MiB cap")
    a=p.parse_args()
    a.stage_dir.mkdir(parents=True,exist_ok=True)
    if a.freeze_only:
        if a.score_fit:
            p.error("--freeze-only and --score-fit are mutually exclusive")
        with exclusive(a.stage_dir/"posterior-worker.lock"):
            freeze(a)
    elif a.variant=="cuda_ad_rgb" and not a.runner_owns_gpu:
        with exclusive(Path(tempfile.gettempdir())/"comfy-opencamera-consensus-cuda0.lock"):
            peak=gpu_mib()
            if peak >= 11776:
                raise RuntimeError("GPU cap already exhausted")
            proc=subprocess.Popen([sys.executable,__file__,*sys.argv[1:],"--runner-owns-gpu"])
            t=time.monotonic()
            try:
                with (a.stage_dir/"device-memory.csv").open("a",encoding="ascii") as log:
                    while True:
                        used=gpu_mib(); peak=max(used,peak)
                        log.write(f"{time.monotonic()-t:.3f},{used}\n"); log.flush()
                        if used>11776:
                            raise RuntimeError(f"Whole-device sampled memory {used} MiB > 11776")
                        try:
                            code=proc.wait(.5)
                            break
                        except subprocess.TimeoutExpired:
                            pass
            finally:
                if proc.poll() is None:
                    proc.terminate(); proc.wait()
                write_json(a.stage_dir/"device-memory.json",{"sampled_peak_mib":peak,"cap_mib":11776})
            if code:
                raise SystemExit(code)
    else:
        with exclusive(a.stage_dir/"posterior-worker.lock"):
            evaluate_only(a) if a.score_fit else run(a)


if __name__=="__main__":
    main()

"""Local, train-only generated geometry observers. Default command is CPU-only preparation.

runtime\\da3-venv\\Scripts\\python.exe scripts\\orbit_generate_observers.py --help
Nothing is downloaded. The isolated GPU worker never connects to a Comfy server.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
DUCK = ROOT / "android" / "evidence" / "duck"
DEPTH = DUCK / "depth"
BUNDLE = DEPTH / "fit_bundle" / "fit_bundle.json"
SPLIT = DEPTH / "split_and_transform_evidence.json"
OUT = ROOT / "output" / "duck" / "consensus" / "generators"
PRIOR = ROOT / "output" / "duck" / "pixal_duck_workflow.json"
BASELINE = ROOT / "output" / "duck" / "comfy" / "duck" / "pixal_duck_watertight_00001_.glb"
DESKTOP = Path(os.environ.get("LOCALAPPDATA", "")) / "Comfy-Desktop"
COMFY = DESKTOP / "ComfyUI-Installs" / "Local" / "ComfyUI"
SHARED = DESKTOP / "ComfyUI-Shared" / "models"
MAP = DUCK / "salvage" / "learned" / "31_depth_train_aliked" / "sparse" / "best"
FRAME = "fit_bundle undistorted COLMAP train SfM, native arbitrary units (not glTF Y-up)"
MEMORY_POLICY = "dedicated process, default normal VRAM with aggressive CPU offload, FP16 DINO compute, BF16 VAE; shape only. Shared kernel lock, allocator ceiling and sampled whole-device cap."
IMPLEMENTATION_HASH = "5d99f8fd2d1a1cc252b860d941717fc4e53cfbc48b623730c9fdd9139dd7f98c"
PIX = "Comfy-Org/Pixal3D/commit/f37641be376725d324c56626007cc477f1249a69"
TRE = "Comfy-Org/TRELLIS.2/commit/430a9d09b2416687018c8fe8edced2ad4858a439"
# Digests are published LFS SHA-256s at the pinned Comfy-Org revisions, not filenames alone.
ASSETS = {
    "pixal": ("diffusion_models", "pixal3d_int8_convrot.safetensors", "4621eac3b715484f79303c7152af641fe0b2b14f4d0e3d394fd6922d00f955ec", PIX, "MIT: Pixal3D"),
    "pixal-mv": ("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors", "6b1eb3328930d921d3b57508d9c46cceec1c174dcedeebc14f176ab67d49f477", PIX, "MIT: Pixal3D"),
    "trellis": ("diffusion_models", "trellis_2_int8_convrot.safetensors", "d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31", TRE, "MIT: TRELLIS.2"),
    "dino": ("clip_vision", "dino_v3_L_naf_fp32.safetensors", "4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f", PIX, "Meta DINOv3 License; bundled NAF Apache-2.0"),
    "shape": ("vae", "trellis_2_shape_vae_bf16.safetensors", "de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4", TRE, "MIT: TRELLIS.2"),
    "texture-unused": ("vae", "trellis_2_texture_vae_bf16.safetensors", "714e5ebf094a610e12a8e3b5175c18a62f37f6ea4218acb6073644456b73ab0e", TRE, "MIT: TRELLIS.2"),
    "hunyuan": ("checkpoints", "hunyuan3d-dit-v2-mv_fp16.safetensors", None, None, "Tencent Hunyuan 3D 2.0 Community License; NOT enabled"),
}
TERMS = {
    "pixal": "https://huggingface.co/TencentARC/Pixal3D/blob/b0cb2e1b794cab9aa0ac38a95d794a4d9337437f/LICENSE",
    "pixal_notice": "https://github.com/TencentARC/Pixal3D/blob/master/NOTICE",
    "pixal_card": "https://huggingface.co/TencentARC/Pixal3D/blob/b0cb2e1b794cab9aa0ac38a95d794a4d9337437f/README.md",
    "pixal_mv_separate_weights": "https://github.com/TencentARC/Pixal3D#multi-view-inference",
    "trellis_single_image_mit": "https://huggingface.co/microsoft/TRELLIS.2-4B/blob/af44b45f2e35a493886929c6d786e563ec68364d/README.md",
    "dino": "https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md",
    "naf": "https://github.com/valeoai/NAF/blob/main/LICENSE",
    "hunyuan": "https://huggingface.co/tencent/Hunyuan3D-2mv/blob/3a761b539b29fe4ff64714813aa9560fd66f5de0/LICENSE",
}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def read_image(path, mode):
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"unreadable image: {path}")
    return image


def check_indices(frames, split, registered):
    ids = [f["encoded_index"] for f in frames]
    allowed = set(split["fit_indices"])
    for group in ("validation", "final_test"):
        pad = split[f"{group}_buffer_frames"]
        for a, b in split[f"{group}_blocks"]:
            allowed.difference_update(range(a - pad, b + pad + 1))
    if (len(ids) != len(set(ids)) or set(ids) - allowed or set(registered) - allowed
            or set(ids) - set(registered)):
        raise ValueError("unregistered, duplicate, or non-training source ID")
    if len(registered) != 72 or len(frames) != 71:
        raise ValueError("expected 71 accepted images from the registered 72-view map")


def training():
    import pycolmap
    bundle, split = load(BUNDLE), load(SPLIT)
    guard = load(DEPTH / "bundle_guard_evidence.json")
    if sha(SPLIT) != guard["source_split_sha256"] or guard["fit_indices"] != split["fit_indices"]:
        raise ValueError("split guard changed")
    if Path(bundle["fit_model"]).resolve() != MAP or Path(bundle["undistorted_model"]).resolve() != DEPTH / "fit_undistorted" / "sparse":
        raise ValueError("unexpected SfM frame")
    model = pycolmap.Reconstruction(bundle["undistorted_model"])
    registered = {int(Path(i.name).stem.split("_")[1]): i for i in model.images.values()}
    frames = sorted(bundle["frames"], key=lambda f: f["encoded_index"])
    check_indices(frames, split, registered)
    for f in frames:
        i = f["encoded_index"]
        stem = f"frame_{i:04d}"
        im = registered[i]
        if (f["name"] != im.name or f["name"] != stem + ".jpg" or
                Path(f["image"]).resolve() != DEPTH / "fit_undistorted" / "images" / f["name"] or
                Path(f["mask"]).resolve() != BUNDLE.parent / "masks" / (stem + ".png") or
                Path(f["source_fit_image"]).resolve() != DEPTH / "splits" / "train" / "images" / f["name"] or
                f["mask_status"] not in ("ok", "repaired_birefnet") or
                not np.allclose(im.cam_from_world().matrix(), np.array(f["extrinsic"])[:3], atol=2e-6) or
                not np.allclose(model.cameras[im.camera_id].calibration_matrix(), f["intrinsic"])):
            raise ValueError(f"source lineage or pinhole calibration mismatch for {i}")
    if Path(bundle["initialization"]).resolve() != BUNDLE.parent / "fit_initialization.npz":
        raise ValueError("unexpected surface initialization")
    with np.load(bundle["initialization"]) as data:
        surface = data["object_centers"].astype(float)
    center = (surface.min(0) + surface.max(0)) / 2
    E = np.array([f["extrinsic"] for f in frames])
    cameras = -np.einsum("nji,nj->ni", E[:, :3, :3], E[:, :3, 3])
    up = unit(bundle["ground_plane"]["plane_normal"])
    if np.median((cameras - center) @ up) < 0:
        up = -up
    return frames, surface, center, cameras, up, sorted(set(registered) - {f["encoded_index"] for f in frames})


def describe_views(frames, surface, center, cameras, up):
    # Front-most train-hull surface cells along each image ray, not presumed visible
    # opposite sides. Use a depth tolerance to handle quantization within a tile.
    direction = unit(cameras - center)
    tol = np.linalg.norm(np.ptp(surface, axis=0)) * .028
    _, unique = np.unique(np.floor(surface / (tol * .6)).astype(int), axis=0, return_index=True)
    points = surface[unique]
    support, rows = [], []
    for f, d in zip(frames, direction):
        E, K = np.array(f["extrinsic"]), np.array(f["intrinsic"])
        q = points @ E[:3, :3].T + E[:3, 3]
        uvw = q @ K.T
        uv = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int)
        mask = read_image(f["mask"], 0)
        h, w = mask.shape
        x, y = uv.T
        valid = (q[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        valid[valid] &= mask[y[valid], x[valid]] >= 128
        tile = y[valid] // 16 * ((w + 15) // 16) + x[valid] // 16
        front = np.full(((w + 15) // 16) * ((h + 15) // 16), np.inf)
        np.minimum.at(front, tile, q[valid, 2])
        seen = np.zeros(len(points), bool)
        seen[valid] = q[valid, 2] <= front[tile] + tol
        support.append(seen)
        rows.append({"id": f["encoded_index"], "direction_object_to_camera_sfm": d.tolist(),
                     "elevation_deg": float(np.degrees(np.arcsin(np.clip(d @ up, -1, 1)))),
                     "sharpness_object": f["sharpness_object"], "visible_proxy_cells": int(seen.sum())})
    return rows, np.asarray(support)


def select_panels(rows, visibility, sizes):
    d = np.array([v["direction_object_to_camera_sfm"] for v in rows])
    elev = np.array([v["elevation_deg"] for v in rows])
    sh = np.log1p([v["sharpness_object"] for v in rows])
    sh = (sh - sh.min()) / max(np.ptp(sh), 1e-8)
    used, panels = set(), []
    exposure = np.zeros(visibility.shape[1], dtype=int)
    for size in sizes:
        local, steps = [], []
        seen = np.zeros_like(exposure, dtype=bool)
        for _ in range(size):
            gain = (visibility & ~seen).sum(axis=1) / max(1, visibility.sum(axis=1).max())
            underseen = (visibility / (1. + exposure)).sum(axis=1) / max(1, visibility.sum(axis=1).max())
            angular = np.degrees(np.arccos(np.clip(d @ d[local].T, -1, 1))).min(1) / 120 if local else np.zeros(len(rows))
            height = np.abs(elev[:, None] - elev[local]).min(1) / max(1., np.ptp(elev)) if local else np.zeros(len(rows))
            scores = .38 * gain + .20 * underseen + .22 * angular + .08 * height + .12 * sh
            scores[list(used)] = -np.inf
            i = int(np.argmax(scores))
            if not np.isfinite(scores[i]):
                raise ValueError("not enough distinct views for requested panels")
            steps.append({"id": rows[i]["id"], "marginal_new_proxy_cells": int((visibility[i] & ~seen).sum()),
                          "nearest_direction_deg": float(angular[i] * 120) if local else None,
                          "score": float(scores[i])})
            local.append(i)
            used.add(i)
            seen |= visibility[i]
        exposure += seen
        panels.append({"source_ids": [s["id"] for s in steps], "steps": steps,
                       "union_visible_proxy_cells": int(seen.sum()), "total_proxy_cells": int(len(seen))})
    return panels


def centered_camera(K, xy, pad, side):
    # Pure rotation about the optical centre (no translating the subject in 2D
    # and pretending the principal point is unchanged).
    lo, hi = xy.min(0), xy.max(0)
    ray = unit(np.linalg.solve(K, [*((lo + hi) / 2), 1.]))
    right = unit(np.cross([0, 1, 0], ray))
    turn = np.stack((right, np.cross(ray, right), ray))
    H0 = turn @ np.linalg.inv(K)
    pts = np.column_stack((xy, np.ones(len(xy)))) @ H0.T
    focal = (side / 2 - 1) / (np.abs(pts[:, :2] / pts[:, 2:]).max() * pad)
    newK = np.array([[focal, 0, side/2], [0, focal, side/2], [0, 0, 1.]])
    return newK @ H0, newK, turn


def conditioning_image(frame, family, folder, basis, origin, scale):
    mask = read_image(frame["mask"], 0)
    image = read_image(frame["image"], cv2.IMREAD_COLOR)
    if image.shape[:2] != mask.shape:
        raise ValueError("misaligned source mask")
    contours, _ = cv2.findContours((mask >= 128).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    xy = np.concatenate(contours).reshape(-1, 2)
    K, E = np.array(frame["intrinsic"]), np.array(frame["extrinsic"])
    H, dstK, turn = centered_camera(K, xy, 1.1 if family.startswith("pixal") else 1.0, 1024)
    rgb = cv2.warpPerspective(np.where(mask[..., None] >= 128, image, 0), H, (1024, 1024))
    dest = folder / f"source_{frame['encoded_index']:04d}.png"
    if not cv2.imwrite(str(dest), rgb):
        raise OSError(dest)
    cam = -E[:3, :3].T @ E[:3, 3]
    c2w = np.eye(4)
    c2w[:3, :3] = basis.T @ (turn @ E[:3, :3]).T @ np.diag([1, -1, -1])
    c2w[:3, 3] = basis.T @ (cam - origin) / scale
    return {"id": frame["encoded_index"], "image": str(dest), "sha256": sha(dest), "source_image_sha256": sha(frame["image"]),
            "source_mask_sha256": sha(frame["mask"]), "source_K": K.tolist(), "source_world_to_cv": E.tolist(),
            "source_px_to_conditioning_px": H.tolist(), "conditioning_K": dstK.tolist(),
            "fov_x_deg": float(np.degrees(2*np.arctan(512/dstK[0, 0]))), "normalized_gl_camera_to_world": c2w.tolist()}


def model_files():
    out = {}
    for key, (kind, name, expected, repo, terms) in ASSETS.items():
        path = asset_path(key)
        h = sha(path) if path.is_file() else None
        out[key] = {"path": str(path), "sha256": h, "expected_sha256": expected,
                    "bytes": path.stat().st_size if h else None, "verified": bool(h and h == expected),
                    "source": "https://huggingface.co/" + repo if repo else None, "terms": terms}
    return out


def asset_path(key):
    kind, name = ASSETS[key][:2]
    candidates = [SHARED / kind / name, COMFY / "models" / kind / name]
    if key == "pixal-mv":
        candidates.insert(0, OUT / "weights" / name)
    return next((p for p in candidates if p.is_file()), candidates[0])


def rebase_main_view(p, surface):
    camera = p["camera"]
    if camera.get("first_view_canonical"):
        return
    c2w = np.asarray([i["normalized_gl_camera_to_world"] for i in p["inputs"]])
    F = np.array([[1., 0, 0, 0], [0, 0, -1, -np.linalg.norm(c2w[0, :3, 3])],
                  [0, 1, 0, 0], [0, 0, 0, 1]])
    G = F @ np.linalg.inv(c2w[0])
    basis, origin, scale = np.array(camera["basis_columns_sfm"]), np.array(camera["origin_sfm"]), camera["scale_sfm"]
    normalized = (surface-origin) @ basis / scale
    # A rigid global rebase, plus uniform normalization, preserves every pixel
    # projection. Frame 0 is now exactly the upstream canonical front at (0,-d,0).
    factor = np.max(np.abs(moved(normalized, G))) / .47
    final = G @ c2w
    final[:, :3, 3] /= factor
    for inp, mat in zip(p["inputs"], final):
        inp["normalized_gl_camera_to_world"] = mat.tolist()
    basis = basis @ G[:3, :3].T
    camera.update(basis_columns_sfm=basis.tolist(), origin_sfm=(origin - scale * basis @ G[:3, 3]).tolist(),
                  scale_sfm=scale * factor, first_view_canonical=True,
                  calibrated_mv="Upstream canonical main frame (0,-d,0); all real relative poses, individual centered optical crops and FOVs preserved. p_sfm = origin + scale * basis @ p_projectionworld. No cardinal/elevation snapping.")


def verify_mv_projection(p, surface):
    camera = p["camera"]
    points = surface[::max(1, len(surface)//1024)]
    local = (points-camera["origin_sfm"]) @ np.asarray(camera["basis_columns_sfm"]) / camera["scale_sfm"]
    errors = []
    for inp in p["inputs"]:
        h = np.asarray(inp["source_px_to_conditioning_px"]) @ inp["source_K"] @ np.asarray(inp["source_world_to_cv"])[:3]
        uvw = points @ h[:, :3].T + h[:, 3]
        cv_px = uvw[:, :2] / uvw[:, 2:]
        pose = np.asarray(inp["normalized_gl_camera_to_world"])
        q = (local-pose[:3, 3]) @ pose[:3, :3]
        focal = 512 / np.tan(np.radians(inp["fov_x_deg"])/2)
        gl_px = 512 + focal * q[:, :2] * [1, -1] / -q[:, 2:]
        errors.append(float(np.linalg.norm(gl_px - cv_px, axis=1).max()))
    if not np.isfinite(errors).all() or max(errors) > .02:
        raise ValueError(f"source-vs-projector pixel mismatch: {errors}")
    camera["calibration_check"] = {"fit_hull_points": len(points), "per_input_max_norm_error_px": errors,
        "compared": "original SfM camera followed by image homography vs normalized GL c2w and per-view FOV"}


def prepare():
    start = time.monotonic()
    path = OUT / "proposals.json"
    if path.exists():
        raise FileExistsError("proposals.json exists; refusing to overwrite the run ledger")
    frames, surface, center, cams, up, excluded = training()
    rows, seen = describe_views(frames, surface, center, cams, up)
    panels = select_panels(rows, seen, (4, 4))
    fit_ids = select_panels(rows, seen, (14,))[0]["source_ids"]
    models = model_files()
    nodefile = COMFY / "comfy_extras" / "nodes_trellis2.py"
    if sha(nodefile) != IMPLEMENTATION_HASH:
        raise ValueError("installed conditioning implementation changed; re-audit before using it")
    save(OUT / "inventory.json", {"models": models, "terms_sources": TERMS, "comfy_conditioning": str(nodefile),
         "comfy_conditioning_sha256": IMPLEMENTATION_HASH, "comfy_revision_inspected": "cab5f4e13b83c58482cd514afb22ca925e117638",
         "conditions": {"dino": "Meta DINOv3 License applies independently of MIT repack; local lawful use, trade controls, notices if redistributing, acknowledge publications. Use constitutes acceptance.",
                        "pixal": "Upstream weights MIT, third-party notices survive. Source HF card marks EU distribution gate. Repack is MIT; no gate is bypassed here.",
                        "naf": "Apache-2.0; used only by Pixal.",
                        "hunyuan": "Excludes EU/UK/South Korea, >1M MAU permission threshold, AUP, no improving other AI models. User eligibility not verified; permanently disabled here."},
         "evidence": "Read-only 127.0.0.1:8195/object_info and installed source: Pixal3DConditioning; Pixal3DMultiViewConditioning (fixed azimuths and zero elevation); Trellis2Conditioning (one image, leading axis is batch); Hunyuan3Dv2ConditioningMultiView.",
         "prior": str(PRIOR), "prior_sha256": sha(PRIOR), "prior_not_reused_as_geometry": True,
         "quant_vs_offloaded_fp16": "unmeasured; no comparable fp16 run"})
    save(OUT / "selection.json", {"strategy": "greedy new visible fit-hull cells, underexposed cells across disjoint panels, true 3D viewing direction gap, measured elevation gap, object sharpness. Hull support is a proxy, not observed depth.",
         "candidates": rows, "panels": panels, "optimizer_ids": fit_ids,
         "source_fingerprints": {str(f["encoded_index"]): [sha(f["image"]), sha(f["mask"])] for f in frames}})
    props = []
    frame_by_id = {f["encoded_index"]: f for f in frames}
    cam_by_id = dict(zip(frame_by_id, cams))
    for k, panel in enumerate(panels):
        ids = panel["source_ids"]
        family = ("pixal", "trellis")[k]
        for fam, sources in [(family, [i]) for i in ids] + [("pixal-mv", ids)]:
            name = f"{fam}-{'-'.join(str(i) for i in sources)}"
            folder = OUT / name
            folder.mkdir(exist_ok=True)
            horizontal = cam_by_id[sources[0]] - center
            y = -unit(horizontal - up * (up @ horizontal))
            basis = np.stack((np.cross(y, up), y, up), axis=1)
            local = (surface - center) @ basis
            origin = center + basis @ ((local.min(0) + local.max(0)) / 2)
            scale = np.ptp(local, axis=0).max() / .94
            inputs = [conditioning_image(frame_by_id[i], fam, folder, basis, origin, scale) for i in sources]
            asset_keys = [fam, "dino", "shape"]
            missing = [key for key in asset_keys if not models[key]["verified"]]
            props.append({"id": name, "family": fam, "class": "generated_correlated",
                "status": "blocked_missing_or_mismatched_asset" if missing else "prepared", "blocked_assets": missing,
                "panel": k, "source_ids": sources, "source_ids_role": "actual conditioning inputs only, not the whole panel",
                "conditioning": "calibrated multiview; dedicated MV checkpoint required" if len(sources) > 1 else "single image (no fusion of embeddings or batch-as-multiview)",
                "assets": {key: models[key] for key in asset_keys}, "inputs": inputs,
                "settings": {"seed": 42, "structure_steps": 12, "shape_steps": 12, "cfg": [7.5, 3.0],
                             "sampler": "euler", "scheduler": "normal", "structure_resolution": 32, "shape_resolution": 512,
                             "texturing": False, "remesh": False, "denoise": 1.0,
                             "precision": "INT8 ConvRot on disk, FP32 DINO file, BF16 shape VAE; runtime dtype logged on execution",
                             "memory": MEMORY_POLICY},
                "camera": {"original": "undistorted pinhole world-to-camera OpenCV +X right,+Y down,+Z forward",
                           "conditioning": "centered 1024 square via optical-center rotation; measured FOV; c2w OpenGL +X right,+Y up,-Z forward. Single-view node uses its canonical front, NOT a known SfM transform.",
                           "calibrated_mv": "Z-up projection world; p_sfm = origin + scale * basis @ p_model; never snapped to rig directions",
                           "basis_columns_sfm": basis.tolist(), "origin_sfm": origin.tolist(), "scale_sfm": float(scale)},
                "raw_mesh_path": None, "aligned_mesh_path": None, "training_residuals": None, "fusion_eligible": False,
                "cost": {"generation_wall_s": None, "peak_torch_allocated_mib": None, "registration_wall_s": None,
                         "quant_vs_offloaded_fp16": "unmeasured"}})
    record = {"schema": "orbit_generated_observers_v1", "frame": FRAME, "bundle": str(BUNDLE),
              "bundle_sha256": sha(BUNDLE), "split_sha256": sha(SPLIT), "input_map": str(MAP),
              "accepted_train_ids": list(frame_by_id), "registered_count": 72, "registered_but_rejected_ids": excluded,
              "independence": "All generated, correlated conditional priors (same capture, shared foundation weights and training masks). Historical fit split only. Not independent of rotating-fold holdouts; exclude there unless remade within each fold.",
              "blocked_families": {"hunyuan": "Territorial and license eligibility unverified; never run."},
              "terms_and_hashes": str(OUT / "inventory.json"), "selection": str(OUT / "selection.json"),
              "alignment_contract": "aligned_mesh_path is null unless exported in native train SfM coordinates. Mean training mask IoU >=0.62, 10th percentile >=0.40 required; rough overlap only, not validation.",
              "proposals": props, "diagnostics": [], "prepare_wall_s": time.monotonic() - start}
    save(path, record)
    return record


def training_rasters(frames, size, full_sensor=False):
    results = []
    for f in frames:
        mask = (read_image(f["mask"], 0) >= 128).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if not w or not h:
            raise ValueError(f"empty training silhouette {f['encoded_index']}")
        if full_sensor:
            sc = size / max(mask.shape)
            A = np.diag([sc, sc, 1])
            wh = tuple(int(np.ceil(i*sc)) for i in mask.shape[::-1])
        else:
            sc = (size * .72) / max(w, h)
            A = np.array([[sc, 0, size/2 - sc*(x+w/2)], [0, sc, size/2 - sc*(y+h/2)], [0, 0, 1]])
            wh = (size, size)
        gt = cv2.warpAffine(mask, A[:2], wh, flags=cv2.INTER_NEAREST)
        results.append({"id": f["encoded_index"], "gt": gt, "sc": sc,
                        "P": A @ np.array(f["intrinsic"]) @ np.array(f["extrinsic"])[:3]})
    return results


def silhouette(vertices, faces, row):
    p = row["P"]
    q = vertices @ p[:, :3].T + p[:, 3]
    out = np.zeros_like(row["gt"])
    if np.any(q[:, 2] <= 0):
        return out
    px = np.rint(q[:, :2] / q[:, 2:]).clip(-32_000, 32_000).astype(np.int32)
    for tri in px[faces]:
        cv2.fillConvexPoly(out, tri, 1)
    return out


def mask_metrics(pred, gt, sc):
    n = (pred | gt).sum()
    iou = float((pred & gt).sum() / max(1, n))
    if not pred.any() or not gt.any():
        return iou, None
    kernel = np.ones((3, 3), np.uint8)
    a, b = pred - cv2.erode(pred, kernel), gt - cv2.erode(gt, kernel)
    if not a.any() or not b.any():
        return iou, None
    dab = cv2.distanceTransform(1 - b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[a.astype(bool)]
    dba = cv2.distanceTransform(1 - a, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[b.astype(bool)]
    return iou, float((dab.mean() + dba.mean()) / (2 * sc))


def transform(par, base, rawcenter, worldcenter, radius, scale0):
    m = np.eye(4)
    m[:3, :3] = scale0 * np.exp(par[3]) * Rotation.from_rotvec(par[:3]).as_matrix() @ base
    m[:3, 3] = worldcenter + radius * par[4:] - m[:3, :3] @ rawcenter
    return m


def moved(vertices, mat):
    return vertices @ mat[:3, :3].T + mat[:3, 3]


def fit_similarity(mesh, surface, up, rows):
    # Optimization fits actual training masks. Convex support extrema give a
    # continuous initializer; direct raster overlap then sees concavities too.
    proxy = mesh.simplify_quadric_decimation(face_count=640) if len(mesh.faces) > 640 else mesh
    vertices, faces = np.asarray(proxy.vertices), np.asarray(proxy.faces)
    rawcenter = (vertices.min(0) + vertices.max(0)) / 2
    worldcenter = (surface.min(0) + surface.max(0)) / 2
    radius = np.linalg.norm(np.ptp(surface, axis=0)) / 2
    scale0 = 2 * radius / np.linalg.norm(np.ptp(vertices, axis=0))
    project = np.array([r["P"] for r in rows])
    angles = np.arange(16) * np.pi/8
    dirs = np.array([np.cos(angles), np.sin(angles)])
    target = np.array([(np.column_stack(np.where(r["gt"]))[:, ::-1] @ dirs).max(0) for r in rows])
    def support(par, base):
        v = moved(vertices, transform(par, base, rawcenter, worldcenter, radius, scale0))
        q = np.einsum("nik,jk->nji", project[:, :, :3], v) + project[:, None, :, 3]
        pix = q[:, :, :2] / np.maximum(q[:, :, 2:], .01)
        return ((pix @ dirs).max(1) - target).ravel()
    # Include overturned and sideways initializations; generated up is not measured up.
    x = unit(np.cross(up, np.eye(3)[np.argmin(np.abs(up))]))
    upright = np.stack((x, up, np.cross(x, up)), axis=1)
    bases = [Rotation.from_rotvec(up * a).as_matrix() @ upright @ tilt.as_matrix()
             for a in np.arange(12) * np.pi/6
             for tilt in Rotation.from_rotvec(np.array([[a, 0, 0] for a in range(4)]) * (np.pi/2))]
    zero = np.zeros(7)
    shortlist = sorted(range(len(bases)), key=lambda i: np.abs(support(zero, bases[i])).mean())[:5]
    best = None
    bounds = ([-1.4]*3 + [-.9] + [-.8]*3, [1.4]*3 + [.9] + [.8]*3)
    for i in shortlist:
        sol = least_squares(support, zero, args=(bases[i],), bounds=bounds, loss="soft_l1",
                            f_scale=2, max_nfev=56)
        loss = np.abs(support(sol.x, bases[i])).mean()
        if best is None or loss < best[0]:
            best = (loss, sol.x, bases[i])
    _, par, base = best
    def overlap(par):
        v = moved(vertices, transform(par, base, rawcenter, worldcenter, radius, scale0))
        scores = []
        for r in rows:
            pred = silhouette(v, faces, r)
            scores.append((pred & r["gt"]).sum() / max(1, (pred | r["gt"]).sum()))
        return np.mean(scores)
    score = overlap(par)
    initial = float(score)
    for step in (.065, .030, .014):
        for k in range(7):
            options = []
            for sign in (-1, 1):
                candidate = par.copy()
                candidate[k] += sign * step * (2 if k < 3 else .65)
                options.append((overlap(candidate), candidate))
            trial, candidate = max(options, key=lambda pair: pair[0])
            if trial > score:
                par, score = candidate, trial
    return transform(par, base, rawcenter, worldcenter, radius, scale0), {
        "support_init_mean_abs_residual_crop_px": float(best[0]), "initializer_mean_iou": initial,
        "refined_mean_iou_proxy": float(score), "fit_ids": [r["id"] for r in rows],
        "method": "48 proper orientations; top 5 robust 7-DOF silhouette-support least squares, then 7-DOF triangle-mask IoU pattern search"}


def register(record, p, diagnostic=False):
    import trimesh
    start = time.monotonic()
    frames, surface, _, _, up, _ = training()
    selection = load(OUT / "selection.json")
    if record["bundle_sha256"] != sha(BUNDLE) or record["split_sha256"] != sha(SPLIT):
        raise ValueError("training geometry or partition changed")
    for f in frames:
        if sha(f["mask"]) != selection["source_fingerprints"][str(f["encoded_index"])][1]:
            raise ValueError("training mask changed")
    raw = Path(p["raw_mesh_path"])
    if sha(raw) != p["raw_sha256"]:
        raise ValueError("raw mesh digest changed")
    scene = trimesh.load_scene(raw, process=False)
    mesh0 = scene.to_geometry()
    mesh = trimesh.Trimesh(vertices=mesh0.vertices, faces=mesh0.faces, process=True)
    if mesh.is_empty or not np.isfinite(mesh.vertices).all() or np.linalg.norm(mesh.extents) < 1e-8:
        raise ValueError("empty or invalid geometry")
    if len(mesh.faces) > 16_000:
        mesh = mesh.simplify_quadric_decimation(face_count=16_000)
    ids = set(selection["optimizer_ids"])
    if len(ids) != 14 or not ids.issubset(record["accepted_train_ids"]):
        raise ValueError("invalid fit subset")
    small = training_rasters([f for f in frames if f["encoded_index"] in ids], 96)
    mat, opt = fit_similarity(mesh, surface, up, small)
    scale = np.cbrt(np.linalg.det(mat[:3, :3]))
    rot = mat[:3, :3] / scale
    if scale <= 0 or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-7) or abs(np.linalg.det(rot)-1) > 1e-7:
        raise ValueError("invalid similarity (reflection or nonuniform scale)")
    mesh.apply_transform(mat)
    observations = []
    for r in training_rasters(frames, 192):
        pred = silhouette(np.asarray(mesh.vertices), np.asarray(mesh.faces), r)
        iou, edge = mask_metrics(pred, r["gt"], r["sc"])
        observations.append({"id": r["id"], "iou": iou, "symmetric_boundary_px_original": edge})
    mean = float(np.mean([r["iou"] for r in observations]))
    p10 = float(np.percentile([r["iou"] for r in observations], 10))
    ok = mean >= .62 and p10 >= .40
    folder = OUT / p["id"]
    folder.mkdir(exist_ok=True)
    output = folder / ("diagnostic_sfm.glb" if diagnostic else "aligned_sfm.glb")
    if ok or diagnostic:
        mesh.export(output)
        reloaded = trimesh.load_scene(output).to_geometry()
        if not np.allclose(reloaded.bounds, mesh.bounds, atol=1e-5) or len(reloaded.faces) != len(mesh.faces):
            raise ValueError("aligned GLB did not round-trip in SfM coordinates")
    p.update({"status": ("diagnostic_only" if diagnostic else "aligned_train_only") if ok else "bad_train_alignment",
              "fusion_eligible": bool(ok and not diagnostic),
              "aligned_mesh_path": str(output) if ok and not diagnostic else None,
              "training_residuals": {"mean_iou": mean, "p10_iou": p10, "per_view": observations,
                                     "raster": "192x192 centered mask ROI, 72% span, projected triangle union; symmetric boundary distance in native source pixels; finite ROI truncates remote outliers",
                                     "scope": "all 71 training views; not predictive validation"},
              "registration": {**opt, "raw_to_sfm_4x4": mat.tolist(), "positive_scale": float(scale),
                               "det_rotation": float(np.linalg.det(rot)), "coordinate_frame": FRAME,
                               "faces": len(mesh.faces), "geometry_only": True, "gate_passed": bool(ok)}})
    if diagnostic:
        p["diagnostic_mesh_path"] = str(output)
    if output.is_file() and (ok or diagnostic):
        p["export_sha256"] = sha(output)
    p["cost"]["registration_wall_s"] = time.monotonic() - start


def check_proposal(record, p):
    fam = p["family"]
    ids = p["source_ids"]
    if fam not in ("pixal", "trellis", "pixal-mv") or not ids or len(ids) != len(set(ids)) or (len(ids) > 1) != (fam == "pixal-mv"):
        raise ValueError("unsupported model/input cardinality")
    if p["id"] != f"{fam}-{'-'.join(map(str, ids))}" or ids != [v["id"] for v in p["inputs"]]:
        raise ValueError("invalid source bindings")
    frames, surface, _, _, _, _ = training()
    by_id = {f["encoded_index"]: f for f in frames}
    if (set(ids) - by_id.keys() or record["accepted_train_ids"] != list(by_id)
            or sha(BUNDLE) != record["bundle_sha256"] or sha(SPLIT) != record["split_sha256"]):
        raise ValueError("source IDs or split changed")
    for v in p["inputs"]:
        f = by_id[v["id"]]
        if (Path(v["image"]).resolve() != OUT / p["id"] / f"source_{v['id']:04d}.png"
                or sha(v["image"]) != v["sha256"] or sha(f["image"]) != v["source_image_sha256"]
                or sha(f["mask"]) != v["source_mask_sha256"]):
            raise ValueError("conditioning image/source digest mismatch")
    if sha(COMFY / "comfy_extras" / "nodes_trellis2.py") != IMPLEMENTATION_HASH:
        raise ValueError("unverified local Comfy implementation")
    for key in (fam, "shape", "dino"):
        path = asset_path(key)
        expected = ASSETS[key][2]
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"missing or incompatible verified {key} asset: {path}")
        p["assets"][key].update(path=str(path), sha256=expected, bytes=path.stat().st_size, verified=True)
    if fam == "pixal-mv":
        rebase_main_view(p, surface)
        verify_mv_projection(p, surface)


def comfy_api(cpu=False):
    sys.path.insert(0, str(COMFY))
    sys.argv[:] = [sys.argv[0], *(["--cpu"] if cpu else ["--bf16-vae", "--fp16-text-enc",
                    "--disable-dynamic-vram", "--disable-smart-memory", "--reserve-vram", "1.0"])]
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    import nodes
    from comfy_extras import nodes_trellis2 as t
    from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes
    return folder_paths, nodes, t, mesh_item_to_glb_bytes


def worker(p):
    if os.environ.get("ORBIT_PARENT_GRANTED_GPU") != p["id"]:
        raise ValueError("use 'run ID --gpu-slot-granted', not a direct worker")
    paths, nodes, t, export = comfy_api()
    import torch
    import comfy.model_management as mm
    fam = p["family"]
    settings = p["settings"]
    for key in (fam, "shape", "dino"):
        path = Path(p["assets"][key]["path"])
        kind = ASSETS[key][0]
        paths.add_model_folder_path(kind, str(path.parent), is_default=True)
        if Path(paths.get_full_path_or_raise(kind, path.name)).resolve() != path.resolve():
            raise ValueError("loader matched a different weight file")
    device = mm.get_torch_device()
    if device.type != "cuda" or torch.cuda.mem_get_info(device)[0] < 6 * 1024**3:
        raise RuntimeError("no sufficiently free CUDA device; no eviction or retry")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., int(os.environ["ORBIT_ALLOCATOR_MIB"]) * 2**20 / total), device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    # Only the 512 shape NAF features are consumed in the smoke graph. Skipping
    # the unused HR arrays affects this private process only, not loaded servers.
    original = t._naf_upsample
    def shape_only(naf, lr, comp, image_size, target, out_device, compute_device):
        return original(naf, lr, comp, image_size, target, out_device, compute_device) if image_size == 512 else None
    t._naf_upsample = shape_only
    with torch.inference_mode():
        vision = nodes.CLIPVisionLoader().load_clip(ASSETS["dino"][1])[0]
        if vision.model_type != "dinov3" or vision.load_device.type != "cuda":
            raise RuntimeError("conditioning requires the recognized CUDA DINOv3 encoder")
        images = torch.stack([torch.from_numpy(cv2.cvtColor(read_image(v["image"], 1), cv2.COLOR_BGR2RGB)).float()/255
                              for v in p["inputs"]])
        if fam == "trellis":
            c = t.Trellis2Conditioning.execute(vision, images)
        elif fam == "pixal":
            c = t.Pixal3DConditioning.execute(vision, images, p["inputs"][0]["fov_x_deg"])
        elif fam == "pixal-mv":
            camera = torch.tensor([v["normalized_gl_camera_to_world"] for v in p["inputs"]], dtype=torch.float32)
            fov = torch.tensor(np.radians([v["fov_x_deg"] for v in p["inputs"]]), dtype=torch.float32)
            c = t._build_pixal3d_conditioning(vision, images, camera, fov, torch.ones(1), num_views=len(images))
        else:
            raise ValueError("unsupported family")
        vae = nodes.VAELoader().load_vae(ASSETS["shape"][1])[0]
        model = nodes.UNETLoader().load_unet(ASSETS[fam][1], "default")[0]
        sampler = nodes.KSampler()
        empty = t.EmptyTrellis2LatentStructure.execute(1)[0]
        def sample(cond, latent, steps, cfg):
            return sampler.sample(model, settings["seed"], steps, cfg, settings["sampler"], settings["scheduler"],
                                  cond[0], cond[1], latent, 1.)[0]
        struct = sample(c, empty, settings["structure_steps"], settings["cfg"][0])
        voxel = t.VaeDecodeStructureTrellis2.execute(struct, vae, "32")[0]
        shape = t.Trellis2ShapeStage.execute(c[0], c[1], voxel)
        latent = sample(shape, shape[2], settings["shape_steps"], settings["cfg"][1])
        mesh = t.VaeDecodeShapeTrellis.execute(latent, vae)[0]
        glb = export(mesh, 0, {"provenance": "generated_correlated", "proposal": p["id"]})
        if not glb:
            raise ValueError("empty model output")
        folder = OUT / p["id"]
        tmp = folder / "raw.glb.writing"
        tmp.write_bytes(glb)
        tmp.replace(folder / "raw.glb")
        torch.cuda.synchronize(device)
        save(folder / "worker_cost.json", {"node_execution_wall_s": time.monotonic() - start,
             "peak_torch_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
             "peak_torch_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
             "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
             "vae_dtype": str(vae.vae_dtype), "dino_dtype": str(vision.dtype), "model_dtype": str(model.model.get_dtype())})


def isolated_gpu(p, cap):
    import psutil
    sys.path.insert(0, str(ROOT / "custom_nodes" / "ComfyUI_OpenCamera3DScan"))
    from orbit_batch import exclusive, gpu_mib
    # Use the coordinator's already-initialized lock, not a second local mutex
    # or a newly created file. The critical section ends BEFORE CPU registration.
    temp_root = next(os.environ[key] for key in ("TMPDIR", "TEMP", "TMP") if os.environ.get(key))
    lock = Path(temp_root) / "comfy-opencamera-consensus-cuda0.lock"
    if not lock.is_file() or lock.stat().st_size < 1:
        raise RuntimeError("coordinator's shared GPU lock is not initialized")
    folder = OUT / p["id"]
    waiting = time.monotonic()
    with exclusive(lock, 3600):
        baseline = gpu_mib()
        budget = cap - baseline - 450
        if budget < 6144:
            raise RuntimeError(f"whole-device headroom too small: {baseline} MiB in use, cap {cap}; no eviction")
        start = time.monotonic()
        p["cost"].update(shared_lock_wait_s=start-waiting, whole_device_cap_mib=cap, gpu_baseline_mib=baseline,
                         process_allocator_cap_mib=budget, sampled_device_peak_mib=baseline)
        with (folder / "worker.log").open("wb") as log, (folder / "device_memory.csv").open("w") as memory:
            memory.write("elapsed_s,whole_device_used_mib\n")
            proc = subprocess.Popen([str(COMFY / ".venv" / "Scripts" / "python.exe"), "-B", __file__, "_worker", p["id"]],
                env={**os.environ, "ORBIT_PARENT_GRANTED_GPU": p["id"], "ORBIT_ALLOCATOR_MIB": str(budget),
                     "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                     "PYTHONUNBUFFERED": "1"}, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    used = gpu_mib()
                    elapsed = time.monotonic() - start
                    p["cost"]["sampled_device_peak_mib"] = max(p["cost"]["sampled_device_peak_mib"], used)
                    memory.write(f"{elapsed:.3f},{used}\n")
                    memory.flush()
                    if used > cap or elapsed > 900:
                        raise RuntimeError(f"private worker stopped: {used} MiB (cap {cap}), {elapsed:.1f}s (cap 900)")
                    try:
                        if proc.wait(timeout=.5):
                            raise RuntimeError(f"private Comfy worker exited {proc.returncode}; see {folder / 'worker.log'}")
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    # The Windows venv launcher may own the actual python child.
                    descendants = psutil.Process(proc.pid).children(recursive=True)
                    for child in reversed(descendants):
                        with contextlib.suppress(psutil.NoSuchProcess):
                            child.kill()
                    proc.kill()
                    proc.wait()
                    psutil.wait_procs(descendants, timeout=10)
                p["cost"]["gpu_slot_wall_s"] = time.monotonic() - start


def summary(rec):
    results = []
    for p in rec["proposals"]:
        cost = p["cost"]
        row = {k: p[k] for k in ("id", "status", "source_ids", "aligned_mesh_path", "fusion_eligible")}
        row.update(gpu_slot_s=cost.get("gpu_slot_wall_s"), cpu_alignment_s=cost.get("registration_wall_s"),
                   sampled_device_peak_mib=cost.get("sampled_device_peak_mib"), error=p.get("error"))
        if p.get("training_residuals"):
            r = p["training_residuals"]
            row.update(mean_train_iou=r["mean_iou"], p10_train_iou=r["p10_iou"],
                       train_ids_below_0_4_iou=[v["id"] for v in r["per_view"] if v["iou"] < .4])
            if "full_sensor" in r:
                row["full_sensor_mean_train_iou"] = r["full_sensor"]["mean_iou"]
        results.append(row)
    save(OUT / "summary.json", {"schema": rec["schema"], "proposals_manifest": str(OUT / "proposals.json"),
         "scope": "generated/correlated, training silhouettes only; individual failures retained",
         "prepare_cpu_s": rec["prepare_wall_s"], "quant_vs_offloaded_fp16": "unmeasured",
         "blocked": rec["blocked_families"], "proposals": results,
         "excluded_diagnostics": [p["id"] for p in rec["diagnostics"]]})


def audit_full_sensor(rec):
    """Complement ROI scores with entire-sensor IoU, without fitting or changing gates."""
    import trimesh
    frames, surface, *_ = training()
    if rec["split_sha256"] != sha(SPLIT) or rec["bundle_sha256"] != sha(BUNDLE):
        raise ValueError("training split or geometry changed")
    fingerprints = load(OUT / "selection.json")["source_fingerprints"]
    if any(sha(f["mask"]) != fingerprints[str(f["encoded_index"])][1] for f in frames):
        raise ValueError("training masks changed")
    rasters = training_rasters(frames, 512, full_sensor=True)
    for p in rec["proposals"]:
        if p["status"] == "prepared":
            p["settings"]["memory"] = MEMORY_POLICY
        if not p.get("aligned_mesh_path"):
            continue
        path = Path(p["aligned_mesh_path"])
        if sha(path) != p["export_sha256"]:
            raise ValueError("aligned export changed")
        if p["family"] == "pixal-mv":
            verify_mv_projection(p, surface)
        if "full_sensor" in p["training_residuals"]:
            continue
        start = time.monotonic()
        mesh = trimesh.load_scene(path).to_geometry()
        result = []
        for r in rasters:
            mask = silhouette(np.asarray(mesh.vertices), np.asarray(mesh.faces), r)
            iou, boundary = mask_metrics(mask, r["gt"], r["sc"])
            result.append({"id": r["id"], "iou": iou, "boundary_px_original": boundary})
        p["training_residuals"]["full_sensor"] = {
            "scope": "all accepted training masks; full sensor, 512px long edge; no fitting or gate changes",
            "mean_iou": float(np.mean([x["iou"] for x in result])), "per_view": result}
        p["cost"]["full_sensor_audit_wall_s"] = time.monotonic() - start


@contextlib.contextmanager
def locked():
    # Windows releases the OS lock on process exit; other local GPU workloads
    # still require the coordinator's explicit slot grant.
    import msvcrt
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "ledger.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def cli():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action")
    sub.add_parser("prepare", help="CPU only; immutable input preparation, no downloads")
    sub.add_parser("preflight", help="CPU only; import the real Comfy nodes in CPU mode, no weight loading")
    sub.add_parser("diagnostic", help="CPU fit old spent Pixal GLB, never a tuning/fusion proposal")
    sub.add_parser("list", help="list prepared proposals and current status")
    sub.add_parser("summary", help="write the compact report from the current ledger without inference")
    sub.add_parser("audit", help="CPU only; add whole-sensor training residuals to aligned proposals")
    for cmd in ("run", "register", "_worker"):
        ap = sub.add_parser(cmd)
        ap.add_argument("id")
        if cmd == "run":
            ap.add_argument("--gpu-slot-granted", action="store_true", required=True,
                            help="coordinator granted this process the GPU and verified the recorded terms apply")
            ap.add_argument("--cap-mib", type=int, default=11776, help="sampled whole-device ceiling; max 11776")
    args = parser.parse_args()
    action = args.action or "prepare"
    ledger = OUT / "proposals.json"
    if action == "preflight":
        exe = COMFY / ".venv" / "Scripts" / "python.exe"
        if Path(sys.executable).resolve() != exe.resolve():
            subprocess.run([str(exe), "-B", __file__, "preflight"], check=True)
            return
        _, n, t, export = comfy_api(cpu=True)
        for node in ("Trellis2Conditioning", "Pixal3DConditioning", "Pixal3DMultiViewConditioning", "Trellis2ShapeStage",
                     "VaeDecodeStructureTrellis2", "VaeDecodeShapeTrellis", "EmptyTrellis2LatentStructure"):
            assert callable(getattr(t, node).execute)
        assert callable(t._build_pixal3d_conditioning) and callable(n.KSampler.sample) and callable(export)
        print("CPU-only import and node interface check passed. No weights loaded, no prompt queued.")
        return
    if action == "_worker":
        p = next(p for p in load(ledger)["proposals"] if p["id"] == args.id)
        worker(p)
        return
    if action == "list":
        for p in load(ledger)["proposals"]:
            print(p["id"], p["status"])
        return
    with locked():
        if action == "prepare":
            rec = prepare()
            summary(rec)
            print(f"{ledger}: {len(rec['proposals'])} records, {rec['prepare_wall_s']:.1f}s (CPU)")
            return
        rec = load(ledger)
        if action == "audit":
            audit_full_sensor(rec)
            save(ledger, rec)
            summary(rec)
            print(OUT / "summary.json")
            return
        if action == "summary":
            summary(rec)
            print(OUT / "summary.json")
            return
        if action == "diagnostic":
            if rec["diagnostics"]:
                raise ValueError("diagnostic already recorded")
            source_ids = load(DUCK / "isolation" / "manifest.json")["source_indices"]
            p = {"id": "diagnostic-old-pixal", "class": "excluded_spent_source_baseline",
                 "source_ids": source_ids, "source_split": "overlaps spent blocks; excluded from all tuning and fusion",
                 "raw_mesh_path": str(BASELINE), "raw_sha256": sha(BASELINE), "fusion_eligible": False, "cost": {}}
            register(rec, p, diagnostic=True)
            rec["diagnostics"].append(p)
        else:
            by_id = {p["id"]: p for p in rec["proposals"]}
            if args.id not in by_id:
                raise ValueError("unknown proposal")
            p = by_id[args.id]
            check_proposal(rec, p)
            if action == "run":
                if not 6144 <= args.cap_mib <= 11776:
                    raise ValueError("whole-device cap must be 6144..11776 MiB")
                if p["status"] not in ("prepared", "failed_generation", "blocked_missing_or_mismatched_asset"):
                    raise ValueError(f"not ready to run: {p['status']}")
                # If an independently provisioned MV file has since appeared,
                # record its verified hash before allowing the previously blocked run.
                for key in (p["family"], "dino", "shape"):
                    asset = p["assets"][key]
                    asset.update(sha256=ASSETS[key][2], verified=True, bytes=Path(asset["path"]).stat().st_size)
                if p["family"] == "pixal-mv":
                    inv_path = OUT / "inventory.json"
                    inv = load(inv_path)
                    inv["models"]["pixal-mv"] = p["assets"]["pixal-mv"]
                    inv["pixal_mv_compatibility"] = "At preparation the dedicated MV file was absent. Public pinned 2 MiB header range: all 4720 keys, dtypes and shapes match installed single-view Comfy architecture. Upstream explicitly selects separate *_mv weights; full dedicated LFS digest checked before use. Local staged file only, not a shared model install."
                    save(inv_path, inv)
                folder = OUT / p["id"]
                if p["status"] == "failed_generation":
                    attempts = p.setdefault("previous_failed_attempts", [])
                    n = len(attempts) + 1
                    attempts.append({"reason": p.pop("error", None), "cost": dict(p["cost"]),
                                     "log": str(folder / f"worker.failed-{n}.log")})
                    for fn in ("worker.log", "device_memory.csv"):
                        old = folder / fn
                        if old.exists():
                            old.rename(old.with_name(f"{old.stem}.failed-{n}{old.suffix}"))
                p.update(status="generating", blocked_assets=[])
                p["implementation_sha256"] = sha(__file__)
                save(ledger, rec)
                p["settings"]["memory"] = MEMORY_POLICY
                start = time.monotonic()
                try:
                    isolated_gpu(p, args.cap_mib)
                    raw = folder / "raw.glb"
                    p.update(status="generated_unregistered", raw_mesh_path=str(raw), raw_sha256=sha(raw))
                    p["cost"].update(load(folder / "worker_cost.json"))
                except BaseException as e:
                    p.update(status="failed_generation", error=f"{e}; inspect {folder / 'worker.log'}")
                    raise
                finally:
                    p["cost"]["generation_wall_s"] = time.monotonic() - start
                    save(ledger, rec)
                    summary(rec)
            if p["status"] not in ("generated_unregistered", "failed_registration"):
                raise ValueError("no unregistered generated mesh")
            try:
                register(rec, p)
            except BaseException as e:
                p.update(status="failed_registration", error=str(e), fusion_eligible=False)
                save(ledger, rec)
                summary(rec)
                raise
        save(ledger, rec)
        print(f"{p['id']}: {p['status']}, train mean IoU {p['training_residuals']['mean_iou']:.4f}; {ledger}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cli()

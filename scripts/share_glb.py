"""Make a shareable copy of a provenance GLB: decimate, stand it upright, carry per-vertex labels, strip metadata.

The fidelity lane writes GLBs in raw SfM world coordinates with per-vertex attributes ``COLOR_0``, ``_PROVENANCE``
(0 measured, 1 measured+prior, 2 prior-only), ``_VIEW_COUNT``, ``_NORMAL_ERR_DEG`` and ``_UNCERTAINTY``.
This script keeps those attributes, transferring them to the simplified mesh by nearest original vertex. Provenance
is categorical, so the label is never averaged. It also rotates the given gravity-up vector onto glTF +Y, so the result
stands upright in any glTF viewer, and it writes a sidecar ``<name>.viewer.json`` for ``viewer/serve.py``.
Decimation can leave detached slivers of one or two faces; they are removed, and the sidecar records whether the
result is watertight.

Units stay whatever the source used, ``sfm_world_units`` for the orbit lane, so this script does not invent a metric
scale. Only geometry and the listed attributes are written; node names, extras and file paths are not copied.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

LABELS = {0: "measured", 1: "measured+prior", 2: "prior-only"}
SCALARS = ("_PROVENANCE", "_VIEW_COUNT", "_NORMAL_ERR_DEG", "_UNCERTAINTY")


def read_glb(path):
    import trimesh
    scene = trimesh.load(path, process=False)
    meshes = list(scene.geometry.values()) if hasattr(scene, "geometry") else [scene]
    if len(meshes) != 1:
        raise ValueError(f"Expected exactly one mesh in {path}, found {len(meshes)}")
    mesh = meshes[0]
    attrs = {}
    for name, value in getattr(mesh, "vertex_attributes", {}).items():
        key = name.upper() if name.upper() in SCALARS else name
        if key in SCALARS:
            attrs[key] = np.asarray(value, dtype=np.float32).reshape(len(mesh.vertices), -1)[:, 0]
    colour = None
    if mesh.visual is not None and getattr(mesh.visual, "kind", None) == "vertex":
        colour = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64), colour, attrs


def rotation_to_y(up):
    up = np.asarray(up, np.float64)
    up = up / np.linalg.norm(up)
    y = np.array([0.0, 1.0, 0.0])
    v, c = np.cross(up, y), float(up @ y)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def drop_slivers(faces):
    """Remove connected pieces with fewer than 4 faces. They cannot enclose a volume; decimation leaves them behind."""
    import trimesh
    parts = trimesh.graph.connected_components(trimesh.graph.face_adjacency(faces), nodes=np.arange(len(faces)))
    keep = np.sort(np.concatenate([p for p in parts if len(p) >= 4] or [np.arange(len(faces))]))
    return faces[keep], len(faces) - len(keep)


def share(source, out, target_faces, up):
    import fast_simplification
    import trimesh
    from scipy.spatial import cKDTree

    verts, faces, colour, attrs = read_glb(source)
    if target_faces and len(faces) > target_faces:
        ratio = 1.0 - target_faces / len(faces)
        new_v, new_f = fast_simplification.simplify(verts.astype(np.float32), faces.astype(np.int32), target_reduction=ratio)
    else:
        new_v, new_f = verts.astype(np.float32), faces.astype(np.int32)
    new_f, slivers = drop_slivers(np.asarray(new_f))
    used = np.unique(new_f)
    remap = np.full(len(new_v), -1, np.int64)
    remap[used] = np.arange(len(used))
    new_v, new_f = np.asarray(new_v)[used], remap[new_f]
    _, nearest = cKDTree(verts).query(new_v, k=1)
    R = rotation_to_y(up)
    upright = (np.asarray(new_v, np.float64) @ R.T)
    centre = np.array([(upright[:, 0].min() + upright[:, 0].max()) / 2, upright[:, 1].min(),
                       (upright[:, 2].min() + upright[:, 2].max()) / 2])
    upright -= centre
    mesh = trimesh.Trimesh(upright, new_f, process=False)
    if colour is not None:
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=colour[nearest])
    for key, value in attrs.items():
        mesh.vertex_attributes[key] = value[nearest].astype(np.float32)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="mesh", geom_name="mesh")
    out.write_bytes(scene.export(file_type="glb"))
    detail = {"schema": "opencamera3d_viewer_meta_v1", "model": out.name, "up_world": [0.0, 1.0, 0.0],
              "units": "sfm_world_units (opaque; no metric scale)", "vertices": int(len(upright)),
              "triangles": int(len(new_f)), "source_triangles": int(len(faces)),
              "sliver_faces_removed": int(slivers),
              "watertight": bool(trimesh.Trimesh(upright, new_f, process=True).is_watertight),
              "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
              "transform": "rotated gravity-up onto +Y, centred in x/z, lowest point at y=0",
              "attribute_transfer": "nearest source vertex (categorical labels are never averaged)",
              "attributes": sorted(["COLOR_0"] * (colour is not None) + list(attrs))}
    if "_PROVENANCE" in attrs:
        codes = np.rint(attrs["_PROVENANCE"][nearest]).astype(int)
        detail["provenance_codes"] = {str(k): v for k, v in LABELS.items()}
        detail["provenance_vertex_fractions"] = {LABELS[k]: round(float(np.mean(codes == k)), 4) for k in LABELS}
    return detail


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target-faces", type=int, default=200000)
    p.add_argument("--up", default="0,1,0", help="gravity-up in the source frame, e.g. from the fold manifest")
    p.add_argument("--meta", type=Path, help="extra JSON fields (scope, labels, notes) to merge into the sidecar")
    a = p.parse_args(argv)
    up = [float(x) for x in a.up.split(",")]
    if len(up) != 3:
        raise SystemExit("--up needs three comma-separated numbers")
    detail = share(a.source, a.out, a.target_faces, up)
    if a.meta:
        detail.update(json.loads(a.meta.read_text(encoding="utf-8")))
    sidecar = a.out.with_suffix(".viewer.json")
    sidecar.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"glb": str(a.out), "sidecar": str(sidecar), "triangles": detail["triangles"]}))


if __name__ == "__main__":
    main()

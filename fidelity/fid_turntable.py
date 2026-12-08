"""Free-camera turntables for fidelity candidates (CPU ray casting, smooth-shaded, optional per-vertex colour).

  fid_turntable.py --meshes reference=PATH,cand=PATH [--colors cand=colors.npy] --out DIR --elevations 30,55,80 --frames 36
Writes DIR/<name>_el<E>.mp4 (side-by-side if several meshes), DIR/<name>_sheet.png (azimuth contact sheet per elevation).
The camera orbits the object's up axis (up_world from folds.json); elevations are degrees above the plane orthogonal to
it, so elevations outside the capture's observed range (folds.json elevation span) show regions that were never observed.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, load_mesh  # noqa: E402


def load_any(p):
    import trimesh
    m = load_mesh(p) if str(p).lower().endswith((".glb", ".gltf")) else trimesh.load(str(p), process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


class Scene:
    def __init__(self, V, F, colors=None):
        self.V, self.F = V, F
        self.vn = vertex_normals(V, F)
        self.colors = colors
        self.scn = o3d.t.geometry.RaycastingScene()
        m = o3d.t.geometry.TriangleMesh()
        m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
        m.triangle.indices = o3d.core.Tensor(F.astype(np.int32))
        self.scn.add_triangles(m)

    def render(self, origin, R_c2w, f, size, light_dir):
        ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
        d = np.stack([(xs + 0.5 - size / 2) / f, -(ys + 0.5 - size / 2) / f, -np.ones_like(xs)], -1)
        d = d @ R_c2w.T
        d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)
        rays = np.concatenate([np.broadcast_to(origin.astype(np.float32), d.shape), d], -1).reshape(-1, 6)
        a = self.scn.cast_rays(o3d.core.Tensor(rays))
        hit = np.isfinite(a["t_hit"].numpy())
        pid = a["primitive_ids"].numpy().astype(np.int64)
        uv = a["primitive_uvs"].numpy()
        img = np.full((size * size, 3), 245, np.uint8)
        if hit.any():
            tri = self.F[pid[hit]]
            u, v = uv[hit, 0:1], uv[hit, 1:2]
            n = (1 - u - v) * self.vn[tri[:, 0]] + u * self.vn[tri[:, 1]] + v * self.vn[tri[:, 2]]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            dv = d.reshape(-1, 3)[hit]
            n = np.where((n * dv).sum(1, keepdims=True) > 0, -n, n)
            lam = np.clip((n * light_dir).sum(1), 0, 1)
            head = np.clip(-(n * dv).sum(1), 0, 1)
            shade = 0.25 + 0.55 * lam + 0.3 * head
            if self.colors is None:
                base = np.array([200, 200, 200], np.float32)[None]  # neutral clay
            else:
                c = self.colors
                base = (1 - u - v) * c[tri[:, 0]] + u * c[tri[:, 1]] + v * c[tri[:, 2]]
            img[hit] = np.clip(base * shade[:, None], 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img.reshape(size, size, 3)[..., ::-1])  # BGR


def camera(center, up, az_deg, el_deg, dist):
    up = up / np.linalg.norm(up)
    ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(up, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    az, el = np.radians(az_deg), np.radians(el_deg)
    dirv = np.cos(el) * (np.cos(az) * e1 + np.sin(az) * e2) + np.sin(el) * up
    pos = center + dist * dirv
    z = dirv  # camera looks along -z
    upc = up if abs(el_deg) < 89.5 else e2
    x = np.cross(upc, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return pos, np.stack([x, y, z], 1)


def label(img, text):
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", required=True)
    ap.add_argument("--colors", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--elevations", default="30,55,80")
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--sheet-cols", type=int, default=6)
    ap.add_argument("--tag", default="turntable")
    a = ap.parse_args()
    folds = json.load(open(BENCH / "folds.json"))
    up = np.array(folds["up_world"], np.float64)
    up = up / np.linalg.norm(up)
    up = -up if folds.get("up_world_is_down", False) else up
    cols = dict(kv.split("=", 1) for kv in a.colors.split(",") if kv)
    scenes = {}
    for kv in a.meshes.split(","):
        n, p = kv.split("=", 1)
        V, F = load_any(p)
        c = np.load(cols[n]).astype(np.float32) if n in cols else None
        scenes[n] = Scene(V, F, c)
    V0 = next(iter(scenes.values())).V
    center = 0.5 * (V0.min(0) + V0.max(0))
    radius = 0.5 * np.linalg.norm(V0.max(0) - V0.min(0))
    dist = 3.2 * radius
    f = a.size * dist / (2.4 * radius)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    light = np.array([0.4, 0.5, 0.75])
    light /= np.linalg.norm(light)
    for el in [float(e) for e in a.elevations.split(",")]:
        frames = []
        for k in range(a.frames):
            az = 360.0 * k / a.frames
            pos, R = camera(center, up, az, el, dist)
            ims = []
            for n, s in scenes.items():
                im = s.render(pos, R, f, a.size, R @ light)
                ims.append(label(im, f"{n}  el {el:.0f}  az {az:.0f}"))
            frames.append(np.concatenate(ims, 1))
        vid = out / f"{a.tag}_el{int(el)}.mp4"
        w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 18, (frames[0].shape[1], frames[0].shape[0]))
        for fr in frames:
            w.write(fr)
        w.release()
        pick = frames[::max(1, a.frames // a.sheet_cols)][:a.sheet_cols]
        cv2.imwrite(str(out / f"{a.tag}_el{int(el)}_sheet.png"), np.concatenate(pick, 0 if len(scenes) > 2 else 0))
        print("wrote", vid.name, flush=True)


if __name__ == "__main__":
    main()

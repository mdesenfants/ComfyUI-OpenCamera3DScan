import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dense_tsdf as dt  # noqa: E402
from opencamera_config import Config  # noqa: E402

SCRATCH = os.environ.get("OPENCAMERA3D_TEST_TMP") or None
if SCRATCH:
    Path(SCRATCH).mkdir(parents=True, exist_ok=True)


def look_at_w2c(centre, target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)) -> np.ndarray:
    centre, target, up = (np.asarray(x, dtype=float) for x in (centre, target, up))
    forward = target - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([right, down, forward])
    w2c[:3, 3] = -w2c[:3, :3] @ centre
    return w2c


def rotation(axis, degrees) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def render_sphere(K, w2c, width, height, radius=1.0) -> np.ndarray:
    """Analytic z-depth of a sphere at the origin (0 = background)."""
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    rays = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    rotation_wc, centre = w2c[:3, :3].T, -w2c[:3, :3].T @ w2c[:3, 3]
    direction = rotation_wc @ rays
    a = (direction ** 2).sum(0)
    b = 2 * centre @ direction
    c = centre @ centre - radius ** 2
    disc = b * b - 4 * a * c
    lam = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), 0.0)
    return lam.reshape(height, width).astype(np.float32)


def sphere_prediction(width=160, height=120, fx=150.0, distance=3.0) -> dict:
    K = np.array([[fx, 0, (width - 1) / 2], [0, fx, (height - 1) / 2], [0, 0, 1.0]])
    poses = []
    for elevation, count in ((0.0, 12), (35.0, 6), (-35.0, 6)):
        for k in range(count):
            az = np.radians(360.0 * k / count + (15.0 if elevation else 0.0))
            el = np.radians(elevation)
            centre = distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            poses.append(look_at_w2c(centre))
    w2c = np.stack(poses)
    depth = np.stack([render_sphere(K, m, width, height) for m in w2c])
    shade = (np.clip(depth / depth.max(), 0, 1) * 200 + 30).astype(np.uint8)
    return {
        "depth": depth,
        "conf": None,
        "K": np.repeat(K[None], len(w2c), 0),
        "w2c": w2c,
        "images": np.repeat(shade[..., None], 3, axis=3),
        "n_views": len(w2c),
        "height": height,
        "width": width,
        "frames": None,
    }


def textured_wall(n_views=6, width=480, height=360, fx=380.0, depth_factor=4, seed=0):
    """Known cameras looking at a textured plane y=0 (|x|,|z| < 4); returns (pred at depth resolution, images)."""
    import cv2

    rng = np.random.default_rng(seed)
    texture = cv2.GaussianBlur(rng.uniform(0, 255, (800, 800)).astype(np.float32), (0, 0), 1.5)
    texture = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    K = np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    rays = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    images, depths, poses = [], [], []
    for k in range(n_views):
        centre = np.array([-1.5 + 3.0 * k / max(n_views - 1, 1), -4.0, 0.3 * (-1) ** k])
        w2c = look_at_w2c(centre)
        world = w2c[:3, :3].T @ rays
        t = -centre[1] / world[1]
        x, z = centre[0] + t * world[0], centre[2] + t * world[2]
        map_x = ((x + 4.0) / 8.0 * 799).reshape(height, width).astype(np.float32)
        map_y = ((4.0 - z) / 8.0 * 799).reshape(height, width).astype(np.float32)
        images.append(cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR))
        depth = t.reshape(height, width).astype(np.float32)
        depths.append(cv2.resize(depth, (width // depth_factor, height // depth_factor), interpolation=cv2.INTER_AREA))
        poses.append(w2c)
    K_depth = K.copy()
    K_depth[:2] /= depth_factor
    pred = {
        "depth": np.stack(depths), "conf": None, "K": np.repeat(K_depth[None], n_views, 0), "w2c": np.stack(poses),
        "images": None, "n_views": n_views, "height": height // depth_factor, "width": width // depth_factor,
        "frames": None,
    }
    return pred, images


def write_export(root: Path, pred: dict) -> Path:
    target = root / "exports" / "npz"
    target.mkdir(parents=True)
    np.savez_compressed(
        target / "results.npz", depth=pred["depth"], conf=np.ones_like(pred["depth"]),
        intrinsics=pred["K"].astype(np.float32), extrinsics=pred["w2c"][:, :3, :].astype(np.float32),
        image=pred["images"])
    return target / "results.npz"


def fake_runtime(root: Path) -> Path:
    model = root / "DA3-SMALL"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    return model


def fake_export(root: Path, pred: dict) -> Path:
    out = root / "run"
    write_export(out / "da3", pred)
    frames = [{"index": i, "source": f"img_{i:02d}.png", "staged": f"frame_{i:04d}.png", "mask": None}
              for i in range(pred["n_views"])]
    (out / "da3" / dt.FRAMES_FILE).write_text(json.dumps(frames), encoding="utf-8")
    return out


class CommandAndRuntimeTests(unittest.TestCase):
    def test_depth_command_requests_npz_with_cameras(self):
        command = dt.build_da3_depth_command("da3", "frames", "out", "models/DA3-SMALL", 504)
        self.assertEqual(command[:3], ["da3", "auto", "frames"])
        for flag, value in (("--export-format", "npz"), ("--model-dir", "models/DA3-SMALL"),
                            ("--export-dir", "out"), ("--process-res", "504"),
                            ("--process-res-method", "upper_bound_resize"), ("--ref-view-strategy", "saddle_balanced")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn("--auto-cleanup", command)

    def test_posed_command_conditions_on_colmap_layout(self):
        command = dt.build_da3_posed_command("da3", "run/colmap", "out", "models/DA3-SMALL", 504)
        self.assertEqual(command[:3], ["da3", "auto", "run/colmap"])
        self.assertIn("--align-to-input-ext-scale", command)
        self.assertEqual(command[command.index("--export-format") + 1], "npz")

    def test_known_cameras_round_trip_and_conventions(self):
        rng = np.random.default_rng(3)
        entries = []
        for k in range(3):
            w2c = look_at_w2c(rng.normal(size=3) * 3 + np.array([0, 0, 4.0]))
            K = np.array([[800.0 + k, 0, 320.5], [0, 790.0, 240.25], [0, 0, 1]])
            entries.append({"name": f"frame_{k:04d}.png", "K": K, "w2c": w2c, "width": 640, "height": 480})
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            dt.write_colmap_text_model(root / "sparse", entries)
            loaded = dt.load_known_cameras(root)
            for entry in entries:
                camera = loaded[entry["name"]]
                np.testing.assert_allclose(camera["w2c"], entry["w2c"], atol=1e-9)
                np.testing.assert_allclose(camera["K"], entry["K"], atol=1e-9)
                self.assertEqual(camera["size"], (640, 480))
            c2w_gl = np.linalg.inv(entries[0]["w2c"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
            (root / "transforms.json").write_text(json.dumps({
                "fl_x": 500.0, "fl_y": 500.0, "cx": 320, "cy": 240, "w": 640, "h": 480,
                "frames": [{"file_path": "images/a.png", "transform_matrix": c2w_gl.tolist()}]}), encoding="utf-8")
            nerf = dt.load_known_cameras(root / "transforms.json")["a.png"]
            np.testing.assert_allclose(nerf["w2c"], entries[0]["w2c"], atol=1e-9)
            (root / "distorted").mkdir()
            (root / "distorted" / "cameras.txt").write_text("1 OPENCV 640 480 500 500 320 240 0.1 0 0 0\n",
                                                            encoding="utf-8")
            (root / "distorted" / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.png\n\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "undistort"):
                dt.load_known_cameras(root / "distorted")

    def test_known_cameras_are_rescaled_to_frame_size_and_aspect_mismatch_is_rejected(self):
        import cv2

        K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1]])
        cameras = {"a.png": {"K": K, "w2c": look_at_w2c((0, -4.0, 1.0)), "size": (640, 480)},
                   "b.png": {"K": K, "w2c": look_at_w2c((4.0, 0, 1.0)), "size": (640, 480)}}
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            frames = Path(tmp)
            cv2.imwrite(str(frames / "frame_0000.png"), np.zeros((240, 320, 3), np.uint8))
            cv2.imwrite(str(frames / "frame_0001.png"), np.zeros((200, 320, 3), np.uint8))
            records = [{"source": "a.png", "staged": "frame_0000.png"}]
            entries = dt.attach_known_cameras(records, frames, cameras)
            np.testing.assert_allclose(entries[0]["K"][:2], K[:2] / 2)
            with self.assertRaisesRegex(ValueError, "aspect"):
                dt.attach_known_cameras([{"source": "b.png", "staged": "frame_0001.png"}], frames, cameras)
            with self.assertRaisesRegex(KeyError, "No known camera"):
                dt.attach_known_cameras([{"source": "c.png", "staged": "frame_0000.png"}], frames, cameras)

    def test_depth_command_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            dt.build_da3_depth_command("da3", "in", "out", "model", 2048)
        with self.assertRaises(ValueError):
            dt.build_da3_depth_command(" ", "in", "out", "model", 504)
        with self.assertRaises(ValueError):
            dt.build_da3_depth_command("da3", "in", "out", "", 504)
        with self.assertRaises(ValueError):
            dt.build_da3_depth_command("da3", "in", "out", "model", 504, "random")

    def test_missing_executable_or_model_is_explicit(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            model = Path(tmp) / "DA3-SMALL"
            model.mkdir()
            (model / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "CLI not found"):
                dt.resolve_da3_runtime(str(Path(tmp) / "no-such-da3.exe"), model, Config({"workspace": tmp}))
            with self.assertRaisesRegex(FileNotFoundError, "model.safetensors"):
                dt.resolve_da3_runtime(sys.executable, model, Config({"workspace": tmp}))
            with self.assertRaisesRegex(FileNotFoundError, "model.safetensors"):
                dt.resolve_da3_runtime(sys.executable, None, Config({"workspace": tmp}))
            (model / "model.safetensors").write_bytes(b"0")
            exe, found = dt.resolve_da3_runtime(sys.executable, model, Config({"workspace": tmp}))
            self.assertEqual(found, model)

    def test_load_prediction_converts_extrinsics_and_records_conventions(self):
        pred = sphere_prediction(64, 48, 60.0)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            write_export(Path(tmp), pred)
            (Path(tmp) / dt.FRAMES_FILE).write_text(json.dumps([{"index": 0, "source": "a.png"}]), encoding="utf-8")
            loaded = dt.load_da3_prediction(tmp)
        self.assertEqual(loaded["w2c"].shape, (pred["n_views"], 4, 4))
        np.testing.assert_allclose(loaded["w2c"], pred["w2c"], atol=1e-6)
        self.assertEqual(loaded["image_size"], (64, 48))
        self.assertEqual(loaded["units"], "da3_relative")
        self.assertFalse(loaded["conventions"]["metric_scale"])
        self.assertEqual(loaded["frames"][0]["source"], "a.png")
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp, self.assertRaises(FileNotFoundError):
            dt.load_da3_prediction(tmp)


class ConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred = sphere_prediction()

    def copy(self):
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.pred.items()}

    def test_consistent_views_pass(self):
        report = dt.check_consistency(self.pred)
        self.assertTrue(report["passed"], report["reasons"])
        self.assertLess(report["pairs"]["median_abs_rel"], 0.01)
        self.assertGreater(report["pairs"]["inlier_ratio"], 0.8)
        self.assertEqual(report["units"], "da3_relative")

    def test_corrupted_pose_fails_naming_the_view(self):
        pred = self.copy()
        # Rotate the camera about its own centre (a rotation about the sphere centre would be unobservable).
        pred["w2c"][4, :3, :] = rotation((0.3, 1.0, 0.2), 10.0) @ pred["w2c"][4, :3, :]
        report = dt.check_consistency(pred)
        self.assertFalse(report["passed"])
        self.assertTrue(any(r.startswith("view 4 ") for r in report["reasons"]), report["reasons"])

    def test_per_view_scale_mismatch_fails(self):
        pred = self.copy()
        pred["depth"][7] *= 1.3
        report = dt.check_consistency(pred)
        self.assertFalse(report["passed"])
        self.assertTrue(any("view 7 " in r and "scale" in r for r in report["reasons"]), report["reasons"])
        self.assertAlmostEqual(report["per_view"][7]["scale_vs_neighbours"], 1.3, delta=0.05)

    def test_intrinsics_for_another_resolution_fail(self):
        pred = self.copy()
        pred["K"] = pred["K"].copy()
        pred["K"][:, :2] *= 2.0
        report = dt.check_consistency(pred)
        self.assertFalse(report["passed"])
        self.assertTrue(any("principal point" in r for r in report["reasons"]), report["reasons"])

    def test_camera_to_world_instead_of_world_to_camera_fails(self):
        pred = self.copy()
        pred["w2c"] = np.linalg.inv(pred["w2c"])
        report = dt.check_consistency(pred)
        self.assertFalse(report["passed"])

    def test_non_orthonormal_rotation_fails(self):
        pred = self.copy()
        pred["w2c"][2, :3, :3] *= 1.1
        report = dt.check_consistency(pred)
        self.assertFalse(report["passed"])
        self.assertIn("view 2 pose", " ".join(report["reasons"]))

    def test_floor_confidence_pixels_are_excluded_even_when_tied_at_the_percentile(self):
        pred = self.copy()
        rng = np.random.default_rng(1)
        floor = rng.random(pred["depth"].shape) < 0.5
        pred["conf"] = np.where(floor, 1.0, 2.0 + rng.random(pred["depth"].shape)).astype(np.float32)
        noise = rng.uniform(0.5, 1.5, pred["depth"].shape)
        pred["depth"] = np.where(floor, pred["depth"] * noise, pred["depth"]).astype(np.float32)
        self.assertFalse(dt.check_consistency(pred, conf_percentile=None)["passed"])
        report = dt.check_consistency(pred, conf_percentile=40.0)
        self.assertTrue(report["passed"], report["reasons"])
        self.assertLess(max(report["confident_fraction"]), 0.5)

    def test_confidence_percentile_is_per_view_so_low_confidence_views_are_kept(self):
        pred = self.copy()
        rng = np.random.default_rng(2)
        decay = np.linspace(4.0, 1.5, pred["n_views"])[:, None, None]
        pred["conf"] = (decay + 0.2 * rng.random(pred["depth"].shape)).astype(np.float32)
        report = dt.check_consistency(pred, conf_percentile=40.0)
        self.assertTrue(report["passed"], report["reasons"])
        sphere_pixels = (pred["depth"] > 0).reshape(pred["n_views"], -1).mean(1)
        kept = np.array(report["confident_fraction"]) / sphere_pixels
        self.assertGreater(kept.min(), 0.5)


class FusionTests(unittest.TestCase):
    def test_tsdf_recovers_sphere(self):
        pred = sphere_prediction()
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            path, detail = dt.fuse_tsdf(pred, None, Path(tmp) / "sphere.ply", conf_percentile=None)
            import open3d as o3d

            mesh = o3d.io.read_triangle_mesh(str(path))
        vertices = np.asarray(mesh.vertices)
        radial = np.abs(np.linalg.norm(vertices, axis=1) - 1.0)
        self.assertLess(np.median(radial), 0.5 * detail["voxel"] + 0.005)
        self.assertLess(np.percentile(radial, 95), 2.0 * detail["voxel"])
        equator = vertices[np.abs(vertices[:, 2]) < 0.3]
        azimuth = np.floor((np.degrees(np.arctan2(equator[:, 1], equator[:, 0])) + 180) / 10).astype(int) % 36
        self.assertEqual(len(np.unique(azimuth)), 36)
        self.assertEqual(detail["components_kept"], 1)
        self.assertEqual(detail["units"], "da3_relative")
        self.assertGreater(detail["mesh"]["triangles"], 1000)

    def test_masks_restrict_fusion(self):
        pred = sphere_prediction(96, 72, 90.0)
        masks = [np.zeros((72, 96), bool) for _ in range(pred["n_views"])]
        for m in masks:
            m[:, :48] = True
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            _, full = dt.fuse_tsdf(pred, None, Path(tmp) / "full.ply", conf_percentile=None)
            _, half = dt.fuse_tsdf(pred, None, Path(tmp) / "half.ply", conf_percentile=None, mask=masks,
                                   voxel=full["voxel"])
        self.assertLess(half["integrated_pixels"], 0.6 * full["integrated_pixels"])

    def test_poisson_closure_is_separate_and_labelled(self):
        pred = sphere_prediction(96, 72, 90.0)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            path, detail = dt.fuse_tsdf(pred, None, Path(tmp) / "s.ply", conf_percentile=None, close="poisson")
            self.assertTrue(Path(detail["closure"]["path"]).is_file())
        self.assertTrue(detail["closure"]["hallucinated_surface"])
        self.assertNotEqual(Path(detail["closure"]["path"]).name, path.name)


class ScaleAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred, cls.images = textured_wall()

    def test_triangulation_recovers_global_and_per_view_depth_scale(self):
        truth = self.pred["depth"].copy()
        pred = dict(self.pred)
        pred["depth"] = truth * 0.5
        pred["depth"][2] *= 0.8
        anchored, report = dt.anchor_depth_scale(pred, self.images)
        self.assertEqual(report["anchored_views"], pred["n_views"])
        self.assertAlmostEqual(report["per_view"][2]["scale"], 2.5, delta=0.05)
        self.assertAlmostEqual(report["per_view"][0]["scale"], 2.0, delta=0.04)
        self.assertLess(np.median(np.abs(anchored["depth"] / truth - 1)), 0.02)
        self.assertEqual(report["view_reasons"], {})
        self.assertEqual(report["global_reasons"], [])

    def test_views_without_triangulated_support_are_flagged(self):
        images = list(self.images)
        images[3] = np.full_like(images[3], 128)
        _, report = dt.anchor_depth_scale(self.pred, images)
        self.assertIsNone(report["per_view"][3]["scale"])
        self.assertEqual(list(report["view_reasons"]), ["3"])
        self.assertEqual(report["global_reasons"], [])
        blank = [np.full_like(image, 128) for image in self.images]
        blank[0] = self.images[0]
        _, report = dt.anchor_depth_scale(self.pred, blank)
        self.assertTrue(report["global_reasons"])

    def test_posed_run_anchors_depth_and_drops_unanchored_views(self):
        import cv2

        pred = dict(self.pred)
        pred["depth"] = self.pred["depth"] * 0.5
        pred["images"] = np.stack([cv2.cvtColor(cv2.resize(im, (pred["width"], pred["height"])), cv2.COLOR_GRAY2RGB)
                                   for im in self.images])
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            model = fake_runtime(root)
            out = fake_export(root, pred)
            frames_file = out / "da3" / dt.FRAMES_FILE
            records = json.loads(frames_file.read_text(encoding="utf-8"))
            (out / "colmap" / "images").mkdir(parents=True)
            full_h, full_w = self.images[0].shape
            for k, record in enumerate(records):
                K = pred["K"][k].copy()
                K[:2] *= full_w / pred["width"]
                record["camera"] = {"K": K.tolist(), "w2c": pred["w2c"][k].tolist(), "size": [full_w, full_h]}
                image = self.images[k] if k != 4 else np.full_like(self.images[k], 128)
                cv2.imwrite(str(out / "colmap" / "images" / record["staged"]), image)
            frames_file.write_text(json.dumps(records), encoding="utf-8")
            kwargs = dict(executable=sys.executable, model_dir=model, config=Config({"workspace": tmp}),
                          reuse_export=True, conf_percentile=0, known_cameras={})
            with self.assertRaises(dt.ConsistencyError) as caught:
                dt.run_da3_tsdf(root / "unused", out, **kwargs)
            self.assertTrue(any("cannot be anchored" in r for r in caught.exception.report["reasons"]))
            mesh, detail = dt.run_da3_tsdf(root / "unused", out, drop_failed_views=True, min_kept_fraction=0.5,
                                           **kwargs)
            self.assertTrue(mesh.is_file())
        self.assertEqual(detail["depth_scale_anchor"]["mode"], "triangulated")
        self.assertEqual([v["index"] for v in detail["dropped_views"]], [4])
        self.assertAlmostEqual(detail["depth_scale_anchor"]["per_view"][0]["scale"], 2.0, delta=0.04)
        self.assertIn("triangulated", detail["pipeline"])

    def test_triangulated_anchor_requires_known_cameras(self):
        with self.assertRaisesRegex(ValueError, "needs known cameras"):
            dt.run_da3_tsdf("unused", "unused", scale_anchor="triangulated")


class OrchestrationTests(unittest.TestCase):
    def _runtime(self, root: Path):
        return fake_runtime(root)

    def _export(self, root: Path, pred: dict):
        return fake_export(root, pred)

    @staticmethod
    def _posed_kwargs(out: Path, pred: dict, model: Path, tmp: str) -> dict:
        frames_file = out / "da3" / dt.FRAMES_FILE
        records = json.loads(frames_file.read_text(encoding="utf-8"))
        for k, record in enumerate(records):
            record["camera"] = {"K": pred["K"][k].tolist(), "w2c": pred["w2c"][k].tolist(),
                                "size": [pred["width"], pred["height"]]}
        frames_file.write_text(json.dumps(records), encoding="utf-8")
        return dict(executable=sys.executable, model_dir=model, config=Config({"workspace": tmp}), reuse_export=True,
                    conf_percentile=0, known_cameras={}, scale_anchor="none")

    def test_inconsistent_export_fails_closed_unless_overridden(self):
        pred = sphere_prediction(96, 72, 90.0)
        pred["depth"][3] *= 1.4
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            model, out = self._runtime(root), self._export(root, pred)
            kwargs = dict(executable=sys.executable, model_dir=model, config=Config({"workspace": tmp}),
                          reuse_export=True, conf_percentile=0)
            with self.assertRaises(dt.ConsistencyError) as caught:
                dt.run_da3_tsdf(root / "unused", out, **kwargs)
            manifest = json.loads(Path(caught.exception.manifest).read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "rejected_inconsistent")
            self.assertFalse((out / "dense_tsdf.ply").exists())
            self.assertTrue(any("img_03.png" in r for r in caught.exception.report["reasons"]))
            mesh, detail = dt.run_da3_tsdf(root / "unused", out, allow_inconsistent=True, **kwargs)
            self.assertTrue(mesh.is_file())
            self.assertTrue(detail["consistency_override"])
            self.assertTrue(any("overridden" in w for w in detail["warnings"]))
            self.assertIn(dt.UNVERIFIED_CAMERAS_WARNING, detail["warnings"])

    def test_drop_failed_views_rechecks_and_fuses_only_verified_views(self):
        pred = sphere_prediction(96, 72, 90.0)
        pred["depth"][3] *= 1.4
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            model, out = self._runtime(root), self._export(root, pred)
            kwargs = self._posed_kwargs(out, pred, model, tmp)
            mesh, detail = dt.run_da3_tsdf(root / "unused", out, drop_failed_views=True, **kwargs)
            self.assertTrue(mesh.is_file())
        self.assertEqual([v["source"] for v in detail["dropped_views"]], ["img_03.png"])
        self.assertEqual(detail["views_fused"], pred["n_views"] - 1)
        self.assertTrue(detail["consistency"]["passed"])
        self.assertFalse(detail["consistency"]["initial_check_all_views"]["passed"])
        self.assertFalse(detail["consistency_override"])

    def test_drop_failed_views_is_refused_without_known_cameras(self):
        with self.assertRaisesRegex(ValueError, "drop_failed_views needs known cameras"):
            dt.run_da3_tsdf("unused", "unused", drop_failed_views=True)

    def test_drop_failed_views_still_fails_closed_when_too_many_views_fail(self):
        pred = sphere_prediction(96, 72, 90.0)
        for k in range(0, pred["n_views"], 3):
            pred["depth"][k] *= 1.4
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            model, out = self._runtime(root), self._export(root, pred)
            kwargs = self._posed_kwargs(out, pred, model, tmp)
            with self.assertRaises(dt.ConsistencyError):
                dt.run_da3_tsdf(root / "unused", out, drop_failed_views=True, min_kept_fraction=0.75, **kwargs)

    def test_consistent_export_produces_mesh_and_manifest(self):
        pred = sphere_prediction(96, 72, 90.0)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            model, out = self._runtime(root), self._export(root, pred)
            mesh, detail = dt.run_da3_tsdf(root / "unused", out, executable=sys.executable, model_dir=model,
                                           config=Config({"workspace": tmp}), reuse_export=True, conf_percentile=0)
            manifest = json.loads((out / dt.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(detail["solver_mode"], "da3_tsdf")
        self.assertEqual(manifest["status"], "complete")
        self.assertFalse(manifest["metric_scale"])
        self.assertIn("Apache-2.0", manifest["licences"]["da3_small_weights"])
        self.assertTrue(detail["verified_triangle_geometry"])
        self.assertIn(dt.UNVERIFIED_CAMERAS_WARNING, detail["warnings"])

    def test_posed_export_must_carry_the_known_cameras(self):
        pred = sphere_prediction(96, 72, 90.0)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            model, out = self._runtime(root), self._export(root, pred)
            frames_file = out / "da3" / dt.FRAMES_FILE
            records = json.loads(frames_file.read_text(encoding="utf-8"))
            for k, record in enumerate(records):
                K = pred["K"][k].copy()
                K[:2] *= 2.0
                record["camera"] = {"K": K.tolist(), "w2c": pred["w2c"][k].tolist(), "size": [192, 144]}
            frames_file.write_text(json.dumps(records), encoding="utf-8")
            kwargs = dict(executable=sys.executable, model_dir=model, config=Config({"workspace": tmp}),
                          reuse_export=True, conf_percentile=0, known_cameras={}, scale_anchor="none")
            mesh, detail = dt.run_da3_tsdf(root / "unused", out, **kwargs)
            self.assertTrue(mesh.is_file())
            self.assertEqual(detail["solver_mode"], dt.SOLVER_MODE_POSED)
            self.assertEqual(detail["units"], dt.KNOWN_CAMERA_UNITS)
            self.assertEqual(detail["warnings"], [])
            records[5]["camera"]["w2c"][0][3] += 0.5
            frames_file.write_text(json.dumps(records), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "does not carry the supplied cameras"):
                dt.run_da3_tsdf(root / "unused", out, **kwargs)

    def test_stage_inputs_orders_and_matches_masks(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            import cv2

            root = Path(tmp)
            (root / "img").mkdir()
            (root / "mask").mkdir()
            for name in ("b", "a", "c"):
                cv2.imwrite(str(root / "img" / f"{name}.png"), np.zeros((8, 8, 3), np.uint8))
                cv2.imwrite(str(root / "mask" / f"{name}.png"), np.full((8, 8), 255, np.uint8))
            records = dt.stage_inputs(root / "img", root / "frames", root / "mask")
            self.assertEqual([r["source"] for r in records], ["a.png", "b.png", "c.png"])
            self.assertEqual(sorted(p.name for p in (root / "frames").iterdir()),
                             ["frame_0000.png", "frame_0001.png", "frame_0002.png"])
            self.assertTrue(dt.read_mask(Path(records[0]["mask"])).all())
            (root / "mask" / "c.png").unlink()
            with self.assertRaises(FileNotFoundError):
                dt.stage_inputs(root / "img", root / "frames", root / "mask")


if __name__ == "__main__":
    unittest.main()

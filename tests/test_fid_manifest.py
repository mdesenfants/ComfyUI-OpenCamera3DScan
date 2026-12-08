"""fid_capture_v1 manifests: adapters (NeRF, bootstrap descriptive.json, rebase), validation errors and the
manifest-driven fid_common on non-duck image sizes and paths with spaces."""
import copy
import json
import os
import shutil
import struct
import unittest
from pathlib import Path

import numpy as np

from test_fid_fixtures import make_manifest, orbit, run_script, scratch

import fid_manifest as fm

COMMON_PROBE = r"""
import json
import numpy as np
import fid_common as fc
rig = fc.Rig()
i = rig.usable()[0]
uv, z = rig.project(np.zeros((1, 3)), i)
ys, xs = np.nonzero(rig.mask(i))
print(json.dumps({"W": fc.W, "H": fc.H, "CROP": fc.CROP, "K": rig.K.tolist(), "usable": len(rig.usable()),
                  "uv": uv[0].tolist(), "z": float(z[0]), "centroid": [float(xs.mean()), float(ys.mean())],
                  "image_shape": list(rig.image(i).shape), "work": str(fc.FID)}))
"""


class NerfAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch("fid manifest ")
        cls.root = Path(cls.tmp.name)
        cls.m640 = make_manifest(cls.root, "wide capture", size=(640, 480), n_az=6, elevations=(10, 40))
        cls.m800 = make_manifest(cls.root, "square capture", size=(800, 800), n_az=6, elevations=(20,), ext=".jpg")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_nerf_manifest_is_relative_valid_and_opencv(self):
        cap = fm.load(self.m640, check_sizes=True)
        data = json.loads(Path(self.m640).read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "fid_capture_v1")
        self.assertEqual((cap.source_size, cap.pinhole_size), ((640, 480), (640, 480)))
        self.assertEqual((cap.k_convention, cap.distortion_model), ("corner", "none"))
        self.assertEqual((data["pose_source"], data["imu_status"]), ("dataset", "not_applicable"))
        self.assertEqual(cap.scale["units"], "sfm_world_units")
        self.assertFalse(cap.scale["metric"])
        self.assertIn("held-out", data["pose_leakage"])
        self.assertTrue(all(not Path(f["image"]).is_absolute() and " " in f["image"] for f in data["frames"]))
        transforms = Path(self.m640).parent / "dataset files" / "transforms.json"
        self.assertEqual(cap.capture_sha256, fm.sha256_file(transforms))
        expected = orbit(6, (10, 40), 4.0, np.eye(3))
        for k, E in enumerate(expected):
            np.testing.assert_allclose(cap.frames[k]["extrinsic"], E, atol=1e-9)
        self.assertEqual(cap.usable(), list(range(12)))

    def test_manifest_hash_ignores_work_dir_and_notes(self):
        data = json.loads(Path(self.m640).read_text(encoding="utf-8"))
        other = dict(data, work_dir="somewhere else", notes="moved")
        self.assertEqual(fm.manifest_sha256(data), fm.manifest_sha256(other))
        other["imu_status"] = "video_only"
        self.assertNotEqual(fm.manifest_sha256(data), fm.manifest_sha256(other))

    def test_rebase_keeps_files_and_gets_a_fresh_work_dir(self):
        out = self.root / "rebased copy" / "deeper dir" / "capture.json"
        fm.rebase(self.m640, out, work_dir="new work")
        a, b = fm.load(self.m640), fm.load(out)
        self.assertEqual([f["image"].resolve() for f in a.frames.values()],
                         [f["image"].resolve() for f in b.frames.values()])
        self.assertEqual(b.work_dir, (out.parent / "new work").resolve())
        self.assertNotEqual(a.work_dir, b.work_dir)
        self.assertEqual(a.capture_sha256, b.capture_sha256)

    def test_fid_common_takes_sizes_and_conventions_from_the_manifest(self):
        for manifest, size in ((self.m640, (640, 480)), (self.m800, (800, 800))):
            with self.subTest(size=size):
                done = run_script(["-c", COMMON_PROBE], manifest)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                out = json.loads(done.stdout.strip().splitlines()[-1])
                self.assertEqual((out["W"], out["H"]), size)
                self.assertEqual(out["CROP"], min(1024, *size))
                self.assertEqual(out["image_shape"][:2], [size[1], size[0]])
                # corner-convention K (cx = w/2) becomes pixel-centre K (cx = w/2 - 0.5)
                self.assertAlmostEqual(out["K"][0][2], size[0] / 2 - 0.5)
                self.assertAlmostEqual(out["K"][1][2], size[1] / 2 - 0.5)
                # the sphere centre projects onto the centroid of its rendered mask
                self.assertAlmostEqual(out["uv"][0], out["centroid"][0], delta=0.6)
                self.assertAlmostEqual(out["uv"][1], out["centroid"][1], delta=0.6)
                self.assertAlmostEqual(out["z"], 4.0, places=6)
                self.assertEqual(Path(out["work"]), (Path(manifest).parent / "fid work").resolve())

    def test_scripts_refuse_to_run_without_a_manifest(self):
        done = run_script(["-c", "import fid_common"])
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("No capture manifest", done.stderr)
        self.assertIn("FID_CAPTURE_MANIFEST", done.stderr)


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch("fid validate ")
        cls.manifest = make_manifest(cls.tmp.name, "small capture", size=(160, 120), n_az=4, elevations=(15,))
        cls.base = Path(cls.manifest).parent
        cls.good = json.loads(Path(cls.manifest).read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, mutate, message, **kw):
        data = copy.deepcopy(self.good)
        mutate(data)
        with self.assertRaises(fm.ManifestError) as ctx:
            fm.validate(data, self.base, **kw)
        self.assertIn(message, str(ctx.exception))
        return str(ctx.exception)

    def test_valid_manifest_passes_with_sizes(self):
        fm.validate(copy.deepcopy(self.good), self.base, check_files=True, check_sizes=True)

    def test_rejections_name_the_problem(self):
        def setf(key, value, k=0):
            return lambda d: d["frames"][k].__setitem__(key, value)

        def nan_extrinsic(d):
            d["frames"][1]["extrinsic"][0][3] = float("nan")

        def dup(d):
            d["frames"][2]["index"] = d["frames"][1]["index"]

        def bad_rot(d):
            d["frames"][0]["extrinsic"][0][0] = 2.0

        def neg_focal(d):
            d["camera"]["pinhole"]["K"][0][0] = -5.0

        cases = [
            (lambda d: d.__setitem__("schema", "fid_capture_v0"), "schema"),
            (lambda d: d.__setitem__("imu_status", "synthetic"), "never synthesised"),
            (lambda d: d.pop("work_dir"), "work_dir"),
            (lambda d: d["capture"].__setitem__("sha256", "abc"), "capture.sha256"),
            (dup, "duplicate frame index"),
            (setf("image", "dataset files/images/missing.png"), "file not found"),
            (setf("mask", "dataset files/masks/missing.png", 3), "file not found"),
            (nan_extrinsic, "non-finite"),
            (setf("extrinsic", [[1, 0, 0, 0], [0, 1, 0, 0]]), "is not one of"),
            (bad_rot, "orthonormal rotation"),
            (neg_focal, "focal lengths must be positive"),
            (setf("extrinsic", None), "registered frames need a world->camera extrinsic"),
            (setf("mask", None), "no mask file is given"),
            (lambda d: d["camera"]["source"]["distortion"].update(model="opencv", coeffs=[0.1, 0.0]), "coefficients"),
            (lambda d: d["camera"]["source"].__setitem__("size", [0, 120]), "camera.source.size"),
            (lambda d: d.__setitem__("feature_boxes", {"beak": {"99": [1, 1, 5, 5]}}), "frame index is not in frames"),
            (lambda d: d.__setitem__("feature_boxes", {"beak": {"0": [5, 5, 1, 1]}}), "box must be [x0, y0, x1, y1]"),
            (lambda d: d.__setitem__("scale", {"units": "metres", "metric": True}), "metric scale needs a measured reference"),
            (lambda d: [f.__setitem__("registered", False) or f.__setitem__("extrinsic", None) for f in d["frames"]],
             "no registered frame"),
        ]
        for mutate, message in cases:
            with self.subTest(message=message):
                self.check(mutate, message)

    def test_inconsistent_image_size_is_rejected(self):
        msg = self.check(lambda d: d["camera"]["source"].__setitem__("size", [200, 120]), "!= camera.source.size",
                         check_sizes=True)
        self.assertIn("160x120", msg)

    def test_optional_feature_boxes_and_measured_scale_are_accepted(self):
        data = copy.deepcopy(self.good)
        data["feature_boxes"] = {"beak": {"0": [10, 10, 40, 30]}}
        data["scale"] = {"units": "sfm_world_units", "metric": True, "metres_per_unit": 0.05,
                         "reference": "calibration board, measured"}
        fm.validate(data, self.base)

    def test_load_without_any_manifest_is_explicit(self):
        old = os.environ.pop(fm.MANIFEST_ENV, None)
        try:
            with self.assertRaises(fm.ManifestError) as ctx:
                fm.load()
            self.assertIn("No capture manifest", str(ctx.exception))
        finally:
            if old is not None:
                os.environ[fm.MANIFEST_ENV] = old


def _write_cameras_bin(path, w, h, f, cx, cy, k):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", 1))
        fh.write(struct.pack("<ii", 1, 2))  # camera 1, SIMPLE_RADIAL
        fh.write(struct.pack("<QQ", w, h))
        fh.write(struct.pack("<4d", f, cx, cy, k))


class DescriptiveAdapterTests(unittest.TestCase):
    """orbit_bootstrap descriptive.json (+ ingest frames, generic masks, COLMAP fit model) -> fid_capture_v1."""

    @classmethod
    def setUpClass(cls):
        import cv2
        cls.tmp = scratch("fid descriptive ")
        job = Path(cls.tmp.name) / "my job"
        sha = "ab" * 32
        n, (w, h) = 5, (96, 64)
        ingest = job / "ingest" / ("1" * 64)
        masks = job / "generic_masks" / ("2" * 64)
        boot = job / "new_capture" / ("3" * 64)
        fit = boot / "fit model"
        for d in (ingest / "frames", masks / "frames", boot / "fit", fit):
            d.mkdir(parents=True, exist_ok=True)
        frames, rows, drows = [], [], []
        poses = orbit(n, (20,), 4.0, np.eye(3))
        for i in range(n):
            img = np.full((h, w, 3), 30 * i, np.uint8)
            cv2.imwrite(str(ingest / "frames" / f"image_{i:06d}.jpg"), img)
            frames.append({"index": i, "file": f"image_{i:06d}.jpg", "sha256": "c" * 64})
            cv2.imwrite(str(masks / "frames" / f"mask_{i:06d}.png"), np.full((h, w), 255, np.uint8))
            rows.append({"encoded_index": i, "mask": f"frames/mask_{i:06d}.png",
                         "status": "uncertain" if i == 4 else "ok", "mask_sha256": "d" * 64})
            if i != 3:  # frame 3 was not registered by the SfM
                a, b = boot / "fit" / f"{i:04d}.jpg", boot / "fit" / f"{i:04d}.png"
                cv2.imwrite(str(a), cv2.resize(img, (48, 32)))
                cv2.imwrite(str(b), np.full((32, 48), 255, np.uint8))
                drows.append({"encoded_index": i, "image": str(a.resolve()), "mask": str(b.resolve()),
                              "extrinsic": poses[i].tolist(),
                              "intrinsic": [[40.0, 0, 24.0], [0, 40.0, 16.0], [0, 0, 1]]})
        (ingest / "capture.json").write_text(json.dumps({"capture_sha256": sha, "frames": frames}), encoding="utf-8")
        (masks / "masks.json").write_text(json.dumps({"spec": {"capture_sha256": sha}, "rows": rows}), encoding="utf-8")
        _write_cameras_bin(fit / "cameras.bin", w, h, 80.0, 48.0, 32.0, -0.02)
        cls.descriptive = boot / "descriptive.json"
        cls.descriptive.write_text(json.dumps({
            "fit_model": str(fit), "capture_sha256": sha, "width": 48, "height": 32, "frames": drows,
            "ground_plane": {"plane_normal": [0, 0, 2.0], "plane_distance": 2.0}, "uncertainty_units": "sfm_world_units",
            "imu_available": False}), encoding="utf-8")
        cls.poses = poses

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_native_frames_with_simple_radial_camera(self):
        out = fm.from_descriptive(self.descriptive, Path(self.tmp.name) / "out native" / "capture.json")
        cap = fm.load(out, check_sizes=True)
        self.assertEqual(cap.source_size, (96, 64))
        self.assertEqual(cap.distortion_model, "opencv")
        np.testing.assert_allclose(cap.distortion, [-0.02, 0, 0, 0])
        np.testing.assert_allclose(cap.source_K, [[80, 0, 48], [0, 80, 32], [0, 0, 1]])
        self.assertEqual(cap.data["imu_status"], "video_only")
        self.assertEqual(cap.data["pose_source"], "colmap_sfm_all_frames")
        self.assertFalse(cap.frames[3]["registered"])
        self.assertIsNone(cap.frames[3]["extrinsic"])
        self.assertEqual(cap.frames[4]["mask_status"], "uncertain")
        self.assertEqual(cap.usable(), [0, 1, 2, 4])
        np.testing.assert_allclose(cap.frames[2]["extrinsic"], self.poses[2])
        np.testing.assert_allclose(cap.ground_plane["normal"], [0, 0, 1])
        self.assertAlmostEqual(cap.ground_plane["distance"], 1.0)

    def test_rectified_fallback_and_imu_status(self):
        data = json.loads(self.descriptive.read_text(encoding="utf-8"))
        data["imu_available"] = True
        alt = self.descriptive.with_name("descriptive imu.json")
        alt.write_text(json.dumps(data), encoding="utf-8")
        out = fm.from_descriptive(alt, Path(self.tmp.name) / "out rect" / "capture.json", prefer_native=False)
        cap = fm.load(out, check_sizes=True)
        self.assertEqual(cap.source_size, (48, 32))
        self.assertEqual(cap.distortion_model, "none")
        self.assertEqual(cap.data["imu_status"], "synchronized")
        self.assertEqual(sorted(cap.frames), [0, 1, 2, 4])


if __name__ == "__main__":
    unittest.main()

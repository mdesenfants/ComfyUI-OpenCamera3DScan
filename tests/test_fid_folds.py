"""Per-capture held-out folds: generated from the manifest's own cameras (any up axis), disjoint train/test/buffer
sets, graceful degradation on small captures, immutability, and the train-only guards of the fitting steps."""
import json
import unittest
from pathlib import Path

import numpy as np

from test_fid_fixtures import make_manifest, rotation, run_script, scratch

import orbit_fidelity

TILT = rotation([1.0, 0.4, 0.0], 35.0)  # neither y-up nor z-up


def _folds(manifest):
    return json.loads((orbit_fidelity.benchmark_dir(manifest) / "folds.json").read_text(encoding="utf-8"))


def _adist(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


class FoldGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch("fid folds ")
        cls.manifest = make_manifest(cls.tmp.name, "tilted orbit", size=(320, 240), n_az=24, elevations=(5, 25, 50),
                                     world_rot=TILT)
        cls.generated = run_script(["fid_folds.py"], cls.manifest)
        cls.folds = _folds(cls.manifest) if cls.generated.returncode == 0 else None

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.generated.returncode, 0, self.generated.stderr[-2000:])

    def test_names_counts_and_frames_of_this_capture(self):
        f = self.folds
        self.assertEqual(f["schema"], "fidelity_folds_v1")
        self.assertEqual(list(f["folds"]), ["A0", "A1", "A2", "E0", "E1"])
        self.assertEqual(orbit_fidelity.fold_names(self.manifest), ["ALL", "A0", "A1", "A2", "E0", "E1"])
        manifest = json.loads(Path(self.manifest).read_text(encoding="utf-8"))
        self.assertEqual(f["capture_sha256"], manifest["capture"]["sha256"])
        self.assertEqual(f["usable_frames"], list(range(72)))
        for name, fd in f["folds"].items():
            c = fd["counts"]
            self.assertEqual(c["test_all"], len(fd["test_frames_all_stride1"]))
            self.assertEqual(c["train"], len(fd["train_frames"]))
            self.assertEqual(c["buffer"], len(fd["buffer_frames"]))
            self.assertEqual(fd["test_frames"], fd["test_frames_all_stride1"][::f["test_stride"]])
            self.assertGreaterEqual(c["test_all"], 3, name)
            self.assertGreaterEqual(c["train"], 6, name)

    def test_up_axis_and_centre_are_estimated_from_the_cameras(self):
        up = np.asarray(self.folds["up_world"])
        self.assertGreater(abs(up @ (TILT @ np.array([0, 0, 1.0]))), 0.99)
        self.assertLess(np.linalg.norm(self.folds["orbit_center_world"]), 0.05)
        el = np.array([self.folds["frames"][str(i)]["el"] for i in range(72)])
        np.testing.assert_allclose(np.sort(np.unique(el.round())), [5, 25, 50], atol=1)

    def test_train_test_buffer_are_disjoint_and_cover_the_capture(self):
        usable = set(self.folds["usable_frames"])
        a_tests = []
        for name, fd in self.folds["folds"].items():
            train, test, buf = map(set, (fd["train_frames"], fd["test_frames_all_stride1"], fd["buffer_frames"]))
            self.assertFalse(train & test, name)
            self.assertFalse(train & buf, name)
            self.assertFalse(test & buf, name)
            self.assertEqual(train | test | buf, usable, name)
            if fd["kind"] == "azimuth_arcs":
                a_tests += sorted(test)
                self.assertIn(fd["arc_width_deg"], (30.0, 40.0, 45.0))
        self.assertEqual(sorted(a_tests), sorted(usable))  # the azimuth folds partition the orbit

    def test_azimuth_training_frames_keep_the_angular_buffer(self):
        frames = self.folds["frames"]
        for name in ("A0", "A1", "A2"):
            fd = self.folds["folds"][name]
            width = fd["arc_width_deg"]
            centres = [s + width / 2 for s in fd["arcs_start_deg"]]
            for i in fd["train_frames"]:
                d = min(_adist(frames[str(i)]["az"], c) for c in centres) - width / 2
                self.assertGreaterEqual(d, fd["buffer_deg"] - 0.01, (name, i))
            for i in fd["test_frames_all_stride1"]:
                d = min(_adist(frames[str(i)]["az"], c) for c in centres)
                self.assertLessEqual(d, width / 2 + 0.01, (name, i))

    def test_folds_are_never_regenerated(self):
        again = run_script(["fid_folds.py"], self.manifest)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("folds are fixed once generated", again.stderr)

    def test_train_only_guard_rejects_any_held_out_frame(self):
        code = ("import json, fid_common as fc\n"
                "f = json.load(open(fc.BENCH / 'folds.json'))['folds']['A0']\n"
                "fc.assert_train_only(f['train_frames'], f, 'ok')\n"
                "for leak in (f['test_frames_all_stride1'][0], f['buffer_frames'][0]):\n"
                "    try:\n"
                "        fc.assert_train_only(f['train_frames'] + [leak], f, 'probe')\n"
                "    except AssertionError as exc:\n"
                "        print('REJECTED', exc)\n")
        done = run_script(["-c", code], self.manifest)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(done.stdout.count("REJECTED probe: held-out frames reached a train-only step"), 2)

    def test_fold_hull_is_train_only_and_bounded(self):
        hull = run_script(["fid_hull.py", "--folds", "A1"], self.manifest)
        self.assertEqual(hull.returncode, 0, hull.stderr[-2000:])
        rep = json.loads((orbit_fidelity.benchmark_dir(self.manifest) / "baselines" / "hull_report.json")
                         .read_text(encoding="utf-8"))["folds"]["A1"]
        self.assertEqual(rep["train_frames"], self.folds["folds"]["A1"]["counts"]["train"])
        self.assertTrue(rep["watertight"])
        lo, hi = np.asarray(rep["bounds"])
        # the visual hull contains the unit sphere and never keeps voxels no training view could see
        self.assertTrue(np.all(lo < -0.9) and np.all(hi > 0.9), rep["bounds"])
        self.assertTrue(np.all(lo > -1.5) and np.all(hi < 1.5), rep["bounds"])


class SmallCaptureTests(unittest.TestCase):
    """24 frames, masks on every other frame only: folds degrade gracefully and unmasked frames never enter."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch("fid small ")
        cls.manifest = make_manifest(cls.tmp.name, "small capture", size=(200, 150), n_az=12, elevations=(10, 30),
                                     mask_every=2)
        cls.generated = run_script(["fid_folds.py"], cls.manifest)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_small_capture_folds(self):
        self.assertEqual(self.generated.returncode, 0, self.generated.stderr[-2000:])
        f = _folds(self.manifest)
        self.assertEqual(f["usable_frames"], list(range(0, 24, 2)))
        self.assertTrue(f["folds"])
        self.assertEqual(f["test_stride"], 1)
        for name, fd in f["folds"].items():
            self.assertGreaterEqual(fd["counts"]["test_all"], 3, name)
            self.assertGreaterEqual(fd["counts"]["train"], 6, name)
            every = fd["train_frames"] + fd["test_frames_all_stride1"] + fd["buffer_frames"]
            self.assertTrue(all(i % 2 == 0 for i in every), name)
        for name, why in f["dropped"].items():
            self.assertIn("elevation span" if name == "E*" else "too few frames", why)

    def test_leaked_fold_is_refused_by_hull_and_provenance(self):
        self.assertEqual(self.generated.returncode, 0, self.generated.stderr[-2000:])
        path = orbit_fidelity.benchmark_dir(self.manifest) / "folds.json"
        good = path.read_text(encoding="utf-8")
        f = json.loads(good)
        name = next(iter(f["folds"]))
        fd = f["folds"][name]
        fd["train_frames"] = fd["train_frames"] + fd["test_frames_all_stride1"][:1]
        try:
            path.write_text(json.dumps(f), encoding="utf-8")
            hull = run_script(["fid_hull.py", "--folds", name], self.manifest)
            self.assertNotEqual(hull.returncode, 0)
            self.assertIn("held-out frames reached a train-only step", hull.stderr)
            code = (f"import fid_provenance as fp\nfrom fid_common import Rig\n"
                    f"fp.select_frames(Rig(), '{name}:train', 150)\n")
            prov = run_script(["-c", code], self.manifest)
            self.assertNotEqual(prov.returncode, 0)
            self.assertIn("held-out frames reached a train-only step", prov.stderr)
        finally:
            path.write_text(good, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

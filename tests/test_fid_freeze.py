"""Per-capture benchmark freezes: written once into the capture's own work_dir, verified fail-closed on any drift
(code, settings, folds, manifest, an edited FROZEN.json), and rejected when they belong to another capture or are a
historical/foreign freeze."""
import json
import os
import shutil
import unittest
from pathlib import Path
from unittest import mock

from test_fid_fixtures import FIDELITY, make_manifest, run_script, scratch, write_config

import orbit_fidelity


def _prepare(root, name, **kw):
    manifest = make_manifest(root, name, size=(200, 150), elevations=(10, 40), **kw)
    for args in (["fid_folds.py"], ["fid_freeze.py", "freeze"]):
        done = run_script(args, manifest)
        if done.returncode:
            raise AssertionError(f"{args} failed: {done.stderr[-2000:]}")
    return manifest


class _Restore:
    """Put a file back exactly as it was, whatever the test did to it."""

    def __init__(self, path):
        self.path, self.data = Path(path), Path(path).read_bytes()

    def __enter__(self):
        return self.path

    def __exit__(self, *exc):
        self.path.write_bytes(self.data)


class FreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch("fid freeze ")
        root = Path(cls.tmp.name)
        cls.a = _prepare(root, "capture A", n_az=12)
        cls.b = _prepare(root, "capture B", n_az=14)
        cls.frozen_a = orbit_fidelity.benchmark_dir(cls.a) / "FROZEN.json"
        cls.frozen_b = orbit_fidelity.benchmark_dir(cls.b) / "FROZEN.json"
        cls.config = write_config(root / "config.json")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def verify(self, manifest, script=FIDELITY / "fid_freeze.py"):
        return run_script([script, "verify"], manifest)

    def assertRefused(self, done, *needles):
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("FREEZE ERROR", done.stderr)
        for needle in needles:
            self.assertIn(needle, done.stderr)

    def test_freeze_lives_in_the_capture_work_dir_and_binds_this_capture(self):
        snap = json.loads(self.frozen_a.read_text(encoding="utf-8"))
        manifest = json.loads(self.a.read_text(encoding="utf-8"))
        self.assertEqual(self.frozen_a.parent.parent, orbit_fidelity.work_dir(self.a))
        self.assertEqual(snap["schema"], "fid_benchmark_freeze_v2")
        self.assertEqual(snap["capture"], {"id": "capture A", "sha256": manifest["capture"]["sha256"]})
        self.assertEqual(sorted(snap["code"]), sorted(orbit_fidelity.FREEZE_CODE))
        self.assertEqual(snap["folds"], ["A0", "A1", "A2", "E0", "E1"])
        done = self.verify(self.a)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(snap["freeze_sha256"], done.stdout)
        self.assertNotEqual(snap["freeze_sha256"], json.loads(self.frozen_b.read_text(encoding="utf-8"))["freeze_sha256"])

    def test_a_freeze_is_never_overwritten(self):
        before = self.frozen_a.read_bytes()
        done = run_script(["fid_freeze.py", "freeze"], self.a)
        self.assertRefused(done, "immutable")
        self.assertEqual(self.frozen_a.read_bytes(), before)

    def test_drift_in_folds_manifest_or_frozen_body_fails_closed(self):
        folds = orbit_fidelity.benchmark_dir(self.a) / "folds.json"
        with _Restore(folds):
            folds.write_bytes(folds.read_bytes() + b"\n")
            self.assertRefused(self.verify(self.a), "BENCHMARK DRIFT", "folds")
        with _Restore(self.a):
            data = json.loads(self.a.read_text(encoding="utf-8"))
            data["frames"][3]["mask_status"] = "uncertain"
            self.a.write_text(json.dumps(data, indent=1), encoding="utf-8")
            self.assertRefused(self.verify(self.a), "BENCHMARK DRIFT", "manifest_sha256")
        with _Restore(self.frozen_a):
            snap = json.loads(self.frozen_a.read_text(encoding="utf-8"))
            snap["iou_guard"] = -0.5
            self.frozen_a.write_text(json.dumps(snap, indent=1), encoding="utf-8")
            self.assertRefused(self.verify(self.a), "edited after freezing")
        self.assertEqual(self.verify(self.a).returncode, 0)

    def test_benchmark_code_drift_fails_closed(self):
        with scratch("fid code copy ") as tmp:
            copy = Path(tmp) / "fidelity"
            shutil.copytree(FIDELITY, copy, ignore=shutil.ignore_patterns("__pycache__", "studies"))
            with open(copy / "fid_bench.py", "a", encoding="utf-8") as f:
                f.write("\n# a later edit of the scoring code\n")
            self.assertRefused(self.verify(self.a, copy / "fid_freeze.py"), "BENCHMARK DRIFT", "code:fid_bench.py")

    def test_freeze_of_another_capture_is_rejected(self):
        with _Restore(self.frozen_b):
            shutil.copy2(self.frozen_a, self.frozen_b)
            self.assertRefused(self.verify(self.b), "belongs to capture 'capture A'")

    def test_folds_of_another_capture_are_rejected(self):
        folds_b = orbit_fidelity.benchmark_dir(self.b) / "folds.json"
        with _Restore(folds_b):
            shutil.copy2(orbit_fidelity.benchmark_dir(self.a) / "folds.json", folds_b)
            self.assertRefused(self.verify(self.b), "was generated for capture")

    def test_historical_or_foreign_freeze_schema_is_rejected(self):
        with _Restore(self.frozen_b):
            snap = json.loads(self.frozen_b.read_text(encoding="utf-8"))
            snap["schema"] = "fid_benchmark_freeze_v1"  # the schema of the historical single-capture study
            self.frozen_b.write_text(json.dumps(snap), encoding="utf-8")
            self.assertRefused(self.verify(self.b), "historical or foreign freeze")

    def test_orbit_fidelity_verify_freeze_returns_the_hash_or_raises(self):
        with mock.patch.dict(os.environ, {"OPENCAMERA3D_CONFIG": str(self.config)}):
            sha = orbit_fidelity.verify_freeze(self.a)
            self.assertEqual(sha, json.loads(self.frozen_a.read_text(encoding="utf-8"))["freeze_sha256"])
            with _Restore(self.frozen_b):
                shutil.copy2(self.frozen_a, self.frozen_b)
                with self.assertRaisesRegex(RuntimeError, "belongs to capture"):
                    orbit_fidelity.verify_freeze(self.b)
            with self.assertRaisesRegex(ValueError, "Fold 'A9' is not defined"):
                orbit_fidelity.stage_for(Path(self.tmp.name) / "job", self.a, "score", "A9", 11776, mesh=__file__)


if __name__ == "__main__":
    unittest.main()

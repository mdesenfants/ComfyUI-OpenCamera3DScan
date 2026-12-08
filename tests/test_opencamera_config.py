import json
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

NODE = Path(__file__).resolve().parents[1]


class ConfigCheckTests(unittest.TestCase):
    def _check(self, skip: str | None = None) -> subprocess.CompletedProcess:
        tmp = Path(tempfile.mkdtemp())
        files = {
            "da3": "py/da3.exe", "mitsuba": "py/mitsuba.exe", "isolation": "py/iso.exe", "comfy": "py/comfy.exe",
            "birefnet_onnx": "m/b.onnx", "palm_onnx": "m/p.onnx",
        }
        dirs = {"da3_small": "m/DA3-SMALL", "comfy_models": "comfy/models", "fidelity_third_party": "tp"}
        for key, rel in files.items():
            if key != skip:
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp / rel).write_bytes(b"")
        for key, rel in dirs.items():
            if key != skip:
                (tmp / rel).mkdir(parents=True, exist_ok=True)
        cfg = {
            "workspace": str(tmp),
            "python": {k: files[k] for k in ("da3", "mitsuba", "isolation", "comfy")},
            "models": {**{k: files[k] for k in ("birefnet_onnx", "palm_onnx")}, **dirs},
        }
        path = tmp / "cfg.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return subprocess.run([sys.executable, str(NODE / "opencamera_config.py"), "--config", str(path), "--check"],
                              capture_output=True, text=True)

    def test_missing_optional_runtimes_do_not_fail_check(self):
        result = self._check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("optional: twodgs_runtime", result.stderr)
        self.assertIn("optional: sam2_runtime", result.stderr)

    def test_missing_required_location_fails_check(self):
        result = self._check(skip="palm_onnx")
        self.assertEqual(result.returncode, 1)
        self.assertIn("MISSING: palm_onnx", result.stderr)

    def test_stage_runner_uses_configured_gpu_lock(self):
        sys.path.insert(0, str(NODE))
        import orbit_batch
        tmp = Path(tempfile.mkdtemp())
        lock = tmp / "shared-cuda0.lock"
        cfg = tmp / "cfg.json"
        cfg.write_text(json.dumps({"gpu": {"lock_file": str(lock)}}), encoding="utf-8")
        with unittest.mock.patch.dict("os.environ", {"OPENCAMERA3D_CONFIG": str(cfg)}):
            self.assertEqual(orbit_batch.gpu_lock_path(), lock)


if __name__ == "__main__":
    unittest.main()

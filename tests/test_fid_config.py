"""Missing or misconfigured dependencies of the fidelity lane fail with ConfigError naming the opencamera_config key
to set (never a fallback to a machine path), and the TRELLIS.2 precision choice maps to pinned checkpoints."""
import os
import unittest
from pathlib import Path
from unittest import mock

from test_fid_fixtures import scratch, write_config

import fid_env
import fid_trellis_prior as trellis
import orbit_fidelity
from opencamera_config import ConfigError

INT8_SHA = "d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31"
BF16_SHA = "bf8ebe29f2d73722ca8a17b7aa65ef07650eb26d04799ae600482058f96921b5"


class _Configured(unittest.TestCase):
    def setUp(self):
        self.tmp = scratch("fid config ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.addCleanup(trellis.use_precision, trellis.DEFAULT_PRECISION)
        self.addCleanup(setattr, trellis, "MODELS", trellis.MODELS)
        self.addCleanup(setattr, trellis, "CAND", trellis.CAND)

    def configure(self, **sections):
        sections.setdefault("workspace", str(self.root / "empty workspace"))
        path = write_config(self.root / "config.json", **sections)
        patch = mock.patch.dict(os.environ, {"OPENCAMERA3D_CONFIG": str(path)})
        patch.start()
        self.addCleanup(patch.stop)
        return path

    def comfy_tree(self, trellis_nodes=True):
        root = self.root / "Comfy UI"
        (root / "comfy").mkdir(parents=True, exist_ok=True)
        (root / "comfy" / "model_management.py").write_text("", encoding="utf-8")  # comfy/ has no __init__.py
        if trellis_nodes:
            (root / "comfy_extras").mkdir(exist_ok=True)
            (root / "comfy_extras" / "nodes_trellis2.py").write_text("", encoding="utf-8")
        return root

    def models_dir(self):
        d = self.root / "comfy models"
        d.mkdir(exist_ok=True)
        return d

    def resolve(self, need_worker, *flags):
        args = trellis.parse_args(["--fold", "A0", *flags])
        trellis.resolve_runtime(args, need_worker)
        return args


class TrellisRuntimeTests(_Configured):
    def test_missing_models_dir_names_models_comfy_models(self):
        self.configure(models={"comfy_models": str(self.root / "no such models")})
        with self.assertRaisesRegex(ConfigError, r"models\.comfy_models"):
            self.resolve(False)

    def test_no_comfy_root_names_comfy_root(self):
        self.configure(models={"comfy_models": str(self.models_dir())})
        with self.assertRaisesRegex(ConfigError, "comfy_root"):
            self.resolve(True)
        self.configure(models={"comfy_models": str(self.models_dir())}, comfy_root=str(self.root))
        with self.assertRaisesRegex(ConfigError, "comfy_root"):
            self.resolve(True)

    def test_comfy_without_trellis_nodes_names_comfy_root(self):
        self.configure(models={"comfy_models": str(self.models_dir())},
                       comfy_root=str(self.comfy_tree(trellis_nodes=False)))
        with self.assertRaisesRegex(ConfigError, "nodes_trellis2.*comfy_root"):
            self.resolve(True)

    def test_missing_worker_python_names_python_comfy(self):
        self.configure(models={"comfy_models": str(self.models_dir())}, comfy_root=str(self.comfy_tree()),
                       python={"comfy": str(self.root / "no venv" / "python.exe")})
        with self.assertRaisesRegex(ConfigError, r"python\.comfy"):
            self.resolve(True)

    def test_complete_config_resolves_and_cli_flags_win(self):
        comfy = self.comfy_tree()
        self.configure(models={"comfy_models": str(self.models_dir())}, comfy_root=str(comfy),
                       python={"comfy": __file__}, gpu={"cap_mib": 8000})
        args = self.resolve(True)
        self.assertEqual(Path(args.comfy_root), comfy)
        self.assertEqual(Path(args.comfy_python), Path(__file__))
        self.assertEqual(args.cap_mib, 8000)
        self.assertEqual(Path(trellis.MODELS), self.models_dir())
        args = self.resolve(False, "--cap-mib", "9000", "--models-dir", str(self.root))
        self.assertEqual((args.cap_mib, Path(trellis.MODELS)), (9000, self.root))

    def test_missing_trellis_checkpoint_names_models_comfy_models(self):
        self.configure(models={"comfy_models": str(self.models_dir())})
        for precision, name in (("int8", "trellis_2_int8_convrot.safetensors"), ("bf16", "trellis_2_bf16.safetensors")):
            self.resolve(False, "--precision", precision)
            trellis.CAND = self.root / "candidates"
            with self.assertRaisesRegex(ConfigError, rf"{name}.*models\.comfy_models"):
                trellis.asset_hashes()


class PrecisionTests(_Configured):
    def test_int8_is_the_default(self):
        self.assertEqual(trellis.parse_args(["--fold", "A0"]).precision, "int8")
        self.assertEqual(trellis.DEFAULT_PRECISION, "int8")
        self.assertEqual(orbit_fidelity.DEFAULT_PRECISION, "int8")
        self.assertEqual(trellis.ASSETS["trellis"][2:], ("trellis_2_int8_convrot.safetensors", INT8_SHA))

    def test_bf16_pins_its_checkpoint_and_reserves_vram_for_offload(self):
        trellis.use_precision("bf16")
        self.assertEqual(trellis.ASSETS["trellis"][2:], ("trellis_2_bf16.safetensors", BF16_SHA))
        rec = trellis.precision_record("bf16", {"trellis": {"path": "x/trellis_2_bf16.safetensors", "sha256": BF16_SHA}})
        self.assertEqual((rec["precision"], rec["sha256_expected"], rec["sha256_verified"]), ("bf16", BF16_SHA, BF16_SHA))
        self.assertEqual(rec["worker_extra_comfy_args"], ["--reserve-vram", "3.5"])
        self.assertEqual(trellis.precision_record("int8")["worker_extra_comfy_args"], [])
        with self.assertRaises(ValueError):
            trellis.use_precision("fp8")
        with self.assertRaises(ValueError):
            orbit_fidelity.build_command("m.json", "prior", "A0", self.root, precision="fp8")


class OtherDependencyTests(_Configured):
    def test_estimator_sources_and_weights_name_their_keys(self):
        self.configure(models={"fidelity_third_party": str(self.root / "missing third party"),
                               "comfy_models": str(self.models_dir())})
        with self.assertRaisesRegex(ConfigError, r"models\.fidelity_third_party"):
            fid_env.require_model("fidelity_third_party")
        with self.assertRaisesRegex(ConfigError, r"MoGe-2.*models\.comfy_models"):
            fid_env.require_model("comfy_models", "geometry_estimation/moge_2_vitl_normal_fp16.safetensors",
                                  "MoGe-2 ViT-L normal weights")

    def test_fidelity_interpreter_is_python_da3(self):
        self.configure(python={"da3": str(self.root / "no da3" / "python.exe")})
        with self.assertRaisesRegex(ConfigError, r"python\.da3"):
            orbit_fidelity.interpreter()
        self.configure(python={"da3": __file__})
        self.assertEqual(orbit_fidelity.interpreter(), Path(__file__))

    def test_gpu_lock_and_cap_come_from_config(self):
        lock = self.root / "gpu lock" / "cuda0.lock"
        self.configure(gpu={"cap_mib": 7000, "lock_file": str(lock)})
        self.assertEqual(fid_env.gpu_cap_mib(), 7000)
        self.assertEqual(fid_env.config().gpu_lock, lock)


if __name__ == "__main__":
    unittest.main()

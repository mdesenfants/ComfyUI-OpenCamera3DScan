"""orbit_fidelity: the public fidelity-lane API used by the node module (command building, stage wiring, lane
contract, freeze verification) and the portability rule that no machine-specific path is baked into the lane."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import orbit_fidelity as fid

STAGE = "c" * 64


def fake_capture(root, folds=("A0", "E1")):
    """A minimal manifest + work_dir with folds.json and FROZEN.json (no images; only the API wiring is exercised)."""
    root = Path(root)
    manifest = root / "capture dir" / "capture.json"
    bench = root / "capture dir" / "work" / "benchmark"
    bench.mkdir(parents=True)
    manifest.write_text(json.dumps({"schema": "fid_capture_v1", "work_dir": "work"}), encoding="utf-8")
    (bench / "folds.json").write_text(json.dumps({"folds": {n: {} for n in folds}}), encoding="utf-8")
    (bench / "FROZEN.json").write_text(json.dumps({"freeze_sha256": "f" * 64}), encoding="utf-8")
    return manifest


def _arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


class CommandTests(unittest.TestCase):
    def test_commands_keep_fold_training_scope_and_guard_misuse(self):
        s = Path("stage")
        refine = fid.build_command("m.json", "refine", "A1", s, prior=Path("p.ply"))
        self.assertEqual((_arg(refine, "--fold"), _arg(refine, "--init"), _arg(refine, "--recipe")),
                         ("A1", "p.ply", "b3_ls_e"))
        for bad in (dict(step="score", fold="ALL", mesh=Path("m.ply")),
                    dict(step="refine", fold="A0", prior=Path("p.ply"), recipe="b12_v1"),
                    dict(step="export", fold="A0", mesh=Path("m.ply")),
                    dict(step="refine", fold="A0"),
                    dict(step="score", fold="../A0", mesh=Path("m.ply")),
                    dict(step="carve", fold="A0")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fid.build_command("m.json", bad.pop("step"), bad.pop("fold"), s, **bad)
        score = fid.build_command("m.json", "score", "E1", s, mesh=Path("m.ply"), photo=False, stride=1)
        self.assertEqual((score[-1], _arg(score, "--folds"), _arg(score, "--stride")), ("--no-photo", "E1", "1"))

    def test_prior_command_carries_precision_budget_and_a_per_stage_tag(self):
        default = fid.build_command("m.json", "prior", "A0", Path("j") / STAGE)
        self.assertEqual((_arg(default, "--precision"), _arg(default, "--cap-mib")), ("int8", "11776"))
        cmd = fid.build_command("m.json", "prior", "A0", Path("j") / STAGE, precision="bf16", seeds="42", n_sets=1,
                                budget=10000)
        self.assertEqual((_arg(cmd, "--precision"), _arg(cmd, "--seeds"), _arg(cmd, "--n-sets"), _arg(cmd, "--cap-mib")),
                         ("bf16", "42", "1", "10000"))
        self.assertEqual(_arg(cmd, "--tag"), "_bf16_v4_n1_r1024_s42_k" + STAGE[:12])
        self.assertEqual(_arg(fid.build_command("m.json", "prior", "A0", Path("not a key")), "--tag"),
                         "_int8_v4_n3_r1024_s42-43")

    def test_export_uses_training_frames_of_the_fold_and_the_prior_spread(self):
        a1 = fid.build_command("m.json", "export", "A1", Path("s"), mesh=Path("fit.ply"), prior=Path("pr") / "prior.ply")
        self.assertEqual(_arg(a1, "--frames"), "A1:train")
        self.assertEqual(Path(_arg(a1, "--spread")), Path("pr") / "prior_vertex_spread.npy")
        every = fid.build_command("m.json", "export", "ALL", Path("s"), mesh=Path("fit.ply"), prior=Path("prior.ply"))
        self.assertEqual(_arg(every, "--frames"), "all")

    def test_evaluation_estimators_never_feed_a_fit(self):
        refine = fid.estimator_commands("refine", "A1")
        self.assertEqual([(_arg(c, "--estimator"), _arg(c, "--frames")) for c in refine], [("moge2", "train:A1")])
        self.assertEqual(_arg(fid.estimator_commands("refine", "ALL")[0], "--frames"), "usable")
        score = fid.estimator_commands("score", "E1", stride=2)
        self.assertEqual(sorted(_arg(c, "--estimator") for c in score), sorted(fid.EVAL_ESTIMATORS))
        self.assertEqual({_arg(c, "--frames") for c in score}, {"test:E1:2"})
        self.assertNotIn(fid.FIT_ESTIMATOR, fid.EVAL_ESTIMATORS)
        for step in ("prior", "export", "turntable"):
            self.assertEqual(fid.estimator_commands(step, "A0"), [])

    def test_summary_keeps_only_the_decision_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            agg = {k: {"mean": 1.0, "lo": 0.5, "hi": 1.5, "n": 17} for k in (*fid.DECISION, "coverage")}
            path = Path(tmp) / "s.json"
            path.write_text(json.dumps({"folds": {"A0": {"aggregate": agg}}}))
            summary = fid.summarize(path, "A0")
            self.assertEqual(set(summary), set(fid.DECISION))
            self.assertEqual(summary["iou"]["n"], 17)


class ApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="orbit fid ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = fake_capture(self.root)
        patcher = patch.object(fid, "interpreter", return_value=Path(sys.executable))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_fold_names_start_with_the_in_sample_scope(self):
        self.assertEqual(fid.fold_names(self.manifest), ["ALL", "A0", "E1"])
        self.assertEqual(fid.work_dir(self.manifest), (self.manifest.parent / "work").resolve())
        with self.assertRaises(FileNotFoundError):
            fid.fold_names(self.root / "missing.json")

    def test_verify_freeze_fails_closed(self):
        failed = type("Done", (), {"returncode": 2, "stdout": "", "stderr": "FREEZE ERROR: BENCHMARK DRIFT ['code']"})()
        with patch.object(fid.subprocess, "run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "drift"):
                fid.verify_freeze(self.manifest)
        ok = type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        with patch.object(fid.subprocess, "run", return_value=ok):
            self.assertEqual(fid.verify_freeze(self.manifest), "f" * 64)

    def test_prepare_capture_rejects_unknown_kinds_and_missing_sources(self):
        with self.assertRaisesRegex(ValueError, "capture kind"):
            fid.prepare_capture(self.root / "job", self.manifest, kind="colmap")
        with self.assertRaises(FileNotFoundError):
            fid.prepare_capture(self.root / "job", self.root / "nope" / "descriptive.json")

    def test_stage_for_validates_and_wires_the_stage(self):
        with self.assertRaisesRegex(ValueError, "Unsupported step"):
            fid.stage_for(self.root / "job", self.manifest, "carve", "A0", 11776)
        with patch.object(fid, "verify_freeze", return_value="f" * 64), \
                patch.object(fid, "run_stage", return_value={"directory": str(self.root / "s")}) as run:
            with self.assertRaisesRegex(ValueError, "not defined for this capture"):
                fid.stage_for(self.root / "job", self.manifest, "prior", "A7", 11776)
            out = fid.stage_for(self.root / "job", self.manifest, "prior", "A0", 9000, precision="bf16", seeds="42")
        self.assertEqual(out, self.root / "s")
        job, stage, py, budget, config = run.call_args.args
        self.assertEqual((stage.name, budget, config), ("fidelity_prior", 9000, {"freeze": "f" * 64}))
        args = list(stage.args)
        self.assertEqual((_arg(args, "--fold"), _arg(args, "--precision"), _arg(args, "--budget")), ("A0", "bf16", "9000"))
        names = {Path(p).name for p in stage.inputs}
        self.assertTrue({"capture.json", "folds.json", "FROZEN.json", "fid_trellis_prior.py", "fid_bench.py"} <= names)

    def test_run_lane_contract(self):
        calls = []

        def fake_stage(job, manifest, step, fold, budget, release=None, report=None, **options):
            calls.append((step, fold, options))
            d = self.root / "stages" / step
            d.mkdir(parents=True, exist_ok=True)
            if step == "prior":
                (d / "DONE.json").write_text(json.dumps({"trellis_precision": {"precision": "int8"}}))
            return d

        with patch.object(fid, "stage_for", side_effect=fake_stage), \
                patch.object(fid, "verify_freeze", return_value="f" * 64):
            lane = fid.run_lane(self.root / "job", self.manifest, "A0", precision="int8", seeds="42")
            every = fid.run_lane(self.root / "job", self.manifest, "ALL")
        self.assertEqual(set(lane), {"prior", "mesh", "glb", "provenance", "turntable", "scope", "labels",
                                     "freeze_sha256", "manifest", "trellis_precision"})
        self.assertEqual([c[0] for c in calls[:4]], ["prior", "refine", "export", "turntable"])
        self.assertEqual(calls[0][2], {"precision": "int8", "seeds": "42"})
        prior = str(self.root / "stages" / "prior" / "prior.ply")
        self.assertEqual(str(calls[1][2]["prior"]), prior)
        self.assertEqual(calls[1][2]["recipe"], "b3_ls_e")
        self.assertEqual(str(calls[2][2]["mesh"]), lane["mesh"])
        self.assertTrue(lane["scope"].startswith("fold A0: fitted on that fold's training frames only"))
        self.assertTrue(every["scope"].startswith("final_descriptive_all"))
        self.assertEqual((lane["freeze_sha256"], lane["trellis_precision"]), ("f" * 64, {"precision": "int8"}))
        self.assertIn("prior-only", lane["labels"])


class PortabilityTests(unittest.TestCase):
    def test_no_machine_or_capture_specific_paths_in_the_generic_lane(self):
        node = Path(fid.__file__).resolve().parent
        files = [node / "orbit_fidelity.py",
                 *[p for p in (node / "fidelity").rglob("*.py") if "studies" not in p.relative_to(node).parts]]
        forbidden = ["C:" + "\\Users", "C:" + "/Users", "LOCAL" + "APPDATA", "Comfy" + "-Desktop",
                     "output/" + "duck", "output\\\\" + "duck", '"output", "' + 'duck"']
        hits = [(p.name, f) for p in files for f in forbidden if f in p.read_text(encoding="utf-8")]
        self.assertEqual(hits, [])
        self.assertGreater(len(files), 15)


if __name__ == "__main__":
    unittest.main()
"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

TRELLIS.2 BF16 vs INT8-ConvRot: same pipeline, same conditioning images, same seeds, only the checkpoint changes.

Precision is a first-class option of the generic fid_trellis_prior.py (--precision int8|bf16; bf16 adds the worker
args --reserve-vram 3.5 and verifies its own sha256; run.json / prior_report.json / DONE.json record it). This wrapper
only adds matched inputs: --seed-inputs REF copies REF's gen/selection.json and view_set_*/cond_*.png into
<fold><tag>/gen first so both precisions condition on byte-identical images.

  fid_trellis_precision.py --duck-workspace DIR --seed-inputs A0 --fold A0 --tag _bf16 --precision bf16 --sets 0 --seeds 42
  fid_trellis_precision.py --duck-workspace DIR --fold A0 --tag _int8rep --precision int8      # run-to-run control
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
import fid_trellis_prior as P  # noqa: E402


def pop_flag(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def peek_flag(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def seed_inputs(ref_fold, fold, tag):
    src, dst = P.CAND / ref_fold / "gen", P.CAND / f"{fold}{tag}" / "gen"
    if not src.is_dir():
        raise SystemExit(f"--seed-inputs: {src} does not exist (run fid_trellis_prior.py --fold {ref_fold} first)")
    for f in list(src.glob("selection.json")) + list(src.glob("view_set_*/cond_*.png")):
        out = dst / f.relative_to(src)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)


def main():
    ref = pop_flag("--seed-inputs")
    if ref:
        fold, tag = peek_flag("--fold"), peek_flag("--tag", "")
        if not fold or "," in fold:
            raise SystemExit("--seed-inputs needs exactly one --fold")
        P.parent_imports()
        seed_inputs(ref, fold, tag)
    P.main()


if __name__ == "__main__":
    main()
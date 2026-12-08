"""Historical duck study only: locate the private duck workspace that these scripts reproduce.

The duck workspace is never bundled. Pass ``--duck-workspace DIR`` (the ComfyUI directory that holds
``output/duck/consensus``) or set ``OPENCAMERA3D_DUCK_WORKSPACE``. Generic modules (fid_common & co.) additionally need
``FID_CAPTURE_MANIFEST`` pointing at a duck manifest built by ``duck_manifest.py`` whose ``work_dir`` is the duck
study's fidelity directory. Nothing here is used by the generic lane.
"""
import os
import sys
from pathlib import Path

ENV = "OPENCAMERA3D_DUCK_WORKSPACE"
FIDELITY_DIR = Path(__file__).resolve().parents[2]
if str(FIDELITY_DIR) not in sys.path:
    sys.path.insert(0, str(FIDELITY_DIR))


def _workspace():
    argv = sys.argv
    for k, a in enumerate(argv):
        if a == "--duck-workspace" and k + 1 < len(argv):
            value = argv[k + 1]
            del argv[k:k + 2]
            return Path(value)
        if a.startswith("--duck-workspace="):
            del argv[k]
            return Path(a.split("=", 1)[1])
    if os.environ.get(ENV):
        return Path(os.environ[ENV])
    raise SystemExit(f"This script reproduces the historical duck study only. Pass --duck-workspace DIR or set {ENV} "
                     "to the ComfyUI directory that contains output/duck/consensus.")


WORKSPACE = _workspace().expanduser().resolve()
ROOT = WORKSPACE
CON = WORKSPACE / "output" / "duck" / "consensus"
FID = CON / "fidelity"
if not (CON / "poses" / "poses.json").is_file():
    raise SystemExit(f"No duck study at {CON} (poses/poses.json missing)")
_ingest = sorted(p for p in (CON / "ingest").glob("*") if (p / "frames").is_dir())
FRAMES = _ingest[0] / "frames" if _ingest else CON / "ingest" / "frames"
POSTERIOR = CON / "posterior-final-descriptive" / "posterior.glb"
PRIOR = CON / "pilot_corrected" / "consensus.glb"
os.environ.setdefault(ENV, str(WORKSPACE))

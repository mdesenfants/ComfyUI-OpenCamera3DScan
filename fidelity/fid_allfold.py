"""'ALL' pseudo-fold for the final descriptive build: every registered frame with a usable mask is a training
frame and nothing is held out. Scores against it are in-sample and are never reported as held-out evidence.

fid_allfold.py hull   # carve the all-frame hull to candidates/final/hull_ALL.ply (same carve settings as the fold hulls)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, Rig, hull_path, jdump  # noqa: E402

ALL_HULL = hull_path("ALL")


def train_frames(rig):
    return [int(i) for i in rig.usable()]


def inject(folds, rig=None):
    """Adds folds['folds']['ALL'] in memory (folds.json on disk is frozen and never rewritten)."""
    rig = rig or Rig()
    folds["folds"]["ALL"] = dict(
        kind="final_descriptive_all", train_frames=train_frames(rig), test_frames=[], test_frames_all_stride1=[],
        buffer_frames=[], note="in-sample: every registered frame trains the final build; no held-out claim")
    return folds


def build_hull(half=None):
    from fid_hull import hull_for
    folds = json.load(open(BENCH / "folds.json"))
    rig = Rig()
    frames = train_frames(rig)
    m, occ, used, info, box = hull_for(rig, frames, folds, half)
    ALL_HULL.parent.mkdir(parents=True, exist_ok=True)
    m.export(ALL_HULL)
    jdump(dict(frames=used, vertices=len(m.vertices), watertight=bool(m.is_watertight), plane=info, box=box,
               bounds=m.bounds.tolist()), ALL_HULL.with_suffix(".json"))
    print("ALL hull", used, len(m.vertices), m.is_watertight)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hull"])
    ap.add_argument("--half", type=float, default=None)
    build_hull(ap.parse_args().half)

# Historical study: the prepared duck lane

This folder keeps the code that produced the original rubber-duck study for provenance only.
It is **not** part of the ComfyUI package, is not imported by any node, and is not run by the test suite
(`python -m unittest discover -s tests` only discovers the top-level `tests` folder).

## What is here

| Path | Purpose at the time |
|---|---|
| `orbit_production.py` | Frozen production schedule, fold freeze and evidence chain for one prepared capture |
| `orbit_mask_observer.py` | Mask observer with a duck-colour identity cue (saturated yellow vs. a warm table) |
| `orbit_bill.py` | Duck-bill appearance proxy used by the historical fold scores |
| `orbit_fold_eval.py`, `orbit_control_score.py` | Per-fold gauges and hull/consensus controls for that study |
| `orbit_dataset.py` | Original dataset transfer, including the duck fit-bundle guard |
| `scripts/` | Pose recovery, observer generation, review and summary scripts bound to that workspace layout |
| `tests/` | The tests these modules had when they were live |
| `workflows/orbit_observe_fit.json` | Graph for the experimental per-capture surfel fit on the duck fit bundle |

## Why it is not generic

- These modules assume a workspace layout (`android/evidence/duck/...`, `output/duck/consensus/...`) and file
  hashes from one private capture, which is not distributed.
- The mask cue, bill proxy and anatomical annotations are specific to that object. Applying them to another
  capture would silently inherit duck assumptions.
- They import each other by bare module name, so they only resolve if this folder is placed on `sys.path`.
- Absolute paths in `workflows/*.json` and in the evidence JSON under `docs/studies/duck/evidence/` were replaced
  with `<workspace>/`, meaning the ComfyUI folder the study ran in.

The generic replacements live at the repository root: `orbit_generic_masks.py` (class-agnostic masks),
`orbit_consensus.py` (config-driven batch lane), `orbit_frames.py` / `orbit_settings.py` (shared helpers and the
frozen production schedule), and the `fidelity/` package. See `docs/studies/duck/` for the published historical
numbers; treat them as one case study, not as a benchmark for other objects.

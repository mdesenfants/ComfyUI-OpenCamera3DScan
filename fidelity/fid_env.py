"""Runtime locations for the fidelity scripts: the package root (orbit_batch, opencamera_config) and the GPU lock.

Every interpreter, model and lock location comes from opencamera_config (OPENCAMERA3D_CONFIG or
opencamera3d.local.json); nothing machine-specific is hard-coded here. See docs/INSTALL.md and docs/FIDELITY.md.
"""
import sys
from pathlib import Path

FIDELITY_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = FIDELITY_DIR.parent
for _p in (str(FIDELITY_DIR), str(PACKAGE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from opencamera_config import ConfigError, load_config  # noqa: E402,F401


def config():
    return load_config()


def gpu_lock(wait_seconds=14400):
    """Context manager holding the shared CUDA0 lock (one heavy GPU job at a time; never broken, only waited on)."""
    from orbit_batch import exclusive
    return exclusive(config().gpu_lock, wait_seconds=wait_seconds)


def gpu_cap_mib():
    return config().gpu_cap_mib


def require_model(key, sub=None, what=None):
    """Configured model path (optionally a file below it), raising ConfigError that names models.<key>."""
    cfg = config()
    base = cfg.model(key)
    if sub is None:
        return base
    p = base / sub
    if not p.exists():
        raise ConfigError(f"Missing {what or sub} at {p} (below models.{key} = {base}). Set models.{key} in "
                          f"{cfg.where()} or place the file there (docs/INSTALL.md section 4, docs/FIDELITY.md).")
    return p

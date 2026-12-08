"""Portable runtime configuration: where interpreters, model files and ComfyUI live.

Nothing here downloads, installs or accepts licence terms. Every location is either configured explicitly or derived
from the workspace (the ComfyUI user directory that holds ``runtime/``). A missing file fails with the config key to
set, never by falling back to another model or interpreter.

Resolution order for the configuration file:
  1. ``OPENCAMERA3D_CONFIG`` (path to a JSON file)
  2. ``opencamera3d.local.json`` next to this module (ignored by git)
  3. ``orbit_workspace.json`` next to this module (legacy pointer: ``{"workspace": ...}``)
The workspace defaults to ``OPENCAMERA3D_WORKSPACE`` or, for a clone inside ``ComfyUI/custom_nodes/<repo>``, the
ComfyUI directory two levels up. See ``opencamera3d.example.json`` for every key.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

NODE = Path(__file__).resolve().parent
CONFIG_ENV = "OPENCAMERA3D_CONFIG"
WORKSPACE_ENV = "OPENCAMERA3D_WORKSPACE"
LOCAL_NAME = "opencamera3d.local.json"
LEGACY_NAME = "orbit_workspace.json"
DEFAULT_CAP_MIB = 11776


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _venv_exe(venv: Path, name: str) -> Path:
    return venv / (f"Scripts/{name}.exe" if os.name == "nt" else f"bin/{name}")


# key -> (description, default relative to the workspace or None when there is no safe default)
PYTHONS = {
    "da3": ("Depth Anything 3 / fidelity scripts environment (torch, open3d, trimesh)", "runtime/da3-venv"),
    "mitsuba": ("Mitsuba 3 inverse-rendering environment", "runtime/mitsuba-venv"),
    "isolation": ("CPU ONNX environment for BiRefNet and the palm detector", "runtime/isolation-venv"),
    "comfy": ("Python of the ComfyUI install that provides comfy_extras.nodes_trellis2", None),
}
MODELS = {
    "birefnet_onnx": ("BiRefNet general ONNX foreground model", "runtime/models/birefnet-general.onnx"),
    "palm_onnx": ("OpenCV Zoo MediaPipe palm detector (2023feb)",
                  "runtime/models/palm_detection_mediapipe_2023feb.onnx"),
    "sam2_runtime": ("SAM 2 runtime directory (vendor/, extras/, sam2.1_hiera_tiny.pt)", "runtime/sam2-observer"),
    "da3_small": ("Depth Anything 3 DA3-SMALL model directory", "runtime/models/DA3-SMALL"),
    "comfy_models": ("ComfyUI models directory holding the TRELLIS.2 and MoGe files", None),
    "fidelity_third_party": ("Fidelity estimator source checkouts (MoGe/, utils3d-moge/, StableNormal/)",
                             "runtime/fidelity-third-party"),
    "twodgs_runtime": ("Optional research-only 2DGS runtime (WSL)", "runtime/2dgs"),
}
# Missing optional locations are reported by --check but do not fail it.
OPTIONAL = {"sam2_runtime", "twodgs_runtime"}


class ConfigError(FileNotFoundError):
    pass


class Config:
    def __init__(self, data: dict | None = None, source: str | None = None):
        self.data = dict(data or {})
        self.source = source
        ws = self.data.get("workspace") or os.environ.get(WORKSPACE_ENV) or NODE.parents[1]
        self.workspace = Path(ws).expanduser().resolve()

    def _path(self, value) -> Path:
        p = Path(str(value)).expanduser()
        return p if p.is_absolute() else (self.workspace / p)

    def python(self, key: str, must_exist: bool = True) -> Path:
        if key not in PYTHONS:
            raise KeyError(key)
        value = (self.data.get("python") or {}).get(key)
        if value:
            path = self._path(value)
        elif key == "comfy":
            path = Path(sys.executable)
        else:
            path = _venv_python(self.workspace / PYTHONS[key][1])
        if must_exist and not path.is_file():
            raise ConfigError(f"Missing {PYTHONS[key][0]} interpreter at {path}. Set python.{key} in "
                              f"{self.where()} or install it (docs/INSTALL.md).")
        return path

    def executable(self, key: str, name: str, must_exist: bool = True) -> Path:
        path = _venv_exe(self.python(key, must_exist).parent.parent, name)
        if must_exist and not path.is_file():
            raise ConfigError(f"Missing {name} next to python.{key} ({path}).")
        return path

    def model(self, key: str, must_exist: bool = True) -> Path:
        if key not in MODELS:
            raise KeyError(key)
        value = (self.data.get("models") or {}).get(key)
        if value:
            path = self._path(value)
        elif key == "comfy_models":
            path = self.comfy_root(must_exist) / "models"
        else:
            path = self.workspace / MODELS[key][1]
        if must_exist and not path.exists():
            raise ConfigError(f"Missing {MODELS[key][0]} at {path}. Set models.{key} in {self.where()}; "
                              "obtain the file yourself under its own licence (docs/INSTALL.md, section 4).")
        return path

    def comfy_root(self, must_exist: bool = True) -> Path:
        value = self.data.get("comfy_root")
        if value:
            path = self._path(value)
        else:
            mod = sys.modules.get("comfy")
            # ComfyUI's comfy/ is a namespace package (no __init__.py, __file__ is None), so use __path__.
            where = list(getattr(mod, "__path__", None) or []) if mod is not None else []
            path = Path(where[0]).resolve().parent if where else self.workspace
        if must_exist and not (path / "comfy" / "model_management.py").is_file():
            raise ConfigError(f"No ComfyUI source tree (comfy/model_management.py) at {path}. "
                              f"Set comfy_root in {self.where()}.")
        return path

    def output_root(self) -> Path:
        value = self.data.get("output_root")
        return self._path(value) if value else self.workspace / "output" / "opencamera3d"

    @property
    def gpu_cap_mib(self) -> int:
        return int((self.data.get("gpu") or {}).get("cap_mib", DEFAULT_CAP_MIB))

    @property
    def gpu_lock(self) -> Path:
        value = (self.data.get("gpu") or {}).get("lock_file")
        return Path(value) if value else Path(tempfile.gettempdir()) / "comfy-opencamera-consensus-cuda0.lock"

    def where(self) -> str:
        return self.source or f"{CONFIG_ENV} or {NODE / LOCAL_NAME}"

    def describe(self) -> dict:
        """Resolved locations and whether each exists. Used by `python -m opencamera_config --check`."""
        out = {"workspace": str(self.workspace), "config": self.where(), "python": {}, "models": {}}
        for k in PYTHONS:
            p = self.python(k, must_exist=False)
            out["python"][k] = {"path": str(p), "exists": p.is_file()}
        for k in MODELS:
            try:
                p = self.model(k, must_exist=False)
                out["models"][k] = {"path": str(p), "exists": p.exists()}
            except ConfigError as exc:
                out["models"][k] = {"path": None, "exists": False, "error": str(exc)}
        return out


def load_config(path: str | os.PathLike | None = None) -> Config:
    candidates = [Path(path)] if path else []
    if not candidates and os.environ.get(CONFIG_ENV):
        candidates.append(Path(os.environ[CONFIG_ENV]))
    candidates += [NODE / LOCAL_NAME, NODE / LEGACY_NAME]
    for c in candidates:
        if c.is_file():
            data = json.loads(c.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"{c} must contain a JSON object")
            return Config(data, str(c))
        if path or (c == candidates[0] and os.environ.get(CONFIG_ENV)):
            raise ConfigError(f"Configuration file {c} does not exist")
    return Config({}, None)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print resolved OpenCamera3DScan runtime locations")
    ap.add_argument("--config")
    ap.add_argument("--check", action="store_true", help="exit 1 when a required location is missing")
    a = ap.parse_args()
    d = load_config(a.config).describe()
    print(json.dumps(d, indent=2))
    if a.check:
        missing = [n for k in ("python", "models") for n, v in d[k].items() if not v["exists"]]
        for n in missing:
            print(f"{'optional' if n in OPTIONAL else 'MISSING'}: {n}", file=sys.stderr)
        if any(n not in OPTIONAL for n in missing):
            sys.exit(1)

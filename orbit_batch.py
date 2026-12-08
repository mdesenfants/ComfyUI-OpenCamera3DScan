"""Content-addressed, restartable execution of local orbit observers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     delete=False) as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


@contextlib.contextmanager
def exclusive(path: Path, wait_seconds: float = 0):
    """Kernel lock: a crashed process releases ownership without deleting a lock file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (PermissionError, BlockingIOError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        yield


def gpu_lock_path() -> Path:
    """The shared CUDA0 lock used by every heavy job; ``gpu.lock_file`` in the config overrides the default."""
    from opencamera_config import load_config
    return load_config().gpu_lock


def gpu_mib() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=8, check=True)
    return int(result.stdout.strip())


@dataclass(frozen=True)
class Stage:
    name: str
    script: Path
    args: tuple[str, ...]
    inputs: tuple[Path, ...]
    products: tuple[str, ...]
    strategy: str
    gpu: bool = False


def outputs(folder: Path, names) -> dict:
    result = {}
    for name in names:
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError(f"Output outside stage: {name}")
        if path.is_dir():
            files = sorted(x for x in path.rglob("*") if x.is_file())
            if not files:
                raise ValueError(f"Empty stage directory: {path}")
        else:
            files = [path]
        for item in files:
            if not item.resolve().is_relative_to(folder.resolve()) or item.stat().st_size == 0:
                raise ValueError(f"Invalid stage product: {item}")
            result[item.relative_to(folder).as_posix()] = digest(item)
    return result


def run_stage(job: Path, stage: Stage, python: Path, cap: int, config: dict) -> dict:
    if not 1024 <= cap <= 11776:
        raise ValueError("Whole-device budget must be 1024..11776 MiB")
    spec = {"name": stage.name, "script": digest(stage.script),
            "runner": digest(Path(__file__)), "args": stage.args,
            "inputs": {str(p): digest(p) for p in stage.inputs},
            "python": str(python), "strategy": stage.strategy, "config": config,
            "budget_mib": cap}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    folder = (job / stage.name / key).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "stage.json"
    with exclusive(folder / "run.lock"):
        if record.is_file():
            previous = json.loads(record.read_text(encoding="utf-8"))
            if previous["status"] == "complete":
                actual = outputs(folder, stage.products)
                if actual != previous["outputs"]:
                    raise ValueError(f"Cached {stage.name} output hash mismatch; quarantine the damaged cache")
                return {**previous, "cache_hit": True, "directory": str(folder)}
        data = {"status": "running", "key": key, "spec": spec, "directory": str(folder)}
        write_json(record, data)
        started = time.monotonic()
        peak = None
        gpu_lock = gpu_lock_path()
        try:
            with exclusive(gpu_lock, 12*3600) if stage.gpu else contextlib.nullcontext():
                admitted=time.monotonic()
                data["gpu_queue_seconds"]=round(admitted-started,3) if stage.gpu else 0
                if stage.gpu and gpu_mib() >= cap:
                    raise RuntimeError("Whole-device VRAM budget already exhausted")
                cmd = [str(python), str(stage.script), *stage.args, "--stage-dir", str(folder)]
                with (folder / "worker.log").open("a", encoding="utf-8") as log, \
                     (folder / "memory.csv").open("a", encoding="ascii") as memory:
                    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        while True:
                            try:
                                used = gpu_mib()
                            except (OSError, ValueError, subprocess.SubprocessError):
                                if stage.gpu:
                                    raise
                                used = None
                            if used is not None:
                                peak = max(peak or 0, used)
                                memory.write(f"{time.monotonic()-started:.3f},{used}\n")
                                memory.flush()
                                if stage.gpu and used > cap:
                                    raise RuntimeError(f"Whole-device VRAM reached {used} MiB > {cap}")
                            try:
                                code = proc.wait(timeout=0.5 if stage.gpu else 3)
                                break
                            except subprocess.TimeoutExpired:
                                pass
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                            proc.wait()
                    if code:
                        raise RuntimeError(f"{stage.name} failed ({code}); see {folder / 'worker.log'}")
                data.update(status="complete",worker_seconds=round(time.monotonic()-admitted,3),
                            outputs=outputs(folder, stage.products))
        except BaseException as exc:
            data.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=str(exc))
            raise
        finally:
            data.update(seconds=round(time.monotonic() - started, 3), peak_device_sample_mib=peak,
                        release="Worker exited. No other application's models were unloaded.")
            write_json(record, data)
        return {**data, "cache_hit": False}

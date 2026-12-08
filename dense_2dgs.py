"""DA3 COLMAP conversion and official 2DGS/TSDF orchestration."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


COLMAP_MODEL_FILES = {
    "cameras.bin",
    "images.bin",
    "points3D.bin",
    "cameras.txt",
    "images.txt",
    "points3D.txt",
}


def build_da3_colmap_command(
    executable: str,
    input_dir: Path,
    export_dir: Path,
    model_dir: str,
    process_res: int = 504,
    num_max_points: int = 300_000,
) -> list[str]:
    if process_res < 336 or process_res > 1024:
        raise ValueError(f"DA3 process_res must be 336..1024, received {process_res}")
    if num_max_points < 50_000 or num_max_points > 1_000_000:
        raise ValueError(
            f"DA3 num_max_points must be 50000..1000000, received {num_max_points}"
        )
    return [
        executable,
        "auto",
        str(input_dir),
        "--model-dir",
        model_dir,
        "--export-format",
        "colmap",
        "--export-dir",
        str(export_dir),
        "--device",
        "cuda",
        "--process-res",
        str(process_res),
        "--process-res-method",
        "upper_bound_resize",
        "--num-max-points",
        str(num_max_points),
        "--conf-thresh-percentile",
        "92.0",
        "--no-show-cameras",
        "--auto-cleanup",
    ]


def prepare_2dgs_dataset(
    da3_export_dir: Path,
    staged_frames_dir: Path,
    destination: Path,
) -> dict[str, object]:
    da3_export_dir = da3_export_dir.resolve()
    staged_frames_dir = staged_frames_dir.resolve()
    destination = destination.resolve()
    model_files = [path for path in da3_export_dir.iterdir() if path.name in COLMAP_MODEL_FILES]
    if not model_files:
        raise RuntimeError(
            f"DA3 COLMAP export contains no cameras/images/points3D model under {da3_export_dir}"
        )
    binary = all((da3_export_dir / f"{name}.bin").is_file() for name in ("cameras", "images", "points3D"))
    text = all((da3_export_dir / f"{name}.txt").is_file() for name in ("cameras", "images", "points3D"))
    if not binary and not text:
        raise RuntimeError("DA3 COLMAP export must contain a complete binary or text camera model")
    images = sorted(
        [
            path
            for path in staged_frames_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ],
        key=lambda path: path.name.casefold(),
    )
    if len(images) < 2:
        raise RuntimeError("2DGS needs at least two COLMAP-linked staged frames")

    sparse = destination / "sparse" / "0"
    image_destination = destination / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    image_destination.mkdir(parents=True, exist_ok=True)
    for stale in image_destination.iterdir():
        if stale.is_file():
            stale.unlink()
    for stale in sparse.iterdir():
        if stale.is_file():
            stale.unlink()
    for image in images:
        shutil.copy2(image, image_destination / image.name)
    copied_model = []
    for source in model_files:
        target = sparse / source.name
        shutil.copy2(source, target)
        copied_model.append(target.name)
    return {
        "dataset": str(destination),
        "image_count": len(images),
        "model_format": "binary" if binary else "text",
        "model_files": sorted(copied_model),
    }


def windows_to_wsl(path: Path) -> str:
    resolved = str(path.resolve())
    if len(resolved) >= 2 and resolved[1] == ":":
        return f"/mnt/{resolved[0].lower()}{resolved[2:].replace(chr(92), '/')}"
    return resolved.replace(chr(92), "/")


def build_2dgs_commands(
    runtime_root: Path,
    repository: Path,
    dataset: Path,
    model_dir: Path,
    iterations: int = 10_000,
    resolution: int = 2,
    mesh_resolution: int = 768,
    unbounded: bool = True,
) -> tuple[list[str], list[str]]:
    if iterations < 100 or iterations > 30_000:
        raise ValueError("2DGS iterations must be 100..30000")
    if resolution < 1 or resolution > 8:
        raise ValueError("2DGS image resolution divisor must be 1..8")
    if mesh_resolution < 512 or mesh_resolution > 1536 or mesh_resolution % 512:
        raise ValueError("2DGS unbounded mesh_resolution must be a 512 multiple from 512..1536")
    if not repository.name:
        raise ValueError("2DGS repository path is blank")
    repo_wsl = windows_to_wsl(repository)
    dataset_wsl = windows_to_wsl(dataset)
    model_wsl = windows_to_wsl(model_dir)
    command_prefix = ["wsl.exe", "-d", "Ubuntu-22.04", "--", "bash"]
    runner = Path(__file__).resolve().parent / "run_2dgs_wsl.sh"
    runner_wsl = windows_to_wsl(runner)
    return (
        [
            *command_prefix,
            runner_wsl,
            windows_to_wsl(runtime_root),
            repo_wsl,
            dataset_wsl,
            model_wsl,
            "train",
            str(iterations),
            str(resolution),
            str(mesh_resolution),
        ],
        [
            *command_prefix,
            runner_wsl,
            windows_to_wsl(runtime_root),
            repo_wsl,
            dataset_wsl,
            model_wsl,
            "render",
            str(iterations),
            str(resolution),
            str(mesh_resolution),
        ],
    )


def run_2dgs_training_and_mesh(
    train_command: list[str],
    render_command: list[str],
    model_dir: Path,
    timeout_seconds: int = 7200,
) -> tuple[Path, dict[str, object]]:
    if timeout_seconds < 60:
        raise ValueError("2DGS timeout must be at least 60 seconds")
    completed = subprocess.run(
        train_command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[-5000:]
        raise RuntimeError(f"2DGS training failed with exit {completed.returncode}: {detail}")
    completed = subprocess.run(
        render_command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[-5000:]
        raise RuntimeError(f"2DGS TSDF rendering failed with exit {completed.returncode}: {detail}")
    candidates = sorted(
        list((model_dir / "train").glob("*ours_*/*post.ply"))
        + list((model_dir / "train").glob("*ours_*/fuse*.ply")),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    candidates = [
        path for path in candidates if path.is_file() and path.stat().st_size > 0
    ]
    if not candidates:
        raise RuntimeError(f"2DGS completed without a non-empty TSDF mesh below {model_dir / 'train'}")
    final = candidates[0]
    return final, {
        "solver": "official 2DGS",
        "mesh": str(final),
        "train_command": train_command,
        "render_command": render_command,
    }


def write_dense_solver_manifest(path: Path, payload: dict[str, object]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return str(path)

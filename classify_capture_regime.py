#!/usr/bin/env python3
"""Cluster-snap capture classifier with explicit data provenance and validation."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASSES = ["turntable", "orbit", "interior_sweep", "exterior_walk"]
FEATURE_NAMES = [
    "duration_sec",
    "net_yaw_deg",
    "peak_gyro_deg",
    "gyro_rms",
    "dominant_axis_ratio",
    "tilt_std_deg",
    "tilt_p95_deg",
    "accel_shake_mean",
    "accel_shake_p95",
    "border_flow_px",
    "center_flow_px",
    "border_to_center_flow_ratio",
    "loop_closure_matches",
    "mean_luma",
    "luma_std",
]


class ClusterSnapClassifier:
    """Regularized sub-cluster prototype classifier with calibrated OOD distance."""

    def __init__(self, classes: list[str], subclusters_per_class: int = 3, temperature: float = 12.0):
        self.classes = [str(item) for item in classes]
        self.k_per_class = max(1, int(subclusters_per_class))
        self.temperature = float(temperature)
        self.prototypes: list[dict[str, Any]] = []
        self.ood_threshold = 2.5

    def _validate_X(self, X: np.ndarray) -> np.ndarray:
        array = np.asarray(X, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError("Classifier features must be a non-empty two-dimensional array")
        if not np.all(np.isfinite(array)):
            raise ValueError("Classifier features contain NaN or infinity")
        return array

    @staticmethod
    def _kmeans(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(42)
        k = min(max(1, k), len(X))
        centers = X[rng.choice(len(X), k, replace=False)].copy()
        labels = np.zeros(len(X), dtype=int)
        for _ in range(40):
            distances = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(distances, axis=1)
            for cluster in range(k):
                members = X[new_labels == cluster]
                if len(members):
                    centers[cluster] = members.mean(axis=0)
            if np.array_equal(labels, new_labels):
                labels = new_labels
                break
            labels = new_labels
        return centers, labels

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClusterSnapClassifier":
        X = self._validate_X(X)
        labels = np.asarray(y, dtype=str)
        if len(X) != len(labels):
            raise ValueError("Feature and label counts differ")
        present = [label for label in self.classes if np.any(labels == label)]
        unknown = sorted(set(labels) - set(self.classes))
        if unknown:
            raise ValueError(f"Unknown training labels: {', '.join(unknown)}")
        if not present:
            raise ValueError("Training data has no supported capture labels")
        self.classes_ = np.asarray(present)
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-6)
        normalized = (X - self.mu) / self.sd
        self.prototypes = []
        for label in self.classes_:
            class_rows = normalized[labels == label]
            centers, assignments = self._kmeans(class_rows, self.k_per_class)
            for cluster in range(len(centers)):
                members = class_rows[assignments == cluster]
                variance = np.var(members, axis=0) + 0.25 if len(members) > 1 else np.ones(normalized.shape[1])
                self.prototypes.append(
                    {
                        "class": str(label),
                        "cluster_id": f"{label}::c{cluster}",
                        "center": centers[cluster],
                        "inv_var": 1.0 / np.maximum(variance, 1e-6),
                        "count": int(len(members)),
                    }
                )
        nearest_training = np.min(self._cluster_distances(X), axis=1) ** 0.5
        self.ood_threshold = max(
            2.5,
            float(np.percentile(nearest_training, 95)) + 1.0 if len(nearest_training) else 2.5,
        )
        return self

    def _cluster_distances(self, X: np.ndarray) -> np.ndarray:
        if not self.prototypes:
            raise RuntimeError("Classifier must be fitted before prediction")
        X = self._validate_X(X)
        if X.shape[1] != len(self.mu):
            raise ValueError(f"Expected {len(self.mu)} classifier features, received {X.shape[1]}")
        normalized = (X - self.mu) / self.sd
        distances = np.empty((len(X), len(self.prototypes)), dtype=np.float64)
        for index, prototype in enumerate(self.prototypes):
            delta = normalized - prototype["center"][None, :]
            distances[:, index] = np.mean((delta * delta) * prototype["inv_var"][None, :], axis=1)
        return distances

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        distances = self._cluster_distances(X)
        class_distances = np.full((len(X), len(self.classes_)), np.inf, dtype=np.float64)
        for class_index, label in enumerate(self.classes_):
            columns = [i for i, item in enumerate(self.prototypes) if item["class"] == label]
            if columns:
                class_distances[:, class_index] = np.min(distances[:, columns], axis=1)
        logits = -class_distances * (self.temperature / 4.0)
        logits -= np.max(logits, axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities[class_distances == np.inf] = 0.0
        return probabilities / np.sum(probabilities, axis=1, keepdims=True)

    def predict_with_snap(self, X: np.ndarray) -> list[dict[str, Any]]:
        X = self._validate_X(X)
        distances = self._cluster_distances(X)
        probabilities = self.predict_proba(X)
        result = []
        for row in range(len(X)):
            cluster = int(np.argmin(distances[row]))
            predicted_index = int(np.argmax(probabilities[row]))
            distance = float(np.sqrt(distances[row, cluster]))
            result.append(
                {
                    "predicted_regime": str(self.classes_[predicted_index]),
                    "snapped_cluster": self.prototypes[cluster]["cluster_id"],
                    "cluster_distance": round(distance, 6),
                    "ood_threshold": round(float(self.ood_threshold), 6),
                    "ood_warning": bool(distance > self.ood_threshold),
                    "confidence": round(float(probabilities[row, predicted_index]), 6),
                    "probabilities": {
                        str(label): round(float(probability), 6)
                        for label, probability in zip(self.classes_, probabilities[row])
                    },
                }
            )
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def extract_features(capture_path: Path, n_samples: int = 10) -> dict[str, float]:
    from extract_orbit_keyframes import align_sensor_samples, estimate_gravity_tilt_deg, resolve_capture

    capture = resolve_capture(Path(capture_path))
    duration = max(1e-3, float((capture.frame_t_ns[-1] - capture.frame_t_ns[0]) * 1e-9))
    tilt, shake = estimate_gravity_tilt_deg(capture.accel_xyz)
    gyro_shake = align_sensor_samples(
        capture.gyro_t_ns, capture.accel_t_ns, shake[:, None].repeat(3, axis=1)
    )[:, 0]
    stationary = (gyro_shake <= np.percentile(gyro_shake, 10)) & (
        np.linalg.norm(capture.gyro_xyz, axis=1) < 0.05
    )
    bias = np.median(capture.gyro_xyz[stationary], axis=0) if np.sum(stationary) >= 5 else np.zeros(3)
    clean_gyro = capture.gyro_xyz - bias
    dt = np.diff(capture.gyro_t_ns, prepend=capture.gyro_t_ns[0]) * 1e-9
    dt[0] = 0.0
    angles = np.cumsum(clean_gyro * dt[:, None], axis=0) * 180.0 / np.pi
    end = np.abs(angles[-1])
    net_yaw = float(np.max(end))

    reader = capture.open_reader()
    grays: list[np.ndarray] = []
    lumas: list[float] = []
    try:
        count = min(reader.frame_count, len(capture.frame_t_ns), max(1, int(n_samples)))
        indices = np.unique(np.linspace(0, reader.frame_count - 1, count, dtype=int))
        for index in indices:
            frame = reader.read(int(index))
            scale = min(1.0, 320.0 / max(frame.shape[:2]))
            small = cv2.resize(
                frame,
                (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            grays.append(gray)
            lumas.append(float(np.mean(gray)))
    finally:
        reader.close()

    border_flows: list[float] = []
    center_flows: list[float] = []
    for first, second in zip(grays, grays[1:]):
        if first.shape != second.shape:
            continue
        height, width = first.shape
        center_mask = np.zeros((height, width), dtype=np.uint8)
        center_mask[int(height * 0.2) : int(height * 0.8), int(width * 0.2) : int(width * 0.8)] = 255
        for mask, bucket in ((cv2.bitwise_not(center_mask), border_flows), (center_mask, center_flows)):
            points = cv2.goodFeaturesToTrack(first, 80, 0.01, 6, mask=mask)
            if points is None or len(points) < 4:
                continue
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None)
            good = status.reshape(-1) == 1
            if np.any(good):
                bucket.append(float(np.median(np.linalg.norm(nxt[good, 0, :] - points[good, 0, :], axis=1))))
    border_flow = float(np.mean(border_flows)) if border_flows else 0.0
    center_flow = float(np.mean(center_flows)) if center_flows else 0.0

    loop_matches = 0.0
    if len(grays) >= 2:
        orb = cv2.ORB_create(nfeatures=400)
        _, first_desc = orb.detectAndCompute(grays[0], None)
        _, last_desc = orb.detectAndCompute(grays[-1], None)
        if first_desc is not None and last_desc is not None:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            loop_matches = float(sum(match.distance < 45 for match in matcher.match(first_desc, last_desc)))

    return {
        "duration_sec": duration,
        "net_yaw_deg": net_yaw,
        "peak_gyro_deg": float(np.max(np.abs(angles))),
        "gyro_rms": float(np.sqrt(np.mean(np.sum(clean_gyro * clean_gyro, axis=1)))),
        "dominant_axis_ratio": float(net_yaw / (np.sum(end) + 1e-6)),
        "tilt_std_deg": float(np.std(tilt)),
        "tilt_p95_deg": float(np.percentile(tilt, 95)),
        "accel_shake_mean": float(np.mean(shake)),
        "accel_shake_p95": float(np.percentile(shake, 95)),
        "border_flow_px": border_flow,
        "center_flow_px": center_flow,
        "border_to_center_flow_ratio": float(border_flow / (center_flow + 0.1)),
        "loop_closure_matches": loop_matches,
        "mean_luma": float(np.mean(lumas)) if lumas else 0.0,
        "luma_std": float(np.std(lumas)) if lumas else 0.0,
    }


def _synthetic_row(rng: np.random.Generator, label: str, index: int) -> dict[str, Any]:
    group = index % 3
    duration = rng.uniform(6.0, 45.0)
    yaw = {
        "turntable": rng.uniform(0.5, 22.0),
        "orbit": rng.uniform(305.0, 410.0),
        "interior_sweep": rng.uniform(55.0, 210.0),
        "exterior_walk": rng.uniform(290.0, 460.0),
    }[label]
    if label == "turntable":
        tilt, shake, border, center = rng.uniform(0.1, 3.5), rng.uniform(0.01, 0.3), rng.uniform(0.05, 1.8), rng.uniform(1.8, 16.0)
    elif label == "orbit":
        tilt, shake, border, center = rng.uniform(1.8, 11.0), rng.uniform(0.2, 1.05), rng.uniform(3.0, 18.0), rng.uniform(1.5, 12.0)
    elif label == "interior_sweep":
        tilt, shake, border, center = rng.uniform(5.0, 22.0), rng.uniform(0.2, 0.65), rng.uniform(2.0, 14.0), rng.uniform(1.5, 14.0)
    else:
        tilt, shake, border, center = rng.uniform(9.0, 20.0), rng.uniform(0.55, 1.45), rng.uniform(4.0, 24.0), rng.uniform(3.0, 18.0)
    peak = yaw + rng.uniform(2.0, 35.0)
    values = {
        "duration_sec": duration,
        "net_yaw_deg": yaw,
        "peak_gyro_deg": peak,
        "gyro_rms": (np.radians(yaw) / duration) * rng.uniform(1.05, 1.8),
        "dominant_axis_ratio": rng.uniform(0.35, 0.95),
        "tilt_std_deg": tilt,
        "tilt_p95_deg": tilt * rng.uniform(1.6, 2.4),
        "accel_shake_mean": shake,
        "accel_shake_p95": shake * rng.uniform(2.0, 3.0),
        "border_flow_px": border,
        "center_flow_px": center,
        "border_to_center_flow_ratio": border / (center + 0.1),
        "loop_closure_matches": (
            rng.uniform(14.0, 85.0) if label in {"turntable", "orbit", "exterior_walk"} else rng.uniform(0.0, 11.0)
        ),
        "mean_luma": rng.uniform(45.0, 220.0),
        "luma_std": rng.uniform(3.0, 32.0),
    }
    return {
        "video": f"synthetic_{label}_c{group}_{index:03d}.mp4",
        "label": label,
        "source": "synthetic",
        **{key: float(value) for key, value in values.items()},
    }


def synthetic_rows(samples_per_class: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(42)
    return [
        _synthetic_row(rng, label, index)
        for label in CLASSES
        for index in range(max(1, int(samples_per_class)))
    ]


def write_feature_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["video", "label", "source", *FEATURE_NAMES]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def featurize_dataset(dataset_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for label in CLASSES:
        label_dir = dataset_dir / label
        if not label_dir.exists():
            continue
        captures = sorted(
            [
                path
                for path in label_dir.iterdir()
                if path.suffix.lower() in {".zip", ".mp4", ".mov"} or path.is_dir()
            ],
            key=lambda path: path.name.casefold(),
        )
        for capture in captures:
            rows.append(
                {
                    "video": str(capture),
                    "label": label,
                    "source": "real",
                    **extract_features(capture),
                }
            )
    if not rows:
        raise RuntimeError(
            f"No captures found in {dataset_dir}; expected class folders containing ZIPs, videos, or Sensor Logger folders"
        )
    return rows


def _rows_from_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Feature CSV is empty: {path}")
    for row in rows:
        source = row.get("source", "").strip().lower()
        if not source:
            source = "synthetic" if str(row.get("video", "")).startswith("synthetic_") else "real"
        row["source"] = source
    return rows


def _numeric_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    X = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float64)
    missing = 0
    for row_index, row in enumerate(rows):
        for column, name in enumerate(FEATURE_NAMES):
            try:
                value = float(row.get(name, ""))
            except (TypeError, ValueError):
                value = np.nan
            if not np.isfinite(value):
                missing += 1
            X[row_index, column] = value
    medians = []
    for column in range(X.shape[1]):
        finite = X[:, column][np.isfinite(X[:, column])]
        medians.append(float(np.median(finite)) if len(finite) else 0.0)
    medians_array = np.asarray(medians, dtype=np.float64)
    for column in range(X.shape[1]):
        bad = ~np.isfinite(X[:, column])
        X[bad, column] = medians_array[column]
    labels = np.asarray([str(row.get("label", "")).strip() for row in rows], dtype=str)
    if any(label not in CLASSES for label in labels):
        unknown = ", ".join(sorted(set(labels) - set(CLASSES)))
        raise ValueError(f"Unsupported labels in training CSV: {unknown}")
    return X, labels, medians_array, missing


def _stratified_folds(labels: np.ndarray) -> list[np.ndarray]:
    class_labels = sorted(set(labels))
    minimum = min(sum(labels == item) for item in class_labels)
    splits = min(5, minimum)
    if splits < 2:
        return []
    folds = [list() for _ in range(splits)]
    rng = np.random.default_rng(42)
    for label in class_labels:
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            folds[offset % splits].append(int(index))
    return [np.asarray(fold, dtype=int) for fold in folds]


def train_bundle(
    rows: list[dict[str, Any]],
    training_mode: str = "mixed",
) -> dict[str, Any]:
    if training_mode not in {"real_only", "synthetic", "mixed"}:
        raise ValueError("training_mode must be real_only, synthetic, or mixed")
    rows = list(rows)
    if training_mode == "real_only":
        rows = [row for row in rows if row.get("source") == "real"]
    elif training_mode == "synthetic":
        rows = [row for row in rows if row.get("source") == "synthetic"]
    if not rows:
        raise RuntimeError(f"No {training_mode} rows available for classifier training")

    X, y, medians, missing_count = _numeric_matrix(rows)
    sources = np.asarray([str(row.get("source", "real")) for row in rows])
    real_indices = np.flatnonzero(sources == "real")
    validation_indices = real_indices if training_mode == "mixed" and len(real_indices) else np.arange(len(rows))
    folds = _stratified_folds(y[validation_indices])
    accuracies = []
    fold_reports = []
    for fold_number, local_validation in enumerate(folds):
        validation = validation_indices[local_validation]
        train = np.setdiff1d(np.arange(len(rows)), validation)
        model = ClusterSnapClassifier(CLASSES).fit(X[train], y[train])
        correct = model.predict(X[validation]) == y[validation]
        accuracy = float(np.mean(correct))
        accuracies.append(accuracy)
        fold_reports.append(
            {
                "fold": fold_number + 1,
                "samples": int(len(validation)),
                "class_counts": dict(Counter(y[validation])),
                "accuracy": round(accuracy, 6),
            }
        )
    real_validation = training_mode in {"real_only", "mixed"} and bool(len(real_indices))
    validation_warning = (
        ""
        if real_validation and folds
        else (
            "No honest real-data CV was possible; synthetic-only or singleton-class results are not real-world accuracy."
        )
    )
    model = ClusterSnapClassifier(CLASSES).fit(X, y)
    class_counts = dict(Counter(y))
    source_counts = dict(Counter(sources))
    metadata = {
        "schema_version": 2,
        "training_mode": training_mode,
        "feature_names": list(FEATURE_NAMES),
        "imputation_values": {name: float(value) for name, value in zip(FEATURE_NAMES, medians)},
        "source_counts": source_counts,
        "class_counts": class_counts,
        "missing_nonfinite_values_imputed": int(missing_count),
        "validation": {
            "protocol": "stratified real-holdout CV" if real_validation else "synthetic/insufficient-data CV",
            "real_data": bool(real_validation and folds),
            "folds": fold_reports,
            "accuracy_mean": round(float(np.mean(accuracies)), 6) if accuracies else None,
            "accuracy_std": round(float(np.std(accuracies)), 6) if accuracies else None,
            "warning": validation_warning,
        },
        "ood_threshold": float(model.ood_threshold),
    }
    return {
        "model": model,
        "features": list(FEATURE_NAMES),
        "classes": CLASSES,
        "schema": {
            "version": 2,
            "feature_names": list(FEATURE_NAMES),
            "imputation_values": metadata["imputation_values"],
        },
        "training_metadata": metadata,
    }


def predict_features(
    bundle: dict[str, Any],
    features: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    schema = bundle.get("schema", {})
    names = list(bundle.get("features") or schema.get("feature_names") or FEATURE_NAMES)
    imputation = schema.get("imputation_values", {})
    values, imputed = [], []
    for name in names:
        try:
            value = float(features.get(name, np.nan))
        except (TypeError, ValueError):
            value = np.nan
        if not np.isfinite(value):
            value = float(imputation.get(name, 0.0))
            imputed.append(name)
        values.append(value)
    model = bundle.get("model")
    if model is None:
        raise ValueError("Classifier pickle is missing its model")
    if hasattr(model, "predict_with_snap"):
        diagnosis = model.predict_with_snap(np.asarray([values], dtype=np.float64))[0]
    else:
        probabilities = model.predict_proba(np.asarray([values], dtype=np.float64))[0]
        index = int(np.argmax(probabilities))
        diagnosis = {
            "predicted_regime": str(model.classes_[index]),
            "snapped_cluster": "legacy::unknown",
            "cluster_distance": None,
            "ood_threshold": None,
            "ood_warning": False,
            "confidence": float(probabilities[index]),
            "probabilities": {str(label): float(value) for label, value in zip(model.classes_, probabilities)},
        }
    return diagnosis, imputed


def cmd_bootstrap(args: argparse.Namespace) -> None:
    rows = synthetic_rows(args.samples_per_class)
    write_feature_rows(args.out_csv, rows)
    print(f"Wrote {len(rows)} synthetic rows to {args.out_csv}")


def cmd_featurize(args: argparse.Namespace) -> None:
    rows = featurize_dataset(args.dataset_dir)
    write_feature_rows(args.out_csv, rows)
    print(f"Wrote {len(rows)} real rows to {args.out_csv}")


def cmd_train(args: argparse.Namespace) -> None:
    bundle = train_bundle(_rows_from_csv(args.features_csv), getattr(args, "training_mode", "mixed"))
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    with args.model_out.open("wb") as handle:
        pickle.dump(bundle, handle)
    metadata = bundle["training_metadata"]
    print(json.dumps(metadata, indent=2))
    print(f"Saved schema-aware ClusterSnap model to {args.model_out}")


def cmd_predict(args: argparse.Namespace) -> None:
    with args.model.open("rb") as handle:
        bundle = pickle.load(handle)
    diagnosis, imputed = predict_features(bundle, extract_features(args.video))
    diagnosis["imputed_features"] = imputed
    print(json.dumps({"capture": str(args.video), **diagnosis}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and run the ClusterSnap capture classifier.")
    commands = parser.add_subparsers(dest="command", required=True)
    bootstrap = commands.add_parser("bootstrap")
    bootstrap.add_argument("--out-csv", type=Path, default=Path("features.csv"))
    bootstrap.add_argument("--samples-per-class", type=int, default=150)
    bootstrap.set_defaults(func=cmd_bootstrap)
    featurize = commands.add_parser("featurize")
    featurize.add_argument("dataset_dir", type=Path)
    featurize.add_argument("--out-csv", type=Path, default=Path("features.csv"))
    featurize.set_defaults(func=cmd_featurize)
    train = commands.add_parser("train")
    train.add_argument("features_csv", type=Path)
    train.add_argument("--model-out", type=Path, default=Path("regime_model.pkl"))
    train.add_argument("--training-mode", choices=["real_only", "synthetic", "mixed"], default="mixed")
    train.set_defaults(func=cmd_train)
    predict = commands.add_parser("predict")
    predict.add_argument("video", type=Path)
    predict.add_argument("--model", type=Path, default=Path("regime_model.pkl"))
    predict.set_defaults(func=cmd_predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

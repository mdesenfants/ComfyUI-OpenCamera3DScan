#!/usr/bin/env python3
"""Apply the isolated OpenCamera workflow contract to the imported morning exports."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / "workflows"


def node_input(name: str, type_name: str, *, link=None, widget=True):
    result = {
        "localized_name": name,
        "name": name,
        "type": type_name,
        "link": link,
    }
    if widget:
        result["widget"] = {"name": name}
    return result


def build_unified() -> None:
    path = WORKFLOWS / "unified_video_to_3d.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for link in data["links"]:
        if link[0] == 38:
            link[1], link[2], link[3], link[4], link[5] = 23, 0, 27, 0, "MESH"
        if link[0] == 50:
            link[1], link[2], link[3], link[4], link[5] = 29, 0, 30, 0, "MESH"
    for gate_id, source_id, type_name in ((40, 13, "MODEL"), (41, 14, "CLIP_VISION"), (42, 15, "VAE"), (43, 16, "VAE")):
        for link in data["links"]:
            if link[1] == gate_id:
                link[1], link[2], link[5] = source_id, 0, type_name
    data["nodes"] = [
        node
        for node in data["nodes"]
        if node["type"] != "SaveImage"
        and node["id"] not in {31, 32, 33, 34, 40, 41, 42, 43, 44, 45}
    ]
    data["links"] = [
        link
        for link in data["links"]
        if link[3] != 4 and link[0] not in set(range(58, 74))
    ]

    router = next(node for node in data["nodes"] if node["type"] == "OpenCamera3DScanRouter")
    router["inputs"] = [
        node_input("capture_path", "STRING"),
        node_input("model_path", "STRING"),
        node_input("dense_frame_count", "INT"),
        node_input("tilt_tol_deg", "FLOAT"),
        node_input("sample_stride", "INT"),
        node_input("manifest_path", "STRING"),
    ]
    router["widgets_values"] = [
        "input/cup",
        "",
        24,
        15,
        2,
        "output/scan_runs/route_manifest.json",
    ]
    router["outputs"] = [
        {"name": "keyframes_4view", "type": "IMAGE", "links": [1]},
        {"name": "keyframes_dense", "type": "IMAGE", "links": [2]},
        {"name": "predicted_regime", "type": "STRING", "links": []},
        {"name": "is_pixal3d_route", "type": "BOOLEAN", "links": [3]},
        {"name": "is_dense_route", "type": "BOOLEAN", "links": [4, 59]},
        {"name": "route_diagnostics", "type": "STRING", "links": [60]},
        {"name": "run_manifest_path", "type": "STRING", "links": [61]},
    ]
    router["properties"] = {"Node name for S&R": "OpenCamera3DScanRouter"}

    existing_types = {node["type"] for node in data["nodes"]}
    preview_template = next((node for node in data["nodes"] if node["type"] == "PreviewAny"), None)
    dense = {
        "id": 31,
        "type": "DenseReconstructionAdapter",
        "pos": [-860, 760],
        "size": [410, 310],
        "flags": {},
        "order": 3,
        "mode": 0,
        "inputs": [
            node_input("enable", "BOOLEAN", link=59),
            node_input("images", "IMAGE", link=58, widget=False),
            node_input("da3_executable", "STRING"),
            node_input("model_dir", "STRING"),
            node_input("output_dir", "STRING"),
            node_input("solver_mode", "COMBO"),
            node_input("wsl_2dgs_runtime", "STRING"),
            node_input("process_res", "INT"),
            node_input("num_max_points", "INT"),
            node_input("iterations", "INT"),
            node_input("resolution_divisor", "INT"),
            node_input("mesh_resolution", "INT"),
        ],
        "outputs": [
            {"name": "mesh_path", "type": "STRING", "links": []},
            {"name": "run_manifest_path", "type": "STRING", "links": []},
        ],
        "properties": {"Node name for S&R": "DenseReconstructionAdapter"},
        "widgets_values": [
            True,  # enable: linked to the router's dense flag; the frontend still stores one value per widget
            "",  # empty: python.da3 from opencamera3d.local.json
            "",  # empty: models.da3_small
            "output/scan_runs/dense",
            "2dgs_tsdf",
            "",  # empty: models.twodgs_runtime
            504,
            300000,
            10000,
            4,
            512,
        ],
        "title": "DA3 -> 2DGS -> TSDF Mesh (Lazy)",
    }
    data["nodes"].append(dense)

    def preview(node_id, title, source_link, pos):
        node = deepcopy(preview_template) if preview_template else {"flags": {}, "mode": 0, "size": [400, 180]}
        node.update(
            {
                "id": node_id,
                "type": "PreviewAny",
                "pos": pos,
                "order": 30 + node_id,
                "inputs": [
                    {
                        "label": "source",
                        "localized_name": "source",
                        "name": "source",
                        "type": "*",
                        "link": source_link,
                    }
                ],
                "outputs": [],
                "properties": {"Node name for S&R": "PreviewAny"},
                "widgets_values": None,
                "title": title,
            }
        )
        return node

    data["nodes"].extend(
        [
            preview(32, "Route Diagnostics + Classifier OOD", 60, [-1460, 920]),
            preview(33, "Router Run Manifest", 61, [-1460, 1120]),
            {
                "id": 34,
                "type": "MarkdownNote",
                "pos": [-2350, 180],
                "size": [410, 650],
                "flags": {},
                "order": 0,
                "mode": 0,
                "inputs": [],
                "outputs": [],
                "properties": {},
                "widgets_values": (
                    "## Unified Video -> 3D\\n\\n"
                    "Set **one input**: `capture_path` may be an MP4/MOV, a Sensor Logger ZIP/folder, "
                    "or a folder containing `Camera/*.jpg` and Sensor Logger CSVs.\\n\\n"
                    "**Small route** — turntable/orbit: four timestamp/quality-selected views flow to Pixal3D "
                    "and save a textured GLB.\\n\\n"
                    "**Dense route** — interior_sweep/exterior_walk: 24 selected frames are serialized into "
                    "the lazy DA3-Small adapter. The required high-fidelity route exports DA3 poses/depth as "
                    "COLMAP, trains official 2DGS, and extracts a TSDF `.ply`. `da3_poisson_fallback` is an "
                    "explicit lower-quality option, never an automatic success fallback. Inactive branches "
                    "are not evaluated.\\n\\n"
                    "Stable metadata: route diagnostics and `output/scan_runs/route_manifest.json`. "
                    "Dense output: the 2DGS `train/ours_*/fuse*_post.ply` (or explicit fallback mesh) and "
                    "`dense_manifest.json`."
                ),
                "title": "Hands-off capture pipeline",
                "color": "#232",
                "bgcolor": "#353",
            },
        ]
    )
    data["links"].extend(
        [
            [58, 3, 0, 31, 1, "IMAGE"],
            [59, 1, 4, 31, 0, "BOOLEAN"],
            [60, 1, 5, 32, 0, "STRING"],
            [61, 1, 6, 33, 0, "STRING"],
        ]
    )

    remesh = {
        "id": 44,
        "type": "RemeshMesh",
        "pos": [1170, 260],
        "size": [360, 330],
        "flags": {},
        "order": 20,
        "mode": 0,
        "inputs": [
            node_input("mesh", "MESH", link=70, widget=False),
            node_input("resolution", "INT"),
            node_input("sign_mode", "COMBO"),
            node_input("band", "FLOAT"),
            node_input("project_back", "FLOAT"),
            node_input("fix_poles", "BOOLEAN"),
            node_input("smooth_iters", "INT"),
            node_input("drop_small_components", "FLOAT"),
            node_input("precluster_max_verts", "INT"),
        ],
        "outputs": [{"name": "mesh", "type": "MESH", "links": [71]}],
        "properties": {"Node name for S&R": "RemeshMesh"},
        "widgets_values": [512, "solid", 1.0, 0.0, False, 0, 0.01, 20000000],
        "title": "Watertight Solid Remesh (before UV)",
    }
    validate = {
        "id": 45,
        "type": "ValidateWatertightMesh",
        "pos": [1900, 440],
        "size": [330, 120],
        "flags": {},
        "order": 25,
        "mode": 0,
        "inputs": [node_input("mesh", "MESH", link=72, widget=False)],
        "outputs": [
            {"name": "mesh", "type": "MESH", "links": [73]},
            {"name": "validation_report", "type": "STRING", "links": []},
        ],
        "properties": {"Node name for S&R": "ValidateWatertightMesh"},
        "widgets_values": None,
        "title": "Fail Closed: Watertight + Winding",
    }
    data["nodes"].extend([remesh, validate])
    for link in data["links"]:
        if link[0] == 38:
            link[3] = 44
        if link[0] == 50:
            link[3] = 45
    data["links"].extend(
        [
            [70, 23, 0, 44, 0, "MESH"],
            [71, 44, 0, 27, 0, "MESH"],
            [72, 29, 0, 45, 0, "MESH"],
            [73, 45, 0, 30, 0, "MESH"],
        ]
    )

    gate_specs = [
        (40, 13, "MODEL", "Pixal UNET loader", [-1320, -140], 66),
        (41, 14, "CLIP_VISION", "Pixal DINO loader", [-960, -140], 67),
        (42, 15, "VAE", "Pixal shape VAE loader", [-600, -140], 68),
        (43, 16, "VAE", "Pixal texture VAE loader", [-240, -140], 69),
    ]
    router_enable_link_ids = []
    for node_id, source_id, type_name, title, position, model_link_id in gate_specs:
        bool_link_id = 22 + node_id
        router_enable_link_ids.append(bool_link_id)
        gate = {
            "id": node_id,
            "type": "LazyBranchGate",
            "pos": position,
            "size": [320, 120],
            "flags": {},
            "order": 1,
            "mode": 0,
            "inputs": [
                node_input("enable", "BOOLEAN", link=bool_link_id),
                node_input("value", "*", link=model_link_id, widget=False),
            ],
            "outputs": [{"name": "value", "type": "*", "links": []}],
            "properties": {"Node name for S&R": "LazyBranchGate"},
            "widgets_values": [True],
            "title": title,
        }
        outgoing = [link for link in data["links"] if link[1] == source_id and link[2] == 0]
        for link in outgoing:
            link[1], link[2], link[5] = node_id, 0, "*"
            gate["outputs"][0]["links"].append(link[0])
        data["nodes"].append(gate)
        data["links"].extend(
            [
                [bool_link_id, 1, 3, node_id, 0, "BOOLEAN"],
                [model_link_id, source_id, 0, node_id, 1, type_name],
            ]
        )
    router["outputs"][3]["links"].extend(router_enable_link_ids)
    data["last_node_id"] = 45
    data["last_link_id"] = max(link[0] for link in data["links"])
    data["revision"] = data.get("revision", 0) + 1
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_training() -> None:
    path = WORKFLOWS / "train_capture_classifier.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    trainer = next(node for node in data["nodes"] if node["type"] == "TrainCaptureRegimeClassifier")
    trainer["inputs"] = [
        node_input("dataset_dir", "STRING"),
        node_input("model_out_path", "STRING"),
        node_input("training_mode", "COMBO"),
        node_input("samples_per_class", "INT"),
    ]
    trainer["widgets_values"] = ["input/scan_dataset", "models/regime_model.pkl", "mixed", 40]
    note = next(node for node in data["nodes"] if node["type"] == "MarkdownNote")
    note["widgets_values"] = (
        "## Capture classifier training\\n\\n"
        "Place real captures under `input/scan_dataset/{turntable,orbit,interior_sweep,exterior_walk}`.\\n\\n"
        "- `real_only`: honest validation on real captures; fails if no real rows exist.\\n"
        "- `synthetic`: bootstrap only; the report explicitly says accuracy is not real-data accuracy.\\n"
        "- `mixed`: synthetic augmentation plus real-only holdout folds.\\n\\n"
        "The pickle persists feature schema, imputation medians, provenance counts, fold protocol, warnings, "
        "and calibrated OOD threshold. Empty class folders and a synthetic 1.000 score are never reported as "
        "real-world accuracy."
    )
    data["revision"] = data.get("revision", 0) + 1
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_router_pixal_public() -> None:
    source_path = WORKFLOWS / "pixal3d_public_object_api.json"
    target_path = WORKFLOWS / "single_input_router_pixal_api.json"
    data = json.loads(source_path.read_text(encoding="utf-8"))
    data["1"] = {
        "class_type": "OpenCamera3DScanRouter",
        "inputs": {
            "capture_path": "samsung_s21_converted",
            "model_path": "",
            "dense_frame_count": 24,
            "tilt_tol_deg": 15.0,
            "sample_stride": 1,
            "manifest_path": "output/public_e2e/router_pixal_manifest.json",
        },
    }
    data["2"] = {
        "class_type": "GateImageBatch",
        "inputs": {
            "enable": ["1", 3],
            "images": ["1", 0],
        },
    }
    for node_id, index, name in (
        ("101", 0, "front"),
        ("102", 1, "left"),
        ("103", 2, "back"),
        ("104", 3, "right"),
    ):
        data[node_id] = {
            "class_type": "ImageFromBatch",
            "inputs": {
                "image": ["2", 0],
                "batch_index": index,
                "length": 1,
            },
        }
    data["31"]["inputs"]["filename_prefix"] = (
        "public_e2e/router_pixal_watertight"
    )
    target_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_router_dense_public() -> None:
    target_path = WORKFLOWS / "single_input_router_dense_api.json"
    data = {
        "1": {
            "class_type": "OpenCamera3DScanRouter",
            "inputs": {
                "capture_path": "eth3d_relief_selected_24",
                "model_path": "",
                "dense_frame_count": 24,
                "tilt_tol_deg": 15.0,
                "sample_stride": 1,
                "manifest_path": "output/public_e2e/router_dense_manifest.json",
            },
        },
        "2": {
            "class_type": "DenseReconstructionAdapter",
            "inputs": {
                "enable": ["1", 4],
                "images": ["1", 1],
                "da3_executable": "",
                "model_dir": "",
                "output_dir": "output/public_e2e/router_dense_node_final",
                "solver_mode": "2dgs_tsdf",
                "wsl_2dgs_runtime": "",
                "process_res": 504,
                "num_max_points": 300000,
                "iterations": 1000,
                "resolution_divisor": 4,
                "mesh_resolution": 512,
            },
        },
    }
    target_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _string_source(node_id, title, value, links, pos):
    return {
        "id": node_id, "type": "PrimitiveString", "title": title, "pos": pos, "size": [420, 60], "flags": {},
        "order": 0, "mode": 0, "inputs": [node_input("value", "STRING")],
        "outputs": [{"localized_name": "STRING", "name": "STRING", "type": "STRING", "links": links, "slot_index": 0}],
        "properties": {"Node name for S&R": "PrimitiveString"}, "widgets_values": [value],
    }


def _fidelity_node(node_id, type_name, title, pos, inputs, outputs, widgets, order):
    return {
        "id": node_id, "type": type_name, "title": title, "pos": pos, "size": [420, 190], "flags": {},
        "order": order, "mode": 0, "inputs": inputs,
        "outputs": [{"localized_name": name, "name": name, "type": "STRING", "links": links, "slot_index": slot}
                    for slot, (name, links) in enumerate(outputs)],
        "properties": {"Node name for S&R": type_name}, "widgets_values": widgets,
    }


FOLD_NOTE = (
    "## Held-out fold benchmark\n\n"
    "1. Run `orbit_fidelity_overnight` (or `FullSuiteOrbitScan` with `stop_after = fidelity`) once and paste its "
    "`capture_manifest` output into **Capture manifest**.\n"
    "2. Set **Fold** to one of the capture's held-out folds (`A0`, `A1`, ...). The same fold feeds all three nodes, so "
    "the prior and the refinement see only that fold's training frames.\n"
    "3. `precision` on the prior node: `int8` (default) or `bf16` (needs the BF16 weights).\n\n"
    "Only this workflow produces held-out evidence. `ALL` is the in-sample build and is refused by the benchmark."
)


def build_fidelity_fold() -> None:
    """Prior -> refinement -> frozen benchmark for one held-out fold, sharing one manifest and one fold value."""
    fold, manifest = "A0", ""
    prior_widgets = [manifest, fold, 4, 1024, "42,43", 11776, "int8"]
    refine_widgets = [manifest, "", fold, "b3_ls_e", 11776]
    bench_widgets = [manifest, "", fold, 4, False, 11776]
    nodes = [
        _string_source(10, "Capture manifest (capture_manifest output of the overnight run)", manifest, [1, 2, 3],
                       [60, 60]),
        _string_source(11, "Fold (held-out fold name, not ALL)", fold, [4, 5, 6], [60, 170]),
        _fidelity_node(1, "TrellisPriorObserver", "TRELLIS.2 prior observer (train frames of the fold)", [540, 60],
                       [node_input("capture_manifest", "STRING", link=1), node_input("fold", "STRING", link=4)],
                       [("prior_mesh_path", [7]), ("report", None)], prior_widgets, 1),
        _fidelity_node(2, "FidelityRefine", "Fidelity refinement + provenance GLB (train frames of the fold)",
                       [1020, 60],
                       [node_input("capture_manifest", "STRING", link=2),
                        node_input("prior_mesh_path", "STRING", link=7), node_input("fold", "STRING", link=5)],
                       [("mesh_path", [8]), ("glb_path", None), ("scope", None)], refine_widgets, 2),
        _fidelity_node(3, "FidelityBenchmark", "Frozen fidelity benchmark (held-out frames of the fold)", [1500, 60],
                       [node_input("capture_manifest", "STRING", link=3), node_input("mesh_path", "STRING", link=8),
                        node_input("fold", "STRING", link=6)],
                       [("score_json_path", None), ("summary", None)], bench_widgets, 3),
        {"id": 12, "type": "MarkdownNote", "pos": [60, 300], "size": [420, 260], "flags": {}, "order": 0, "mode": 0,
         "inputs": [], "outputs": [], "properties": {}, "widgets_values": [FOLD_NOTE]},
    ]
    links = [[1, 10, 0, 1, 0, "STRING"], [2, 10, 0, 2, 0, "STRING"], [3, 10, 0, 3, 0, "STRING"],
             [4, 11, 0, 1, 1, "STRING"], [5, 11, 0, 2, 2, "STRING"], [6, 11, 0, 3, 2, "STRING"],
             [7, 1, 0, 2, 1, "STRING"], [8, 2, 0, 3, 1, "STRING"]]
    ui = {"last_node_id": 12, "last_link_id": 8, "nodes": nodes, "links": links, "groups": [], "config": {},
          "extra": {"ds": {"scale": 1, "offset": [0, 0]}}, "version": 0.4}
    (WORKFLOWS / "orbit_fidelity_fold_benchmark.json").write_text(json.dumps(ui, indent=2) + "\n", encoding="utf-8")
    api = {
        "10": {"class_type": "PrimitiveString", "inputs": {"value": manifest}},
        "11": {"class_type": "PrimitiveString", "inputs": {"value": fold}},
        "1": {"class_type": "TrellisPriorObserver", "inputs": {
            "capture_manifest": ["10", 0], "fold": ["11", 0], "views_per_set": 4, "resolution": 1024,
            "seeds": "42,43", "max_vram_mib": 11776, "precision": "int8"}},
        "2": {"class_type": "FidelityRefine", "inputs": {
            "capture_manifest": ["10", 0], "prior_mesh_path": ["1", 0], "fold": ["11", 0], "recipe": "b3_ls_e",
            "max_vram_mib": 11776}},
        "3": {"class_type": "FidelityBenchmark", "inputs": {
            "capture_manifest": ["10", 0], "mesh_path": ["2", 0], "fold": ["11", 0], "stride": 4,
            "photo_metrics": False, "max_vram_mib": 11776}},
    }
    (WORKFLOWS / "orbit_fidelity_fold_benchmark_api.json").write_text(json.dumps(api, indent=2) + "\n",
                                                                       encoding="utf-8")


def build_full_suite() -> None:
    """One FullSuiteOrbitScan node per overnight workflow; all four outputs, including capture_manifest."""
    for name, stop_after, title in (("orbit_full_suite_overnight", "overnight", "Full-suite scan (overnight)"),
                                    ("orbit_fidelity_overnight", "fidelity", "Full-suite scan: fidelity lane (overnight)")):
        widgets = ["orbit_capture.zip", stop_after, 11776]
        node = _fidelity_node(1, "FullSuiteOrbitScan", title, [60, 90], [],
                              [(n, None) for n in ("evidence_json", "mesh_path", "scope", "capture_manifest")],
                              widgets, 0)
        ui = {"last_node_id": 1, "last_link_id": 0, "nodes": [node], "links": [], "groups": [], "config": {},
              "extra": {"ds": {"scale": 1, "offset": [0, 0]}}, "version": 0.4}
        (WORKFLOWS / f"{name}.json").write_text(json.dumps(ui, indent=2) + "\n", encoding="utf-8")
        api = {"1": {"class_type": "FullSuiteOrbitScan", "inputs": dict(zip(
            ("capture_path", "stop_after", "max_vram_mib"), widgets))}}
        (WORKFLOWS / f"{name}_api.json").write_text(json.dumps(api, indent=2) + "\n", encoding="utf-8")


DENSE_TSDF_NOTE = (
    "## Dense mesh from known cameras (permissive)\n\n"
    "DA3-SMALL depth conditioned on **your** cameras, fused with Open3D TSDF (Apache-2.0 / MIT).\n\n"
    "1. **images_dir**: undistorted frames (.png/.jpg).\n"
    "2. **known_cameras**: a COLMAP *text* model folder (PINHOLE or SIMPLE_PINHOLE; `cameras.txt` + `images.txt`) "
    "or a NeRF `transforms.json`, keyed by the same file names. DA3's own camera estimates are never used.\n"
    "3. **masks_dir** (optional): foreground masks with the same file stems for an object-only mesh.\n\n"
    "Views that fail the consistency checks are dropped and the rest re-checked; if the views still disagree the "
    "node stops without a mesh. Units are those of the cameras (metric only if they are). "
    "See docs/DENSE_BACKENDS.md."
)


def build_dense_tsdf() -> None:
    """One PosedDepthTSDFMesh node plus a note; the permissive dense path for captures with known cameras."""
    widgets = ["", "", "", "output/scan_runs/dense_tsdf", 504, 0, True, "none"]
    names = ("images_dir", "known_cameras", "masks_dir", "output_dir", "process_res", "max_views",
             "drop_failed_views", "close")
    node = _fidelity_node(1, "PosedDepthTSDFMesh", "DA3 + TSDF Mesh from Known Cameras (permissive)", [520, 60], [],
                          [(n, None) for n in ("mesh_path", "run_manifest_path", "summary")], widgets, 0)
    note = {"id": 2, "type": "MarkdownNote", "pos": [60, 60], "size": [420, 300], "flags": {}, "order": 0,
            "mode": 0, "inputs": [], "outputs": [], "properties": {}, "widgets_values": [DENSE_TSDF_NOTE]}
    ui = {"last_node_id": 2, "last_link_id": 0, "nodes": [node, note], "links": [], "groups": [], "config": {},
          "extra": {"ds": {"scale": 1, "offset": [0, 0]}}, "version": 0.4}
    (WORKFLOWS / "dense_tsdf_known_cameras.json").write_text(json.dumps(ui, indent=2) + "\n", encoding="utf-8")
    api = {"1": {"class_type": "PosedDepthTSDFMesh", "inputs": dict(zip(names, widgets))}}
    (WORKFLOWS / "dense_tsdf_known_cameras_api.json").write_text(json.dumps(api, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    builders = {"unified": build_unified, "training": build_training, "router_pixal": build_router_pixal_public,
                "router_dense": build_router_dense_public, "fidelity_fold": build_fidelity_fold,
                "full_suite": build_full_suite, "dense_tsdf": build_dense_tsdf}
    for key in sys.argv[1:] or builders:
        builders[key]()
    print(f"Updated workflows in {WORKFLOWS}")

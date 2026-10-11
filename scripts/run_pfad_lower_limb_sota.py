"""Full 42-case task-matched official reconstruction on frozen observations.

Existing first-record fibula fits address a different input unit. This experiment
uses every cached sweep in each anatomy case and retains the original reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import run_pfad_hip as hip

ROOT = hip.ROOT


def feature_paths(cfg: dict) -> list[Path]:
    paths = sorted((ROOT / cfg["feature_root"]).rglob("*.npz"))
    if len(paths) != len(cfg["specimens"]) * len(cfg["anatomies"]):
        raise ValueError("Full original cohort requires 42 cached cases")
    return paths


def observations(cfg: dict, path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with np.load(path) as feature:
        raw = feature["ray_origins_mm"].astype(np.float64) + feature["ray_depths_mm"][:, None].astype(np.float64) * feature["ray_directions"]
        direction = feature["ray_directions"].astype(np.float64)
    support = {"raw_gate": raw}
    for name, key in (("pfad_gate", "pfad_predictions"), ("set_transformer_gate", "set_transformer_predictions")):
        with np.load(ROOT / cfg[key] / path.name) as prediction:
            keep = prediction["selection_keep"].astype(bool)
            support[name] = (raw + prediction["correction"][:, None] * direction)[keep]
    if cfg.get("utility_predictions"):
        with np.load(ROOT / cfg["utility_predictions"] / path.name) as prediction:
            if bool(prediction["inference_uses_CT"]) or np.any(prediction["coordinate_update_mm"] != 0):
                raise ValueError("The new utility support must be CT-free and retain observed positions")
            support["utility_gate"] = raw[prediction["selection_keep"].astype(bool)]
    return raw, support


def prepare(cfg: dict, study: Path, paths: list[Path]) -> None:
    for path in paths:
        pending = [condition for condition in cfg["input_conditions"] if not (study / "inputs" / condition / (path.stem + ".xyz")).exists()]
        if not pending:
            continue
        raw, support = observations(cfg, path)
        inputs = {"raw": raw, "set_transformer_selected": support["set_transformer_gate"]}
        if "utility_gate" in support:
            inputs["utility_spatial"] = support["utility_gate"]
        for condition in pending:
            output = study / "inputs" / condition / (path.stem + ".xyz")
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".xyz.part")
            np.savetxt(temporary, inputs[condition], fmt="%.8f")
            temporary.replace(output)
            print(f"Input {path.stem}/{condition}: {len(inputs[condition])} observations", flush=True)


def linux_path(value: Path) -> str:
    if not value.drive:
        return str(value)
    return "/mnt/" + value.drive[0].lower() + str(value)[2:].replace("\\", "/")


def fit(cfg: dict, study: Path, path: Path, reconstructor: str, condition: str) -> None:
    output = study / reconstructor / condition / "runs" / path.stem
    command = ["wsl.exe", "-d", cfg["sota_wsl_distribution"], "--", "env", "CUDA_VISIBLE_DEVICES=0", "OMP_NUM_THREADS=8",
               "PYTHONPATH=" + cfg["sota_runtime_pythonpath"], cfg["sota_runtime_python"], "-u",
               linux_path(ROOT / "scripts/run_ultraboneudf_downstream.py"),
               "train-record" if reconstructor == "ultraboneudf" else "train-funsr",
               "--input-xyz", linux_path(study / "inputs" / condition / (path.stem + ".xyz")),
               "--output-dir", linux_path(output), "--gpu", "0", "--seed", str(cfg["fit_seed"]),
               "--maxiter", str(cfg["iterations"][reconstructor]), "--batch-size", "5000", "--mesh-depth", "9",
               "--report-frequency", "3000"]
    subprocess.run(command, check=True)


def reference(cfg: dict, study: Path, path: Path) -> np.ndarray:
    if cfg.get("reference_archive_root"):
        with np.load(ROOT / cfg["reference_archive_root"] / (path.stem + "_reference.npz")) as cached:
            return cached["points_mm"]
    output = study / "references" / path.name
    if output.exists():
        with np.load(output) as cached:
            return cached["reference_mm"]
    with np.load(path) as feature:
        rays = hip.core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                             feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
        mesh = Path(cfg["dataset_root"]) / str(feature["specimen"]) / "CT_bone_segmentations" / (str(feature["anatomy"]) + ".stl")
        depth, _ = hip.core.ct_first_intersections(mesh, rays)
        finite = np.isfinite(depth)
        points = rays.origins_mm[finite].astype(np.float64) + depth[finite, None] * rays.directions[finite]
    hip.save_arrays(output, reference_mm=points, first_intersection_depth_mm=depth,
                    reference_policy=np.asarray(cfg["reference_policy"]))
    return points


def required_supports(cfg: dict) -> list[str]:
    if cfg.get("support_conditions"):
        return cfg["support_conditions"]
    required = ["full", "raw_gate", "pfad_gate", "set_transformer_gate"]
    if cfg.get("utility_predictions"):
        required.append("utility_gate")
    return required


def evaluate(cfg: dict, study: Path, path: Path, reconstructor: str, condition: str,
             *, summarize_result: bool = True) -> None:
    import open3d as o3d
    import trimesh

    root = study / reconstructor / condition
    run_root = root / "runs" / path.stem
    run = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
    if run["status"] != "complete":
        raise ValueError(f"Incomplete fit: {run_root}")
    output = study / "evaluation" / (reconstructor + "_" + condition) / (path.stem + ".json")
    result = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {"specimen": path.stem.split("_")[0], "anatomy": path.stem.split("_", 1)[1],
              "metrics": {}, "fitting_input_condition": condition, "reference_policy": cfg["reference_policy"], "CT_used_during_fit": False}
    required = required_supports(cfg)
    if set(required).issubset(result["metrics"]):
        return
    _, supports = observations(cfg, path)
    target_path = Path(cfg["dataset_root"]) / result["specimen"] / "CT_bone_segmentations" / (result["anatomy"] + ".stl")
    target = trimesh.load_mesh(target_path, process=True)
    scene = hip.core.build_open3d_surface_scene(target)
    first_hits = reference(cfg, study, path)
    mesh = trimesh.load_mesh(run_root / "mesh.obj", process=False)
    for name in required:
        if name in result["metrics"]:
            continue
        surface = mesh.copy()
        if name != "full":
            keep = cKDTree(supports[name]).query(surface.triangles_center, workers=8)[0] <= cfg["support_radius_mm"]
            surface.update_faces(keep)
            surface.remove_unreferenced_vertices()
        if not len(surface.faces):
            raise ValueError(f"Empty gated mesh: {path.stem}/{name}")
        destination = root / "surfaces" / path.stem / (name + ".ply")
        destination.parent.mkdir(parents=True, exist_ok=True)
        surface.export(destination)
        sampled_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(surface.vertices),
                                                o3d.utility.Vector3iVector(np.asarray(surface.faces, dtype=np.int32)))
        o3d.utility.random.seed(cfg["surface_sample_seed"])
        points = np.asarray(sampled_mesh.sample_points_uniformly(cfg["surface_sample_points"]).points)
        metric = hip.core.point_set_metrics(target, points, first_hits, cfg["normal_neighbours"], scene)
        metric.update(mesh_vertices=len(surface.vertices), mesh_triangles=len(surface.faces))
        result["metrics"][name] = metric
        # A completed case can receive its first new gate while the fitting
        # process reads other cases. Readers see a complete JSON document.
        output.parent.mkdir(parents=True, exist_ok=True)
        pending = output.with_name(output.name + ".pending")
        pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for attempt in range(5):
            try:
                pending.replace(output)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1)
        print(f"Surface {path.stem}/{reconstructor}/{condition}/{name}: CD {metric['chamfer_l1_mm']:.4f}", flush=True)
    if summarize_result:
        summarize(cfg, study, reconstructor, condition)


def summarize(cfg: dict, study: Path, reconstructor: str, condition: str) -> None:
    root = study / "evaluation" / (reconstructor + "_" + condition)
    rows = []
    for path in sorted(root.glob("specimen*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        rows.extend({"specimen": case["specimen"], "anatomy": case["anatomy"], "method": method, **metric}
                    for method, metric in case["metrics"].items())
    table = pd.DataFrame(rows)
    table.to_csv(root / "cases.csv", index=False)
    macro = table.groupby(["specimen", "method"])[table.select_dtypes(include="number").columns].mean().reset_index()
    macro.to_csv(root / "specimens.csv", index=False)
    required = required_supports(cfg)
    total = len(cfg["specimens"]) * len(cfg["anatomies"])
    if any(int((table.method == method).sum()) != total for method in required):
        return
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {
        "n_independent": len(cfg["specimens"]), "independent_unit": "specimen",
        "fitting_input_condition": condition, "reference_policy": cfg["reference_policy"], "methods": {}}
    endpoints = ("chamfer_l1_mm", "hd95_mm", "fscore_1mm", "coverage_1mm", "normal_consistency")
    changed = False
    for method in required:
        if method in summary["methods"]:
            continue
        data = macro[macro.method == method]
        summary["methods"][method] = {e: {"mean": float(data[e].mean()), "sd": float(data[e].std(ddof=1))} for e in endpoints}
        changed = True
    if changed:
        hip.write_json(summary_path, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "evaluate"))
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/lower_limb_sota.json"))
    parser.add_argument("--wait-hip-selected", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    study = ROOT / cfg["output_root"]
    paths = feature_paths(cfg)
    if args.stage in ("prepare", "run"):
        prepare(cfg, study, paths)
    if args.wait_hip_selected:
        pending = [ROOT / "results/pfad_hip/evaluation" / ("sota_" + reconstructor + "_input_hip_loso_inner_policy_set_transformer") / "summary.json"
                   for reconstructor in cfg["reconstructors"]]
        print("Waiting for current Hip selected-input official fits before using the GPU", flush=True)
        while not all(p.exists() for p in pending):
            time.sleep(20)
    if args.stage in ("run", "evaluate"):
        for path in paths:
            for reconstructor in cfg["reconstructors"]:
                for condition in cfg["input_conditions"]:
                    if args.stage == "run":
                        fit(cfg, study, path, reconstructor, condition)
                    evaluate(cfg, study, path, reconstructor, condition)


if __name__ == "__main__":
    main()

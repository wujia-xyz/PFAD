"""Align a frozen selector's nested decision rule with geometric error.

No additional model is trained. The same policy class is selected by either
the existing F1 criterion or a training-only point Chamfer criterion. Cached
CT distances and references are read only for inner validation and evaluation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

import run_pfad_hip as hip
import run_pfad_support_consensus as geometry

ROOT = hip.ROOT
METHODS = {
    "pfad_geometric_policy": ("attentive_set", "hip_loso"),
    "set_transformer_geometric_policy": ("set_transformer", "hip_loso_set_transformer"),
    "risk_binary_geometric_policy": ("risk_binary", None),
    "risk_binary_balanced_geometric_policy": ("risk_binary_balanced", None),
    "risk_set_transformer_geometric_policy": ("risk_set_transformer_binary", None),
    "risk_set_transformer_binary": ("risk_set_transformer_binary", None),
    "risk_capped_2": ("risk_capped_2", None),
    "risk_capped_8": ("risk_capped_8", None),
    "risk_capped_8_mse": ("risk_capped_8_mse", None),
    "risk_set_transformer_capped_8": ("risk_set_transformer_capped_8", None),
}


def prior_path(base: Path, settings: dict, method: str, path: Path, outer: str, inner: bool) -> Path:
    source, protocol = METHODS[method]
    validation = path.stem.split("_")[0]
    if protocol is None:
        root = ROOT / settings["risk_root"]
        return (root / "inner_predictions" / f"{outer}_val_{validation}" / source / path.name
                if inner else root / "predictions" / source / path.name)
    return (base / "predictions" / "policy_inner" / f"{outer}_val_{validation}_{source}" / path.name
            if inner else base / "predictions" / protocol / path.name)


def scores(probability: np.ndarray, method: str, cfg: dict) -> dict[str, np.ndarray]:
    if METHODS[method][1] is None:
        return {"validity": 1 - probability[:, 0]}
    return {name: hip.policy_score(probability, name) for name in cfg["policy_score_options"]}


def candidate_keys(method: str, cfg: dict) -> list[tuple[str, float | None, float]]:
    names = ["validity"] if METHODS[method][1] is None else cfg["policy_score_options"]
    return [(s, float(t), float(f)) for s in names for t in cfg["policy_thresholds"] for f in cfg["policy_retention_floors"]] + [
        (s, None, cfg["retained_fraction"]) for s in names]


@lru_cache(maxsize=42)
def cached_geometry(feature_path: str, base_root: str, neighbours: int,
                    teacher_root: str | None = None, reference_root: str | None = None) -> tuple:
    path, base = Path(feature_path), Path(base_root)
    with np.load(path) as feature:
        rays = hip.core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                             feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
        points, counts = rays.points_mm, feature["counts"]
    # Both cohorts reuse their existing scientific first-intersection references.
    if reference_root is not None:
        with np.load(Path(reference_root) / (path.stem + "_reference.npz")) as reference:
            target_points = reference["points_mm"]
    else:
        with np.load(base / "references" / path.name) as reference:
            visible, depth = reference["visible"], reference["target_depth_mm"]
            target_points = rays.origins_mm[visible] + depth[visible, None] * rays.directions[visible]
    labels = hip.archive_index(teacher_root)[path.name] if teacher_root is not None else base / "teacher_labels" / path.name
    with np.load(labels) as teacher:
        accuracy, joint = teacher["target_surface_distance_mm"], teacher["joint_target"].astype(bool)
    distances, indices = cKDTree(points).query(target_points, k=min(neighbours, len(points)), workers=1)
    return points, counts, target_points, accuracy, joint, np.atleast_2d(distances), np.atleast_2d(indices)


def case_geometry(cfg: dict, path: Path, base: Path, neighbours: int) -> tuple:
    return cached_geometry(str(path), str(base), neighbours,
                           str(ROOT / cfg["teacher_root"]) if cfg.get("teacher_root") else None,
                           str(ROOT / cfg["reference_archive_root"]) if cfg.get("reference_archive_root") else None)


def point_chamfer(data: tuple, keep: np.ndarray) -> tuple[float, float, float]:
    points, _, reference, accuracy, _, distance, index = data
    selected_neighbours = keep[index]
    completeness = np.where(selected_neighbours, distance, np.inf).min(axis=1)
    missing = ~np.isfinite(completeness)
    if missing.any():
        # This fallback makes the short neighbour cache exact for every policy;
        # an omitted neighbour never becomes a clipped or fabricated distance.
        completeness[missing] = cKDTree(points[keep]).query(reference[missing], workers=1)[0]
    acc, comp = float(accuracy[keep].mean()), float(completeness.mean())
    if not np.isfinite(acc + comp):
        raise RuntimeError("Nonfinite inner geometric policy risk")
    return 0.5 * (acc + comp), acc, comp


def measure_inner_case(cfg: dict, settings: dict, base: Path, path: Path, outer: str, pending: list[str]) -> dict:
    data = case_geometry(cfg, path, base, settings["reference_neighbours"])
    _, counts, _, _, target, _, _ = data
    result = {}
    for method in pending:
        with np.load(prior_path(base, settings, method, path, outer, True)) as prior:
            by_score = scores(prior["probability"], method, cfg)
        rows, previous = [], []
        for score_name, threshold, floor in candidate_keys(method, cfg):
            keep, _ = hip.core.coverage_constrained_selector_mask(by_score[score_name], np.inf if threshold is None else threshold, counts, floor)
            reused = next((value for mask, value in previous if np.array_equal(mask, keep)), None)
            if reused is None:
                cd, accuracy, completeness = point_chamfer(data, keep)
                reused = {"point_chamfer_mm": cd, "accuracy_mm": accuracy, "completeness_mm": completeness,
                          "joint_f1": geometry.f1(keep, target), "retained_fraction": float(keep.mean())}
                previous.append((keep, reused))
            rows.append(reused)
        result[method] = rows
    print(f"Inner geometry {outer}/{path.stem}: {len(pending)} frozen selectors", flush=True)
    return result


def calibrate(cfg: dict, settings: dict, base: Path, study: Path) -> None:
    with ThreadPoolExecutor(max_workers=settings["workers"]) as pool:
        for outer in cfg["specimens"]:
            pending = [m for m in settings["methods"] if not (study / "policies" / f"{outer}_{m}.json").exists()]
            if not pending:
                continue
            training = [s for s in cfg["specimens"] if s != outer]
            paths = hip.hip_feature_paths(cfg, training)
            futures = [pool.submit(measure_inner_case, cfg, settings, base, p, outer, pending) for p in paths]
            results = [future.result() for future in futures]
            for method in pending:
                candidates = []
                for index, (score, threshold, floor) in enumerate(candidate_keys(method, cfg)):
                    inner = [result[method][index] for result in results]
                    values = {key: float(np.mean([row[key] for row in inner])) for key in inner[0]}
                    candidates.append({"score": score, "threshold": threshold, "minimum_record_retention": floor, **values})
                best = min(candidates, key=lambda row: (row["point_chamfer_mm"], -row["retained_fraction"], -row["minimum_record_retention"]))
                hip.write_json(study / "policies" / f"{outer}_{method}.json", {
                    "held_out": outer, "training_specimens": training, "method": method, "selected": best,
                    "candidates": candidates, "criterion": settings["criterion"], "CT_used_for_test_policy": False,
                    "frozen_inner_predictions": True, "geometry": "point set; extracted surface is the separate outer primary endpoint"})
                print(f"Geometry policy {outer}/{method}: {best}", flush=True)


def predict(cfg: dict, settings: dict, base: Path, study: Path) -> None:
    for path in hip.hip_feature_paths(cfg, cfg["specimens"]):
        outer = path.stem.split("_")[0]
        with np.load(path) as feature:
            counts = feature["counts"]
        for method in settings["methods"]:
            destination = study / "predictions" / method / path.name
            if destination.exists():
                continue
            prior = prior_path(base, settings, method, path, outer, False)
            with np.load(prior) as source:
                probability = source["probability"]
            policy_path = study / "policies" / f"{outer}_{method}.json"
            selected = json.loads(policy_path.read_text(encoding="utf-8"))["selected"]
            score = scores(probability, method, cfg)[selected["score"]]
            keep, retention = hip.core.coverage_constrained_selector_mask(score, np.inf if selected["threshold"] is None else selected["threshold"], counts, selected["minimum_record_retention"])
            hip.save_arrays(destination, probability=probability, selection_keep=keep, record_retention=retention,
                            prior_path=np.asarray(str(prior)), policy_path=np.asarray(str(policy_path)),
                            inference_uses_CT=np.asarray(False), coordinate_update_mm=np.asarray(0.0))
            print(f"Geometry support {path.stem}/{method}: retained {keep.mean():.3f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "predict", "evaluate", "all"))
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/geometric_policy.json"))
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / settings["base_config"]).read_text(encoding="utf-8"))
    base, study = ROOT / cfg["output_root"], ROOT / settings["output_root"]
    if args.stage in ("calibrate", "all"):
        calibrate(cfg, settings, base, study)
        cached_geometry.cache_clear()
    if args.stage == "all":
        dependency = ROOT / settings["reuse_evaluation_root"] / "summary.json"
        if not dependency.exists():
            print("Waiting for existing risk models' first outer evaluation", flush=True)
        while not dependency.exists():
            time.sleep(20)
    if args.stage in ("predict", "all"):
        predict(cfg, settings, base, study)
    if args.stage in ("evaluate", "all"):
        primary = settings["primary_method"]
        controls = [method for method in settings["methods"] if method != primary] + [
            "risk_binary", "risk_binary_balanced", "risk_set_transformer_binary", "pfad_selection", "set_transformer", primary + "_sor_count_matched"]
        geometry.evaluate(cfg, settings, base, study, learned=settings["methods"], control_budgets=(primary,), comparisons={primary: controls})


if __name__ == "__main__":
    main()

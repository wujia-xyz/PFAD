"""Test sweep-balanced posterior support using frozen nested predictions.

Graphs use ultrasound coordinates and sweep identity only. Locality and mixing
are selected from inner validation specimens; outer CT enters evaluation only.
All previous fits and evaluations are reused, never replayed.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

import run_pfad_hip as hip

ROOT = hip.ROOT
VARIANTS = {
    "attentive_set": ("pfad", "hip_loso", "pfad_selection", "hip_loso_inner_policy"),
    "set_transformer": ("set_transformer", "hip_loso_set_transformer", "set_transformer", "hip_loso_inner_policy_set_transformer"),
}


def graph_path(study: Path, case: str, radius: float, operator: str) -> Path:
    return study / "graphs" / f"{case}_r{radius:g}_{operator}.npz"


def graph_study(experiment: dict, study: Path) -> Path:
    return ROOT / experiment["graph_root"] if experiment.get("graph_root") else study


def build_graphs(cfg: dict, experiment: dict, study: Path, path: Path) -> None:
    expected = [graph_path(study, path.stem, r, op)
                for r in experiment["radii_mm"] for op in experiment["operators"]]
    if all(p.exists() for p in expected):
        return
    with np.load(path) as feature:
        points = feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
        counts = feature["counts"].astype(int)
    n = len(points)
    boundaries = np.concatenate(([0], np.cumsum(counts)))
    maximum_radius = max(experiment["radii_mm"])
    source_edges = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        query = np.concatenate((np.arange(start), np.arange(end, n)))
        neighbours = min(experiment["neighbours_per_source_sweep"], end - start)
        if not len(query) or neighbours == 0:
            continue
        distance, index = cKDTree(points[start:end]).query(
            points[query], k=neighbours, distance_upper_bound=maximum_radius,
            workers=experiment["workers"])
        distance, index = distance.reshape(len(query), neighbours), index.reshape(len(query), neighbours)
        valid = np.isfinite(distance)
        row = np.broadcast_to(query[:, None], distance.shape)[valid].astype(np.int32)
        col = (index[valid] + start).astype(np.int32)
        source_edges.append((row, col, distance[valid].astype(np.float32)))
    for radius in experiment["radii_mm"]:
        row_parts, col_parts, balanced_parts, pooled_parts = [], [], [], []
        overlap = np.zeros(n, dtype=np.int32)
        sigma = radius * experiment["gaussian_sigma_fraction_of_radius"]
        for row_all, col_all, distance_all in source_edges:
            local = distance_all <= radius
            row, col, distance = row_all[local], col_all[local], distance_all[local]
            weight = np.exp(-0.5 * (distance / sigma) ** 2).astype(np.float32)
            mass = np.bincount(row, weights=weight, minlength=n)
            overlap += mass > 0
            row_parts.append(row)
            col_parts.append(col)
            pooled_parts.append(weight)
            balanced_parts.append((weight / mass[row]).astype(np.float32))
        rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int32)
        cols = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int32)
        missing = np.flatnonzero(overlap == 0).astype(np.int32)
        pooled = np.concatenate(pooled_parts) if pooled_parts else np.empty(0, dtype=np.float32)
        balanced = np.concatenate(balanced_parts) if balanced_parts else np.empty(0, dtype=np.float32)
        pooled_mass = np.bincount(rows, weights=pooled, minlength=n)
        weights = {"balanced": balanced / overlap[rows], "pooled": pooled / pooled_mass[rows]}
        for operator in experiment["operators"]:
            output = graph_path(study, path.stem, radius, operator)
            if output.exists():
                continue
            matrix = sparse.csr_matrix((np.concatenate((weights[operator], np.ones(len(missing), dtype=np.float32))),
                                        (np.concatenate((rows, missing)), np.concatenate((cols, missing)))),
                                       shape=(n, n), dtype=np.float32)
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".part.npz")
            sparse.save_npz(temporary, matrix)
            temporary.replace(output)
        print(f"Graph {path.stem}/r{radius:g}: {len(rows)} edges, "
              f"{1 - len(missing) / n:.3f} overlap, mean {overlap.mean():.2f} source sweeps", flush=True)


def frozen_policy(base: Path, specimen: str, variant: str) -> dict:
    return json.loads((base / "policies" / f"{specimen}_{variant}_full.json").read_text(encoding="utf-8"))["selected"]


def support_mask(probability: np.ndarray, counts: np.ndarray, policy: dict) -> tuple[np.ndarray, np.ndarray]:
    threshold = np.inf if policy["threshold"] is None else policy["threshold"]
    return hip.core.coverage_constrained_selector_mask(
        hip.policy_score(probability, policy["score"]), threshold, counts, policy["minimum_record_retention"])


def f1(keep: np.ndarray, target: np.ndarray) -> float:
    return float(2 * np.count_nonzero(keep & target) / max(int(keep.sum()) + int(target.sum()), 1))


def posterior_mask(probability: np.ndarray, prior: np.ndarray, counts: np.ndarray, policy: dict, experiment: dict) -> tuple[np.ndarray, np.ndarray]:
    if not experiment.get("fixed_prior_counts", False):
        return support_mask(probability, counts, policy)
    prior_keep, _ = support_mask(prior, counts, policy)
    keep = hip.count_matched_mask(hip.policy_score(probability, policy["score"]), counts, prior_keep)
    start = 0
    retention = []
    for count in counts:
        end = start + int(count)
        retention.append(float(keep[start:end].mean()))
        start = end
    return keep, np.asarray(retention)


def calibrate(cfg: dict, experiment: dict, base: Path, study: Path) -> None:
    for held_out in cfg["specimens"]:
        training = [s for s in cfg["specimens"] if s != held_out]
        for variant in experiment["prior_variants"]:
            prefix = VARIANTS[variant][0]
            policy = frozen_policy(base, held_out, variant)
            pending = [op for op in experiment["operators"] if not (study / "policies" / f"{held_out}_{prefix}_{op}.json").exists()]
            if not pending:
                continue
            candidates = [(0.0, 0.0)] + [(float(r), float(a)) for r in experiment["radii_mm"]
                                         for a in experiment["mixing_coefficients"] if a > 0]
            values = {op: {pair: [] for pair in candidates} for op in pending}
            for validation in training:
                for path in hip.hip_feature_paths(cfg, [validation]):
                    prediction_path = base / "predictions" / "policy_inner" / f"{held_out}_val_{validation}_{variant}" / path.name
                    with np.load(prediction_path) as prediction, np.load(path) as feature, np.load(base / "teacher_labels" / path.name) as teacher:
                        probability, counts, target = prediction["probability"], feature["counts"], teacher["joint_target"].astype(bool)
                    keep, _ = support_mask(probability, counts, policy)
                    identity = (f1(keep, target), float(keep.mean()))
                    for op in pending:
                        values[op][(0.0, 0.0)].append(identity)
                        for radius in experiment["radii_mm"]:
                            neighbour_probability = sparse.load_npz(graph_path(graph_study(experiment, study), path.stem, radius, op)) @ probability
                            for alpha in experiment["mixing_coefficients"]:
                                if alpha == 0:
                                    continue
                                posterior = (1 - alpha) * probability + alpha * neighbour_probability
                                keep, _ = posterior_mask(posterior, probability, counts, policy, experiment)
                                values[op][(float(radius), float(alpha))].append((f1(keep, target), float(keep.mean())))
            for op in pending:
                rows = [{"radius_mm": r, "alpha": a, "specimen_macro_joint_f1": float(np.mean([v[0] for v in scores])),
                         "mean_retained_fraction": float(np.mean([v[1] for v in scores]))}
                        for (r, a), scores in values[op].items()]
                best = max(rows, key=lambda row: (row["specimen_macro_joint_f1"], -row["alpha"], -row["radius_mm"]))
                output = study / "policies" / f"{held_out}_{prefix}_{op}.json"
                hip.write_json(output, {"held_out": held_out, "training_specimens": training, "variant": variant,
                                       "operator": op, "frozen_base_policy": policy, "selected": best, "candidates": rows,
                                       "criterion": experiment["selection"], "test_CT_used_for_selection": False})
                print(f"Selected {held_out}/{prefix}_{op}: {best}", flush=True)


def predict(cfg: dict, experiment: dict, base: Path, study: Path) -> None:
    for held_out in cfg["specimens"]:
        for variant in experiment["prior_variants"]:
            prefix, source_protocol, _, _ = VARIANTS[variant]
            for op in experiment["operators"]:
                policy_path = study / "policies" / f"{held_out}_{prefix}_{op}.json"
                policy = json.loads(policy_path.read_text(encoding="utf-8"))
                settings = policy["selected"]
                for path in hip.hip_feature_paths(cfg, [held_out]):
                    output = study / "predictions" / (prefix + "_" + op) / path.name
                    if output.exists():
                        continue
                    with np.load(base / "predictions" / source_protocol / path.name) as prior, np.load(path) as feature:
                        original_probability = prior["probability"]
                        probability = original_probability
                        if settings["alpha"] > 0:
                            neighbour = sparse.load_npz(graph_path(graph_study(experiment, study), path.stem, settings["radius_mm"], op)) @ probability
                            probability = ((1 - settings["alpha"]) * probability + settings["alpha"] * neighbour).astype(np.float32)
                        keep, retention = posterior_mask(probability, original_probability, feature["counts"], policy["frozen_base_policy"], experiment)
                        hip.save_arrays(output, probability=probability, selection_keep=keep, record_retention=retention,
                                        feature_path=np.asarray(str(path)), checkpoint=prior["checkpoint"],
                                        policy_path=np.asarray(str(policy_path)), inference_uses_CT=np.asarray(False),
                                        correction=np.zeros(len(keep), dtype=np.float32))
                    print(f"Posterior {held_out}/{prefix}_{op}/{path.stem}: retained {keep.mean():.3f}", flush=True)


def paired_effect(values: np.ndarray) -> dict:
    n = len(values)
    signs = np.asarray(list(itertools.product((-1, 1), repeat=n)))
    p = float(np.mean(np.abs((signs * values).mean(axis=1)) >= abs(values.mean()) - 1e-12))
    samples = (np.asarray(list(itertools.product(range(n), repeat=n))) if n <= 6 else
               np.random.default_rng(20261006).integers(0, n, size=(100000, n)))
    intervals = np.quantile(values[samples].mean(axis=1), (0.025, 0.975))
    sd = float(values.std(ddof=1))
    return {"mean_chamfer_reduction_mm": float(values.mean()), "sd_paired_reduction_mm": sd,
            "bootstrap_specimen_percentile_95_interval_mm": intervals.tolist(),
            "exact_paired_sign_flip_two_sided_p": p,
            "standardized_paired_effect_dz": float(values.mean() / sd) if sd else None,
            "specimens_improved": int((values > 0).sum()), "n_specimens": n}


def summarize(cfg: dict, study: Path, comparisons: dict | None = None) -> None:
    root = study / "evaluation"
    rows = []
    for path in sorted(root.glob("specimen*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        for method, result in case["metrics"].items():
            for geometry in ("pointset", "surface"):
                rows.append({"specimen": case["specimen"], "anatomy": case["anatomy"], "method": method,
                             "geometry": geometry, "retained_fraction": result["retained_fraction"], **result[geometry]})
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(root / "cases.csv", index=False)
    numeric = [c for c in table.select_dtypes(include="number").columns if c not in ("points", "mesh_vertices", "mesh_triangles")]
    macro = table.groupby(["specimen", "method", "geometry"])[numeric].mean().reset_index()
    macro.to_csv(root / "specimens.csv", index=False)
    if len(set(zip(table.specimen, table.anatomy))) != len(cfg["specimens"]) * len(cfg["anatomies"]):
        return
    endpoints = ("chamfer_l1_mm", "hd95_mm", "fscore_1mm", "coverage_1mm", "normal_consistency", "retained_fraction")
    summary_path = root / "summary.json"
    summary = (json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else
               {"n_independent": len(cfg["specimens"]), "independent_unit": "specimen",
                "statistics": "equal anatomy means within specimen; specimen SD and paired effects",
                "methods": {}, "paired_surface_effects": {}})
    for geometry in ("pointset", "surface"):
        saved_methods = summary["methods"].setdefault(geometry, {})
        for method, data in macro[macro.geometry == geometry].groupby("method"):
            if method not in saved_methods:
                saved_methods[method] = {e: {"mean": float(data[e].mean()), "sd": float(data[e].std(ddof=1))} for e in endpoints}
    paired = macro[macro.geometry == "surface"].pivot(index="specimen", columns="method", values="chamfer_l1_mm")
    if comparisons is None:
        comparisons = {"pfad_balanced": ("pfad_selection", "pfad_pooled", "set_transformer", "pfad_balanced_sor_count_matched"),
                       "set_transformer_balanced": ("set_transformer", "set_transformer_pooled", "set_transformer_balanced_sor_count_matched")}
    for candidate, controls in comparisons.items():
        for control in controls:
            key = candidate + "_vs_" + control
            if key not in summary["paired_surface_effects"]:
                summary["paired_surface_effects"][key] = paired_effect((paired[control] - paired[candidate]).to_numpy())
    hip.write_json(root / "summary.json", summary)
    for method, endpoints_by_name in summary["methods"]["surface"].items():
        print(f"Cohort {method}: CD {endpoints_by_name['chamfer_l1_mm']['mean']:.4f}, "
              f"HD95 {endpoints_by_name['hd95_mm']['mean']:.4f}, F1 {endpoints_by_name['fscore_1mm']['mean']:.4f}", flush=True)


def evaluate(cfg: dict, experiment: dict, base: Path, study: Path, learned: list[str] | None = None, control_budgets: tuple[str, ...] = ("pfad_balanced", "set_transformer_balanced"), comparisons: dict | None = None) -> None:
    if cfg.get("cohort") == "lower_limb":
        from run_pfad_lower_limb_risk import evaluate as evaluate_lower_limb
        evaluate_lower_limb(cfg, experiment, base, study, learned, control_budgets, comparisons)
        return
    import open3d as o3d
    import trimesh

    if learned is None:
        learned = [VARIANTS[v][0] + "_" + op for v in experiment["prior_variants"] for op in experiment["operators"]]
    for path in hip.hip_feature_paths(cfg, cfg["specimens"]):
        result_path = study / "evaluation" / (path.stem + ".json")
        baseline_root = ROOT / cfg["baseline_evaluation_root"] if cfg.get("baseline_evaluation_root") else base / "evaluation" / "hip_loso_inner_policy"
        baseline = json.loads((baseline_root / (path.stem + ".json")).read_text(encoding="utf-8"))
        if experiment.get("reuse_evaluation_root"):
            saved_case = json.loads((ROOT / experiment["reuse_evaluation_root"] / (path.stem + ".json")).read_text(encoding="utf-8"))
            baseline["metrics"].update(saved_case["metrics"])
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {**baseline, "protocol": study.name, "metrics": dict(baseline["metrics"])}
        expected = learned + [m + "_" + control for m in control_budgets
                              for control in ("sor_count_matched", "plane_count_matched", "random_count_matched")]
        if all(m in result["metrics"] for m in expected):
            continue
        with np.load(path) as feature:
            rays = hip.core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                                 feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
            points, counts = rays.points_mm, feature["counts"]
            reference, _ = hip.physical_reference(cfg, feature, rays, path.stem)
            plane_score = -(np.abs(feature["plane_centre_mm"]) + feature["plane_disagreement_mm"])
            specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
        masks = {"raw": np.ones(len(points), dtype=bool)}
        for _, (_, _, method, protocol) in VARIANTS.items():
            with np.load(hip.sota_prediction_path(cfg, protocol, path)) as prediction:
                masks[method] = prediction["selection_keep"].astype(bool)
        with np.load(hip.sota_prediction_path(cfg, "hip_loso_inner_policy_controls", path)) as controls:
            masks.update({name: controls[name].astype(bool) for name in controls.files if name.endswith("matched")})
        for method, root in experiment.get("reuse_prediction_roots", {}).items():
            with np.load(ROOT / root / path.name) as prediction:
                masks[method] = prediction["selection_keep"].astype(bool)
        for method in learned:
            with np.load(study / "predictions" / method / path.name) as prediction:
                masks[method] = prediction["selection_keep"].astype(bool)
        distance = cKDTree(points).query(points, k=min(25, len(points)), workers=experiment["workers"])[0]
        scores = {"sor_count_matched": -distance[:, 1:].mean(axis=1), "plane_count_matched": plane_score,
                  "random_count_matched": np.random.default_rng(cfg["seed"]).random(len(points))}
        for method in control_budgets:
            for control, score in scores.items():
                name = method + "_" + control
                masks[name] = hip.count_matched_mask(score, counts, masks[method])
                control_path = study / "predictions" / name / path.name
                if not control_path.exists():
                    hip.save_arrays(control_path, selection_keep=masks[name], inference_uses_CT=np.asarray(False))
        mesh = None
        scene = None
        record_index = np.repeat(np.arange(len(counts)), counts)
        for method in expected:
            if method in result["metrics"]:
                continue
            keep = masks[method]
            identical = next((previous for previous in result["metrics"] if previous in masks and np.array_equal(masks[previous], keep)), None)
            if identical is not None:
                result["metrics"][method] = result["metrics"][identical]
                result.setdefault("reused_identical_support", {})[method] = identical
            else:
                if mesh is None:
                    mesh = trimesh.load_mesh(ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations" / (anatomy + ".stl"), process=True)
                    scene = hip.core.build_open3d_surface_scene(mesh)
                selected = points[keep]
                row = {"retained_fraction": float(keep.mean()),
                       "pointset": hip.core.point_set_metrics(mesh, selected, reference, cfg["normal_neighbours"], scene)}
                surface = hip.core.reconstruct_sweep_topology_surface(selected, rays.directions[keep], record_index[keep],
                            rays.frame_index[keep], rays.column_index[keep], rays.confidence[keep],
                            max_frame_gap=1, max_column_gap_px=64, max_edge_mm=5.0)
                output = study / "surfaces" / path.stem / (method + ".ply")
                output.parent.mkdir(parents=True, exist_ok=True)
                if not o3d.io.write_triangle_mesh(str(output), surface):
                    raise IOError(str(output))
                o3d.utility.random.seed(260831)
                sampled = np.asarray(surface.sample_points_uniformly(cfg["surface_sample_points"]).points)
                row["surface"] = hip.core.point_set_metrics(mesh, sampled, reference, cfg["normal_neighbours"], scene)
                row["surface"].update(mesh_vertices=len(surface.vertices), mesh_triangles=len(surface.triangles))
                result["metrics"][method] = row
            hip.write_json(result_path, result)
            print(f"Surface {path.stem}/{method}: CD {result['metrics'][method]['surface']['chamfer_l1_mm']:.4f}", flush=True)
    summarize(cfg, study, comparisons)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("graphs", "calibrate", "predict", "evaluate", "all"))
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/cross_sweep_consensus.json"))
    args = parser.parse_args()
    experiment = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / experiment["base_config"]).read_text(encoding="utf-8"))
    base, study = ROOT / cfg["output_root"], ROOT / experiment["output_root"]
    if args.stage in ("graphs", "all"):
        for path in hip.hip_feature_paths(cfg, cfg["specimens"]):
            build_graphs(cfg, experiment, graph_study(experiment, study), path)
    if args.stage in ("calibrate", "all"):
        calibrate(cfg, experiment, base, study)
    if args.stage in ("predict", "all"):
        predict(cfg, experiment, base, study)
    if args.stage in ("evaluate", "all"):
        evaluate(cfg, experiment, base, study)


if __name__ == "__main__":
    main()

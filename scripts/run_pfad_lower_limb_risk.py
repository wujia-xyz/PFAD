"""First evaluation of geometric-utility selectors on the original 42 cases.

Existing source labels, acquisition features, references and baseline metrics
are read directly. New candidates retain the original observation coordinates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import run_pfad_hip as hip
import run_pfad_support_consensus as geometry

ROOT = hip.ROOT


def baseline(cfg: dict, path: Path) -> dict:
    if cfg.get("baseline_evaluation_root"):
        saved = json.loads((ROOT / cfg["baseline_evaluation_root"] / (path.stem + ".json")).read_text(encoding="utf-8"))
        return {"specimen": saved["specimen"], "anatomy": saved["anatomy"],
                "reference_policy": saved["reference_policy"], "current_coordinate_update_mm": 0.0,
                "legacy_coordinate_policy": saved["legacy_coordinate_policy"], "inference_uses_CT": False,
                "metrics": {method: saved["metrics"][method] for method in ("raw", "pfad_selection", "set_transformer")}}
    legacy = ROOT / cfg["legacy_result_root"]
    points = json.loads((legacy / "selector_attentive_loocv/nested_policy" /
                         (path.stem + ".pointset.json")).read_text(encoding="utf-8"))
    surfaces = json.loads((legacy / "surface_attentive_nested/sweep_topology_f1_c64_e5" /
                           path.stem / "surface.json").read_text(encoding="utf-8"))
    comparator = json.loads((ROOT / cfg["reference_archive_root"] /
                             (path.stem + ".json")).read_text(encoding="utf-8"))
    clean = next(row for row in comparator["conditions"] if row["condition"]["family"] == "clean")
    retained = {}
    for method, root in (("pfad_selection", cfg["pfad_predictions"]),
                         ("set_transformer", cfg["set_transformer_predictions"])):
        with np.load(ROOT / root / path.name) as prediction:
            retained[method] = float(prediction["selection_keep"].mean())
    return {"specimen": path.stem.split("_")[0], "anatomy": path.stem.split("_", 1)[1],
            "reference_policy": cfg["reference_policy"], "current_coordinate_update_mm": 0.0,
            "legacy_coordinate_policy": "PFAD and Set Transformer use their original common bounded geometric update",
            "inference_uses_CT": False,
            "metrics": {
                "raw": {"retained_fraction": 1.0, "pointset": points["all_points_metrics"]["raw"],
                        "surface": surfaces["metrics"]["raw"]},
                "pfad_selection": {"retained_fraction": retained["pfad_selection"],
                        "pointset": points["all_points_metrics"]["selector_refined"],
                        "surface": surfaces["metrics"]["deployed"]},
                "set_transformer": {"retained_fraction": retained["set_transformer"],
                        "pointset": clean["metrics"]["set_transformer"],
                        "surface": comparator["clean_surface_metrics"]["set_transformer"]}}}


def evaluate(cfg: dict, settings: dict, base: Path, study: Path, learned: list[str] | None,
             control_budgets: tuple[str, ...], comparisons: dict | None) -> None:
    import open3d as o3d
    import trimesh

    if learned is None:
        raise ValueError("The source experiment requires an explicit method list")
    expected = learned + [m + "_" + control for m in control_budgets
                         for control in ("sor_count_matched", "plane_count_matched", "random_count_matched")]
    for path in hip.hip_feature_paths(cfg, cfg["specimens"]):
        output = study / "evaluation" / (path.stem + ".json")
        if output.exists():
            result = json.loads(output.read_text(encoding="utf-8"))
        else:
            result = baseline(cfg, path)
            if settings.get("reuse_evaluation_root"):
                previous = json.loads((ROOT / settings["reuse_evaluation_root"] /
                                       (path.stem + ".json")).read_text(encoding="utf-8"))
                result["metrics"].update(previous["metrics"])
            result["protocol"] = study.name
        if all(method in result["metrics"] for method in expected):
            continue
        with np.load(path) as feature:
            rays = hip.core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                                 feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
            points, counts = rays.points_mm, feature["counts"]
            plane_score = -(np.abs(feature["plane_centre_mm"]) + feature["plane_disagreement_mm"])
        with np.load(ROOT / cfg["reference_archive_root"] / (path.stem + "_reference.npz")) as reference:
            first_hits = reference["points_mm"]
        masks = {"raw": np.ones(len(points), dtype=bool)}
        # Corrected legacy selections are excluded from identical-support reuse:
        # matching a mask does not make their vertex coordinates identical.
        for method, root in settings.get("reuse_prediction_roots", {}).items():
            with np.load(ROOT / root / path.name) as prediction:
                masks[method] = prediction["selection_keep"].astype(bool)
        if settings.get("reuse_evaluation_root"):
            previous_predictions = (ROOT / settings["reuse_evaluation_root"]).parent / "predictions"
            for method in result["metrics"]:
                previous_prediction = previous_predictions / method / path.name
                if method in masks or not previous_prediction.is_file():
                    continue
                with np.load(previous_prediction) as prediction:
                    if ("coordinate_update_mm" in prediction.files
                            and float(prediction["coordinate_update_mm"]) == 0.0):
                        masks[method] = prediction["selection_keep"].astype(bool)
        for method in learned:
            with np.load(study / "predictions" / method / path.name) as prediction:
                masks[method] = prediction["selection_keep"].astype(bool)
        distances = cKDTree(points).query(points, k=min(25, len(points)), workers=settings["workers"])[0]
        scores = {"sor_count_matched": -distances[:, 1:].mean(axis=1), "plane_count_matched": plane_score,
                  "random_count_matched": np.random.default_rng(cfg["seed"]).random(len(points))}
        for method in control_budgets:
            for control, score in scores.items():
                name = method + "_" + control
                masks[name] = hip.count_matched_mask(score, counts, masks[method])
                prediction_path = study / "predictions" / name / path.name
                if not prediction_path.exists():
                    hip.save_arrays(prediction_path, selection_keep=masks[name], inference_uses_CT=np.asarray(False),
                                    coordinate_update_mm=np.asarray(0.0))
        mesh, scene = None, None
        record_index = np.repeat(np.arange(len(counts)), counts)
        for method in expected:
            if method in result["metrics"]:
                continue
            keep = masks[method]
            identical = next((prior for prior in result["metrics"] if prior in masks and
                              np.array_equal(masks[prior], keep)), None)
            if identical is not None:
                result["metrics"][method] = result["metrics"][identical]
                result.setdefault("reused_identical_support", {})[method] = identical
            else:
                if mesh is None:
                    target = Path(cfg["dataset_root"]) / result["specimen"] / "CT_bone_segmentations" / (result["anatomy"] + ".stl")
                    mesh = trimesh.load_mesh(target, process=True)
                    scene = hip.core.build_open3d_surface_scene(mesh)
                selected = points[keep]
                row = {"retained_fraction": float(keep.mean()),
                       "pointset": hip.core.point_set_metrics(mesh, selected, first_hits, cfg["normal_neighbours"], scene)}
                surface = hip.core.reconstruct_sweep_topology_surface(selected, rays.directions[keep], record_index[keep],
                              rays.frame_index[keep], rays.column_index[keep], rays.confidence[keep],
                              max_frame_gap=1, max_column_gap_px=64, max_edge_mm=5.0)
                destination = study / "surfaces" / path.stem / (method + ".ply")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not o3d.io.write_triangle_mesh(str(destination), surface):
                    raise IOError(str(destination))
                if not len(surface.triangles):
                    raise ValueError(f"Empty selected surface: {path.stem}/{method}")
                o3d.utility.random.seed(260831)
                sampled = np.asarray(surface.sample_points_uniformly(cfg["surface_sample_points"]).points)
                row["surface"] = hip.core.point_set_metrics(mesh, sampled, first_hits, cfg["normal_neighbours"], scene)
                row["surface"].update(mesh_vertices=len(surface.vertices), mesh_triangles=len(surface.triangles))
                result["metrics"][method] = row
            hip.write_json(output, result)
            print(f"Source surface {path.stem}/{method}: CD {result['metrics'][method]['surface']['chamfer_l1_mm']:.4f}", flush=True)
    geometry.summarize(cfg, study, comparisons)

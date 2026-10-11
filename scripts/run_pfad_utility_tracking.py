"""First frozen-model pose sensitivity for geometric utility on both cohorts."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

import run_pfad_geometric_risk as risk
import run_pfad_posterior_coverage as spatial
import run_pfad_support_consensus as geometry

hip = risk.hip
ROOT = hip.ROOT
UTILITY = "risk_set_transformer_capped_8"
HARD = "risk_set_transformer_binary"
METHODS = ("raw", "utility_spatial", "hard_spatial", "hard_matched", "sor_count_matched")
RAY_FIELDS = ("origins_mm", "directions", "depths_mm", "confidence", "frame_index", "column_index")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class LimitedTree(cKDTree):
    def query(self, *args, **kwargs):
        kwargs["workers"] = 2
        return super().query(*args, **kwargs)


def conditions(settings: dict) -> list[dict]:
    return [{"id": f"pose_{str(float(level)).replace('.', 'p')}_r{repeat}",
             "level": float(level), "replicate": repeat}
            for level in settings["levels"] for repeat in range(settings["replicates"])]


def load_arrays(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def original_rays(cfg: dict, meta: dict, feature: dict, case: str) -> tuple:
    source, query = [], []
    if cfg.get("cohort") == "lower_limb":
        cache = ROOT / meta["raw_ray_root"] / (case + ".npz")
        if cache.exists():
            with np.load(cache) as data:
                for index in range(len(feature["records"])):
                    source.append(hip.core.Rays(**{key: data[f"s{index}_{key}"] for key in RAY_FIELDS}))
                    query.append(hip.core.Rays(**{key: data[f"q{index}_{key}"] for key in RAY_FIELDS}))
        else:
            dataset = ROOT / cfg["dataset_root"]
            for index, record in enumerate(feature["records"]):
                acquisition = hip.core.load_record(dataset, str(feature["specimen"]), str(feature["anatomy"]), str(record))
                combined = hip.core.extract_rays(acquisition, stride=4, offset=0, line_mode="skeleton")
                parts = [combined.column_index % 8 == 0, combined.column_index % 32 == 4]
                s, q = [hip.core.Rays(**{key: getattr(combined, key)[mask] for key in RAY_FIELDS}) for mask in parts]
                if len(q) != int(feature["counts"][index]):
                    raise ValueError(f"Acquisition query count differs: {case}/{record}")
                source.append(s)
                query.append(q)
            hip.save_arrays(cache, **{f"{kind}{index}_{key}": getattr(rays, key)
                for kind, records in (("s", source), ("q", query)) for index, rays in enumerate(records) for key in RAY_FIELDS})
    else:
        specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
        for record in hip.hip_records(cfg, specimen, anatomy):
            with np.load(hip.record_cache(cfg, specimen, record)) as data:
                source.append(hip.core.Rays(**{key: data["source_" + key] for key in RAY_FIELDS}))
                query.append(hip.core.Rays(**{key: data["query_" + key] for key in RAY_FIELDS}))
    return source, query


def transform_rays(rays, rotation, translation, pivot):
    return hip.core.Rays(
        origins_mm=(rays.origins_mm - pivot) @ rotation.T + pivot + translation,
        directions=rays.directions @ rotation.T, depths_mm=rays.depths_mm,
        confidence=rays.confidence, frame_index=rays.frame_index, column_index=rays.column_index)


def perturbed_features(settings: dict, meta: dict, cfg: dict, clean: Path,
                       study: Path, condition: dict) -> Path:
    case = clean.stem
    if meta.get("pose_feature_root"):
        cached = ROOT / meta["pose_feature_root"] / case / (condition["id"] + ".npz")
        if cached.exists():
            return cached
    output = study / "features" / case / (condition["id"] + ".npz")
    if output.exists():
        return output
    feature = load_arrays(clean)
    source, query = original_rays(cfg, meta, feature, case)
    specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
    released_transforms = None
    if meta.get("pose_transform_root"):
        released_transforms = read(ROOT / meta["pose_transform_root"] / case / (condition["id"] + ".json"))["transforms"]
    else:
        rng = np.random.default_rng(np.random.SeedSequence([
            settings["hip_seed"], int(specimen.replace("specimen", "")),
            cfg["anatomies"].index(anatomy), condition["replicate"]]))
    transformed_source, transformed_query, transforms = [], [], []
    for index, (s, q) in enumerate(zip(source, query, strict=True)):
        if released_transforms is not None:
            transform = released_transforms[index]
            rotation, translation, pivot = [np.asarray(transform[key]) for key in ("rotation", "translation_mm", "pivot_mm")]
        else:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            rotation = Rotation.from_rotvec(axis * np.deg2rad(condition["level"])).as_matrix()
            translation = direction * condition["level"]
            pivot = q.points_mm.mean(axis=0)
        transformed_source.append(transform_rays(s, rotation, translation, pivot))
        transformed_query.append(transform_rays(q, rotation, translation, pivot))
        transforms.append({"rotation": rotation.tolist(), "translation_mm": translation.tolist(),
                           "pivot_mm": pivot.tolist()})
    anchor, centre, disagreement, nearest, neighbourhood, evidence, frames, counts = hip.core.case_anchor_arrays(
        transformed_source, transformed_query)
    feature.update(analytic=anchor, plane_centre_mm=centre, plane_disagreement_mm=disagreement,
                   cross_sweep_nearest_mm=nearest, cross_sweep_neighbourhood_mm=neighbourhood,
                   source_evidence=evidence, counts=counts,
                   agreement=np.clip(1 - disagreement / hip.core.AGREEMENT_SCALE_MM, 0, 1))
    mapping = {"origins_mm": "ray_origins_mm", "directions": "ray_directions", "depths_mm": "ray_depths_mm",
               "confidence": "ray_confidence", "frame_index": "ray_record_frame", "column_index": "ray_column"}
    for field, key in mapping.items():
        dtype = np.int32 if field in ("frame_index", "column_index") else np.float32
        feature[key] = np.concatenate([getattr(q, field) for q in transformed_query]).astype(dtype)
    feature["pose_transforms"] = np.asarray(json.dumps(transforms))
    feature["condition"] = np.asarray(json.dumps(condition))
    hip.save_arrays(output, **feature)
    return output


def frozen_model(cfg: dict, settings: dict, meta: dict, kind: str, specimen: str, method: str, device):
    bundle = meta.get(kind + "_checkpoint_root")
    if bundle is None:
        return risk.load_frozen_model(cfg, settings, ROOT / settings["output_root"], specimen, method, device)
    checkpoint = ROOT / bundle / specimen / "model.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    training = [item for item in cfg["specimens"] if item != specimen]
    epochs = settings.get("method_epochs", {}).get(method, settings["epochs"])
    if saved["method"] != method or saved["training_specimens"] != training or saved["epoch"] < epochs:
        raise ValueError("Frozen model and completed specimen split must agree")
    if saved["anatomy_order"] != cfg["anatomies"]:
        raise ValueError("Frozen anatomy order differs from the acquisition")
    model = risk.build_model(method, settings, device)
    model.load_state_dict(saved["state_dict"])
    model.class_factors = saved.get("class_factors", (1.0, 1.0))
    model.checkpoint_path = str(checkpoint)
    return model.eval()


def quotas(keep: np.ndarray, counts: np.ndarray) -> np.ndarray:
    split = np.r_[0, np.cumsum(counts)].astype(int)
    return np.asarray([keep[start:end].sum() for start, end in zip(split[:-1], split[1:])], dtype=np.uint64)


def top_counts(score: np.ndarray, counts: np.ndarray, budget: np.ndarray) -> np.ndarray:
    keep = np.zeros(len(score), dtype=bool)
    start = 0
    for count, number in zip(counts, budget, strict=True):
        end = start + int(count)
        selected = np.argsort(-score[start:end], kind="stable")[:int(number)]
        keep[start + selected] = True
        start = end
    return keep


def spatial_masks(study: Path, case: str, path: Path, counts: np.ndarray, jobs: list[tuple], clean_graph_root: str | None = None) -> list[np.ndarray]:
    output = [None] * len(jobs)
    active, indexes = [], []
    for index, (q, budget, policy) in enumerate(jobs):
        if policy["radius_mm"] == 0:
            output[index] = top_counts(q, counts, budget)
        else:
            active.append((q.astype(np.float64), budget, policy["radius_mm"], policy["confidence_weight"], "posterior"))
            indexes.append(index)
    if active:
        graph_study = study / "spatial" / case
        engine = {"voxel_mm": 1.0, "radii_mm": [max(job[2] for job in active)],
                  "runtime_distribution": "Ubuntu", "engine": ".cache/pfad_posterior_coverage",
                  "engine_source": "scripts/pfad_posterior_coverage.cpp"}
        if clean_graph_root:
            engine["reuse_graph_root"] = clean_graph_root
        spatial.prepare_graph(engine, graph_study, path)
        masks = spatial.engine_jobs(engine, graph_study, path.stem, graph_study / "scratch" / path.stem, active)
        for index, mask in zip(indexes, masks, strict=True):
            output[index] = mask
    return output


def predict_conditions(settings: dict, meta: dict, cfg: dict, path: Path, study: Path) -> list[tuple]:
    case, specimen = path.stem, path.stem.split("_", 1)[0]
    clean = load_arrays(path)
    counts = clean["counts"]
    with np.load(ROOT / meta["utility_mask_root"] / path.name) as selected:
        utility_keep = selected["selection_keep"].astype(bool)
    with np.load(ROOT / meta["hard_mask_root"] / path.name) as selected:
        hard_keep = selected["selection_keep"].astype(bool)
    utility_budget, hard_budget = quotas(utility_keep, counts), quotas(hard_keep, counts)
    up = read(ROOT / meta["utility_spatial_policy"].format(specimen=specimen))["selected"]
    hp = read(ROOT / meta["hard_spatial_policy"].format(specimen=specimen))["selected"]
    original_spatial = read(ROOT / meta["utility_spatial_config"])
    clean_graph_root = str(spatial.graph_directory(original_spatial, ROOT / original_spatial["output_root"], case).parent)
    items = [(path, {"id": "clean", "level": 0.0, "replicate": 0})]
    items.extend((perturbed_features(settings, meta, cfg, path, study, c), c) for c in conditions(settings))
    settings_u, settings_h = read(ROOT / meta["utility_model_config"]), read(ROOT / meta["hard_model_config"])
    device = torch.device("cpu")
    model_u = model_h = None
    for feature_path, condition in items:
        output = study / "predictions" / case / (condition["id"] + ".npz")
        if output.exists():
            continue
        start = time.monotonic()
        if condition["id"] == "clean":
            with np.load(ROOT / meta["utility_field_root"] / path.name) as data:
                utility_q = 1 - data["probability"][:, 0]
            with np.load(ROOT / meta["hard_field_root"] / path.name) as data:
                hard_q = 1 - data["probability"][:, 0]
            matched, = spatial_masks(study, case, feature_path, counts, [(hard_q, utility_budget, up)], clean_graph_root)
            masks = {"utility_spatial": utility_keep, "hard_spatial": hard_keep, "hard_matched": matched}
        else:
            if model_u is None:
                model_u = frozen_model(cfg, settings_u, meta, "utility", specimen, UTILITY, device)
                model_h = frozen_model(cfg, settings_h, meta, "hard", specimen, HARD, device)
            _, p_u = risk.risk_probability(cfg, settings_u, feature_path, model_u, device)
            _, p_h = risk.risk_probability(cfg, settings_h, feature_path, model_h, device)
            utility_q, hard_q = 1 - p_u[:, 0], 1 - p_h[:, 0]
            masks_list = spatial_masks(study, case, feature_path, counts, [
                (utility_q, utility_budget, up), (hard_q, hard_budget, hp), (hard_q, utility_budget, up)])
            masks = dict(zip(("utility_spatial", "hard_spatial", "hard_matched"), masks_list, strict=True))
            with np.load(feature_path) as feature:
                points = feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
            distance = cKDTree(points).query(points, k=min(25, len(points)), workers=2)[0][:, 1:].mean(axis=1)
            masks["sor_count_matched"] = top_counts(-distance, counts, utility_budget)
        if not np.isfinite(utility_q).all() or not np.isfinite(hard_q).all():
            raise ValueError(f"Nonfinite frozen field: {case}/{condition['id']}")
        for name, keep in masks.items():
            expected = hard_budget if name == "hard_spatial" else utility_budget
            if not np.array_equal(quotas(keep, counts), expected):
                raise ValueError(f"Quota not preserved: {case}/{condition['id']}/{name}")
        hip.save_arrays(output, utility_q=utility_q, hard_q=hard_q, **{name + "_keep": keep for name, keep in masks.items()},
            condition=np.asarray(json.dumps(condition)), feature_path=np.asarray(str(feature_path)),
            coordinate_update_mm=np.asarray(0.0), inference_uses_CT=np.asarray(False),
            utility_budget=utility_budget, hard_budget=hard_budget)
        graph = study / "spatial" / case / "graphs" / feature_path.stem
        if graph.resolve().is_relative_to(study.resolve()):
            for filename in ("graph.json", "pointer.bin", "column.bin", "distance.bin", "voxel.bin", "record.bin"):
                cache = graph / filename
                if cache.is_file():
                    cache.unlink()
        print(f"Frozen pose prediction {case}/{condition['id']}: {time.monotonic()-start:.1f}s, CPU", flush=True)
    return items


def clean_reference(cfg: dict, path: Path) -> np.ndarray:
    if cfg.get("cohort") == "lower_limb":
        with np.load(ROOT / cfg["reference_archive_root"] / (path.stem + "_reference.npz")) as data:
            return data["points_mm"]
    with np.load(path) as feature, np.load(ROOT / cfg["output_root"] / "references" / (path.stem + ".npz")) as data:
        mask = data["visible"]
        return feature["ray_origins_mm"][mask] + data["target_depth_mm"][mask, None] * feature["ray_directions"][mask]


def evaluate_case(settings: dict, meta: dict, cfg: dict, path: Path, study: Path, items: list[tuple]) -> None:
    import open3d as o3d
    import trimesh
    specimen, anatomy = path.stem.split("_", 1)
    original = read(ROOT / meta["clean_evaluation_root"] / (path.stem + ".json"))["metrics"]
    clean_names = {"raw": "raw", "utility_spatial": meta["clean_utility_method"],
                  "hard_spatial": meta["clean_hard_method"],
                  "sor_count_matched": meta["clean_utility_method"] + "_sor_count_matched"}
    target = scene = reference = None
    for feature_path, condition in items:
        destination = study / "evaluation" / path.stem / (condition["id"] + ".json")
        result = read(destination) if destination.exists() else {
            "specimen": specimen, "anatomy": anatomy, "condition": condition, "metrics": {},
            "reference": "fixed unperturbed visible interfaces", "coordinates": "perturbed tracking, acquired depths preserved",
            "model_fitted": False, "policy_reselected": False}
        if set(METHODS).issubset(result["metrics"]):
            continue
        feature = load_arrays(feature_path)
        predicted = load_arrays(study / "predictions" / path.stem / (condition["id"] + ".npz"))
        points = feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
        record = np.repeat(np.arange(len(feature["counts"])), feature["counts"])
        masks = {"raw": np.ones(len(points), dtype=bool)}
        masks.update({name: predicted[name + "_keep"].astype(bool) for name in METHODS[1:] if name + "_keep" in predicted})
        if condition["id"] == "clean":
            result["metrics"].update({name: original[key] for name, key in clean_names.items()})
        for name in METHODS:
            if name in result["metrics"]:
                continue
            alias = next((other for other in result["metrics"] if other in masks and np.array_equal(masks[other], masks[name])), None)
            if alias is not None:
                result["metrics"][name] = result["metrics"][alias]
                result.setdefault("identical_support_reuse", {})[name] = alias
                continue
            if target is None:
                dataset = Path(cfg["dataset_root"])
                if not dataset.is_absolute():
                    dataset = ROOT / dataset
                target = trimesh.load_mesh(dataset / specimen / "CT_bone_segmentations" / (anatomy + ".stl"), process=True)
                scene = hip.core.build_open3d_surface_scene(target)
                reference = clean_reference(cfg, path)
            keep = masks[name]
            mesh = hip.core.reconstruct_sweep_topology_surface(
                points[keep], feature["ray_directions"][keep], record[keep], feature["ray_record_frame"][keep],
                feature["ray_column"][keep], feature["ray_confidence"][keep], max_frame_gap=1,
                max_column_gap_px=64, max_edge_mm=5.0)
            if not len(mesh.triangles):
                raise ValueError(f"Empty first pose surface: {path.stem}/{condition['id']}/{name}")
            output = study / "surfaces" / path.stem / condition["id"] / (name + ".ply")
            output.parent.mkdir(parents=True, exist_ok=True)
            o3d.io.write_triangle_mesh(str(output), mesh)
            o3d.utility.random.seed(settings["surface_sample_seed"])
            sampled = np.asarray(mesh.sample_points_uniformly(settings["surface_sample_points"]).points)
            metric = {"retained_fraction": float(keep.mean()),
                "pointset": hip.core.point_set_metrics(target, points[keep], reference, cfg["normal_neighbours"], scene),
                "surface": hip.core.point_set_metrics(target, sampled, reference, cfg["normal_neighbours"], scene)}
            metric["surface"].update(mesh_vertices=len(mesh.vertices), mesh_triangles=len(mesh.triangles))
            result["metrics"][name] = metric
            hip.write_json(destination, result)
            print(f"Pose surface {path.stem}/{condition['id']}/{name}: CD {metric['surface']['chamfer_l1_mm']:.3f}", flush=True)
        hip.write_json(destination, result)


def run_case(config_path: str, cohort: str, case: str) -> None:
    settings = read(Path(config_path))
    meta = settings["cohorts"][cohort]
    cfg = read(ROOT / meta["base_config"])
    torch.set_num_threads(settings["threads_per_worker"])
    hip.core.cKDTree = LimitedTree
    study = ROOT / settings["output_root"] / cohort
    path = next(p for p in hip.hip_feature_paths(cfg, cfg["specimens"]) if p.stem == case)
    start = time.monotonic()
    items = predict_conditions(settings, meta, cfg, path, study)
    evaluate_case(settings, meta, cfg, path, study, items)
    print(f"Pose case complete {cohort}/{case}: {time.monotonic()-start:.1f}s", flush=True)


def summarize(settings: dict, cohort: str) -> None:
    import pandas as pd
    meta = settings["cohorts"][cohort]
    cfg = read(ROOT / meta["base_config"])
    study = ROOT / settings["output_root"] / cohort
    rows = []
    expected = {(p.stem, c["id"]) for p in hip.hip_feature_paths(cfg, cfg["specimens"])
                for c in [{"id": "clean"}] + conditions(settings)}
    present = set()
    for path in (study / "evaluation").glob("*/*.json"):
        data = read(path)
        if set(METHODS).issubset(data["metrics"]):
            present.add((path.parent.name, data["condition"]["id"]))
        for method, metrics in data["metrics"].items():
            for representation in ("pointset", "surface"):
                rows.append({"specimen": data["specimen"], "anatomy": data["anatomy"],
                    "level": data["condition"]["level"], "replicate": data["condition"]["replicate"],
                    "method": method, "geometry": representation, "retained_fraction": metrics["retained_fraction"],
                    **metrics[representation]})
    if not rows:
        return
    out = study / "evaluation"
    table = pd.DataFrame(rows)
    table.to_csv(out / "cases.csv", index=False)
    numeric = ["chamfer_l1_mm", "hd95_mm", "fscore_1mm", "coverage_1mm", "normal_consistency", "retained_fraction"]
    anatomy = table.groupby(["specimen", "anatomy", "level", "method", "geometry"])[numeric].mean().reset_index()
    macro = anatomy.groupby(["specimen", "level", "method", "geometry"])[numeric].mean().reset_index()
    macro.to_csv(out / "specimens.csv", index=False)
    if present != expected:
        return
    summary_path = out / "summary.json"
    if summary_path.exists():
        return
    summary = {"independent_unit": "specimen", "n_independent": len(cfg["specimens"]), "replicates": settings["replicates"],
        "levels": [0.0] + settings["levels"], "quota_policy": settings["quota_policy"], "model_fitted": False,
        "policy_reselected": False, "methods": {}, "paired_effects": {}}
    for level in summary["levels"]:
        summary["methods"][str(level)] = {}
        for method in METHODS:
            values = macro[(macro.level == level) & (macro.method == method) & (macro.geometry == "surface")]
            summary["methods"][str(level)][method] = {
                name: {"mean": float(values[name].mean()), "sd": float(values[name].std(ddof=1))} for name in numeric}
        a = macro[(macro.level == level) & (macro.method == settings["primary_method"]) & (macro.geometry == "surface")].set_index("specimen")
        controls = ["hard_matched"] if level == 0 else settings["controls"]
        for control in controls:
            b = macro[(macro.level == level) & (macro.method == control) & (macro.geometry == "surface")].set_index("specimen").loc[a.index]
            gain = geometry.paired_effect((b.chamfer_l1_mm - a.chamfer_l1_mm).to_numpy())
            cov = geometry.paired_effect((a.coverage_1mm - b.coverage_1mm).to_numpy())
            cov = {{"mean_chamfer_reduction_mm": "mean_coverage_gain", "sd_paired_reduction_mm": "sd_paired_coverage_gain",
                    "bootstrap_specimen_percentile_95_interval_mm": "bootstrap_specimen_percentile_95_interval"}.get(k, k): v for k, v in cov.items()}
            summary["paired_effects"][f"{level}/{control}"] = {"paired_chamfer": gain, "paired_coverage": cov}
    import sys
    sys.path.insert(0, str(ROOT / "scripts/manuscript/tmi_heads_only"))
    from generate_geometric_selection_figures import adjust_holm_family
    for endpoint in ("paired_chamfer", "paired_coverage"):
        adjust_holm_family({key: value[endpoint] for key, value in summary["paired_effects"].items()})
    hip.write_json(summary_path, summary)
    print(f"Complete frozen-pose summary {cohort}: {len(cfg['specimens'])} independent specimen means", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "summarize"))
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/utility_tracking_sensitivity.json"))
    parser.add_argument("--case", action="append", help="cohort/case; completed cells are reused")
    parser.add_argument("--cohort", choices=("hip", "lower_limb"), help="restrict to one complete cohort")
    args = parser.parse_args()
    settings = read(Path(args.config))
    if args.stage == "run":
        spatial.compile_engine({"runtime_distribution": "Ubuntu", "engine": ".cache/pfad_posterior_coverage",
            "engine_source": "scripts/pfad_posterior_coverage.cpp"})
        tasks = []
        for cohort, meta in settings["cohorts"].items():
            if args.cohort and cohort != args.cohort:
                continue
            cfg = read(ROOT / meta["base_config"])
            tasks.extend((cohort, p.stem) for p in hip.hip_feature_paths(cfg, cfg["specimens"]))
        if args.case:
            tasks = [tuple(case.split("/", 1)) for case in args.case]
            if args.cohort:
                tasks = [task for task in tasks if task[0] == args.cohort]
        with ProcessPoolExecutor(max_workers=settings["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_case, str(Path(args.config).resolve()), *task): task for task in tasks}
            for future in as_completed(futures):
                future.result()
    for cohort in settings["cohorts"]:
        if not args.cohort or cohort == args.cohort:
            summarize(settings, cohort)


if __name__ == "__main__":
    main()

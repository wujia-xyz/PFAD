"""Shared helpers for the extended evaluation (cluster selectors, learned point classifiers,
positional ablation, off-target removal, runtime, sweep count and failure cases).

Every function here either imports an existing project function unchanged or is a
line-for-line copy of the evaluation code in run_pfad_lower_limb_risk.evaluate /
run_pfad_support_consensus.evaluate restricted to one mask. Outputs go to
results/extended_evaluation/. Set PFAD_DATA_ROOT to override the UltraBones100k root of
configs/pfad/lower_limb_utility_base.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_pfad_hip as hip  # noqa: E402
import run_pfad_geometric_policy as gp  # noqa: E402
import run_pfad_support_consensus as geometry  # noqa: E402
import run_pfad_posterior_coverage as spatial  # noqa: E402

ROOT = hip.ROOT
OUT_ROOT = ROOT / "results" / "extended_evaluation"
ENGINE = ".cache/pfad_posterior_coverage"
ENGINE_SOURCE = "scripts/pfad_posterior_coverage.cpp"
MAIN = "risk_set_transformer_capped_8"
FINAL = MAIN + "_posterior_coverage"

COHORTS = {
    "lower_limb": {
        "base_config": "configs/pfad/lower_limb_utility_base.json",
        "risk_config": "configs/pfad/lower_limb_geometric_utility.json",
        "spatial_config": "configs/pfad/lower_limb_posterior_coverage.json",
        "risk_root": "results/pfad_lower_limb_geometric_utility",
        "spatial_root": "results/pfad_lower_limb_posterior_coverage",
        "graph_root": "results/pfad_lower_limb_posterior_coverage/graphs",
        "paper": "paper_results/lower_limb/geometric_utility",
    },
    "hip": {
        "base_config": "configs/pfad/ultrabones_hip.json",
        "risk_config": "configs/pfad/capped_geometric_risk.json",
        "spatial_config": "configs/pfad/capped_posterior_coverage.json",
        "risk_root": "results/pfad_hip/capped_geometric_risk",
        "spatial_root": "results/pfad_hip/capped_posterior_coverage",
        "graph_root": "results/pfad_hip/posterior_coverage/graphs",
        "paper": "paper_results/hip/geometric_utility",
    },
}

CASE_COLUMNS = ["specimen", "anatomy", "method", "geometry", "retained_fraction", "accuracy_mean_mm",
                "accuracy_median_mm", "accuracy_p95_mm", "chamfer_l1_mm", "completeness_mean_mm",
                "completeness_median_mm", "completeness_p95_mm", "coverage_1mm", "coverage_2mm", "fscore_1mm",
                "fscore_2mm", "hd95_mm", "normal_angle_mean_deg", "normal_angle_median_deg",
                "normal_consistency", "points", "precision_1mm", "precision_2mm", "mesh_triangles",
                "mesh_vertices"]
ENDPOINTS = ("chamfer_l1_mm", "hd95_mm", "fscore_1mm", "coverage_1mm", "normal_consistency", "retained_fraction")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_cfg(cohort: str) -> dict:
    cfg = read_json(ROOT / COHORTS[cohort]["base_config"])
    if cohort == "lower_limb" and os.environ.get("PFAD_DATA_ROOT"):
        cfg["dataset_root"] = os.environ["PFAD_DATA_ROOT"]
    cfg["cohort"] = cohort
    return cfg


def feature_paths(cfg: dict, specimens: list[str]) -> list[Path]:
    return hip.hip_feature_paths(cfg, specimens)


def case_inputs(cfg: dict, path: Path) -> dict:
    with np.load(path) as feature:
        rays = hip.core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                             feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
        counts = feature["counts"].astype(np.int64)
        specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
        if cfg["cohort"] == "lower_limb":
            with np.load(ROOT / cfg["reference_archive_root"] / (path.stem + "_reference.npz")) as reference:
                first_hits = reference["points_mm"]
            mesh_path = ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations" / (anatomy + ".stl")
        else:
            first_hits, _ = hip.physical_reference(cfg, feature, rays, path.stem)
            mesh_path = ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations" / (anatomy + ".stl")
    return {"rays": rays, "counts": counts, "specimen": specimen, "anatomy": anatomy,
            "reference": first_hits, "mesh_path": mesh_path}


_MESH: dict = {}


def target_mesh(mesh_path: Path):
    import trimesh
    key = str(mesh_path)
    if key not in _MESH:
        _MESH.clear()
        mesh = trimesh.load_mesh(mesh_path, process=True)
        _MESH[key] = (mesh, hip.core.build_open3d_surface_scene(mesh))
    return _MESH[key]


def evaluate_mask(cfg: dict, inputs: dict, keep: np.ndarray, ply_path: Path | None = None) -> dict:
    """Identical surface pipeline to the original evaluate(): mesh, sample, metrics."""
    import open3d as o3d

    rays, counts = inputs["rays"], inputs["counts"]
    keep = np.asarray(keep, dtype=bool)
    mesh, scene = target_mesh(inputs["mesh_path"])
    points = rays.points_mm
    record_index = np.repeat(np.arange(len(counts)), counts)
    selected = points[keep]
    row = {"retained_fraction": float(keep.mean()),
           "pointset": hip.core.point_set_metrics(mesh, selected, inputs["reference"], cfg["normal_neighbours"], scene)}
    surface = hip.core.reconstruct_sweep_topology_surface(
        selected, rays.directions[keep], record_index[keep], rays.frame_index[keep], rays.column_index[keep],
        rays.confidence[keep], max_frame_gap=1, max_column_gap_px=64, max_edge_mm=5.0)
    if ply_path is not None:
        ply_path.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_triangle_mesh(str(ply_path), surface):
            raise IOError(str(ply_path))
    if not len(surface.triangles):
        row["surface"] = None
        row["empty_surface"] = True
        return row
    o3d.utility.random.seed(260831)
    sampled = np.asarray(surface.sample_points_uniformly(cfg["surface_sample_points"]).points)
    row["surface"] = hip.core.point_set_metrics(mesh, sampled, inputs["reference"], cfg["normal_neighbours"], scene)
    row["surface"].update(mesh_vertices=len(surface.vertices), mesh_triangles=len(surface.triangles))
    return row


def metric_rows(specimen: str, anatomy: str, method: str, result: dict) -> list[dict]:
    rows = []
    for geometry_name in ("pointset", "surface"):
        metrics = result.get(geometry_name)
        if metrics is None:
            continue
        row = {"specimen": specimen, "anatomy": anatomy, "method": method, "geometry": geometry_name,
               "retained_fraction": result["retained_fraction"]}
        row.update({k: metrics.get(k) for k in CASE_COLUMNS[5:] if k in metrics})
        rows.append(row)
    return rows


def spatial_settings(graph_root: Path | None) -> dict:
    settings = {"engine": ENGINE, "engine_source": ENGINE_SOURCE, "voxel_mm": 1.0, "radii_mm": [1.0, 2.0, 4.0],
                "runtime_distribution": "Ubuntu"}
    ensure_engine(settings)
    if graph_root is not None:
        settings["reuse_graph_root"] = str(graph_root.relative_to(ROOT)) if graph_root.is_absolute() else str(graph_root)
    return settings


_COMPILED: set = set()


def ensure_engine(settings: dict) -> None:
    """Build the coverage engine from scripts/pfad_posterior_coverage.cpp when it is missing or older."""
    settings.setdefault("engine_source", ENGINE_SOURCE)
    key = (settings["engine"], settings.get("runtime_distribution"))
    if key not in _COMPILED:
        spatial.compile_engine(settings)
        _COMPILED.add(key)


def quota_mask(utility: np.ndarray, counts: np.ndarray, policy: dict) -> tuple[np.ndarray, np.ndarray]:
    threshold = np.inf if policy["threshold"] is None else policy["threshold"]
    keep, _ = hip.core.coverage_constrained_selector_mask(utility, threshold, counts, policy["minimum_record_retention"])
    split = np.r_[0, np.cumsum(counts)].astype(int)
    budget = np.asarray([keep[a:b].sum() for a, b in zip(split[:-1], split[1:])], dtype=np.uint64)
    return keep, budget


def spatial_mask(settings: dict, study: Path, case: str, utility: np.ndarray, budget: np.ndarray, keep: np.ndarray,
                 policy: dict, operator: str = "posterior") -> np.ndarray:
    if policy["radius_mm"] == 0:
        return keep.copy()
    jobs = [(utility.astype(np.float64), budget, policy["radius_mm"], policy["confidence_weight"], operator)]
    return spatial.engine_jobs(settings, study, case, study / "scratch" / "outer" / case, jobs)[0]


def paired(values: np.ndarray, cohort: str) -> dict:
    effect = geometry.paired_effect(np.asarray(values, dtype=float))
    if cohort == "hip":
        effect.pop("exact_paired_sign_flip_two_sided_p", None)
    return effect


def specimen_means(table, endpoints=ENDPOINTS):
    surface = table[table.geometry == "surface"]
    return surface.groupby(["specimen", "method"])[list(endpoints)].mean().reset_index()


def paper_cases(cohort: str):
    import pandas as pd
    return pd.read_csv(ROOT / COHORTS[cohort]["paper"] / "cases.csv")

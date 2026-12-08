"""Cluster-based selectors on the same candidate sets (acquired coordinates).

dbscan_cluster: Open3D DBSCAN (min_points 10), keep clusters with size >= tau * largest;
    (eps, tau) chosen per outer fold on training specimens by the main method's inner criterion
    (point Chamfer: teacher distance accuracy + first-intersection completeness, case mean over
    training specimens; each specimen has three anatomies so this equals anatomy-then-specimen mean).
    Cases above 200,000 candidates: 1-mm voxel downsampling (voxel centroids) to below 200,000,
    DBSCAN on the centroids, labels carried back to every candidate through its voxel.
dbscan_largest_sor: merge_records_and_denoise of main_UltraBones100k.py in the official NeuralBoneReg code
    with its defaults: work cap 200,000 (seeded random subsample), DBSCAN eps 2 mm, min_points 10,
    keep the largest cluster, then Open3D SOR nb_neighbors 20, std_ratio 2.0. No selection.
No per-sweep quota; retained counts are set by each method.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common as c

EPS = (1.0, 2.0, 4.0)
TAUS = (1.0, 0.5, 0.2, 0.1, 0.05)
MIN_POINTS = 10
WORK_POINTS = 200000
SEED = 20261207


def case_points(path: Path) -> np.ndarray:
    with np.load(path) as feature:
        return (feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]).astype(np.float64)


def dbscan(points: np.ndarray, eps: float) -> np.ndarray:
    import open3d as o3d
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    return np.asarray(pcd.cluster_dbscan(eps=eps, min_points=MIN_POINTS), dtype=np.int64)


def voxel_labels(points: np.ndarray, eps: float) -> tuple[np.ndarray, dict]:
    if len(points) <= WORK_POINTS:
        return dbscan(points, eps), {"downsampled": False}
    width = 1.0
    while True:
        _, inverse, counts = np.unique(np.floor(points / width).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        if len(counts) <= WORK_POINTS:
            break
        width *= 1.25
    inverse = inverse.ravel()
    centroids = np.column_stack([np.bincount(inverse, weights=points[:, a]) / counts for a in range(3)])
    labels = dbscan(centroids, eps)
    return labels[inverse], {"downsampled": True, "voxel_mm": width, "working_points": int(len(counts))}


def labels_for_case(args: tuple) -> str:
    path, out = args
    points = case_points(path)
    for eps in EPS:
        destination = out / "labels" / f"{path.stem}_eps{eps:g}.npz"
        if destination.exists():
            continue
        labels, info = voxel_labels(points, eps)
        c.hip.save_arrays(destination, labels=labels, info=np.asarray(json.dumps(info)))
    return path.stem


def tau_mask(labels: np.ndarray, tau: float) -> np.ndarray:
    if labels.max() < 0:
        return np.zeros(len(labels), dtype=bool)
    sizes = np.bincount(labels[labels >= 0])
    kept = np.flatnonzero(sizes >= tau * sizes.max())
    return np.isin(labels, kept)


def largest_sor_mask(points: np.ndarray) -> tuple[np.ndarray, dict]:
    import open3d as o3d
    index = np.arange(len(points))
    info = {"subsampled": False}
    if len(points) > WORK_POINTS:
        index = np.sort(np.random.default_rng(SEED).choice(len(points), WORK_POINTS, replace=False))
        info = {"subsampled": True, "working_points": WORK_POINTS}
    labels = dbscan(points[index], 2.0)
    if labels.max() >= 0:
        index = index[labels == np.bincount(labels[labels >= 0]).argmax()]
    keep = np.zeros(len(points), dtype=bool)
    if len(index):
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[index]))
        _, survivors = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        keep[index[np.asarray(survivors, dtype=np.int64)]] = True
    info["retained"] = int(keep.sum())
    return keep, info


def load_mask(out: Path, case: str, eps: float, tau: float) -> np.ndarray:
    with np.load(out / "labels" / f"{case}_eps{eps:g}.npz") as data:
        return tau_mask(data["labels"], tau)


def select(cfg: dict, out: Path) -> None:
    base = c.ROOT / cfg["output_root"]
    paths = {p.stem: p for p in c.feature_paths(cfg, cfg["specimens"])}
    inner = {}
    for stem, path in paths.items():
        data = c.gp.case_geometry(cfg, path, base, 16)
        inner[stem] = {(eps, tau): (*c.gp.point_chamfer(data, mask), float(mask.mean())) if (mask := load_mask(out, stem, eps, tau)).any()
                       else (np.inf, np.inf, np.inf, 0.0) for eps in EPS for tau in TAUS}
        c.gp.cached_geometry.cache_clear()
    for outer in cfg["specimens"]:
        training = [s for s in cfg["specimens"] if s != outer]
        cases = [p.stem for p in c.feature_paths(cfg, training)]
        rows = []
        for eps in EPS:
            for tau in TAUS:
                values = np.asarray([inner[s][(eps, tau)] for s in cases])
                rows.append({"eps_mm": eps, "tau": tau, "min_points": MIN_POINTS, "point_chamfer_mm": float(values[:, 0].mean()),
                             "accuracy_mm": float(values[:, 1].mean()), "completeness_mm": float(values[:, 2].mean()),
                             "retained_fraction": float(values[:, 3].mean())})
        best = min(rows, key=lambda r: (r["point_chamfer_mm"], -r["retained_fraction"], r["eps_mm"], -r["tau"]))
        c.hip.write_json(out / "policies" / f"{outer}_dbscan_cluster.json",
                         {"held_out": outer, "training_specimens": training, "selected": best, "candidates": rows,
                          "criterion": "training-only case-mean point Chamfer (same as the main inner geometric criterion)",
                          "test_CT_used_for_selection": False})
        print(f"dbscan_cluster policy {outer}: eps {best['eps_mm']}, tau {best['tau']}, inner CD {best['point_chamfer_mm']:.4f}", flush=True)


def predict_and_evaluate(cfg: dict, out: Path, specimens: list[str]) -> None:
    for path in c.feature_paths(cfg, specimens):
        outer = path.stem.split("_")[0]
        policy = c.read_json(out / "policies" / f"{outer}_dbscan_cluster.json")["selected"]
        masks = {"dbscan_cluster": load_mask(out, path.stem, policy["eps_mm"], policy["tau"])}
        masks["dbscan_largest_sor"], info = largest_sor_mask(case_points(path))
        for method, keep in masks.items():
            c.hip.save_arrays(out / "predictions" / method / path.name, selection_keep=keep, inference_uses_CT=np.asarray(False),
                              coordinate_update_mm=np.asarray(0.0))
        evaluation = out / "evaluation" / (path.stem + ".json")
        result = c.read_json(evaluation) if evaluation.exists() else {"specimen": outer, "anatomy": path.stem.split("_", 1)[1],
                                                                      "metrics": {}, "policy": policy, "largest_sor": info}
        inputs = None
        for method, keep in masks.items():
            if method in result["metrics"]:
                continue
            if not keep.any() or keep.sum() < 3:
                result["metrics"][method] = {"retained_fraction": float(keep.mean()), "pointset": None, "surface": None, "empty_selection": True}
                continue
            inputs = inputs or c.case_inputs(cfg, path)
            result["metrics"][method] = c.evaluate_mask(cfg, inputs, keep, out / "surfaces" / path.stem / (method + ".ply"))
            c.hip.write_json(evaluation, result)
            s = result["metrics"][method]["surface"]
            print(f"{path.stem}/{method}: retained {keep.mean():.3f}, CD {s['chamfer_l1_mm'] if s else float('nan'):.4f}", flush=True)
        c.hip.write_json(evaluation, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=("lower_limb", "hip"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = c.load_cfg(args.cohort)
    out = c.OUT_ROOT / "cluster_selectors" / args.cohort
    paths = c.feature_paths(cfg, cfg["specimens"])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stem in pool.map(labels_for_case, [(p, out) for p in paths]):
            print(f"labels {stem}", flush=True)
    select(cfg, out)
    predict_and_evaluate(cfg, out, cfg["specimens"])


if __name__ == "__main__":
    main()

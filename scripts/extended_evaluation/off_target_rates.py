"""Off-target removal rates (post hoc; CT distances never enter any selection).

Off-surface candidate: target_surface_distance_mm > 8 mm; near-surface: <= 2 mm (training label
archives, hip.teacher_path). Per case and method on the retained set:
  removal rate of off-surface points = removed off / all off   (undefined when a case has none)
  retention rate of near-surface points = kept near / all near
  off-surface share of the retained set = kept off / kept
Raw reports only the share. Aggregation: case -> specimen mean over anatomies -> cohort mean and
SD across specimens; per anatomy: one case per specimen -> mean and SD across specimens.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as c

OFF_MM, NEAR_MM = 8.0, 2.0
SOR = (20, 2.0)


def sources(cohort: str) -> dict[str, Path | None]:
    spatial = c.ROOT / c.COHORTS[cohort]["spatial_root"] / "predictions"
    return {
        "raw": None,
        "sor_standard": c.OUT_ROOT / "off_target" / cohort / "sor_standard",
        "sor_count_matched": spatial / f"{c.FINAL}_sor_count_matched",
        "plane_count_matched": spatial / f"{c.FINAL}_plane_count_matched",
        "random_count_matched": spatial / f"{c.FINAL}_random_count_matched",
        "dbscan_cluster": c.OUT_ROOT / "cluster_selectors" / cohort / "predictions" / "dbscan_cluster",
        "dbscan_largest_sor": c.OUT_ROOT / "cluster_selectors" / cohort / "predictions" / "dbscan_largest_sor",
        "mlp_context": c.OUT_ROOT / "mlp_context" / cohort / "spatial" / "predictions" / "mlp_context_posterior_coverage",
        "pointnet2": c.OUT_ROOT / "pointnet2" / cohort / "spatial" / "predictions" / "pointnet2_posterior_coverage",
        "ours_final": c.ROOT / c.COHORTS[cohort]["paper"] / "predictions",
    }


def case_points(path: Path) -> np.ndarray:
    with np.load(path) as feature:
        return (feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]).astype(np.float64)


def sor_standard(points: np.ndarray, destination: Path) -> np.ndarray:
    if destination.exists():
        with np.load(destination) as data:
            return data["selection_keep"]
    import open3d as o3d
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    _, survivors = pcd.remove_statistical_outlier(nb_neighbors=SOR[0], std_ratio=SOR[1])
    keep = np.zeros(len(points), dtype=bool)
    keep[np.asarray(survivors, dtype=np.int64)] = True
    c.hip.save_arrays(destination, selection_keep=keep, inference_uses_CT=np.asarray(False),
                      nb_neighbors=np.asarray(SOR[0]), std_ratio=np.asarray(SOR[1]))
    return keep


def rates(keep: np.ndarray, off: np.ndarray, near: np.ndarray) -> dict:
    kept = int(keep.sum())
    kept_off = int((keep & off).sum())
    return {"kept": kept, "kept_off": kept_off, "kept_near": int((keep & near).sum()),
            "off_removal_rate": (1.0 - kept_off / off.sum()) if off.any() else np.nan,
            "near_retention_rate": (keep & near).sum() / near.sum() if near.any() else np.nan,
            "off_share_retained": kept_off / kept if kept else np.nan}


def cohort_rows(cohort: str, methods: list[str]) -> list[dict]:
    cfg = c.load_cfg(cohort)
    src = sources(cohort)
    rows = []
    for path in c.feature_paths(cfg, cfg["specimens"]):
        specimen, anatomy = path.stem.split("_", 1)
        with np.load(c.hip.teacher_path(cfg, path)) as teacher:
            distance = teacher["target_surface_distance_mm"].astype(np.float64)
        points = case_points(path)
        if len(distance) != len(points):
            raise ValueError(f"{path.name}: teacher {len(distance)} vs candidates {len(points)}")
        off, near = distance > OFF_MM, distance <= NEAR_MM
        base = {"cohort": cohort, "specimen": specimen, "anatomy": anatomy, "candidates": len(points),
                "off_surface": int(off.sum()), "near_surface": int(near.sum())}
        for method in methods:
            if method == "raw":
                keep = np.ones(len(points), dtype=bool)
            elif method == "sor_standard":
                keep = sor_standard(points, src[method] / path.name)
            else:
                file = src[method] / path.name
                if not file.exists():
                    raise FileNotFoundError(file)
                with np.load(file) as data:
                    keep = data["selection_keep"].astype(bool)
            if len(keep) != len(points):
                raise ValueError(f"{method}/{path.name}: mask {len(keep)} vs candidates {len(points)}")
            row = {**base, "method": method, **rates(keep, off, near)}
            if method == "raw":
                row["off_removal_rate"] = row["near_retention_rate"] = np.nan
            rows.append(row)
        print(f"{path.stem}: off {off.mean():.3f}, near {near.mean():.3f}", flush=True)
    return rows


def summarize(cases: pd.DataFrame) -> pd.DataFrame:
    values = ["off_removal_rate", "near_retention_rate", "off_share_retained"]
    out = []
    specimens = cases.groupby(["cohort", "method", "specimen"])[values].mean().reset_index()
    for (cohort, method), group in specimens.groupby(["cohort", "method"], sort=False):
        row = {"cohort": cohort, "level": "cohort", "anatomy": "all", "method": method, "n_specimens": len(group)}
        for v in values:
            row[v + "_mean"], row[v + "_sd"] = group[v].mean(), group[v].std(ddof=1)
        row["cases_without_off_surface"] = int((cases[(cases.cohort == cohort) & (cases.method == method)].off_surface == 0).sum())
        out.append(row)
    for (cohort, anatomy, method), group in cases.groupby(["cohort", "anatomy", "method"], sort=False):
        row = {"cohort": cohort, "level": "anatomy", "anatomy": anatomy, "method": method, "n_specimens": len(group)}
        for v in values:
            row[v + "_mean"], row[v + "_sd"] = group[v].mean(), group[v].std(ddof=1)
        row["cases_without_off_surface"] = int((group.off_surface == 0).sum())
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorts", nargs="+", default=["lower_limb", "hip"])
    parser.add_argument("--methods", nargs="+", default=list(sources("hip")))
    parser.add_argument("--out", default=str(c.OUT_ROOT / "off_target"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = pd.DataFrame([r for cohort in args.cohorts for r in cohort_rows(cohort, args.methods)])
    order = {m: i for i, m in enumerate(args.methods)}
    cases = cases.sort_values(["cohort", "specimen", "anatomy", "method"], key=lambda s: s.map(order) if s.name == "method" else s)
    cases.to_csv(out / "cases.csv", index=False)
    summary = summarize(cases)
    summary.to_csv(out / "rates.csv", index=False)
    print(summary[summary.level == "cohort"].to_string())


if __name__ == "__main__":
    main()

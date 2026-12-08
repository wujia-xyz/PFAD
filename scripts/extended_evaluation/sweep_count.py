"""Sweep-count sensitivity with every learned and selected quantity frozen.

For a case with S sweeps and each k in {2, 3, 4, 6, 8} below S, three distinct k-sweep subsets are
drawn once (seed 20261207 with specimen number, anatomy index and k) and written to a manifest
before anything is evaluated; failures are recorded, never redrawn. Inside a subset the
cross-sweep evidence is recomputed with core.case_anchor_arrays on the subset's source and query
rays only (the query context is rebuilt from the subset when the case is loaded). The frozen
outer-fold model predicts on CPU; the frozen geometric policy (theta, f) sets the quota; a fresh
CT-free coverage graph and the frozen (rho, lambda) give the final selection. Controls: Raw
(all subset candidates) and SOR with the same per-sweep counts (score: minus the mean distance to
the 24 nearest subset candidates, as in the original control). Reference: CT first interfaces of
the subset rays only (lower limb: per-ray first hits on the target mesh; hip: cached visible
first interfaces). k = S uses the frozen paper results. Subset inputs are built here instead of
through case_inputs/physical_reference. The lower limb reads the per-sweep source and query rays
from the raw_rays/ folder written by scripts/audits/pfad_tcsvt/generate_acquisition_features.py;
set PFAD_RAW_RAYS to that folder.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import common as c

hip, core = c.hip, c.hip.core
KS = (2, 3, 4, 6, 8)
SEED = 20261207
SUBSETS = 3
RAY_FIELDS = ("origins_mm", "directions", "depths_mm", "confidence", "frame_index", "column_index")
RAW_RAYS = Path(os.environ["PFAD_RAW_RAYS"]) if os.environ.get("PFAD_RAW_RAYS") else None
RECOMPUTED = ("analytic", "plane_centre_mm", "plane_disagreement_mm", "cross_sweep_nearest_mm",
              "cross_sweep_neighbourhood_mm", "source_evidence", "frame", "counts", "agreement")
RAY_KEYS = {"origins_mm": "ray_origins_mm", "directions": "ray_directions", "depths_mm": "ray_depths_mm",
            "confidence": "ray_confidence", "frame_index": "ray_record_frame", "column_index": "ray_column"}
RECORD_KEYS = ("records", "record_image_widths", "record_image_heights", "record_scale_mm", "record_frame_counts")
METHODS = ("ours_final", "raw", "sor_count_matched")
OUT = c.OUT_ROOT / "sweep_count"


class LimitedTree(cKDTree):
    def query(self, *args, **kwargs):
        kwargs["workers"] = 2
        return super().query(*args, **kwargs)


def load_arrays(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def case_path(cohort: str, case: str) -> Path:
    cfg = c.load_cfg(cohort)
    return next(p for p in c.feature_paths(cfg, cfg["specimens"]) if p.stem == case)


# ----------------------------------------------------------------------------- manifest
def manifest() -> pd.DataFrame:
    rows = []
    for cohort in ("lower_limb", "hip"):
        cfg = c.load_cfg(cohort)
        for path in c.feature_paths(cfg, cfg["specimens"]):
            with np.load(path) as feature:
                records = [str(r) for r in feature["records"]]
                counts = feature["counts"].astype(int)
                specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
            S = len(records)
            for k in KS:
                if k >= S:
                    continue
                rng = np.random.default_rng(np.random.SeedSequence(
                    [SEED, int(specimen.replace("specimen", "")), cfg["anatomies"].index(anatomy), k]))
                draws: list[tuple] = []
                while len(draws) < SUBSETS:
                    subset = tuple(int(i) for i in np.sort(rng.choice(S, k, replace=False)))
                    if subset not in draws:
                        draws.append(subset)
                for j, subset in enumerate(draws):
                    rows.append({"cohort": cohort, "case": path.stem, "specimen": specimen, "anatomy": anatomy,
                                 "S": S, "k": k, "subset": j, "stem": f"{path.stem}__k{k}_s{j}",
                                 "record_indices": " ".join(map(str, subset)),
                                 "records": " ".join(records[i] for i in subset),
                                 "candidates": int(counts[list(subset)].sum()),
                                 "smallest_sweep_candidates": int(counts[list(subset)].min())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- inputs
def source_query(cohort: str, cfg: dict, feature: dict, case: str) -> tuple[list, list]:
    """Read-only access to the archived per-sweep source and query rays."""
    source, query = [], []
    if cohort == "lower_limb":
        if RAW_RAYS is None:
            raise SystemExit("Set PFAD_RAW_RAYS to the raw_rays/ folder of the lower-limb acquisition features")
        with np.load(RAW_RAYS / (case + ".npz")) as data:
            for index in range(len(feature["records"])):
                source.append(core.Rays(**{key: data[f"s{index}_{key}"] for key in RAY_FIELDS}))
                query.append(core.Rays(**{key: data[f"q{index}_{key}"] for key in RAY_FIELDS}))
    else:
        specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
        records = hip.hip_records(cfg, specimen, anatomy)
        names = [str(r) for r in feature["records"]]
        if len(records) != len(names) or not all(str(r).endswith(n) for r, n in zip(records, names)):
            raise ValueError(f"Record order differs from the archive: {case}")
        for record in records:
            with np.load(hip.record_cache(cfg, specimen, record)) as data:
                source.append(core.Rays(**{key: data["source_" + key] for key in RAY_FIELDS}))
                query.append(core.Rays(**{key: data["query_" + key] for key in RAY_FIELDS}))
    return source, query


def subset_feature(cohort: str, cfg: dict, path: Path, subset: tuple, destination: Path) -> tuple[dict, np.ndarray]:
    feature = load_arrays(path)
    source, query = source_query(cohort, cfg, feature, path.stem)
    counts = feature["counts"].astype(np.int64)
    record_index = np.repeat(np.arange(len(counts)), counts)
    points_mask = np.isin(record_index, subset)
    total = len(record_index)
    anchor, centre, disagreement, nearest, neighbourhood, evidence, frames, sub_counts = core.case_anchor_arrays(
        [source[i] for i in subset], [query[i] for i in subset])
    out = {}
    for key, value in feature.items():
        if key in RECORD_KEYS:
            out[key] = value[list(subset)]
        elif value.ndim >= 1 and value.shape[0] == total and key not in RECOMPUTED:
            out[key] = value[points_mask]
        else:
            out[key] = value
    out.update(analytic=anchor, plane_centre_mm=centre, plane_disagreement_mm=disagreement,
               cross_sweep_nearest_mm=nearest, cross_sweep_neighbourhood_mm=neighbourhood,
               source_evidence=evidence, frame=frames, counts=sub_counts,
               agreement=np.clip(1 - disagreement / core.AGREEMENT_SCALE_MM, 0, 1).astype(np.float32))
    for field, key in RAY_KEYS.items():
        rays = np.concatenate([getattr(query[i], field) for i in subset])
        if not np.array_equal(rays.astype(feature[key].dtype), feature[key][points_mask]):
            raise ValueError(f"Query rays differ from the archived candidates: {path.stem}/{field}")
    if not np.array_equal(sub_counts, counts[list(subset)]):
        raise ValueError(f"Subset counts differ: {path.stem}")
    out["subset_record_indices"] = np.asarray(subset, dtype=np.int64)
    out["subset_of"] = np.asarray(path.name)
    hip.save_arrays(destination, **out)
    return out, points_mask


def lower_limb_ray_hits(cfg: dict, path: Path, feature: dict) -> np.ndarray:
    """Per-ray first hits on the target mesh (NaN for misses), checked against the archived reference."""
    destination = OUT / "lower_limb" / "reference_rays" / path.name
    if destination.exists():
        with np.load(destination) as data:
            return data["target_depth_mm"]
    rays = core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                     feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
    mesh = Path(cfg["dataset_root"]) / str(feature["specimen"]) / "CT_bone_segmentations" / (str(feature["anatomy"]) + ".stl")
    depth, backend = core.ct_first_intersections(mesh, rays)
    finite = np.isfinite(depth)
    hits = rays.origins_mm[finite] + depth[finite, None] * rays.directions[finite]
    with np.load(c.ROOT / cfg["reference_archive_root"] / (path.stem + "_reference.npz")) as reference:
        archived = reference["points_mm"]
    if hits.shape != archived.shape or not np.allclose(hits, archived, atol=1e-5, rtol=0):
        raise ValueError(f"Per-ray first hits differ from the archived reference: {path.stem}")
    hip.save_arrays(destination, target_depth_mm=depth, backend=np.asarray(backend))
    return depth


def subset_reference(cohort: str, cfg: dict, path: Path, clean: dict, points_mask: np.ndarray) -> np.ndarray:
    origins, directions = clean["ray_origins_mm"], clean["ray_directions"]
    if cohort == "lower_limb":
        depth = lower_limb_ray_hits(cfg, path, clean)
        visible = np.isfinite(depth)
    else:
        with np.load(c.ROOT / cfg["output_root"] / "references" / path.name) as data:
            depth, visible = data["target_depth_mm"], data["visible"].astype(bool)
    chosen = visible & points_mask
    return origins[chosen] + depth[chosen, None] * directions[chosen]


def mesh_path(cohort: str, cfg: dict, specimen: str, anatomy: str) -> Path:
    root = Path(cfg["dataset_root"]) if cohort == "lower_limb" else c.ROOT / cfg["dataset_root"]
    return root / specimen / "CT_bone_segmentations" / (anatomy + ".stl")


# ----------------------------------------------------------------------------- frozen model
_MODEL: dict = {}


def frozen_model(cohort: str, specimen: str):
    import torch
    from torch import nn
    key = (cohort, specimen)
    if key not in _MODEL:
        _MODEL.clear()
        path = c.ROOT / c.COHORTS[cohort]["risk_root"] / "checkpoints" / specimen / (c.MAIN + ".pt")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["method"] != c.MAIN or saved["epoch"] < 24:
            raise ValueError(f"Unexpected checkpoint {path}")
        model = core.build_sweep_selector("set_transformer")
        model.fusion[-1] = nn.Linear(model.fusion[-1].in_features, 1)
        model.load_state_dict(saved["state_dict"])
        _MODEL[key] = model.eval()
    return _MODEL[key]


def policies(cohort: str, specimen: str) -> tuple[dict, dict]:
    names = c.COHORTS[cohort]
    geo = c.read_json(c.ROOT / names["risk_root"] / "policies" / f"{specimen}_{c.MAIN}.json")["selected"]
    sp = c.read_json(c.ROOT / names["spatial_root"] / "policies" / f"{specimen}_{c.MAIN}.json")["selected"]
    return geo, sp


def quotas(keep: np.ndarray, counts: np.ndarray) -> np.ndarray:
    split = np.r_[0, np.cumsum(counts)].astype(int)
    return np.asarray([keep[a:b].sum() for a, b in zip(split[:-1], split[1:])], dtype=np.uint64)


# ----------------------------------------------------------------------------- one subset
def run_subset(job: dict, study: Path, evaluate: bool = True) -> dict:
    import torch
    torch.set_num_threads(2)
    core.cKDTree = LimitedTree
    cohort, case, stem = job["cohort"], job["case"], job["stem"]
    subset = tuple(int(i) for i in str(job["record_indices"]).split())
    destination = study / "evaluation" / (stem + ".json")
    if destination.exists():
        return c.read_json(destination)
    cfg = c.load_cfg(cohort)
    path = case_path(cohort, case)
    specimen, anatomy = job["specimen"], job["anatomy"]
    result = {"cohort": cohort, "case": case, "specimen": specimen, "anatomy": anatomy, "S": int(job["S"]),
              "k": int(job["k"]), "subset": int(job["subset"]), "records": job["records"], "metrics": {},
              "frozen": {"model": True, "geometric_policy": True, "spatial_policy": True}, "failure": None}
    start = time.monotonic()
    try:
        feature_path = study / "features" / (stem + ".npz")
        if feature_path.exists():
            feature = load_arrays(feature_path)
            clean = load_arrays(path)
            record_index = np.repeat(np.arange(len(clean["counts"])), clean["counts"])
            points_mask = np.isin(record_index, subset)
        else:
            feature, points_mask = subset_feature(cohort, cfg, path, subset, feature_path)
            clean = load_arrays(path)
        counts = feature["counts"].astype(np.int64)
        model = frozen_model(cohort, specimen)
        case_data = core.load_student_case(feature_path, hip.maximum_sources([feature_path]), anatomy_free=False,
                                           anatomy_order=cfg["anatomies"])
        probability = core.predict_sweep_set_selector(model, case_data, batch_size=8192, device=torch.device("cpu"))
        utility = 1.0 - probability[:, 0]
        if not np.isfinite(utility).all():
            raise ValueError("Nonfinite utility")
        geo, sp = policies(cohort, specimen)
        keep_rank, budget = c.quota_mask(utility, counts, geo)
        settings = c.spatial_settings(None)
        c.spatial.prepare_graph(settings, study, feature_path)
        keep_final = c.spatial_mask(settings, study, stem, utility, budget, keep_rank, sp)
        if not np.array_equal(quotas(keep_final, counts), budget):
            raise ValueError("Spatial selection changed the quota")
        points = feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
        distance = cKDTree(points).query(points, k=min(25, len(points)), workers=2)[0][:, 1:].mean(axis=1)
        keep_sor = hip.count_matched_mask(-distance, counts, keep_final)
        hip.save_arrays(study / "predictions" / (stem + ".npz"), probability=probability, keep_rank=keep_rank,
                        keep_final=keep_final, keep_sor=keep_sor, sweep_budget=budget, inference_uses_CT=np.asarray(False))
        result.update(points=int(len(points)), retained_final=int(keep_final.sum()), sweep_budget=budget.tolist(),
                      geometric_policy=geo, spatial_policy={k: sp[k] for k in ("radius_mm", "confidence_weight")})
        if not evaluate:
            result["seconds"] = time.monotonic() - start
            return {**result, "_arrays": {"feature": feature, "probability": probability, "keep_rank": keep_rank,
                                          "keep_final": keep_final, "keep_sor": keep_sor}}
        reference = subset_reference(cohort, cfg, path, clean, points_mask)
        result["reference_points"] = int(len(reference))
        if len(reference) == 0:
            result["failure"] = "empty_subset_reference"
        else:
            rays = core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                             feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
            inputs = {"rays": rays, "counts": counts, "specimen": specimen, "anatomy": anatomy,
                      "reference": reference, "mesh_path": mesh_path(cohort, cfg, specimen, anatomy)}
            for method, keep in (("ours_final", keep_final), ("raw", np.ones(len(points), dtype=bool)),
                                 ("sor_count_matched", keep_sor)):
                result["metrics"][method] = c.evaluate_mask(cfg, inputs, keep, study / "surfaces" / stem / (method + ".ply"))
    except Exception as error:  # recorded and counted, never redrawn
        result["failure"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()
    result["seconds"] = time.monotonic() - start
    hip.write_json(destination, result)
    return result


def run_case_jobs(jobs: list[dict]) -> list[str]:
    lines = []
    for job in jobs:
        study = OUT / job["cohort"]
        result = run_subset(job, study)
        surface = (result["metrics"].get("ours_final") or {}).get("surface") or {}
        lines.append(f"{job['stem']}: {result.get('failure') or 'ok'}, CD ours {surface.get('chamfer_l1_mm', float('nan')):.3f}, "
                     f"{result.get('seconds', 0):.0f}s")
    return lines


# ----------------------------------------------------------------------------- k = S check
def check_full(cohort: str, case: str) -> dict:
    """Run the subset code with every sweep and compare with the frozen archive and masks."""
    path = case_path(cohort, case)
    with np.load(path) as feature:
        S = len(feature["counts"])
        specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
    job = {"cohort": cohort, "case": case, "specimen": specimen, "anatomy": anatomy, "S": S, "k": S, "subset": 0,
           "stem": f"{case}__full_check", "record_indices": " ".join(map(str, range(S))), "records": "all"}
    study = OUT / "check" / cohort
    result = run_subset(job, study, evaluate=False)
    if result.get("failure"):
        raise RuntimeError(result["failure"])
    arrays = result.pop("_arrays")
    clean = load_arrays(path)
    names = c.COHORTS[cohort]
    report = {"cohort": cohort, "case": case, "S": S}
    for key in RECOMPUTED:
        a, b = np.asarray(arrays["feature"][key], dtype=np.float64), np.asarray(clean[key], dtype=np.float64)
        report[f"max_abs_diff_{key}"] = float(np.abs(a - b).max()) if a.shape == b.shape else "shape mismatch"
    with np.load(c.ROOT / names["risk_root"] / "predictions" / c.MAIN / path.name) as frozen:
        report["max_abs_probability_diff"] = float(np.abs(arrays["probability"] - frozen["probability"]).max())
        report["rank_mask_mismatch"] = int((arrays["keep_rank"] != frozen["selection_keep"].astype(bool)).sum())
    with np.load(c.ROOT / names["paper"] / "predictions" / path.name) as frozen:
        report["final_mask_mismatch_vs_paper"] = int((arrays["keep_final"] != frozen["selection_keep"].astype(bool)).sum())
    with np.load(c.ROOT / names["spatial_root"] / "predictions" / f"{c.FINAL}_sor_count_matched" / path.name) as frozen:
        report["sor_count_matched_mismatch_vs_results"] = int((arrays["keep_sor"] != frozen["selection_keep"].astype(bool)).sum())
    report["points"] = int(len(arrays["keep_final"]))
    report["seconds"] = result["seconds"]
    return report


# ----------------------------------------------------------------------------- summary
def summarize() -> None:
    plan = pd.read_csv(OUT / "manifest.csv")
    rows, failures = [], []
    for job in plan.to_dict("records"):
        path = OUT / job["cohort"] / "evaluation" / (job["stem"] + ".json")
        if not path.exists():
            failures.append({**job, "failure": "not_run"})
            continue
        result = c.read_json(path)
        if result.get("failure"):
            failures.append({**job, "failure": result["failure"]})
        for method in METHODS:
            metrics = result["metrics"].get(method)
            surface = metrics.get("surface") if metrics else None
            if surface is None:
                if metrics is not None:
                    failures.append({**job, "failure": f"empty_surface:{method}"})
                continue
            rows.append({"cohort": job["cohort"], "case": job["case"], "specimen": job["specimen"], "anatomy": job["anatomy"],
                         "S": job["S"], "k": job["k"], "subset": job["subset"], "method": method,
                         "chamfer_l1_mm": surface["chamfer_l1_mm"], "coverage_1mm": surface["coverage_1mm"],
                         "hd95_mm": surface["hd95_mm"], "fscore_1mm": surface["fscore_1mm"],
                         "retained_fraction": metrics["retained_fraction"]})
    subsets = pd.DataFrame(rows)
    subsets.to_csv(OUT / "subsets.csv", index=False)
    pd.DataFrame(failures).to_csv(OUT / "failures.csv", index=False)
    frozen_names = {"ours_final": c.FINAL, "raw": "raw", "sor_count_matched": f"{c.FINAL}_sor_count_matched"}
    out = []
    for cohort in ("lower_limb", "hip"):
        paper = c.paper_cases(cohort)
        paper = paper[paper.geometry == "surface"]
        cases = subsets[subsets.cohort == cohort].groupby(["specimen", "anatomy", "k", "method"])[
            ["chamfer_l1_mm", "coverage_1mm"]].mean().reset_index()
        for k in sorted(cases.k.unique()):
            at_k = cases[cases.k == k]
            for method in METHODS:
                data = at_k[at_k.method == method]
                spec = data.groupby("specimen")[["chamfer_l1_mm", "coverage_1mm"]].mean()
                same = paper[paper.method == frozen_names[method]].merge(data[["specimen", "anatomy"]], on=["specimen", "anatomy"])
                frozen_spec = same.groupby("specimen")[["chamfer_l1_mm", "coverage_1mm"]].mean()
                out.append({"cohort": cohort, "k": int(k), "method": method, "n_cases": len(data), "n_specimens": len(spec),
                            "chamfer_l1_mm_mean": spec.chamfer_l1_mm.mean(), "chamfer_l1_mm_sd": spec.chamfer_l1_mm.std(ddof=1),
                            "coverage_1mm_mean": spec.coverage_1mm.mean(), "coverage_1mm_sd": spec.coverage_1mm.std(ddof=1),
                            "same_cases_at_S_chamfer_mean": frozen_spec.chamfer_l1_mm.mean(),
                            "same_cases_at_S_chamfer_sd": frozen_spec.chamfer_l1_mm.std(ddof=1),
                            "same_cases_at_S_coverage_mean": frozen_spec.coverage_1mm.mean(),
                            "same_cases_at_S_coverage_sd": frozen_spec.coverage_1mm.std(ddof=1)})
        for method in METHODS:
            data = paper[paper.method == frozen_names[method]]
            spec = data.groupby("specimen")[["chamfer_l1_mm", "coverage_1mm"]].mean()
            out.append({"cohort": cohort, "k": "S", "method": method, "n_cases": len(data), "n_specimens": len(spec),
                        "chamfer_l1_mm_mean": spec.chamfer_l1_mm.mean(), "chamfer_l1_mm_sd": spec.chamfer_l1_mm.std(ddof=1),
                        "coverage_1mm_mean": spec.coverage_1mm.mean(), "coverage_1mm_sd": spec.coverage_1mm.std(ddof=1)})
    pd.DataFrame(out).to_csv(OUT / "by_k.csv", index=False)
    print(pd.DataFrame(out).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("manifest", "check", "run", "summarize"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cases", nargs="*", default=[], help="check: cohort:case pairs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "manifest":
        path = OUT / "manifest.csv"
        table = manifest()
        if path.exists():
            if not table.equals(pd.read_csv(path).astype(table.dtypes.to_dict())):
                raise ValueError("A different manifest already exists; the draw is fixed once")
        else:
            table.to_csv(path, index=False)
        print(table.groupby(["cohort", "k"]).agg(subsets=("stem", "size"), cases=("case", "nunique")).to_string())
    elif args.stage == "check":
        reports = [check_full(*item.split(":")) for item in args.cases]
        existing = c.read_json(OUT / "full_check.json") if (OUT / "full_check.json").exists() else []
        hip.write_json(OUT / "full_check.json", existing + reports)
        print(json.dumps(reports, indent=1))
    elif args.stage == "run":
        plan = pd.read_csv(OUT / "manifest.csv", dtype={"record_indices": str})
        groups = [g.to_dict("records") for _, g in plan.groupby("case", sort=False)]
        groups.sort(key=lambda g: -sum(j["candidates"] for j in g))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_case_jobs, g) for g in groups]
            for future in as_completed(futures):
                for line in future.result():
                    print(line, flush=True)
    else:
        summarize()


if __name__ == "__main__":
    main()

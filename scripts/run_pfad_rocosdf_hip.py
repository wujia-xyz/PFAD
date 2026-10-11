"""Prepare physical axial/coronal groups and compare official RoCoSDF."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import subprocess
import time

import numpy as np

import run_pfad_hip as hip
from run_pfad_lower_limb_sota import linux_path

ROOT = hip.ROOT


def prepare(cfg: dict, settings: dict, paths: list[Path]) -> None:
    import open3d as o3d
    for protocol in settings["input_protocols"]:
        study = ROOT / cfg["output_root"] / "sota" / hip.sota_study_name("rocosdf", protocol)
        for path in paths:
            destination = study / "inputs" / path.stem
            if all((destination / name).exists() for name in ("axial.ply", "coronal.ply", "normalization.json")):
                continue
            with np.load(path) as feature:
                points = feature["ray_origins_mm"].astype(np.float64) + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
                records = np.repeat(feature["records"], feature["counts"])
            keep = np.ones(len(points), dtype=bool)
            if protocol is not None:
                with np.load(hip.sota_prediction_path(cfg, protocol, path)) as prediction:
                    if bool(prediction["inference_uses_CT"]):
                        raise ValueError("CT-dependent selections cannot supply a CT-free baseline")
                    if "coordinate_update_mm" in prediction and np.any(prediction["coordinate_update_mm"] != 0):
                        raise ValueError("RoCoSDF inputs must retain the observed coordinates")
                    keep = prediction["selection_keep"].astype(bool)
            selected = points[keep]
            center = (selected.max(axis=0) + selected.min(axis=0)) / 2
            scale = float(np.ptp(selected, axis=0).max())
            destination.mkdir(parents=True, exist_ok=True)
            group_counts = {}
            for direction in ("axial", "coronal"):
                group = np.asarray(["_" + direction + "/" in str(record) for record in records]) & keep
                group_counts[direction] = int(group.sum())
                if group.sum() < 50:
                    raise ValueError(f"Insufficient released {direction} observations: {path.stem}")
                cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector((points[group] - center) / scale))
                if not o3d.io.write_point_cloud(str(destination / (direction + ".ply")), cloud):
                    raise IOError(str(destination))
            hip.write_json(destination / "normalization.json", {"center_mm": center.tolist(), "scale_mm": scale,
                           "input_protocol": protocol or "raw", "group_counts": group_counts, "CT_used": False})
            print(f"RoCo inputs {path.stem}/{protocol or 'raw'}: {group_counts}", flush=True)


def wait_for(paths: list[Path], label: str) -> None:
    if not all(path.exists() for path in paths):
        print(f"Waiting for {label}", flush=True)
    while not all(path.exists() for path in paths):
        time.sleep(20)


def evaluation_config(cfg: dict, settings: dict, protocol: str | None) -> dict:
    evaluation = dict(cfg)
    utility_protocol = settings["utility_input_protocol"]
    gate = settings["support_gate"]
    if protocol == utility_protocol:
        evaluation["sota_support_protocols"] = {gate: utility_protocol}
        evaluation["sota_count_matched_controls"] = False
        evaluation["sota_primary_gate"] = gate
    else:
        evaluation["sota_additional_support_protocols"] = {gate: utility_protocol}
    return evaluation


def evaluate_existing(cfg: dict, settings: dict, paths: list[Path]) -> None:
    """Add the new utility support to completed fields without fitting again."""
    for protocol in settings["input_protocols"]:
        evaluation = evaluation_config(cfg, settings, protocol)
        study = ROOT / cfg["output_root"] / "sota" / hip.sota_study_name("rocosdf", protocol)
        for path in paths:
            run_file = study / "runs" / path.stem / "run.json"
            if run_file.exists() and json.loads(run_file.read_text(encoding="utf-8"))["status"] == "complete":
                hip.evaluate_sota_case(evaluation, path, "rocosdf", protocol)
        hip.summarize_sota(evaluation, "rocosdf", protocol)


def fit_protocol(cfg: dict, settings: dict, path: Path, protocol: str | None) -> None:
    """Fit one independent field; each process retains its own RNG and log."""
    study = ROOT / cfg["output_root"] / "sota" / hip.sota_study_name("rocosdf", protocol)
    run_root = study / "runs" / path.stem
    run_file = run_root / "run.json"
    if run_file.exists() and json.loads(run_file.read_text(encoding="utf-8"))["status"] == "complete":
        print(f"Reusing completed RoCoSDF {path.stem}/{protocol or 'raw'}", flush=True)
        return
    environment = ["CUDA_VISIBLE_DEVICES=0", "OMP_NUM_THREADS=8", "PYTHONPATH=" + settings["runtime_pythonpath"]]
    command = ["wsl.exe", "-d", cfg["sota_wsl_distribution"], "--", "env", *environment,
               cfg["sota_runtime_python"], "-u", linux_path(ROOT / "scripts/run_rocosdf_adapter.py"),
               "--input-dir", linux_path(study / "inputs" / path.stem), "--output-dir", linux_path(run_root),
               "--gpu", "0", "--seed", str(settings["seed"]), "--iterations", str(settings["iterations_per_phase"])]
    run_root.mkdir(parents=True, exist_ok=True)
    print(f"Fitting RoCoSDF {path.stem}/{protocol or 'raw'}; log {run_root / 'fit.log'}", flush=True)
    with (run_root / "fit.log").open("ab", buffering=0) as output:
        subprocess.run(command, check=True, stdout=output, stderr=subprocess.STDOUT)


def run_case(cfg: dict, settings: dict, path: Path) -> None:
    for protocol in settings["input_protocols"]:
        fit_protocol(cfg, settings, path, protocol)
        evaluation = evaluation_config(cfg, settings, protocol)
        hip.evaluate_sota_case(evaluation, path, "rocosdf", protocol)
        hip.summarize_sota(evaluation, "rocosdf", protocol)


def run_queue(cfg: dict, settings: dict, paths: list[Path], scheduled: bool) -> None:
    """Use the available fitting slots, with serial first surface evaluations."""
    maximum = min(2, max(1, int(settings.get("max_fitting_workers", 1))))
    source_summaries = [ROOT / "results/pfad_lower_limb_sota/evaluation" / (method + "_" + condition) / "summary.json"
                        for method in ("ultraboneudf", "funsr") for condition in ("raw", "set_transformer_selected")]
    jobs = [(path, protocol) for path in paths for protocol in settings["input_protocols"]]
    active = {}
    announced = None
    with ThreadPoolExecutor(max_workers=maximum) as executor:
        while jobs or active:
            limit = maximum if not scheduled or all(path.exists() for path in source_summaries) else 1
            if limit != announced:
                print(f"RoCoSDF fitting slots: {limit}; RTX4090 only, official budgets unchanged", flush=True)
                announced = limit
            while jobs and len(active) < limit:
                path, protocol = jobs.pop(0)
                future = executor.submit(fit_protocol, cfg, settings, path, protocol)
                active[future] = (path, protocol)
            done, _ = wait(active, timeout=20, return_when=FIRST_COMPLETED)
            for future in done:
                path, protocol = active.pop(future)
                future.result()
                evaluation = evaluation_config(cfg, settings, protocol)
                hip.evaluate_sota_case(evaluation, path, "rocosdf", protocol)
                hip.summarize_sota(evaluation, "rocosdf", protocol)


def field_diagnostic(cfg: dict, settings: dict, path: Path) -> None:
    """First evaluation of frozen directional fields for one completed case."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree
    protocol=settings["utility_input_protocol"]
    study=ROOT/cfg["output_root"]/"sota"/hip.sota_study_name("rocosdf",protocol)
    run_root=study/"runs"/path.stem
    fields=("axial","coronal","csg_max")
    result_path=ROOT/cfg["output_root"]/"evaluation/sota_rocosdf_field_diagnostic"/(path.stem+".json")
    expected={field+suffix for field in fields for suffix in ("","_utility_gate")}
    if result_path.exists():
        saved=json.loads(result_path.read_text(encoding="utf-8"))
        completed=set(saved["metrics"])|set(saved.get("empty_surfaces",[]))
        if expected.issubset(completed):
            print(f"Reusing completed frozen-field controls for {path.stem}",flush=True)
            return
    command=["wsl.exe","-d",cfg["sota_wsl_distribution"],"--","env","CUDA_VISIBLE_DEVICES=0",
        "OMP_NUM_THREADS=8","PYTHONPATH="+settings["runtime_pythonpath"],
        cfg["sota_runtime_python"],"-u",linux_path(ROOT/"scripts/run_rocosdf_adapter.py"),
        "--input-dir",linux_path(study/"inputs"/path.stem),"--output-dir",linux_path(run_root),
        "--gpu","0","--extract-fields",*fields]
    print(f"Extracting frozen RoCoSDF directional fields for {path.stem}; RTX4090 only",flush=True)
    with (run_root/"fit.log").open("ab",buffering=0) as log:
        subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    result_path=ROOT/cfg["output_root"]/"evaluation/sota_rocosdf_field_diagnostic"/(path.stem+".json")
    values=json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {
        "specimen":path.stem.split("_",1)[0],"anatomy":path.stem.split("_",1)[1],
        "hypothesis":"CSG maximum fusion of partially overlapping directional fields restricts completeness",
        "fitting_input_protocol":protocol,"new_fitting":False,"reference_policy":"image_bounded_unoccluded_first_interface",
        "support_radius_mm":settings["support_radius_mm"],"CT_used_during_field_extraction":False,"metrics":{}}
    refined_path=hip.sota_result_root(cfg,"rocosdf",protocol)/(path.stem+".json")
    refined=json.loads(refined_path.read_text(encoding="utf-8"))["metrics"]
    values["existing_refined_metrics"]={name:refined[name] for name in ("rocosdf","rocosdf_utility_gate")}
    with np.load(path) as feature:
        specimen,anatomy=str(feature["specimen"]),str(feature["anatomy"])
        rays=hip.core.Rays(feature["ray_origins_mm"],feature["ray_directions"],feature["ray_depths_mm"],
            feature["ray_confidence"],feature["ray_record_frame"],feature["ray_column"])
        reference,_=hip.physical_reference(cfg,feature,rays,path.stem)
    with np.load(hip.sota_prediction_path(cfg,protocol,path)) as prediction:
        if bool(prediction["inference_uses_CT"]):
            raise ValueError("CT-dependent selection cannot supply a field diagnostic")
        support=rays.points_mm[prediction["selection_keep"].astype(bool)]
    target=trimesh.load_mesh(ROOT/cfg["dataset_root"]/specimen/"CT_bone_segmentations"/(anatomy+".stl"),process=True)
    scene=hip.core.build_open3d_surface_scene(target)
    tree=cKDTree(support)
    for field in fields:
        original=trimesh.load_mesh(run_root/("field_"+field+".obj"),process=False)
        for gated in (False,True):
            method=field+("_utility_gate" if gated else "")
            if method in values["metrics"] or method in values.get("empty_surfaces",[]):
                continue
            surface=original.copy()
            if gated:
                keep=tree.query(surface.triangles_center,workers=-1)[0]<=settings["support_radius_mm"]
                surface.update_faces(keep)
                surface.remove_unreferenced_vertices()
            if not len(surface.faces):
                values.setdefault("empty_surfaces",[]).append(method)
                hip.write_json(result_path,values)
                print(f"Saved-field diagnostic {method}: empty zero-level surface",flush=True)
                continue
            destination=study/"surfaces"/path.stem/("field_"+method+".ply")
            destination.parent.mkdir(parents=True,exist_ok=True)
            surface.export(destination)
            sampled_mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(surface.vertices)),
                o3d.utility.Vector3iVector(np.asarray(surface.faces,dtype=np.int32)))
            o3d.utility.random.seed(260831)
            sampled=np.asarray(sampled_mesh.sample_points_uniformly(cfg["surface_sample_points"]).points)
            measured=hip.core.point_set_metrics(target,sampled,reference,cfg["normal_neighbours"],scene)
            measured.update(mesh_vertices=len(surface.vertices),mesh_triangles=len(surface.faces),
                retained_face_fraction=len(surface.faces)/len(original.faces),
                bounds_mm=surface.bounds.tolist())
            values["metrics"][method]=measured
            hip.write_json(result_path,values)
            print(f"Saved-field diagnostic {method}: accuracy {measured['accuracy_mean_mm']:.3f}, completeness {measured['completeness_mean_mm']:.3f}, CD {measured['chamfer_l1_mm']:.3f} mm",flush=True)


def run_field_controls(cfg: dict, settings: dict, paths: list[Path], scheduled: bool) -> None:
    """Complete one frozen-field cohort as the original official fits finish."""
    protocol=settings["utility_input_protocol"]
    for path in paths:
        run_root=ROOT/cfg["output_root"]/"sota"/hip.sota_study_name("rocosdf",protocol)/"runs"/path.stem
        metrics_path=hip.sota_result_root(cfg,"rocosdf",protocol)/(path.stem+".json")
        notified=False
        while True:
            try:
                fitted=json.loads((run_root/"run.json").read_text(encoding="utf-8"))["status"]=="complete"
                evaluated={"rocosdf","rocosdf_utility_gate"}.issubset(json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"])
                ready=fitted and evaluated
            except (FileNotFoundError,json.JSONDecodeError,PermissionError):
                ready=False
            if ready: break
            if not scheduled:
                raise ValueError(f"Frozen RoCoSDF control requires a complete fit and first evaluation: {path.stem}")
            if not notified:
                print(f"Waiting for the original completed RoCoSDF utility-input fit: {path.stem}",flush=True)
                notified=True
            time.sleep(20)
        field_diagnostic(cfg,settings,path)
    summarize_field_controls(cfg,settings,paths)
    import sys
    sys.path.insert(0,str(ROOT/"scripts/manuscript/tmi_heads_only"))
    import generate_geometric_selection_figures as paper
    paper.add_official_effects()
    paper.add_source_effects()
    paper.latex_tables()
    if paper.integrate_matched_results():
        paper.render(matched_input=True)
        paper.compile_and_sync_manuscript()


def summarize_field_controls(cfg: dict, settings: dict, paths: list[Path]) -> None:
    """Aggregate the first complete frozen-field cohort, retaining empty outcomes."""
    output=ROOT/cfg["output_root"]/"evaluation/sota_rocosdf_field_diagnostic"
    summary_path=output/"summary.json"
    if summary_path.exists():
        return
    expected={field+suffix for field in ("axial","coronal","csg_max") for suffix in ("","_utility_gate")}
    endpoints=("chamfer_l1_mm","hd95_mm","fscore_1mm","coverage_1mm","normal_consistency",
        "accuracy_mean_mm","completeness_mean_mm")
    rows=[]
    empty={}
    for path in paths:
        values=json.loads((output/(path.stem+".json")).read_text(encoding="utf-8"))
        if not expected.issubset(set(values["metrics"])|set(values.get("empty_surfaces",[]))):
            raise ValueError(f"Incomplete frozen-field case: {path.stem}")
        for method in values.get("empty_surfaces",[]):
            empty.setdefault(method,[]).append(path.stem)
        for method in sorted(expected.intersection(values["metrics"])):
            metric=values["metrics"][method]
            rows.append({"specimen":values["specimen"],"anatomy":values["anatomy"],"method":method,
                **{key:metric[key] for key in endpoints}})
    table=hip.pd.DataFrame(rows)
    table.to_csv(output/"cases.csv",index=False)
    macro=table.groupby(["specimen","method"])[list(endpoints)].mean().reset_index()
    macro.to_csv(output/"specimens.csv",index=False)
    methods={}
    for method in sorted(expected):
        if int((table.method==method).sum())!=len(paths):
            continue
        data=macro[macro.method==method]
        methods[method]={endpoint:{"mean":float(data[endpoint].mean()),"sd":float(data[endpoint].std(ddof=1))}
            for endpoint in endpoints}
    hip.write_json(summary_path,{"independent_unit":"specimen","n_independent":len(cfg["specimens"]),
        "n_cases":len(paths),"methods":methods,"empty_surface_cases":empty,
        "fitting_input_protocol":settings["utility_input_protocol"],"new_fitting":False,
        "CT_used_during_field_extraction":False,
        "scope":"Frozen official directional and unrefined CSG-maximum field controls; released final refined results remain separate."})
    print(f"Complete frozen RoCoSDF field cohort: {len(paths)} cases, {len(methods)} finite full-cohort conditions",flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate-existing", "run", "field-diagnostic", "field-controls"))
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/hip_rocosdf.json"))
    parser.add_argument("--scheduled", action="store_true")
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / settings["base_config"]).read_text(encoding="utf-8"))
    cfg["sota_prediction_roots"] = {**cfg.get("sota_prediction_roots", {}), **settings["prediction_roots"]}
    cfg["sota_support_radius_mm"] = settings["support_radius_mm"]
    paths = hip.hip_feature_paths(cfg, cfg["specimens"])
    prepare(cfg, settings, paths)
    if args.stage == "field-controls":
        run_field_controls(cfg,settings,paths,args.scheduled)
    if args.stage == "field-diagnostic":
        first=next(path for path in paths if path.stem==settings["first_case"])
        field_diagnostic(cfg,settings,first)
    if args.stage == "evaluate-existing":
        evaluate_existing(cfg, settings, paths)
    if args.stage == "run":
        first = next(path for path in paths if path.stem == settings["first_case"])
        if args.scheduled:
            summaries = [ROOT / name for name in settings["before_fit_wait_for"]]
            if settings.get("wait_for_original_source", False):
                summaries.extend(ROOT / "results/pfad_lower_limb_sota/evaluation" / (method + "_" + condition) / "summary.json"
                                 for method in ("ultraboneudf", "funsr") for condition in ("raw", "set_transformer_selected"))
            wait_for(summaries, "required completed input-matched baselines before the next RoCoSDF fitting pipeline")
        ordered = [first] + [path for path in paths if path != first]
        run_queue(cfg, settings, ordered, args.scheduled)
        import sys
        sys.path.insert(0, str(ROOT / "scripts/manuscript/tmi_heads_only"))
        import generate_geometric_selection_figures as paper
        paper.add_official_effects()
        paper.add_source_effects()
        paper.latex_tables()
        if paper.integrate_matched_results():
            paper.render(matched_input=True)
            paper.compile_and_sync_manuscript()


if __name__ == "__main__":
    main()

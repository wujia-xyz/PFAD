"""Select spatial support by expected reliable coverage with frozen models.

Preserve the prior exact point count in every sweep. A partition-matroid
lazy greedy rule trades geometric coverage against mean retained reliability.
Only inner training specimens choose its radius and confidence coefficient.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time

import numpy as np
from scipy.spatial import cKDTree

import run_pfad_geometric_policy as gp
import run_pfad_hip as hip
from run_pfad_lower_limb_sota import linux_path
import run_pfad_support_consensus as geometry

ROOT = hip.ROOT


def runtime_prefix(settings: dict) -> list[str]:
    return ["wsl.exe", "-d", settings["runtime_distribution"], "--"] if os.name == "nt" else []


def engine_path(settings: dict) -> str:
    engine = settings["engine"]
    return engine if PurePosixPath(engine).is_absolute() else linux_path(ROOT / engine)


def compile_engine(settings: dict) -> None:
    # The executable is a disposable local build; no shared environment changes.
    prefix, engine = runtime_prefix(settings), engine_path(settings)
    current=subprocess.run(prefix+["test",engine,"-nt",linux_path(ROOT/settings["engine_source"])],capture_output=True)
    if current.returncode==0:
        return
    subprocess.run(prefix+["mkdir", "-p", str(PurePosixPath(engine).parent)], check=True)
    subprocess.run(prefix+["g++", "-O3", "-std=c++17",
                    linux_path(ROOT / settings["engine_source"]), "-o", engine], check=True)


def graph_directory(settings: dict, study: Path, case: str) -> Path:
    return (ROOT / settings["reuse_graph_root"] if settings.get("reuse_graph_root") else study / "graphs") / case


def prepare_graph(settings: dict, study: Path, path: Path) -> None:
    destination = graph_directory(settings,study,path.stem)
    if (destination / "graph.json").exists():
        return
    with np.load(path) as feature:
        points = feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
        counts = feature["counts"]
    _, voxel = np.unique(np.floor(points / settings["voxel_mm"]).astype(np.int64), axis=0, return_inverse=True)
    number = int(voxel.max()) + 1
    mass = np.bincount(voxel, minlength=number)
    centres = np.column_stack([np.bincount(voxel, weights=points[:, axis], minlength=number) / mass for axis in range(3)])
    tree = cKDTree(centres)
    lengths = tree.query_ball_point(points, max(settings["radii_mm"]), return_length=True, workers=1)
    pointer = np.r_[0, np.cumsum(lengths)].astype(np.uint64)
    column = np.empty(int(pointer[-1]), dtype=np.uint32)
    distance = np.empty(len(column), dtype=np.float32)
    for start in range(0, len(points), 8192):
        groups = tree.query_ball_point(points[start:start+8192], max(settings["radii_mm"]), workers=1)
        for offset, neighbours in enumerate(groups):
            i = start + offset
            selected = slice(int(pointer[i]), int(pointer[i+1]))
            column[selected] = neighbours
            distance[selected] = np.linalg.norm(centres[neighbours] - points[i], axis=1)
    destination.mkdir(parents=True, exist_ok=True)
    for key, data in {"pointer":pointer,"column":column,"distance":distance,"voxel":voxel.astype(np.uint32),
                      "record":np.repeat(np.arange(len(counts), dtype=np.uint32),counts)}.items():
        temporary = destination / (key + ".bin.part")
        data.tofile(temporary)
        temporary.replace(destination / (key + ".bin"))
    hip.write_json(destination / "graph.json", {"points":len(points),"voxel_demands":number,"edges":len(column),
                   "voxel_mm":settings["voxel_mm"],"maximum_radius_mm":max(settings["radii_mm"]),"CT_used":False})
    print(f"Coverage graph {path.stem}: {number} voxels, {len(column)} edges",flush=True)


def source_policy(prior: Path, specimen: str, method: str) -> dict:
    return json.loads((prior / "policies" / f"{specimen}_{method}.json").read_text(encoding="utf-8"))["selected"]


def score_and_budget(cfg: dict, policy_settings: dict, base: Path, prior: Path, path: Path, outer: str, method: str, inner: bool) -> tuple:
    source = gp.prior_path(base, policy_settings, method, path, outer, inner)
    with np.load(source) as prediction, np.load(path) as feature:
        probability, counts = prediction["probability"], feature["counts"]
    policy = source_policy(prior,outer,method)
    q = gp.scores(probability, method, cfg)[policy["score"]]
    keep, _ = hip.core.coverage_constrained_selector_mask(q,np.inf if policy["threshold"] is None else policy["threshold"],counts,policy["minimum_record_retention"])
    split = np.r_[0,np.cumsum(counts)].astype(int)
    budget = np.asarray([keep[start:end].sum() for start,end in zip(split[:-1],split[1:])],dtype=np.uint64)
    return q.astype(np.float64),budget,keep


def engine_jobs(settings: dict, study: Path, case: str, directory: Path, jobs: list[tuple]) -> list[np.ndarray]:
    directory.mkdir(parents=True,exist_ok=True)
    lines,outputs = [],[]
    for index,(q,budget,radius,confidence,operator) in enumerate(jobs):
        score,bud,output = [directory / f"job{index}_{suffix}.bin" for suffix in ("score","budget","keep")]
        q.tofile(score);budget.tofile(bud)
        lines.append(f"{linux_path(score)} {linux_path(bud)} {radius} {confidence} {operator} {linux_path(output)}")
        outputs.append(output)
    manifest=directory / "jobs.txt"
    manifest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    result=subprocess.run(runtime_prefix(settings)+[engine_path(settings),
                    linux_path(graph_directory(settings,study,case)),linux_path(manifest)],capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Coverage engine failed for {case}: {result.stderr.decode('utf-8',errors='replace')}")
    masks=[np.fromfile(path,dtype=np.uint8).astype(bool) for path in outputs]
    # Successful scratch buffers are regenerable; scientific scores, selected
    # masks and the common graph remain. Failed engine buffers stay for repair.
    for index in range(len(jobs)):
        for suffix in ("score","budget","keep"):
            (directory / f"job{index}_{suffix}.bin").unlink()
    manifest.unlink()
    return masks


def measure_case(cfg: dict, settings: dict, policy_settings: dict, base: Path, prior: Path, study: Path, outer: str, path: Path) -> dict:
    destination=study / "inner_scores" / outer / (path.stem+".json")
    if destination.exists():
        return json.loads(destination.read_text(encoding="utf-8"))
    data=gp.case_geometry(cfg,path,base,settings["reference_neighbours"])
    parameters=[(r,w) for r in settings["radii_mm"] for w in settings["confidence_weights"]]
    jobs=[]
    for method in settings["methods"]:
        q,budget,_=score_and_budget(cfg,policy_settings,base,prior,path,outer,method,True)
        jobs.extend((q,budget,r,w,"posterior") for r,w in parameters)
    masks=engine_jobs(settings,study,path.stem,study / "scratch" / outer / path.stem,jobs)
    result={}
    for m,method in enumerate(settings["methods"]):
        rows=[]
        for j,(radius,confidence) in enumerate(parameters):
            keep=masks[m*len(parameters)+j]
            cd,accuracy,completeness=gp.point_chamfer(data,keep)
            rows.append({"radius_mm":radius,"confidence_weight":confidence,"point_chamfer_mm":cd,
                         "accuracy_mm":accuracy,"completeness_mm":completeness,"joint_f1":geometry.f1(keep,data[4]),
                         "retained_fraction":float(keep.mean())})
        result[method]=rows
    hip.write_json(destination,result)
    print(f"Inner posterior coverage {outer}/{path.stem}: {len(jobs)} choices",flush=True)
    return result


def calibrate(cfg: dict, settings: dict, policy_settings: dict, base: Path, prior: Path, study: Path) -> None:
    with ThreadPoolExecutor(max_workers=settings["workers"]) as pool:
        for outer in cfg["specimens"]:
            if all((study / "policies" / f"{outer}_{method}.json").exists() for method in settings["methods"]):
                continue
            training=[s for s in cfg["specimens"] if s!=outer]
            futures=[pool.submit(measure_case,cfg,settings,policy_settings,base,prior,study,outer,p) for p in hip.hip_feature_paths(cfg,training)]
            results=[f.result() for f in futures]
            for method in settings["methods"]:
                if (study / "policies" / f"{outer}_{method}.json").exists():continue
                source=source_policy(prior,outer,method)
                rows=[{"radius_mm":0.0,"confidence_weight":0.0,**{k:source[k] for k in ("point_chamfer_mm","accuracy_mm","completeness_mm","joint_f1","retained_fraction")}}]
                for index in range(len(results[0][method])):
                    row=results[0][method][index]
                    rows.append({key:row[key] if key in ("radius_mm","confidence_weight") else float(np.mean([result[method][index][key] for result in results])) for key in row})
                selected=min(rows,key=lambda row:(row["point_chamfer_mm"],row["radius_mm"],row["confidence_weight"]))
                hip.write_json(study / "policies" / f"{outer}_{method}.json",{"held_out":outer,"training_specimens":training,
                    "source_method":method,"selected":selected,"candidates":rows,"criterion":settings["inner_criterion"],
                    "point_counts":"exact prior count separately in every sweep","test_CT_used_for_selection":False})
                print(f"Coverage policy {outer}/{method}: {selected}",flush=True)
    gp.cached_geometry.cache_clear()


def predict(cfg: dict, settings: dict, policy_settings: dict, base: Path, prior: Path, study: Path) -> None:
    for path in hip.hip_feature_paths(cfg,cfg["specimens"]):
        outer=path.stem.split("_")[0]
        jobs,meta=[],[]
        for method in settings["methods"]:
            if all((study / "predictions" / (method+"_"+operator+"_coverage") / path.name).exists()
                   for operator in settings["operators"]):
                continue
            policy=json.loads((study / "policies" / f"{outer}_{method}.json").read_text(encoding="utf-8"))["selected"]
            q,budget,identity=score_and_budget(cfg,policy_settings,base,prior,path,outer,method,False)
            for operator in settings["operators"]:
                destination=study / "predictions" / (method+"_"+operator+"_coverage") / path.name
                if destination.exists():continue
                if policy["radius_mm"]==0:
                    hip.save_arrays(destination,selection_keep=identity,inference_uses_CT=np.asarray(False),coordinate_update_mm=np.asarray(0.0))
                else:
                    jobs.append((q,budget,policy["radius_mm"],policy["confidence_weight"],operator));meta.append((destination,budget))
        if jobs:
            masks=engine_jobs(settings,study,path.stem,study / "scratch" / "outer" / path.stem,jobs)
            for keep,(destination,budget) in zip(masks,meta):
                hip.save_arrays(destination,selection_keep=keep,sweep_budget=budget,inference_uses_CT=np.asarray(False),coordinate_update_mm=np.asarray(0.0))
        print(f"Posterior coverage support {path.stem}: {len(jobs)} changed objectives",flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","calibrate","predict","evaluate","all"))
    parser.add_argument("--config",default=str(ROOT / "configs/pfad/posterior_coverage.json"))
    parser.add_argument("--additional-control-budget", action="append", default=[],
                        help="First evaluation of extra count-matched controls; completed metrics are reused")
    parser.add_argument("--specimen", action="append", help="Prepare or predict only these outer folds; may be repeated")
    parser.add_argument("--method", action="append", help="Predict only these configured methods; may be repeated")
    args=parser.parse_args()
    settings=json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg=json.loads((ROOT / settings["base_config"]).read_text(encoding="utf-8"))
    policy_settings=json.loads((ROOT / settings["policy_config"]).read_text(encoding="utf-8"))
    base,prior,study=ROOT / cfg["output_root"],ROOT / policy_settings["output_root"],ROOT / settings["output_root"]
    if args.specimen and args.stage not in ("prepare", "predict"):
        parser.error("--specimen applies only to graph preparation or frozen prediction")
    if args.method and args.stage != "predict":
        parser.error("--method applies only to frozen prediction")
    if any(specimen not in cfg["specimens"] for specimen in (args.specimen or [])):
        parser.error("Every requested specimen must be an outer fold in the base configuration")
    if any(method not in settings["methods"] for method in (args.method or [])):
        parser.error("Every requested method must be present in the study configuration")
    if args.specimen:
        cfg = {**cfg, "specimens": list(dict.fromkeys(args.specimen))}
    if args.method:
        settings = {**settings, "methods": list(dict.fromkeys(args.method))}
    if settings.get("wait_for") and args.stage=="all":
        dependency=ROOT/settings["wait_for"]
        if not dependency.exists():
            print("Waiting for the new geometric-risk fits and first evaluation",flush=True)
        while not dependency.exists():time.sleep(20)
    if args.stage in ("prepare","calibrate","predict","all"):
        compile_engine(settings)
    if args.stage in ("prepare","all"):
        with ThreadPoolExecutor(max_workers=settings["workers"]) as pool:
            futures=[pool.submit(prepare_graph,settings,study,p) for p in hip.hip_feature_paths(cfg,cfg["specimens"])]
            for f in futures:f.result()
    if args.stage in ("calibrate","all"):calibrate(cfg,settings,policy_settings,base,prior,study)
    if args.stage in ("predict","all"):predict(cfg,settings,policy_settings,base,prior,study)
    if args.stage in ("evaluate","all"):
        primary=settings["primary_source"]+"_posterior_coverage"
        methods=[m+"_"+op+"_coverage" for m in settings["methods"] for op in settings["operators"]]
        controls=[m for m in methods if m!=primary]+settings["methods"]+[primary+"_sor_count_matched"]
        comparisons={primary:controls, **settings.get("additional_comparisons", {})}
        budgets=tuple(dict.fromkeys([primary]+settings.get("additional_control_budgets", [])+args.additional_control_budget))
        geometry.evaluate(cfg,settings,base,study,learned=methods,control_budgets=budgets,comparisons=comparisons)


if __name__=="__main__":main()

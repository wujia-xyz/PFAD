"""Prepare UltraBonesHip and run PFAD transfer without target CT at inference.

Completed scientific outputs are reused. The primary transfer model is trained
once on the existing 42 lower-limb cases with anatomy identity removed. Hip
leave-one-specimen-out training, when requested, is a separate adaptation study.
"""
from __future__ import annotations

import argparse
import bisect
import ctypes
import gc
import json
import os
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.morphology import skeletonize
import torch

ROOT = Path(__file__).resolve().parents[1]
package_root = ROOT / "src" if (ROOT / "src" / "pfad").exists() else ROOT / "deliverables" / "PFAD" / "src"
sys.path.insert(0, str(package_root))
sys.path.insert(0, str(ROOT / "third_party" / "NeuralBoneReg"))
from pfad import core


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def save_arrays(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def wait_for_extraction(pid: int | None) -> None:
    if pid is None:
        return
    if os.name != "nt":
        raise ValueError("--wait-extraction-pid is a Windows option")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:  # process has already exited
            return
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        print(f"Waiting for archive extraction (PID {pid})", flush=True)
        while kernel.WaitForSingleObject(handle, 30000) == 258:
            pass
        code = ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        if code.value != 0:
            raise RuntimeError(f"Archive extraction failed with exit code {code.value}")
    finally:
        kernel.CloseHandle(handle)


def hip_records(cfg: dict, specimen: str, anatomy: str) -> list[Path]:
    base = ROOT / cfg["dataset_root"] / specimen / "ultrasound_records"
    records = [p for group in cfg["merge_map"][anatomy]
               for p in sorted((base / group).glob("record*")) if p.is_dir()]
    if len(records) < 2:
        raise ValueError(f"Need at least two complete sweeps: {specimen}/{anatomy}")
    return records


def record_cache(cfg: dict, specimen: str, record: Path) -> Path:
    return ROOT / cfg["output_root"] / "records" / specimen / record.parent.name / (record.name + ".npz")


def concatenate_rays(parts: list[core.Rays]) -> core.Rays:
    if not parts:
        raise ValueError("A sweep produced no sampled bone candidates")
    return core.Rays(**{key: np.concatenate([getattr(p, key) for p in parts])
                        for key in core.Rays.__dataclass_fields__})


def project_frame(mask: np.ndarray, row: pd.Series, frame: int, cfg: dict) -> tuple[core.Rays, core.Rays]:
    height, width = mask.shape
    if (height, width) != (829, 638):
        raise ValueError(f"Unexpected native Hip image size: {mask.shape}")
    scale = float(row.space_factor)
    if not np.isclose(scale, 0.080227, rtol=0, atol=1e-7):
        raise ValueError(f"Unexpected Hip pixel scale: {scale}")
    if not np.isclose(float(row.space_factor_2), scale, rtol=0, atol=1e-7):
        raise ValueError("Hip projection expects equal x/y scales")
    rotation = Rotation.from_euler("xyz", [row.euler_x, row.euler_y, row.euler_z], degrees=True).as_matrix()
    translation = np.asarray([row.x, row.y, row.z], dtype=np.float64)
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("Nonfinite tracked pose")
    line = skeletonize(mask >= core.THRESHOLD)
    rows, columns = np.nonzero(line)
    output = []
    for prefix in ("source", "query"):
        stride, offset = cfg[prefix + "_column_stride"], cfg[prefix + "_column_offset"]
        chosen = columns % stride == offset
        rr, cc = rows[chosen], columns[chosen]
        local_origins = np.column_stack([
            (cc + 0.5 - width / 2) * scale,
            np.full(len(cc), (0.5 - height / 2) * scale + 44.17691472),
            np.zeros(len(cc)),
        ])
        direction = rotation[:, 1]
        output.append(core.Rays(
            origins_mm=(local_origins @ rotation.T + translation).astype(np.float32),
            directions=np.broadcast_to(direction, (len(cc), 3)).copy().astype(np.float32),
            depths_mm=(rr * scale).astype(np.float32),
            confidence=(mask[rr, cc].astype(np.float32) / 255),
            frame_index=np.full(len(cc), frame, dtype=np.int32),
            column_index=cc.astype(np.int32),
        ))
    return tuple(output)


def prepare_records(cfg: dict, specimens: list[str], device: torch.device) -> None:
    if cfg["frame_stride"] != 1:
        raise ValueError("This fixed external protocol uses every available frame")
    pending, paths, offsets = [], [], [0]
    for specimen in specimens:
        for anatomy in cfg["anatomies"]:
            for record in hip_records(cfg, specimen, anatomy):
                output = record_cache(cfg, specimen, record)
                if output.exists():
                    continue
                table = pd.read_csv(record / "poses.csv")
                if table.empty:
                    raise ValueError(f"Empty tracking record: {record}")
                pending.append((specimen, record, output, table))
                for row in table.itertuples(index=False):
                    name = str(row.file_path).replace("\\", "/").rsplit("/", 1)[-1]
                    paths.append(str(record / "UltrasoundImages" / name))
                offsets.append(len(paths))
    if not pending:
        print("Bone candidates already available", flush=True)
        return
    checkpoint = ROOT / cfg["upstream_checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Provide the fixed official checkpoint: {checkpoint}")
    from reconstruction.segmentation import BoneSegmenter

    segmenter = BoneSegmenter(str(checkpoint), device=str(device),
                             batch_size=cfg["segmentation_batch_size"],
                             num_workers=cfg["segmentation_workers"], amp=False)
    print(f"Segmenting {len(paths)} frames in {len(pending)} new records on {device}", flush=True)
    source_parts, query_parts = [], []
    expected = 0
    for index, mask in segmenter.predict_masks(paths):
        if index != expected:
            raise IOError(f"Unreadable ultrasound frame: {paths[expected]}")
        expected += 1
        record_index = bisect.bisect_right(offsets, index) - 1
        specimen, record, output, table = pending[record_index]
        frame = index - offsets[record_index]
        source, query = project_frame(mask, table.iloc[frame], frame, cfg)
        if len(source):
            source_parts.append(source)
        if len(query):
            query_parts.append(query)
        if expected == offsets[record_index + 1]:
            arrays = {}
            for prefix, parts in (("source", source_parts), ("query", query_parts)):
                rays = concatenate_rays(parts)
                arrays.update({prefix + "_" + key: getattr(rays, key)
                               for key in core.Rays.__dataclass_fields__})
            save_arrays(output, **arrays, frame_count=np.asarray(len(table)),
                        width=np.asarray(638), height=np.asarray(829), scale_mm=np.asarray(0.080227))
            print(f"Candidates: {specimen}/{record.parent.name}/{record.name} "
                  f"({len(table)} frames, {len(arrays['query_depths_mm'])} query points)", flush=True)
            source_parts, query_parts = [], []
    if expected != len(paths):
        raise IOError(f"Unreadable ultrasound frame: {paths[expected]}")
    del segmenter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def prepare_features(cfg: dict, specimens: list[str]) -> None:
    for specimen in specimens:
        for anatomy in cfg["anatomies"]:
            output = ROOT / cfg["output_root"] / "features" / f"{specimen}_{anatomy}.npz"
            if output.exists():
                continue
            records = hip_records(cfg, specimen, anatomy)
            training, queries, frame_counts = [], [], []
            for record in records:
                with np.load(record_cache(cfg, specimen, record)) as archive:
                    for prefix, target in (("source", training), ("query", queries)):
                        target.append(core.Rays(**{key: archive[prefix + "_" + key]
                                                   for key in core.Rays.__dataclass_fields__}))
                    frame_counts.append(int(archive["frame_count"]))
            anchor, centre, disagreement, nearest, neighbourhood, evidence, frames, counts = core.case_anchor_arrays(training, queries)
            ray_arrays = {"ray_" + key: np.concatenate([getattr(q, field) for q in queries])
                          for key, field in (("origins_mm", "origins_mm"), ("directions", "directions"),
                                             ("depths_mm", "depths_mm"), ("confidence", "confidence"),
                                             ("record_frame", "frame_index"), ("column", "column_index"))}
            save_arrays(output, **ray_arrays, analytic=anchor, plane_centre_mm=centre,
                        plane_disagreement_mm=disagreement, cross_sweep_nearest_mm=nearest,
                        cross_sweep_neighbourhood_mm=neighbourhood, source_evidence=evidence,
                        source_evidence_names=np.asarray(core.SOURCE_EVIDENCE_NAMES),
                        agreement=np.clip(1 - disagreement / core.AGREEMENT_SCALE_MM, 0, 1),
                        frame=frames, counts=counts,
                        records=np.asarray([str(r.relative_to(r.parents[1])).replace("\\", "/") for r in records]),
                        record_image_widths=np.full(len(records), 638, dtype=np.int32),
                        record_image_heights=np.full(len(records), 829, dtype=np.int32),
                        record_scale_mm=np.full(len(records), 0.080227, dtype=np.float32),
                        record_frame_counts=np.asarray(frame_counts, dtype=np.int32),
                        specimen=np.asarray(specimen), anatomy=np.asarray(anatomy),
                        evaluation_stride=np.asarray(cfg["query_column_stride"]),
                        evaluation_offset=np.asarray(cfg["query_column_offset"]), line_mode=np.asarray("skeleton"))
            print(f"Features: {specimen}/{anatomy}, {sum(counts)} query points, {len(records)} sweeps", flush=True)


def maximum_sources(paths: list[Path]) -> int:
    result = 0
    for path in paths:
        with np.load(path) as archive:
            result = max(result, len(archive["counts"]) - 1)
    return result


def train_model(cfg: dict, paths: list[Path], labels: dict[str, Path], output: Path,
                dataset: str, device: torch.device, variant: str = "attentive_set", taxonomy: list[str] | None = None,
                ranking_weight: float = 0.0) -> None:
    if output.exists():
        print(f"Using existing model: {output}", flush=True)
        return
    maximum = maximum_sources(paths)
    cases = [core.load_student_case(p, maximum, labels[p.name], anatomy_free=taxonomy is None,
                                    anatomy_order=taxonomy) for p in paths]
    epochs = cfg["comparator_epochs"] if variant == "set_transformer" else cfg["epochs"]
    print(f"Training {variant} on {len(cases)} {dataset} cases, {epochs} epochs", flush=True)
    model, losses = core.train_sweep_set_selector(
        cases, epochs=epochs, batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"], seed=cfg["seed"], device=device,
        student_variant=variant, teacher_target="soft", ranking_weight=ranking_weight)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.part")
    torch.save({"state_dict": model.cpu().state_dict(), "variant": variant,
                "anatomy_free": taxonomy is None, "anatomy_order": taxonomy, "training_dataset": dataset,
                "training_cases": [p.stem for p in paths], "max_sources": maximum,
                "settings": {"epochs": epochs, "ranking_weight": ranking_weight,
                             **{k: cfg[k] for k in ("batch_size", "learning_rate", "seed")}}}, temporary)
    temporary.replace(output)
    write_json(output.with_suffix(".loss.json"), {"epoch_loss": losses})
    print(f"Model saved: {output}; final loss {losses[-1]:.5f}", flush=True)
    del model, cases
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def train_source(cfg: dict, device: torch.device, variant: str = "attentive_set") -> None:
    source = ROOT / "results/first_arrival_refinement/rebuild_v2"
    features_root = ROOT / cfg["source_features_root"] if cfg.get("source_features_root") else source / "features"
    teacher_root = ROOT / cfg["source_teacher_root"] if cfg.get("source_teacher_root") else source / "teacher_labels"
    paths = sorted(features_root.rglob("*.npz"))
    labels = {p.name: p for p in teacher_root.rglob("*.npz")}
    if len(paths) != 42 or len({p.stem.split("_")[0] for p in paths}) != 14:
        raise ValueError("The source-only model requires all 42 existing cases from 14 original specimens")
    name = "source_set_transformer_anatomy_free.pt" if variant == "set_transformer" else "source_anatomy_free.pt"
    train_model(cfg, paths, labels, ROOT / cfg["output_root"] / "checkpoints" / name, "UltraBones100k", device, variant)


@lru_cache(maxsize=8)
def archive_index(directory: str) -> dict[str, Path]:
    paths = sorted(Path(directory).rglob("*.npz"))
    result = {path.name: path for path in paths}
    if len(result) != len(paths):
        raise ValueError(f"Repeated specimen-anatomy archive names in {directory}")
    return result


def hip_feature_paths(cfg: dict, specimens: list[str]) -> list[Path]:
    if cfg.get("feature_root"):
        paths = archive_index(str(ROOT / cfg["feature_root"]))
        return [paths[f"{s}_{a}.npz"] for s in specimens for a in cfg["anatomies"]]
    return [ROOT / cfg["output_root"] / "features" / f"{s}_{a}.npz"
            for s in specimens for a in cfg["anatomies"]]


def teacher_path(cfg: dict, feature_path: Path) -> Path:
    if cfg.get("teacher_root"):
        return archive_index(str(ROOT / cfg["teacher_root"]))[feature_path.name]
    return ROOT / cfg["output_root"] / "teacher_labels" / feature_path.name


def sota_study_name(reconstructor: str, input_protocol: str | None = None) -> str:
    if input_protocol is None:
        return reconstructor
    if not input_protocol or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in input_protocol):
        raise ValueError("An input protocol must be a named prediction directory")
    return reconstructor + "_input_" + input_protocol


def sota_result_root(cfg: dict, reconstructor: str, input_protocol: str | None = None) -> Path:
    name = ("sota" if reconstructor == "ultraboneudf" else "sota_" + reconstructor) if input_protocol is None else "sota_" + sota_study_name(reconstructor, input_protocol)
    return ROOT / cfg["output_root"] / "evaluation" / name


def sota_prediction_path(cfg: dict, protocol: str, feature_path: Path) -> Path:
    external = cfg.get("sota_prediction_roots", {}).get(protocol)
    root = ROOT / external if external else ROOT / cfg["output_root"] / "predictions" / protocol
    return root / feature_path.name


def sota_support_protocols(cfg: dict) -> dict[str, str]:
    protocols = dict(cfg.get("sota_support_protocols", {
        "pfad_fixed_gate": "hip_loso",
        "set_transformer_fixed_gate": "hip_loso_set_transformer",
        "pfad_adaptive_gate": "hip_loso_calibrated_policy",
        "set_transformer_adaptive_gate": "hip_loso_calibrated_policy_set_transformer",
        "pfad_inner_gate": "hip_loso_inner_policy",
        "set_transformer_inner_gate": "hip_loso_inner_policy_set_transformer",
    }))
    protocols.update(cfg.get("sota_additional_support_protocols", {}))
    return protocols


def required_sota_methods(cfg: dict, reconstructor: str) -> list[str]:
    prefix = "udf" if reconstructor == "ultraboneudf" else reconstructor
    names = [prefix, prefix + "_raw_gate"]
    names.extend(prefix + "_" + name for name in sota_support_protocols(cfg))
    if cfg.get("sota_count_matched_controls", True):
        names.extend(prefix + "_" + name + "_gate" for name in
                     ("sor_count_matched", "plane_count_matched", "random_count_matched"))
    return names


def prepare_sota_inputs(cfg: dict, specimens: list[str], input_protocol: str | None = None) -> None:
    """Export cached observations, optionally using a CT-free frozen selector."""
    output_root = ROOT / cfg["output_root"] / "sota" / sota_study_name("ultraboneudf", input_protocol) / "inputs"
    output_root.mkdir(parents=True, exist_ok=True)
    for path in hip_feature_paths(cfg, specimens):
        output = output_root / (path.stem + ".xyz")
        if output.exists():
            print(f"Using existing SOTA input: {output}", flush=True)
            continue
        with np.load(path) as feature:
            points = feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
        if input_protocol is not None:
            with np.load(sota_prediction_path(cfg, input_protocol, path)) as prediction:
                if bool(prediction["inference_uses_CT"]):
                    raise ValueError("CT-dependent selections cannot supply a CT-free baseline")
                if "coordinate_update_mm" in prediction and np.any(prediction["coordinate_update_mm"] != 0):
                    raise ValueError("This Hip input protocol must retain the observed coordinates")
                points = points[prediction["selection_keep"].astype(bool)]
        temporary = output.with_suffix(".xyz.part")
        np.savetxt(temporary, points, fmt="%.8f")
        temporary.replace(output)
        print(f"SOTA input: {path.stem}, {len(points)} points; protocol {input_protocol or 'raw'}", flush=True)


def evaluate_sota_case(cfg: dict, path: Path, reconstructor: str = "ultraboneudf", input_protocol: str | None = None) -> None:
    import open3d as o3d
    import trimesh

    base = ROOT / cfg["output_root"]
    study = base / "sota" / sota_study_name(reconstructor, input_protocol)
    prefix = "udf" if reconstructor == "ultraboneudf" else reconstructor
    run_root = study / "runs" / path.stem
    run = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
    if run["status"] != "complete":
        raise ValueError(f"UDF fitting is not scientifically valid: {path.stem}")
    result_path = sota_result_root(cfg, reconstructor, input_protocol) / (path.stem + ".json")
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    metrics = dict(result["metrics"]) if result else {}
    if set(required_sota_methods(cfg, reconstructor)).issubset(metrics):
        return
    with np.load(path) as feature:
        specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
        rays = core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                         feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
        points = rays.points_mm
        reference, _ = physical_reference(cfg, feature, rays, path.stem)
    target = trimesh.load_mesh(ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations" / (anatomy + ".stl"), process=True)
    scene = core.build_open3d_surface_scene(target)
    udf_mesh = trimesh.load_mesh(run_root / "mesh.obj", process=False)
    radius = cfg["sota_support_radius_mm"]
    support_sets = {prefix + "_raw_gate": points}
    for suffix, protocol in sota_support_protocols(cfg).items():
        method = prefix + "_" + suffix
        prediction_path = sota_prediction_path(cfg, protocol, path)
        if prediction_path.exists():
            with np.load(prediction_path) as prediction:
                if bool(prediction["inference_uses_CT"]):
                    raise ValueError("CT-dependent support cannot gate a CT-free reconstruction")
                support_sets[method] = points[prediction["selection_keep"].astype(bool)]
    controls_path = sota_prediction_path(cfg, "hip_loso_inner_policy_controls", path)
    inner_prediction = sota_prediction_path(cfg, "hip_loso_inner_policy", path)
    if cfg.get("sota_count_matched_controls", True) and not controls_path.exists() and inner_prediction.exists():
        with np.load(path) as feature, np.load(inner_prediction) as prediction:
            selected = prediction["selection_keep"].astype(bool)
            neighbour_distances = cKDTree(points).query(points, k=min(25, len(points)), workers=-1)[0]
            scores = {"sor_count_matched": -neighbour_distances[:, 1:].mean(axis=1),
                      "plane_count_matched": -(np.abs(feature["plane_centre_mm"]) + feature["plane_disagreement_mm"]),
                      "random_count_matched": np.random.default_rng(cfg["seed"]).random(len(points))}
            save_arrays(controls_path, **{name: count_matched_mask(score, feature["counts"], selected)
                                         for name, score in scores.items()},
                        inference_uses_CT=np.asarray(False),
                        policy=np.asarray("exact per-sweep point counts matched to the PFAD inner policy"))
    if cfg.get("sota_count_matched_controls", True) and controls_path.exists():
        with np.load(controls_path) as controls:
            for name in ("sor_count_matched", "plane_count_matched", "random_count_matched"):
                support_sets[prefix + "_" + name + "_gate"] = points[controls[name].astype(bool)]
    methods = [prefix] + list(support_sets)
    for method in methods:
        if method in metrics:
            continue
        surface = udf_mesh.copy()
        if method != prefix:
            keep_faces = cKDTree(support_sets[method]).query(surface.triangles_center, workers=-1)[0] <= radius
            surface.update_faces(keep_faces)
            surface.remove_unreferenced_vertices()
        if not len(surface.faces):
            raise ValueError(f"Empty surface after {method}: {path.stem}")
        output = study / "surfaces" / path.stem / (method + ".ply")
        output.parent.mkdir(parents=True, exist_ok=True)
        surface.export(output)
        sampled_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(surface.vertices)),
                                               o3d.utility.Vector3iVector(np.asarray(surface.faces, dtype=np.int32)))
        o3d.utility.random.seed(260831)
        sampled = np.asarray(sampled_mesh.sample_points_uniformly(cfg["surface_sample_points"]).points)
        measured = core.point_set_metrics(target, sampled, reference, cfg["normal_neighbours"], scene)
        measured.update(mesh_vertices=len(surface.vertices), mesh_triangles=len(surface.faces),
                        retained_face_fraction=len(surface.faces) / len(udf_mesh.faces))
        metrics[method] = measured
        write_json(result_path, {"specimen": specimen, "anatomy": anatomy, "metrics": metrics,
                                 "reference_policy": "image_bounded_unoccluded_first_interface",
                                 "support_radius_mm": radius, "CT_used_during_reconstruction": False,
                                 "fitting_input_protocol": input_protocol or "raw"})
        print(f"SOTA surface: {path.stem}/{method}, CD {measured['chamfer_l1_mm']:.3f} mm", flush=True)


def summarize_sota(cfg: dict, reconstructor: str = "ultraboneudf", input_protocol: str | None = None) -> None:
    prefix = "udf" if reconstructor == "ultraboneudf" else reconstructor
    root = sota_result_root(cfg, reconstructor, input_protocol)
    rows = []
    for path in sorted(root.glob("specimen*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        for method, metric in case["metrics"].items():
            rows.append({"specimen": case["specimen"], "anatomy": case["anatomy"], "method": method, **metric})
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(root / "cases.csv", index=False)
    macro = table.groupby(["specimen", "method"])[table.select_dtypes(include="number").columns].mean().reset_index()
    macro.to_csv(root / "specimens.csv", index=False)
    required = required_sota_methods(cfg, reconstructor)
    if any(sum(table.method == method) != len(cfg["specimens"]) * len(cfg["anatomies"]) for method in required):
        return
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {
        "independent_unit": "specimen", "n_independent": len(cfg["specimens"]),
        "primary_method": prefix + "_" + cfg.get("sota_primary_gate", "pfad_inner_gate"), "methods": {},
        "fitting_input_protocol": input_protocol or "raw"}
    if set(required).issubset(summary["methods"]):
        return
    for method in required:
        if method in summary["methods"]:
            continue
        data = macro[macro.method == method]
        summary["methods"][method] = {name: {"mean": float(data[name].mean()), "sd": float(data[name].std(ddof=1))}
                                       for name in ("chamfer_l1_mm", "hd95_mm", "fscore_1mm", "coverage_1mm", "normal_consistency")}
    write_json(summary_path, summary)


def run_sota(cfg: dict, specimens: list[str], fit: bool, reconstructor: str = "ultraboneudf", wait_fits: bool = False, input_protocol: str | None = None) -> None:
    import os
    import subprocess
    import sys
    import time

    prepare_sota_inputs(cfg, specimens, input_protocol)
    for path in hip_feature_paths(cfg, specimens):
        study = ROOT / cfg["output_root"] / "sota" / sota_study_name(reconstructor, input_protocol)
        output = study / "runs" / path.stem
        if not fit and wait_fits:
            prefix = "udf" if reconstructor == "ultraboneudf" else "funsr"
            case_path = sota_result_root(cfg, reconstructor, input_protocol) / (path.stem + ".json")
            initial_methods = {prefix, prefix + "_raw_gate", prefix + "_pfad_fixed_gate",
                               prefix + "_set_transformer_fixed_gate", prefix + "_pfad_adaptive_gate",
                               prefix + "_set_transformer_adaptive_gate"}
            started = time.monotonic()
            notified = False
            while True:
                if case_path.exists():
                    case = json.loads(case_path.read_text(encoding="utf-8"))
                    if initial_methods.issubset(case["metrics"]):
                        break
                if not notified:
                    print(f"Waiting for the existing official {reconstructor} fit/evaluation: {path.stem}", flush=True)
                    notified = True
                if time.monotonic() - started > 8 * 3600:
                    raise TimeoutError(f"Existing fit did not finish: {reconstructor}/{path.stem}")
                time.sleep(15)
        if fit:
            script = ROOT / "scripts/run_ultraboneudf_downstream.py"
            input_path = ROOT / cfg["output_root"] / "sota" / sota_study_name("ultraboneudf", input_protocol) / "inputs" / (path.stem + ".xyz")
            fitting_command = "train-record" if reconstructor == "ultraboneudf" else "train-funsr"
            def linux_path(value: Path) -> str:
                return "/mnt/" + value.drive[0].lower() + str(value)[2:].replace("\\", "/")
            if os.name == "nt":
                environment = ["CUDA_VISIBLE_DEVICES=0", "OMP_NUM_THREADS=8"]
                if cfg.get("sota_runtime_pythonpath"):
                    environment.append("PYTHONPATH=" + cfg["sota_runtime_pythonpath"])
                command = ["wsl.exe", "-d", cfg.get("sota_wsl_distribution", "Ubuntu"), "--", "env", *environment,
                           cfg.get("sota_runtime_python", "python3"), "-u",
                           linux_path(script), fitting_command, "--input-xyz", linux_path(input_path), "--output-dir", linux_path(output)]
            else:
                command = [sys.executable, "-u", str(script), fitting_command, "--input-xyz", str(input_path), "--output-dir", str(output)]
            iterations = cfg["sota_udf_iterations"] if reconstructor == "ultraboneudf" else cfg["sota_funsr_iterations"]
            command.extend(["--gpu", "0", "--seed", "42", "--maxiter", str(iterations),
                            "--batch-size", "5000", "--mesh-depth", "9", "--report-frequency", "3000"])
            subprocess.run(command, check=True)
        if (output / "run.json").exists():
            evaluate_sota_case(cfg, path, reconstructor, input_protocol)
            summarize_sota(cfg, reconstructor, input_protocol)


def predict(cfg: dict, paths: list[Path], checkpoint: Path, protocol: str, device: torch.device) -> None:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not saved["anatomy_free"] and not saved.get("anatomy_order"):
        raise ValueError("A conditional model must declare its training anatomy categories")
    model = core.build_sweep_selector(saved["variant"]).to(device)
    model.load_state_dict(saved["state_dict"])
    for path in paths:
        output = ROOT / cfg["output_root"] / "predictions" / protocol / path.name
        if output.exists():
            continue
        case = core.load_student_case(path, maximum_sources([path]), anatomy_free=saved["anatomy_free"],
                                      anatomy_order=saved.get("anatomy_order"))
        probability = core.predict_sweep_set_selector(model, case, batch_size=cfg["batch_size"], device=device)
        score = probability[:, 0] * probability[:, 1]
        keep, retention = core.coverage_constrained_selector_mask(score, np.inf, case["counts"], cfg["retained_fraction"])
        with np.load(path) as feature:
            correction = np.clip(core.ANALYTIC_RELAXATION * feature["analytic"],
                                 -cfg["depth_correction_mm"], cfg["depth_correction_mm"])
        save_arrays(output, probability=probability, selection_keep=keep, correction=correction,
                    record_retention=retention, feature_path=np.asarray(str(path)),
                    checkpoint=np.asarray(str(checkpoint)), protocol=np.asarray(protocol),
                    inference_uses_CT=np.asarray(False))
        print(f"Prediction: {protocol}/{path.stem}, retained {keep.mean():.3f}", flush=True)
    del model
    gc.collect()


def make_hip_labels(cfg: dict, specimens: list[str]) -> None:
    for path in hip_feature_paths(cfg, specimens):
        output = ROOT / cfg["output_root"] / "teacher_labels" / path.name
        if output.exists():
            continue
        with np.load(path) as feature:
            specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
            points = feature["ray_origins_mm"] + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
        mesh_root = ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations"
        distances = np.column_stack([core.mesh_surface_distance(mesh_root / (a + ".stl"), points)
                                     for a in cfg["anatomies"]])
        target = cfg["anatomies"].index(anatomy)
        d = distances[:, target]
        a_target = distances.argmin(axis=1) == target
        s_target = d <= core.TEACHER_SURFACE_TOLERANCE_MM
        logits = -distances / core.TEACHER_ANATOMY_TEMPERATURE_MM
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        a_prob = weights[:, target] / weights.sum(axis=1)
        s_prob = 1 / (1 + np.exp(np.clip((d - core.TEACHER_SURFACE_TOLERANCE_MM) / core.TEACHER_SURFACE_TEMPERATURE_MM, -40, 40)))
        save_arrays(output, specimen=np.asarray(specimen), anatomy=np.asarray(anatomy),
                    anatomy_target=a_target, surface_valid=s_target, joint_target=a_target & s_target,
                    teacher_anatomy_probability=a_prob, teacher_surface_probability=s_prob,
                    teacher_joint_probability=a_prob * s_prob, target_surface_distance_mm=d,
                    nearest_anatomy=distances.argmin(axis=1), anatomy_order=np.asarray(cfg["anatomies"]))


def adapt_hip(cfg: dict, device: torch.device) -> None:
    make_hip_labels(cfg, cfg["specimens"])
    paths = hip_feature_paths(cfg, cfg["specimens"])
    labels = {p.name: ROOT / cfg["output_root"] / "teacher_labels" / p.name for p in paths}
    for held_out in cfg["specimens"]:
        test = hip_feature_paths(cfg, [held_out])
        train = [p for p in paths if p not in test]
        checkpoint = ROOT / cfg["output_root"] / "checkpoints" / f"hip_leave_{held_out}_out.pt"
        train_model(cfg, train, labels, checkpoint, "UltraBonesHip_training_folds", device, taxonomy=cfg["anatomies"])
        predict(cfg, test, checkpoint, "hip_loso", device)
        comparator = ROOT / cfg["output_root"] / "checkpoints" / f"hip_set_transformer_leave_{held_out}_out.pt"
        train_model(cfg, train, labels, comparator, "UltraBonesHip_training_folds", device,
                    "set_transformer", cfg["anatomies"])
        predict(cfg, test, comparator, "hip_loso_set_transformer", device)
        evaluate(cfg, [held_out], "hip_loso")


def diagnose_budget(cfg: dict, device: torch.device, specimens: list[str]) -> None:
    """Test the observed 12/24-epoch mismatch once, retaining prior evidence."""
    trial_cfg = {**cfg, "epochs": cfg["comparator_epochs"]}
    paths = hip_feature_paths(cfg, cfg["specimens"])
    labels = {p.name: ROOT / cfg["output_root"] / "teacher_labels" / p.name for p in paths}
    for held_out in specimens:
        test = hip_feature_paths(cfg, [held_out])
        train = [p for p in paths if p not in test]
        checkpoint = ROOT / cfg["output_root"] / "checkpoints" / f"hip_budget_matched_leave_{held_out}_out.pt"
        train_model(trial_cfg, train, labels, checkpoint, "UltraBonesHip_training_folds",
                    device, taxonomy=cfg["anatomies"])
        predict(cfg, test, checkpoint, "hip_loso_budget_matched", device)
        evaluate(cfg, [held_out], "hip_loso_budget_matched", reuse_protocol="hip_loso")


def diagnose_ranking(cfg: dict, device: torch.device, specimens: list[str]) -> None:
    """One matched intervention for both selectors, without test-set tuning."""
    trial_cfg = {**cfg, "epochs": cfg["comparator_epochs"]}
    paths = hip_feature_paths(cfg, cfg["specimens"])
    labels = {p.name: ROOT / cfg["output_root"] / "teacher_labels" / p.name for p in paths}
    for held_out in specimens:
        test = hip_feature_paths(cfg, [held_out])
        train = [p for p in paths if p not in test]
        for variant, prefix, protocol in (
                ("attentive_set", "hip_rank_matched", "hip_loso_rank_matched"),
                ("set_transformer", "hip_set_transformer_rank_matched", "hip_loso_rank_matched_set_transformer")):
            checkpoint = ROOT / cfg["output_root"] / "checkpoints" / f"{prefix}_leave_{held_out}_out.pt"
            train_model(trial_cfg, train, labels, checkpoint, "UltraBonesHip_training_folds",
                        device, variant, cfg["anatomies"], ranking_weight=cfg["diagnostic_ranking_weight"])
            predict(cfg, test, checkpoint, protocol, device)
        evaluate(cfg, [held_out], "hip_loso_rank_matched", reuse_protocol="hip_loso")


def policy_score(probability: np.ndarray, score: str) -> np.ndarray:
    return {"anatomy": probability[:, 0], "surface": probability[:, 1],
            "joint": probability[:, 2], "factor": probability[:, 0] * probability[:, 1]}[score]


def count_matched_mask(score: np.ndarray, counts: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Match the learned selector's exact number of points in every sweep."""
    keep = np.zeros(len(score), dtype=bool)
    start = 0
    for count in counts:
        end = start + int(count)
        budget = int(selected[start:end].sum())
        indices = np.argsort(-score[start:end], kind="stable")[:budget] + start
        keep[indices] = True
        start = end
    return keep


def calibrate_policy(cfg: dict, device: torch.device, specimens: list[str], full_score_policy: bool = False) -> None:
    """Select threshold and coverage floor exclusively within training donors."""
    paths = hip_feature_paths(cfg, cfg["specimens"])
    labels = {p.name: ROOT / cfg["output_root"] / "teacher_labels" / p.name for p in paths}
    scores = cfg["policy_score_options"] if full_score_policy else ["factor"]
    candidates = [(s, float(t), float(f)) for s in scores
                  for t in cfg["policy_thresholds"] for f in cfg["policy_retention_floors"]]
    candidates.extend((s, np.inf, cfg["retained_fraction"]) for s in scores)
    protocol = "hip_loso_inner_policy" if full_score_policy else "hip_loso_calibrated_policy"
    output_root = ROOT / cfg["output_root"]
    for held_out in specimens:
        training_specimens = [s for s in cfg["specimens"] if s != held_out]
        for variant, source_protocol, output_protocol in (
                ("attentive_set", "hip_loso", protocol),
                ("set_transformer", "hip_loso_set_transformer", protocol + "_set_transformer")):
            suffix = "_full" if full_score_policy else ""
            policy_path = output_root / "policies" / f"{held_out}_{variant}{suffix}.json"
            if not policy_path.exists():
                validation_cases = []
                for validation_specimen in training_specimens:
                    validation_paths = hip_feature_paths(cfg, [validation_specimen])
                    inner_paths = hip_feature_paths(cfg, [s for s in training_specimens if s != validation_specimen])
                    inner_protocol = f"policy_inner/{held_out}_val_{validation_specimen}_{variant}"
                    if not all((output_root / "predictions" / inner_protocol / p.name).exists() for p in validation_paths):
                        checkpoint = output_root / "checkpoints" / "policy_inner" / f"{held_out}_val_{validation_specimen}_{variant}.pt"
                        symmetric_checkpoint = output_root / "checkpoints" / "policy_inner" / f"{validation_specimen}_val_{held_out}_{variant}.pt"
                        if not checkpoint.exists() and symmetric_checkpoint.exists():
                            checkpoint = symmetric_checkpoint
                        train_model(cfg, inner_paths, labels, checkpoint, "Hip_inner_training_specimens",
                                    device, variant, cfg["anatomies"])
                        predict(cfg, validation_paths, checkpoint, inner_protocol, device)
                    for path in validation_paths:
                        with np.load(output_root / "predictions" / inner_protocol / path.name) as prediction, np.load(path) as feature, np.load(labels[path.name]) as teacher:
                            validation_cases.append((prediction["probability"],
                                                     feature["counts"], teacher["joint_target"].astype(bool)))
                candidate_rows = []
                for score_name, threshold, floor in candidates:
                    f1_values, retentions = [], []
                    for probability, counts, target in validation_cases:
                        score = policy_score(probability, score_name)
                        keep, _ = core.coverage_constrained_selector_mask(score, threshold, counts, floor)
                        tp = np.count_nonzero(keep & target)
                        f1_values.append(2 * tp / max(int(keep.sum()) + int(target.sum()), 1))
                        retentions.append(float(keep.mean()))
                    candidate_rows.append({"score": score_name, "threshold": None if np.isinf(threshold) else threshold,
                                           "minimum_record_retention": floor,
                                           "specimen_macro_joint_f1": float(np.mean(f1_values)),
                                           "mean_retained_fraction": float(np.mean(retentions))})
                best = max(candidate_rows, key=lambda row: (row["specimen_macro_joint_f1"],
                                                           row["mean_retained_fraction"], row["minimum_record_retention"]))
                write_json(policy_path, {"held_out": held_out, "variant": variant,
                                         "training_specimens": training_specimens,
                                         "inner_split": "leave_one_training_specimen_out",
                                         "criterion": "equal-weight anatomy F1 within specimen, then specimen mean",
                                         "selected": best, "candidates": candidate_rows,
                                         "test_CT_used_for_selection": False})
                print(f"Policy: {held_out}/{variant}, {best}", flush=True)
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            selected = policy["selected"]
            threshold = np.inf if selected["threshold"] is None else selected["threshold"]
            for path in hip_feature_paths(cfg, [held_out]):
                output = output_root / "predictions" / output_protocol / path.name
                if output.exists():
                    continue
                with np.load(output_root / "predictions" / source_protocol / path.name) as frozen, np.load(path) as feature:
                    probability = frozen["probability"]
                    keep, retention = core.coverage_constrained_selector_mask(
                        policy_score(probability, selected.get("score", "factor")), threshold,
                        feature["counts"], selected["minimum_record_retention"])
                    save_arrays(output, probability=probability, selection_keep=keep,
                                correction=frozen["correction"], record_retention=retention,
                                checkpoint=frozen["checkpoint"], feature_path=np.asarray(str(path)),
                                policy_path=np.asarray(str(policy_path)), protocol=np.asarray(output_protocol),
                                inference_uses_CT=np.asarray(False))
                print(f"Adaptive support: {output_protocol}/{path.stem}, retained {keep.mean():.3f}", flush=True)
        evaluate(cfg, [held_out], protocol, reuse_protocol="hip_loso")


def physical_reference(cfg: dict, feature, rays: core.Rays, case_name: str) -> tuple[np.ndarray, dict]:
    """Evaluation-only CT first interfaces inside the actual B-mode image depth."""
    output = ROOT / cfg["output_root"] / "references" / (case_name + ".npz")
    specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
    if not output.exists():
        meshes = ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations"
        target_depth, _ = core.ct_first_intersections(meshes / (anatomy + ".stl"), rays)
        first_bone_depth, _ = core.ct_first_intersections(meshes / "all.stl", rays)
        max_depth = np.repeat((feature["record_image_heights"] - 1) * feature["record_scale_mm"], feature["counts"])
        inside = np.isfinite(target_depth) & (target_depth >= 0) & (target_depth <= max_depth)
        # A deeper target behind a different bone is not a directly visible interface.
        visible = inside & (target_depth <= first_bone_depth + 1e-3)
        save_arrays(output, target_depth_mm=target_depth, first_bone_depth_mm=first_bone_depth,
                    maximum_image_depth_mm=max_depth, inside_image=inside, visible=visible)
    with np.load(output) as cached:
        visible = cached["visible"]
        target_depth = cached["target_depth_mm"]
        inside = cached["inside_image"]
        metadata = {"candidate_rays": len(rays), "finite_target_hits": int(np.isfinite(target_depth).sum()),
                    "within_image_hits": int(inside.sum()), "unoccluded_target_hits": int(visible.sum())}
    if not visible.any():
        raise ValueError(f"No directly visible CT interface inside the image: {case_name}")
    reference = rays.origins_mm[visible] + target_depth[visible, None] * rays.directions[visible]
    return reference, metadata


def update_coverage(previous: dict, points: np.ndarray, reference: np.ndarray) -> dict:
    """Retain the existing accuracy and normals; measure the new coverage endpoint."""
    result = dict(previous)
    completeness = cKDTree(points).query(reference, workers=-1)[0]
    result.update(completeness_mean_mm=float(completeness.mean()),
                  completeness_median_mm=float(np.median(completeness)),
                  completeness_p95_mm=float(np.percentile(completeness, 95)))
    result["chamfer_l1_mm"] = 0.5 * (result["accuracy_mean_mm"] + result["completeness_mean_mm"])
    result["hd95_mm"] = max(result["accuracy_p95_mm"], result["completeness_p95_mm"])
    for threshold in (1, 2):
        coverage = float(np.mean(completeness <= threshold))
        precision = result[f"precision_{threshold}mm"]
        result[f"coverage_{threshold}mm"] = coverage
        result[f"fscore_{threshold}mm"] = 2 * precision * coverage / (precision + coverage) if precision + coverage else 0.0
    return result


def evaluate(cfg: dict, specimens: list[str], protocol: str, reuse_protocol: str | None = None) -> None:
    import open3d as o3d
    import trimesh

    result_root = ROOT / cfg["output_root"] / "evaluation" / protocol
    for path in hip_feature_paths(cfg, specimens):
        output = result_root / (path.stem + ".json")
        previous = json.loads(output.read_text(encoding="utf-8")) if output.exists() else None
        bounded_previous = previous and previous.get("reference_policy") == "image_bounded_unoccluded_first_interface"
        comparator_protocol = "source_set_transformer" if protocol == "source_only" else "hip_loso_set_transformer"
        if protocol in ("hip_loso_rank_matched", "hip_loso_calibrated_policy", "hip_loso_inner_policy"):
            comparator_protocol = protocol + "_set_transformer"
        comparator_path = ROOT / cfg["output_root"] / "predictions" / comparator_protocol / path.name
        include_comparator = comparator_path.exists()
        required_methods = {"pfad_selection", "pfad_selection_correction", "raw", "sor_matched", "plane_matched"}
        if include_comparator:
            required_methods.add("set_transformer")
        if protocol == "hip_loso_inner_policy":
            required_methods.update(("sor_count_matched", "plane_count_matched", "random_count_matched"))
        if bounded_previous and required_methods.issubset(previous["metrics"]):
            continue
        with np.load(path) as feature, np.load(ROOT / cfg["output_root"] / "predictions" / protocol / path.name) as prediction:
            specimen, anatomy = str(feature["specimen"]), str(feature["anatomy"])
            rays = core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                             feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
            points = rays.points_mm
            mesh_path = ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations" / (anatomy + ".stl")
            reference, visibility_metadata = physical_reference(cfg, feature, rays, path.stem)
            need_mesh = previous is None or not required_methods.issubset(previous["metrics"])
            mesh = trimesh.load_mesh(mesh_path, process=True) if need_mesh else None
            scene = core.build_open3d_surface_scene(mesh) if mesh is not None else None
            methods = {}
            reused_baselines = {}
            if previous is None and protocol != "source_only":
                baseline_protocol = reuse_protocol or "source_only"
                source_result = ROOT / cfg["output_root"] / "evaluation" / baseline_protocol / (path.stem + ".json")
                if source_result.exists():
                    existing = json.loads(source_result.read_text(encoding="utf-8"))
                    baseline_names = ["raw", "sor_matched", "plane_matched"]
                    if reuse_protocol and include_comparator and comparator_protocol == "hip_loso_set_transformer":
                        baseline_names.append("set_transformer")
                    reused_baselines = {name: existing["metrics"][name] for name in baseline_names}
            if not bounded_previous:
                learned_keep = prediction["selection_keep"].astype(bool)
                corrected = rays.origins_mm + (rays.depths_mm + prediction["correction"])[:, None] * rays.directions
                methods.update(pfad_selection=(points, learned_keep),
                               pfad_selection_correction=(corrected, learned_keep))
                if not reused_baselines:
                    plane_score = -(np.abs(feature["plane_centre_mm"]) + feature["plane_disagreement_mm"])
                    neighbour_distances = cKDTree(points).query(points, k=min(25, len(points)), workers=-1)[0]
                    sor_score = -neighbour_distances[:, 1:].mean(axis=1)
                    plane_keep, _ = core.coverage_constrained_selector_mask(plane_score, np.inf, feature["counts"], cfg["retained_fraction"])
                    sor_keep, _ = core.coverage_constrained_selector_mask(sor_score, np.inf, feature["counts"], cfg["retained_fraction"])
                    methods.update(raw=(points, np.ones(len(points), dtype=bool)), sor_matched=(points, sor_keep),
                                   plane_matched=(points, plane_keep))
            if include_comparator and "set_transformer" not in reused_baselines:
                with np.load(comparator_path) as comparator:
                    methods["set_transformer"] = (points, comparator["selection_keep"].astype(bool))
            if protocol == "hip_loso_inner_policy":
                learned_keep = prediction["selection_keep"].astype(bool)
                plane_score = -(np.abs(feature["plane_centre_mm"]) + feature["plane_disagreement_mm"])
                neighbour_distances = cKDTree(points).query(points, k=min(25, len(points)), workers=-1)[0]
                sor_score = -neighbour_distances[:, 1:].mean(axis=1)
                random_score = np.random.default_rng(cfg["seed"]).random(len(points))
                control_masks = {}
                for name, score in (("sor_count_matched", sor_score), ("plane_count_matched", plane_score),
                                    ("random_count_matched", random_score)):
                    control_masks[name] = count_matched_mask(score, feature["counts"], learned_keep)
                    if not bounded_previous or name not in previous["metrics"]:
                        methods[name] = (points, control_masks[name])
                controls_path = ROOT / cfg["output_root"] / "predictions" / "hip_loso_inner_policy_controls" / path.name
                if not controls_path.exists():
                    save_arrays(controls_path, **control_masks, inference_uses_CT=np.asarray(False),
                                policy=np.asarray("exact per-sweep point counts matched to the PFAD inner policy"))
                # Identical masks from an existing condition use its scientific result.
                prior_protocol = "hip_loso_calibrated_policy"
                prior_result_path = ROOT / cfg["output_root"] / "evaluation" / prior_protocol / (path.stem + ".json")
                prior_result = json.loads(prior_result_path.read_text(encoding="utf-8")) if prior_result_path.exists() else None
                for name, prior_prediction_protocol in (("pfad_selection", prior_protocol),
                                                         ("set_transformer", prior_protocol + "_set_transformer")):
                    prior_prediction_path = ROOT / cfg["output_root"] / "predictions" / prior_prediction_protocol / path.name
                    if name not in methods or prior_result is None or not prior_prediction_path.exists():
                        continue
                    with np.load(prior_prediction_path) as prior_prediction:
                        if np.array_equal(methods[name][1], prior_prediction["selection_keep"]):
                            reused_baselines[name] = prior_result["metrics"][name]
                            del methods[name]
                            if name == "pfad_selection" and "pfad_selection_correction" in methods:
                                reused_baselines["pfad_selection_correction"] = prior_result["metrics"]["pfad_selection_correction"]
                                del methods["pfad_selection_correction"]
            record_index = np.repeat(np.arange(len(feature["counts"])), feature["counts"])
            metrics = dict(previous["metrics"]) if bounded_previous else dict(reused_baselines)
            metrics.update(reused_baselines)
            for name, (all_points, keep) in methods.items():
                if bounded_previous and name in metrics:
                    continue
                reuse_accuracy = previous is not None and not bounded_previous and name in previous["metrics"]
                selected = all_points[keep]
                row = {"retained_fraction": float(keep.mean()),
                       "pointset": (update_coverage(previous["metrics"][name]["pointset"], selected, reference)
                                    if reuse_accuracy else core.point_set_metrics(mesh, selected, reference, cfg["normal_neighbours"], scene))}
                surface_path = ROOT / cfg["output_root"] / "surfaces" / protocol / path.stem / (name + ".ply")
                if reuse_accuracy:
                    surface = o3d.io.read_triangle_mesh(str(surface_path))
                else:
                    surface = core.reconstruct_sweep_topology_surface(
                        selected, rays.directions[keep], record_index[keep], rays.frame_index[keep],
                        rays.column_index[keep], rays.confidence[keep],
                        max_frame_gap=1, max_column_gap_px=64, max_edge_mm=5.0)
                    surface_path.parent.mkdir(parents=True, exist_ok=True)
                    if not o3d.io.write_triangle_mesh(str(surface_path), surface):
                        raise IOError(f"Could not save surface: {surface_path}")
                o3d.utility.random.seed(260831)
                sampled = np.asarray(surface.sample_points_uniformly(number_of_points=cfg["surface_sample_points"]).points)
                row["surface"] = (update_coverage(previous["metrics"][name]["surface"], sampled, reference)
                                  if reuse_accuracy else core.point_set_metrics(mesh, sampled, reference, cfg["normal_neighbours"], scene))
                row["surface"].update(mesh_vertices=len(surface.vertices), mesh_triangles=len(surface.triangles))
                metrics[name] = row
            result = {"specimen": specimen, "anatomy": anatomy, "protocol": protocol,
                      "independent_unit": "specimen", "reference_points": len(reference),
                      "reference_policy": "image_bounded_unoccluded_first_interface",
                      "reference": "target CT first hits inside B-mode depth and not behind another bone; evaluation only",
                      "visibility": visibility_metadata, "metrics": metrics}
            if previous and not bounded_previous:
                result["initial_unbounded_ray_metrics"] = previous["metrics"]
                result["initial_unbounded_reference_points"] = previous["reference_points"]
            elif previous and "initial_unbounded_ray_metrics" in previous:
                result["initial_unbounded_ray_metrics"] = previous["initial_unbounded_ray_metrics"]
                result["initial_unbounded_reference_points"] = previous["initial_unbounded_reference_points"]
            write_json(output, result)
            print(f"{'Added comparator to' if bounded_previous else 'Evaluated'} {protocol}/{path.stem}: raw surface CD "
                  f"{metrics['raw']['surface']['chamfer_l1_mm']:.3f}, selected "
                  f"{metrics['pfad_selection']['surface']['chamfer_l1_mm']:.3f} mm", flush=True)
    rows = []
    for path in sorted(result_root.glob("specimen*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        for method, metrics in case["metrics"].items():
            for geometry in ("pointset", "surface"):
                rows.append({"specimen": case["specimen"], "anatomy": case["anatomy"], "method": method,
                             "geometry": geometry, "retained_fraction": metrics["retained_fraction"], **metrics[geometry]})
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(result_root / "cases.csv", index=False)
        numeric = [c for c in table.select_dtypes(include="number").columns if c not in ("points", "mesh_vertices", "mesh_triangles")]
        macro = table.groupby(["specimen", "method", "geometry"], sort=True)[numeric].mean().reset_index()
        macro.to_csv(result_root / "specimens.csv", index=False)
        expected = {(s, a) for s in cfg["specimens"] for a in cfg["anatomies"]}
        present = set(zip(table["specimen"], table["anatomy"]))
        comparator_complete = sum(table.method == "set_transformer") == 2 * len(expected)
        if present == expected and comparator_complete and not (result_root / "summary.json").exists():
            summarize_external(cfg, protocol, macro, result_root)


def summarize_external(cfg: dict, protocol: str, macro: pd.DataFrame, result_root: Path) -> None:
    """One scientific summary with five specimen means as independent units."""
    methods = ["raw", "sor_matched", "plane_matched", "pfad_selection", "pfad_selection_correction"]
    if "set_transformer" in set(macro.method):
        methods.insert(3, "set_transformer")
    if protocol == "hip_loso_inner_policy":
        methods.extend(("sor_count_matched", "plane_count_matched", "random_count_matched"))
    endpoints = ["chamfer_l1_mm", "hd95_mm", "fscore_1mm", "coverage_1mm", "normal_consistency", "retained_fraction"]
    summary = {"protocol": protocol, "specimens": cfg["specimens"], "n_independent": len(cfg["specimens"]),
               "anatomies_per_specimen": cfg["anatomies"], "primary_method": "pfad_selection",
               "statistics": "equal-weight anatomy means within specimen, then specimen means",
               "methods": {}, "selection_effect": {}}
    for geometry in ("pointset", "surface"):
        summary["methods"][geometry] = {}
        for method in methods:
            selected = macro[(macro.geometry == geometry) & (macro.method == method)]
            summary["methods"][geometry][method] = {
                endpoint: {"mean": float(selected[endpoint].mean()), "sd": float(selected[endpoint].std(ddof=1)),
                           "min": float(selected[endpoint].min()), "max": float(selected[endpoint].max())}
                for endpoint in endpoints}
        paired = macro[macro.geometry == geometry].pivot(index="specimen", columns="method", values="chamfer_l1_mm")
        gain = paired["raw"] - paired["pfad_selection"]
        summary["selection_effect"][geometry] = {
            "mean_paired_chamfer_reduction_mm": float(gain.mean()),
            "reduction_percent_of_raw_mean": float(100 * gain.mean() / paired["raw"].mean()),
            "specimens_with_lower_chamfer": int((gain > 0).sum()),
            "correction_increment_mm": float((paired["pfad_selection"] - paired["pfad_selection_correction"]).mean())}
    render_external_figure(cfg, protocol, macro)
    write_json(result_root / "summary.json", summary)


def render_external_figure(cfg: dict, protocol: str, macro: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = ["raw", "sor_matched", "plane_matched", "pfad_selection", "pfad_selection_correction"]
    if "set_transformer" in set(macro.method):
        methods.insert(3, "set_transformer")
    if protocol == "hip_loso_inner_policy":
        methods = ["raw", "random_count_matched", "sor_count_matched", "plane_count_matched",
                   "set_transformer", "pfad_selection", "pfad_selection_correction"]
    endpoints = ["chamfer_l1_mm", "hd95_mm", "fscore_1mm"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    labels_by_method = dict(raw="Raw", sor_matched="SOR", plane_matched="Plane", set_transformer="Set Tr.",
                            pfad_selection="PFAD", pfad_selection_correction="PFAD + δ",
                            random_count_matched="Random*", sor_count_matched="SOR*", plane_count_matched="Plane*")
    colours_by_method = dict(raw="#8a8a8a", sor_matched="#547b9e", plane_matched="#61a69a", set_transformer="#7972a8",
                             pfad_selection="#d77931", pfad_selection_correction="#a25173",
                             random_count_matched="#adb4b9", sor_count_matched="#547b9e", plane_count_matched="#61a69a")
    labels, colours = [labels_by_method[m] for m in methods], [colours_by_method[m] for m in methods]
    for row, geometry in enumerate(("pointset", "surface")):
        for col, endpoint in enumerate(endpoints):
            axis = axes[row, col]
            paired = macro[macro.geometry == geometry].pivot(index="specimen", columns="method", values=endpoint)
            for specimen_index, specimen in enumerate(cfg["specimens"]):
                values = paired.loc[specimen, methods].to_numpy(dtype=float)
                x = np.arange(len(methods)) + (specimen_index - 2) * 0.045
                axis.plot(x, values, color="#c3c3c3", linewidth=0.65, zorder=1)
                axis.scatter(x, values, c=colours, s=12, zorder=2)
            means = paired[methods].mean(axis=0).to_numpy()
            axis.scatter(np.arange(len(methods)), means, c=colours, marker="_", s=180, linewidths=1.6, zorder=3)
            axis.set_xticks(np.arange(len(methods)), labels, rotation=45, ha="right")
            axis.set_title(("Points" if row == 0 else "Surface") + " · " + ["Chamfer", "HD95", "F1 at 1 mm"][col])
            axis.set_ylabel("mm" if col < 2 else "F1")
            axis.grid(axis="y", color="#e5e5e5", linewidth=0.5)
            if col == 2:
                axis.set_ylim(0, 1)
    figure_root = ROOT / cfg["output_root"] / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_root / f"{protocol}_external.pdf")
    figure.savefig(figure_root / f"{protocol}_external.png", dpi=200)
    plt.close(figure)


def run_external(cfg: dict, specimens: list[str], device: torch.device) -> None:
    train_source(cfg, device)
    train_source(cfg, device, "set_transformer")
    for specimen in specimens:
        prepare_records(cfg, [specimen], device)
        prepare_features(cfg, [specimen])
        predict(cfg, hip_feature_paths(cfg, [specimen]), ROOT / cfg["output_root"] / "checkpoints/source_anatomy_free.pt", "source_only", device)
        predict(cfg, hip_feature_paths(cfg, [specimen]), ROOT / cfg["output_root"] / "checkpoints/source_set_transformer_anatomy_free.pt", "source_set_transformer", device)
        evaluate(cfg, [specimen], "source_only")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "prepare-sota", "run-sota", "evaluate-sota", "run-funsr", "evaluate-funsr", "train-source", "train-comparator", "transfer", "transfer-comparator", "adapt-hip", "diagnose-budget", "diagnose-ranking", "calibrate-policy", "calibrate-full-policy", "evaluate", "figure", "all"])
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/ultrabones_hip.json"))
    parser.add_argument("--specimen", action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--protocol", choices=["source_only", "hip_loso", "hip_loso_budget_matched", "hip_loso_rank_matched", "hip_loso_calibrated_policy", "hip_loso_inner_policy"], default="source_only")
    parser.add_argument("--wait-extraction-pid", type=int)
    parser.add_argument("--wait-fits", action="store_true", help="Evaluate new support conditions once each existing official fit has finished")
    parser.add_argument("--sota-input-protocol", help="Frozen CT-free prediction directory used before fitting, stored separately from raw fits")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    specimens = args.specimen or cfg["specimens"]
    if any(s not in cfg["specimens"] for s in specimens):
        raise ValueError("Unknown Hip specimen")
    torch.set_num_threads(8)
    device = core.choose_device(args.device)
    if args.stage == "all":
        wait_for_extraction(args.wait_extraction_pid)
        run_external(cfg, specimens, device)
        return
    if args.stage == "prepare":
        wait_for_extraction(args.wait_extraction_pid)
        prepare_records(cfg, specimens, device)
        prepare_features(cfg, specimens)
    if args.stage == "prepare-sota":
        prepare_sota_inputs(cfg, specimens, args.sota_input_protocol)
    if args.stage in ("run-sota", "evaluate-sota"):
        run_sota(cfg, specimens, fit=args.stage == "run-sota", wait_fits=args.wait_fits, input_protocol=args.sota_input_protocol)
    if args.stage in ("run-funsr", "evaluate-funsr"):
        run_sota(cfg, specimens, fit=args.stage == "run-funsr", reconstructor="funsr", wait_fits=args.wait_fits, input_protocol=args.sota_input_protocol)
    if args.stage == "train-source":
        train_source(cfg, device)
    if args.stage == "train-comparator":
        train_source(cfg, device, "set_transformer")
    if args.stage == "transfer":
        predict(cfg, hip_feature_paths(cfg, specimens), ROOT / cfg["output_root"] / "checkpoints/source_anatomy_free.pt", "source_only", device)
    if args.stage == "transfer-comparator":
        predict(cfg, hip_feature_paths(cfg, specimens), ROOT / cfg["output_root"] / "checkpoints/source_set_transformer_anatomy_free.pt", "source_set_transformer", device)
    if args.stage == "adapt-hip":
        adapt_hip(cfg, device)
    if args.stage == "diagnose-budget":
        diagnose_budget(cfg, device, specimens)
    if args.stage == "diagnose-ranking":
        diagnose_ranking(cfg, device, specimens)
    if args.stage == "calibrate-policy":
        calibrate_policy(cfg, device, specimens)
    if args.stage == "calibrate-full-policy":
        calibrate_policy(cfg, device, specimens, full_score_policy=True)
    if args.stage == "evaluate":
        reuse = "hip_loso" if args.protocol in ("hip_loso_budget_matched", "hip_loso_rank_matched", "hip_loso_calibrated_policy", "hip_loso_inner_policy") else None
        evaluate(cfg, specimens, args.protocol, reuse_protocol=reuse)
    if args.stage == "figure":
        macro = pd.read_csv(ROOT / cfg["output_root"] / "evaluation" / args.protocol / "specimens.csv")
        render_external_figure(cfg, args.protocol, macro)


if __name__ == "__main__":
    main()

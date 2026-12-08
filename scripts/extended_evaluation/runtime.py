"""Runtime per case on one GPU, with optional CPU inference and baseline timing.

Per case (all 57), timed once after one untimed warm-up pass per cohort (its first case):
  1. cross-sweep evidence features from the candidates (core.case_anchor_arrays on archived rays);
  2. network inference on the GPU, and with --cpu also on the CPU (input building from the archive
     reported apart);
  3. quota (frozen geometric policy) + spatial selection (fresh CT-free graph + coverage engine,
     also reported apart);
  4. meshing (sweep-topology surface of the final selection).
Model and file loading are excluded. The final mask is compared with the frozen paper mask.
Also: hip segmentation network per-frame time over 200 consecutive frames (batch 1, after 10
warm-up frames; batched throughput with the pipeline's batch 32 reported as well). With
--baselines, the context MLP and PointNet++ outer-fold models under results/extended_evaluation
are timed on the same case. The detector needs the NeuralBoneReg code in third_party/NeuralBoneReg.
"""
from __future__ import annotations

import os
THREADS = int(os.environ.get("PFAD_TIMING_THREADS", "16"))
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = str(THREADS)

import argparse
import copy
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in third_party/ from the detector import

import numpy as np
import pandas as pd
import torch

import common as c
import sweep_count as sc

hip, core = c.hip, c.hip.core
OUT = c.OUT_ROOT / "runtime"


def tick(device: torch.device | None = None) -> float:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def time_case(cohort: str, cfg: dict, path: Path, study: Path, gpu: torch.device, cpu: bool = False,
              baselines: bool = False) -> dict:
    feature = sc.load_arrays(path)
    specimen = str(feature["specimen"])
    source, query = sc.source_query(cohort, cfg, feature, path.stem)
    model_cpu = sc.frozen_model(cohort, specimen)
    model_gpu = copy.deepcopy(model_cpu).to(gpu).eval()
    geo, sp = sc.policies(cohort, specimen)
    row = {"cohort": cohort, "case": path.stem, "candidates": int(feature["counts"].sum()), "sweeps": len(feature["counts"])}

    t0 = tick()
    anchor, *_ = core.case_anchor_arrays(source, query)
    row["features_s"] = tick() - t0
    if len(anchor) != row["candidates"]:
        raise ValueError(path.stem)

    t0 = tick()
    case = core.load_student_case(path, hip.maximum_sources([path]), anatomy_free=False, anatomy_order=cfg["anatomies"])
    row["input_building_s"] = tick() - t0

    t0 = tick(gpu)
    probability = core.predict_sweep_set_selector(model_gpu, case, batch_size=8192, device=gpu)
    row["inference_gpu_s"] = tick(gpu) - t0
    if cpu:
        t0 = tick()
        probability_cpu = core.predict_sweep_set_selector(model_cpu, case, batch_size=8192, device=torch.device("cpu"))
        row["inference_cpu_s"] = tick() - t0
        row["gpu_cpu_max_abs_diff"] = float(np.abs(probability - probability_cpu).max())

    utility = 1.0 - probability[:, 0]
    counts = case["counts"]
    t0 = tick()
    keep_rank, budget = c.quota_mask(utility, counts, geo)
    row["quota_s"] = tick() - t0
    settings = c.spatial_settings(None)
    t0 = tick()
    c.spatial.prepare_graph(settings, study, path)
    row["graph_s"] = tick() - t0
    t0 = tick()
    keep = c.spatial_mask(settings, study, path.stem, utility, budget, keep_rank, sp)
    row["engine_s"] = tick() - t0
    row["spatial_selection_s"] = row["graph_s"] + row["engine_s"]
    row["quota_and_spatial_s"] = row["quota_s"] + row["spatial_selection_s"]

    rays = core.Rays(feature["ray_origins_mm"], feature["ray_directions"], feature["ray_depths_mm"],
                     feature["ray_confidence"], feature["ray_record_frame"], feature["ray_column"])
    record = np.repeat(np.arange(len(counts)), counts)
    t0 = tick()
    mesh = core.reconstruct_sweep_topology_surface(
        rays.points_mm[keep], rays.directions[keep], record[keep], rays.frame_index[keep], rays.column_index[keep],
        rays.confidence[keep], max_frame_gap=1, max_column_gap_px=64, max_edge_mm=5.0)
    row["meshing_s"] = tick() - t0
    row["mesh_triangles"] = int(len(mesh.triangles))
    row["total_gpu_s"] = row["features_s"] + row["input_building_s"] + row["inference_gpu_s"] + row["quota_and_spatial_s"] + row["meshing_s"]
    if cpu:
        row["total_cpu_s"] = row["total_gpu_s"] - row["inference_gpu_s"] + row["inference_cpu_s"]
    with np.load(c.ROOT / c.COHORTS[cohort]["paper"] / "predictions" / path.name) as frozen:
        row["final_mask_mismatch_vs_paper"] = int((keep != frozen["selection_keep"].astype(bool)).sum())
    del model_gpu
    if baselines:
        row.update(time_baselines(cohort, cfg, path, specimen, case, gpu, cpu))
    torch.cuda.empty_cache()
    return row


def baseline_models(cohort: str, specimen: str) -> tuple:
    import learned_scorers as drv
    import pointnet2_backend as pn
    root = c.OUT_ROOT
    mlp = drv.ContextMLP()
    mlp.load_state_dict(torch.load(root / "mlp_context" / cohort / "checkpoints" / specimen / "mlp_context.pt",
                                   map_location="cpu", weights_only=False)["state_dict"])
    pointnet = pn.PointNet2SemSeg()
    pointnet.load_state_dict(torch.load(root / "pointnet2" / cohort / "checkpoints" / specimen / "pointnet2.pt",
                                        map_location="cpu", weights_only=False)["state_dict"])
    return mlp.eval(), pointnet.eval()


def time_baselines(cohort: str, cfg: dict, path: Path, specimen: str, case: dict, gpu: torch.device,
                   cpu: bool) -> dict:
    """Context MLP and PointNet++ outer-fold models on the same case. The MLP uses the main method's
    input (case, built above); PointNet++ input building (point features from the file) is timed apart
    and its inference is the three-partition loop of pointnet2_backend.probability, timed inside it
    with CUDA synchronisation."""
    import pointnet2_backend as pn
    row = {}
    mlp_cpu, pointnet = baseline_models(cohort, specimen)
    mlp_gpu = copy.deepcopy(mlp_cpu).to(gpu).eval()
    t0 = tick(gpu)
    p_gpu = core.predict_sweep_set_selector(mlp_gpu, case, batch_size=8192, device=gpu)
    row["mlp_context_inference_gpu_s"] = tick(gpu) - t0
    with np.load(c.OUT_ROOT / "mlp_context" / cohort / "predictions" / "mlp_context" / path.name) as saved:
        row["mlp_context_max_abs_diff_vs_saved"] = float(np.abs(p_gpu - saved["probability"]).max())
        if cpu:
            t0 = tick()
            p_cpu = core.predict_sweep_set_selector(mlp_cpu, case, batch_size=8192, device=torch.device("cpu"))
            row["mlp_context_inference_cpu_s"] = tick() - t0
            row["mlp_context_max_abs_diff_vs_saved"] = max(row["mlp_context_max_abs_diff_vs_saved"],
                                                           float(np.abs(p_cpu - saved["probability"]).max()))
    settings = c.read_json(c.ROOT / "configs" / "pfad" / "extended" / f"pointnet2_{cohort}.json")
    t0 = tick()
    pn.point_features(cfg, path)
    row["pointnet2_input_building_s"] = tick() - t0
    pointnet = pointnet.to(gpu)
    _, q = pn.probability(cfg, settings, "pointnet2", path, pointnet, gpu)
    row["pointnet2_inference_gpu_s"] = float(pointnet.last_inference_seconds)
    # farthest_point_sample starts from a random point (torch.randint), so PointNet++ inference is
    # not bit-reproducible; mean difference and correlation show that the right model is loaded.
    with np.load(c.OUT_ROOT / "pointnet2" / cohort / "predictions" / "pointnet2" / path.name) as saved:
        difference = np.abs(q - saved["probability"])
        row["pointnet2_max_abs_diff_vs_saved"] = float(difference.max())
        row["pointnet2_mean_abs_diff_vs_saved"] = float(difference.mean())
        row["pointnet2_corr_vs_saved"] = float(np.corrcoef(q[:, 0], saved["probability"][:, 0])[0, 1])
    del mlp_gpu, pointnet
    return row


def parameter_counts() -> dict:
    import learned_scorers as drv
    import pointnet2_backend as pn
    main = hip.core.build_sweep_selector("set_transformer")
    main.fusion[-1] = torch.nn.Linear(main.fusion[-1].in_features, 1)
    return {name: int(sum(p.numel() for p in model.parameters()))
            for name, model in (("main_set_transformer", main), ("mlp_context", drv.ContextMLP()), ("pointnet2", pn.PointNet2SemSeg()))}


def detector(gpu: torch.device, frames: int = 200, warmup: int = 10) -> dict:
    sys.path.insert(0, str(c.ROOT / "third_party" / "NeuralBoneReg"))
    import cv2
    from reconstruction.segmentation import BoneSegmenter, _preprocess_image
    import segmentation_models_pytorch as smp
    cfg = c.load_cfg("hip")
    record = c.ROOT / cfg["dataset_root"] / "specimen00" / "ultrasound_records" / "left_femur_axial" / "record04"
    table = pd.read_csv(record / "poses.csv")
    paths = [str(record / "UltrasoundImages" / str(name).replace("\\", "/").rsplit("/", 1)[-1])
             for name in table.file_path.iloc[:frames + warmup]]
    segmenter = BoneSegmenter(str(c.ROOT / cfg["upstream_checkpoint"]), device=str(gpu), batch_size=32, num_workers=0, amp=False)
    t0 = time.perf_counter()
    prepared = [_preprocess_image(p) for p in paths]
    preprocess = (time.perf_counter() - t0) / len(paths)
    per_frame = []
    for index, (image, height, width) in enumerate(prepared):
        t0 = tick(gpu)
        prediction = segmenter._forward_threshold(image.unsqueeze(0))[0]
        cv2.resize(prediction, (width, height))
        elapsed = tick(gpu) - t0
        if index >= warmup:
            per_frame.append(elapsed)
    batch = torch.stack([image for image, _, _ in prepared[warmup:]])
    segmenter._forward_threshold(batch[:32])
    t0 = tick(gpu)
    for start in range(0, len(batch), 32):
        predictions = segmenter._forward_threshold(batch[start:start + 32])
        for k, (_, height, width) in enumerate(prepared[warmup + start:warmup + start + len(predictions)]):
            cv2.resize(predictions[k], (width, height))
    batched = (tick(gpu) - t0) / len(batch)
    return {"record": str(record.relative_to(c.ROOT)), "frames_timed": len(per_frame), "warmup_frames": warmup,
            "model": type(segmenter.model).__name__, "smp_version": smp.__version__,
            "parameters": int(sum(p.numel() for p in segmenter.model.parameters())),
            "per_frame_batch1_ms_mean": 1000 * float(np.mean(per_frame)), "per_frame_batch1_ms_median": 1000 * float(np.median(per_frame)),
            "per_frame_batch1_ms_min": 1000 * float(np.min(per_frame)), "per_frame_batch1_ms_max": 1000 * float(np.max(per_frame)),
            "per_frame_batch32_ms": 1000 * batched, "preprocess_read_resize_ms_per_frame": 1000 * preprocess}


def machine(gpu: torch.device) -> dict:
    cpu = subprocess.run(["bash", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core'"], capture_output=True, text=True).stdout
    load = subprocess.run(["bash", "-c", "uptime; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv"],
                          capture_output=True, text=True).stdout
    return {"cpu": cpu.strip().splitlines(), "torch_threads": torch.get_num_threads(), "omp_threads": THREADS,
            "gpu": torch.cuda.get_device_name(gpu), "torch": torch.__version__, "python": platform.python_version(),
            "load_at_start": load.strip().splitlines()}


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-detector", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="also time CPU inference")
    parser.add_argument("--baselines", action="store_true", help="also time the context MLP and PointNet++")
    parser.add_argument("--out", default=str(OUT), help="output directory (timing/ and timing_warmup/ must not exist in it)")
    args = parser.parse_args()
    OUT = Path(args.out)
    torch.set_num_threads(THREADS)
    gpu = torch.device("cuda:0")
    for name in ("timing", "timing_warmup"):
        if (OUT / name).exists():
            raise SystemExit(f"{OUT / name} exists: prepare_graph would reuse its graphs; use an empty directory")
    OUT.mkdir(parents=True, exist_ok=True)
    info = machine(gpu)
    rows = []
    for cohort in ("lower_limb", "hip"):
        cfg = c.load_cfg(cohort)
        paths = c.feature_paths(cfg, cfg["specimens"])
        time_case(cohort, cfg, paths[0], OUT / "timing_warmup" / cohort, gpu, args.cpu, args.baselines)
        for path in paths:
            rows.append(time_case(cohort, cfg, path, OUT / "timing" / cohort, gpu, args.cpu, args.baselines))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "timing.csv", index=False)
    stages = ["features_s", "input_building_s", "inference_gpu_s", "inference_cpu_s", "quota_s", "graph_s", "engine_s",
              "spatial_selection_s", "quota_and_spatial_s", "meshing_s", "total_gpu_s", "total_cpu_s",
              "mlp_context_inference_gpu_s", "mlp_context_inference_cpu_s", "pointnet2_input_building_s",
              "pointnet2_inference_gpu_s"]
    stages = [stage for stage in stages if stage in table.columns]
    summary = table.groupby("cohort", sort=False)[stages].agg(["median", "min", "max"])
    summary.to_csv(OUT / "timing_summary.csv")
    info["parameters"] = parameter_counts()
    info["detector"] = None if args.skip_detector else detector(gpu)
    info["load_at_end"] = subprocess.run(["bash", "-c", "uptime"], capture_output=True, text=True).stdout.strip()
    hip.write_json(OUT / "machine.json", info)
    print(summary.T.to_string())
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

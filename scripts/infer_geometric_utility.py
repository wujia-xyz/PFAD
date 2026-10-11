"""Apply a frozen geometric-utility model and export unchanged observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import run_pfad_geometric_risk as risk
import run_pfad_posterior_coverage as spatial

ROOT = risk.ROOT


def export_mesh(features: Path, prediction: Path, destination: Path) -> None:
    if destination.exists():
        return
    import open3d as o3d

    with np.load(features) as feature, np.load(prediction) as selected:
        keep = selected["selection_keep"].astype(bool)
        points = feature["ray_origins_mm"].astype(np.float64) + feature["ray_depths_mm"][:, None] * feature["ray_directions"]
        record = np.repeat(np.arange(len(feature["counts"])), feature["counts"])
        mesh = risk.hip.core.reconstruct_sweep_topology_surface(
            points[keep], feature["ray_directions"][keep], record[keep],
            feature["ray_record_frame"][keep], feature["ray_column"][keep],
            feature["ray_confidence"][keep], max_frame_gap=1,
            max_column_gap_px=64, max_edge_mm=5.0,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(destination), mesh):
        raise IOError(f"Could not write {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True, help="Frozen geometric threshold/count policy")
    parser.add_argument("--spatial-policy", type=Path, required=True, help="Frozen radius/coefficient policy")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--workspace", type=Path, help="Reusable ultrasound graph and disposable engine buffers")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--wsl-distribution", default="Ubuntu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not args.output.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        method, settings = saved["method"], saved["settings"]
        if method not in settings.get("target_distance_caps_mm", {}):
            raise ValueError("This entry point requires a bounded continuous-utility model")
        epochs = settings.get("method_epochs", {}).get(method, settings["epochs"])
        if saved["epoch"] < epochs:
            raise ValueError("Use a completed checkpoint for frozen inference")
        anatomy_order = saved.get("anatomy_order")
        if anatomy_order is None:
            raise ValueError("Use the inference checkpoint containing its trained anatomy order")
        geometric = json.loads(args.policy.read_text(encoding="utf-8"))
        coverage = json.loads(args.spatial_policy.read_text(encoding="utf-8"))
        if geometric["method"] != method or coverage["source_method"] != method:
            raise ValueError("The model and frozen policies must describe the same method")
        if geometric["held_out"] != coverage["held_out"] or geometric["held_out"] in saved["training_specimens"]:
            raise ValueError("The policies must share the checkpoint's held-out training split")
        with np.load(args.features) as feature:
            anatomy = str(feature["anatomy"].item())
            specimen = str(feature["specimen"].item())
        if anatomy not in anatomy_order:
            raise ValueError(f"Anatomy {anatomy} is outside the trained taxonomy")
        if specimen in saved["training_specimens"]:
            raise ValueError("Use the checkpoint that excluded this study specimen")
        device = risk.hip.core.choose_device(args.device)
        model = risk.build_model(method, settings, device)
        model.load_state_dict(saved["state_dict"])
        model.class_factors = saved.get("class_factors", (1.0, 1.0))
        cfg = {"anatomies": anatomy_order}
        case, probability = risk.risk_probability(
            cfg, {**settings, "batch_size": args.batch_size}, args.features, model.eval(), device,
        )
        q = 1 - probability[:, 0]
        policy = geometric["selected"]
        if policy["score"] != "validity":
            raise ValueError("Continuous utility uses the complementary bounded-loss score")
        keep, _ = risk.hip.core.coverage_constrained_selector_mask(
            q, np.inf if policy["threshold"] is None else policy["threshold"],
            case["counts"], policy["minimum_record_retention"],
        )
        split = np.r_[0, np.cumsum(case["counts"])].astype(int)
        budget = np.asarray([keep[start:end].sum() for start, end in zip(split[:-1], split[1:])], dtype=np.uint64)
        coverage_policy = coverage["selected"]
        radius = coverage_policy["radius_mm"]
        if radius > 0:
            workspace = (args.workspace or args.output.parent / ".utility_coverage").resolve()
            engine_settings = {
                "voxel_mm": 1.0, "radii_mm": [radius],
                "reuse_graph_root": str(workspace / "graphs"),
                "runtime_distribution": args.wsl_distribution,
                "engine": ".cache/pfad_posterior_coverage",
                "engine_source": "scripts/pfad_posterior_coverage.cpp",
            }
            spatial.compile_engine(engine_settings)
            spatial.prepare_graph(engine_settings, workspace, args.features)
            keep = spatial.engine_jobs(
                engine_settings, workspace, args.features.stem,
                workspace / "scratch" / args.features.stem,
                [(q.astype(np.float64), budget, radius, coverage_policy["confidence_weight"], "posterior")],
            )[0]
        risk.hip.save_arrays(
            args.output, probability=probability, estimated_risk=1-q,
            utility=q, selection_keep=keep, sweep_budget=budget,
            feature_path=np.asarray(str(args.features.resolve())),
            checkpoint=np.asarray(str(args.checkpoint.resolve())),
            inference_uses_CT=np.asarray(False), coordinate_update_mm=np.asarray(0.0),
        )
    if args.mesh:
        export_mesh(args.features, args.output, args.mesh)
    with np.load(args.output) as prediction:
        retention = float(prediction["selection_keep"].mean())
    print(json.dumps({"prediction": str(args.output), "retention": retention, "inference_uses_CT": False}, indent=2))


if __name__ == "__main__":
    main()

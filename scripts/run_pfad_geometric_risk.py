"""Distance-risk distillation with binary and conditional-mean controls.

The first experiment changes only the ranking at the strongest frozen CT-free
per-sweep support budget. CT distances supervise training specimens only.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run_pfad_hip as hip
import run_pfad_support_consensus as geometry

ROOT = hip.ROOT


def build_model(method: str, settings: dict, device: torch.device) -> nn.Module:
    output_width = len(settings["distance_edges_mm"]) - 2 if method == "risk_spectrum" else 1
    model = hip.core.build_sweep_selector("set_transformer") if method.startswith("risk_set_transformer_") else hip.core.AttentiveSweepSelector()
    model.fusion[-1] = nn.Linear(model.fusion[-1].in_features, output_width)
    return model.to(device)


def load_case(cfg: dict, path: Path, sources: int) -> dict:
    return hip.core.load_student_case(path, sources, anatomy_free=False, anatomy_order=cfg["anatomies"])


def load_frozen_model(cfg: dict, settings: dict, study: Path, held_out: str, method: str, device: torch.device) -> nn.Module:
    checkpoint = study / "checkpoints" / held_out / (method + ".pt")
    if not checkpoint.exists() and settings.get("reuse_outer_checkpoint_root"):
        checkpoint = ROOT / settings["reuse_outer_checkpoint_root"] / held_out / (method + ".pt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    training = [specimen for specimen in cfg["specimens"] if specimen != held_out]
    if saved["method"] != method or saved["training_specimens"] != training:
        raise ValueError("Frozen checkpoint belongs to a different method or training split")
    epochs = settings.get("method_epochs", {}).get(method, settings["epochs"])
    if saved["epoch"] < epochs:
        raise ValueError("Frozen inference requires a completed training checkpoint")
    model = build_model(method, settings, device)
    model.load_state_dict(saved["state_dict"])
    model.class_factors = saved.get("class_factors", (1.0, 1.0))
    model.checkpoint_path = str(checkpoint)
    return model.eval()


def checkpoint_model(output: Path, model: nn.Module, optimizer, epoch: int, history: list, settings: dict, training: list[str], method: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.part")
    torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "history": history, "settings": settings, "training_specimens": training, "method": method,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "parameters": sum(p.numel() for p in model.parameters()), "inference_uses_CT": False,
                "class_factors": getattr(model, "class_factors", (1.0, 1.0))}, temporary)
    temporary.replace(output)


def fit(cfg: dict, settings: dict, base: Path, study: Path, held_out: str, method: str, device: torch.device, training_specimens: list[str] | None = None) -> nn.Module:
    output = study / "checkpoints" / held_out / (method + ".pt")
    training = training_specimens if training_specimens is not None else [s for s in cfg["specimens"] if s != held_out]
    epochs = settings.get("method_epochs", {}).get(method, settings["epochs"])
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    model = build_model(method, settings, device)
    model.checkpoint_path = str(output)
    model.class_factors = (1.0, 1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    completed, history = 0, []
    reuse = ROOT / settings["reuse_outer_checkpoint_root"] / held_out / (method + ".pt") if settings.get("reuse_outer_checkpoint_root") else output
    load_path = output if output.exists() else reuse
    if load_path.exists():
        saved = torch.load(load_path, map_location="cpu", weights_only=False)
        if saved["training_specimens"] != training:
            raise ValueError("Checkpoint belongs to a different training split")
        model.load_state_dict(saved["state_dict"])
        model.class_factors = saved.get("class_factors", (1.0, 1.0))
        model.checkpoint_path = str(load_path)
        completed, history = saved["epoch"], saved["history"]
        if completed >= epochs:
            return model.eval()
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
    paths = hip.hip_feature_paths(cfg, training)
    sources = hip.maximum_sources(paths)
    cases = [load_case(cfg, p, sources) for p in paths]
    source = np.concatenate([c["source"] for c in cases])
    mask = np.concatenate([c["mask"] for c in cases])
    query = np.concatenate([c["global"] for c in cases])
    distances = []
    for path in paths:
        with np.load(hip.teacher_path(cfg, path)) as teacher:
            d = teacher["target_surface_distance_mm"]
            if not np.isfinite(d).all():
                raise ValueError(f"Nonfinite geometric teacher distance: {path.name}")
            distances.append(np.clip(d, 0, settings["distance_cap_mm"]))
    distances = np.concatenate(distances).astype(np.float32)
    total = len(source)
    weights = np.concatenate([np.full(len(c["source"]), total / (len(cases) * len(c["source"])), dtype=np.float32) for c in cases])
    if method in settings.get("target_distance_caps_mm", {}):
        target = np.minimum(distances[:, None] / settings["target_distance_caps_mm"][method], 1.0).astype(np.float32)
    elif method == "risk_spectrum":
        target = (distances[:, None] > np.asarray(settings["distance_edges_mm"][1:-1])[None, :]).astype(np.float32)
    elif method in ("risk_binary", "risk_binary_balanced", "risk_set_transformer_binary"):
        target = (distances[:, None] > settings["binary_tolerance_mm"]).astype(np.float32)
    else:
        target = distances[:, None] / settings["distance_cap_mm"]
    if method == "risk_binary_balanced":
        prevalence = float(np.clip(target.mean(), 1e-3, 1 - 1e-3))
        positive, negative = 0.5 / prevalence, 0.5 / (1 - prevalence)
        weights *= np.where(target[:, 0] > 0.5, positive, negative).astype(np.float32)
        weights /= weights.mean()
        model.class_factors = (positive, negative)
    tensors = [torch.from_numpy(x).to(device) for x in (source, mask, query, target, weights)]
    del cases, source, mask, query, target, weights, distances
    for epoch in range(completed + 1, epochs + 1):
        model.train()
        order = torch.randperm(total, device=device)
        accumulated = 0.0
        for start in range(0, total, settings["batch_size"]):
            select = order[start:start + settings["batch_size"]]
            s, m, q, t, w = [tensor[select] for tensor in tensors]
            logits = model(s, m, q)
            if method == "risk_mean" or settings.get("method_loss", {}).get(method) == "mse":
                losses = (torch.sigmoid(logits) - t).square().squeeze(1)
            else:
                losses = F.binary_cross_entropy_with_logits(logits, t, reduction="none").mean(dim=1)
                if method == "risk_spectrum":
                    survival = torch.sigmoid(logits)
                    losses = losses + settings["monotonicity_weight"] * F.relu(survival[:, 1:] - survival[:, :-1]).mean(dim=1)
            loss = (losses * w).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite risk loss: {held_out}/{method}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            accumulated += float(loss.detach()) * len(select)
        history.append(accumulated / total)
        print(f"Train {held_out}/{method}: epoch {epoch}/{epochs}, loss {history[-1]:.6f}", flush=True)
        if epoch % settings["checkpoint_every_epochs"] == 0 or epoch == epochs:
            checkpoint_model(output, model, optimizer, epoch, history, settings, training, method)
            hip.write_json(output.with_suffix(".loss.json"), {"epoch_loss": history})
    del tensors
    gc.collect()
    return model.eval()


def risk_probability(cfg: dict, settings: dict, path: Path, model: nn.Module, device: torch.device) -> tuple[dict, np.ndarray]:
    case = load_case(cfg, path, hip.maximum_sources([path]))
    probability = hip.core.predict_sweep_set_selector(model, case, batch_size=settings["batch_size"], device=device)
    positive, negative = getattr(model, "class_factors", (1.0, 1.0))
    if positive != negative:
        probability = negative * probability / (positive * (1 - probability) + negative * probability)
    return case, probability


def calibrate(cfg: dict, settings: dict, base: Path, study: Path, device: torch.device) -> None:
    geometric = settings.get("policy_criterion") == "point_chamfer"
    if geometric:
        import run_pfad_geometric_policy as gp
    for held_out in cfg["specimens"]:
        training = [s for s in cfg["specimens"] if s != held_out]
        for method in settings["methods"]:
            output = study / "policies" / f"{held_out}_{method}.json"
            if output.exists():
                continue
            validation_cases = []
            for validation in training:
                paths = hip.hip_feature_paths(cfg, [validation])
                prior_root = study / "inner_predictions" / f"{held_out}_val_{validation}" / method
                if not all((prior_root / p.name).exists() for p in paths):
                    if cfg.get("inner_folds"):
                        group = training.index(validation) % cfg["inner_folds"]
                        validation_group = [s for index, s in enumerate(training) if index % cfg["inner_folds"] == group]
                        inner_training = [s for s in training if s not in validation_group]
                        split = f"inner_{held_out}_group{group}_{cfg['inner_folds']}fold"
                    else:
                        inner_training = [s for s in training if s != validation]
                        split = "inner_" + "_".join(sorted((held_out, validation)))
                    model = fit(cfg, settings, base, study, split, method, device, inner_training)
                    for path in paths:
                        if (prior_root / path.name).exists():
                            continue
                        _, probability = risk_probability(cfg, settings, path, model, device)
                        hip.save_arrays(prior_root / path.name, probability=probability,
                                        checkpoint=np.asarray(model.checkpoint_path), inference_uses_CT=np.asarray(False))
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                for path in paths:
                    with np.load(prior_root / path.name) as prior, np.load(path) as feature, np.load(hip.teacher_path(cfg, path)) as teacher:
                        validation_cases.append((1 - prior["probability"][:, 0], feature["counts"], teacher["joint_target"].astype(bool), path))
            candidates = [(float(t), float(f)) for t in cfg["policy_thresholds"] for f in cfg["policy_retention_floors"]]
            candidates.append((np.inf, cfg["retained_fraction"]))
            rows = []
            for threshold, floor in candidates:
                scores, retentions, distances = [], [], []
                for score, counts, target, path in validation_cases:
                    keep, _ = hip.core.coverage_constrained_selector_mask(score, threshold, counts, floor)
                    scores.append(geometry.f1(keep, target))
                    retentions.append(float(keep.mean()))
                    if geometric:
                        data = gp.case_geometry(cfg, path, base, settings["reference_neighbours"])
                        distances.append(gp.point_chamfer(data, keep))
                row = {"threshold": None if np.isinf(threshold) else threshold, "minimum_record_retention": floor,
                       "specimen_macro_joint_f1": float(np.mean(scores)), "mean_retained_fraction": float(np.mean(retentions))}
                if geometric:
                    mean = np.mean(distances, axis=0)
                    row.update(score="validity", point_chamfer_mm=float(mean[0]), accuracy_mm=float(mean[1]),
                               completeness_mm=float(mean[2]), joint_f1=float(np.mean(scores)), retained_fraction=float(np.mean(retentions)))
                rows.append(row)
            best = (min(rows, key=lambda row: (row["point_chamfer_mm"], -row["mean_retained_fraction"], -row["minimum_record_retention"])) if geometric
                    else max(rows, key=lambda row: (row["specimen_macro_joint_f1"], row["mean_retained_fraction"], row["minimum_record_retention"])))
            hip.write_json(output, {"held_out": held_out, "training_specimens": training, "method": method, "selected": best,
                                   "candidates": rows, "criterion": "inner specimen macro point Chamfer" if geometric else "same inner specimen macro joint-label F1 as existing selectors",
                                   "test_CT_used_for_selection": False})
            print(f"Risk policy {held_out}/{method}: {best}", flush=True)
    if geometric:
        gp.cached_geometry.cache_clear()


def predict(cfg: dict, settings: dict, base: Path, study: Path, held_out: str, method: str, model: nn.Module, device: torch.device) -> None:
    for path in hip.hip_feature_paths(cfg, [held_out]):
        output = study / "predictions" / method / path.name
        if output.exists():
            continue
        case, probability = risk_probability(cfg, settings, path, model, device)
        if method == "risk_spectrum":
            probability = np.minimum.accumulate(probability, axis=1)
            widths = np.diff(np.asarray(settings["distance_edges_mm"], dtype=np.float32))
            risk = widths[0] + probability @ widths[1:]
        elif method in ("risk_binary", "risk_binary_balanced", "risk_set_transformer_binary") or method in settings.get("target_distance_caps_mm", {}):
            risk = probability[:, 0]
        else:
            risk = probability[:, 0] * settings["distance_cap_mm"]
        if settings.get("nested_policy", False):
            policy = json.loads((study / "policies" / f"{held_out}_{method}.json").read_text(encoding="utf-8"))["selected"]
            threshold = np.inf if policy["threshold"] is None else policy["threshold"]
            keep, _ = hip.core.coverage_constrained_selector_mask(1 - risk, threshold, case["counts"], policy["minimum_record_retention"])
        else:
            with np.load(base / "predictions" / settings["budget_protocol"] / path.name) as prior:
                keep = hip.count_matched_mask(-risk, case["counts"], prior["selection_keep"].astype(bool))
        hip.save_arrays(output, probability=probability, estimated_risk=risk, selection_keep=keep,
                        feature_path=np.asarray(str(path)), inference_uses_CT=np.asarray(False),
                        checkpoint=np.asarray(model.checkpoint_path),
                        budget_protocol=np.asarray("independent_nested_policy" if settings.get("nested_policy") else settings["budget_protocol"]), coordinate_update_mm=np.asarray(0.0))
        print(f"Risk support {held_out}/{method}/{path.stem}: retained {keep.mean():.3f}", flush=True)


def probability_metrics(cfg: dict, settings: dict, base: Path, study: Path) -> None:
    """First probability/ranking assessment of the frozen binary predictions."""
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    output = study / "evaluation" / "summary.json"
    summary = json.loads(output.read_text(encoding="utf-8"))
    if "probability_metrics" in summary:
        return
    rows, bins = [], []
    binary_methods = [m for m in settings["methods"] if m in ("risk_binary", "risk_binary_balanced", "risk_set_transformer_binary")]
    for path in hip.hip_feature_paths(cfg, cfg["specimens"]):
        with np.load(hip.teacher_path(cfg, path)) as teacher:
            target = teacher["target_surface_distance_mm"] > settings["binary_tolerance_mm"]
        for method in binary_methods:
            with np.load(study / "predictions" / method / path.name) as prediction:
                p = prediction["probability"][:, 0].astype(np.float64)
            if not np.isfinite(p).all():
                raise RuntimeError(f"Nonfinite frozen probability: {path.stem}/{method}")
            index = np.minimum((p * 10).astype(int), 9)
            ece = 0.0
            for b in range(10):
                member = index == b
                if not member.any():
                    continue
                predicted, observed = float(p[member].mean()), float(target[member].mean())
                ece += float(member.mean()) * abs(predicted - observed)
                bins.append({"specimen": path.stem.split("_")[0], "anatomy": path.stem.split("_", 1)[1],
                             "method": method, "bin": b, "points": int(member.sum()),
                             "predicted_bad_probability": predicted, "observed_bad_fraction": observed})
            clipped = np.clip(p, 1e-7, 1 - 1e-7)
            rows.append({"specimen": path.stem.split("_")[0], "anatomy": path.stem.split("_", 1)[1], "method": method,
                         "brier": float(np.mean((p - target) ** 2)),
                         "log_loss": float(-np.mean(target * np.log(clipped) + (~target) * np.log1p(-clipped))),
                         "ece_10_equal_width_bins": ece, "auroc": float(roc_auc_score(target, p)),
                         "valid_average_precision": float(average_precision_score(~target, 1 - p))})
    table = pd.DataFrame(rows)
    table.to_csv(output.parent / "probability_cases.csv", index=False)
    pd.DataFrame(bins).to_csv(output.parent / "probability_calibration.csv", index=False)
    endpoints = ("brier", "log_loss", "ece_10_equal_width_bins", "auroc", "valid_average_precision")
    macro = table.groupby(["specimen", "method"])[list(endpoints)].mean().reset_index()
    summary["probability_metrics"] = {"target": "target CT surface distance greater than the fixed 2-mm tolerance",
        "selection_or_calibration_fitted_on_test": False, "independent_unit": "specimen",
        "methods": {method: {key: {"mean": float(data[key].mean()), "sd": float(data[key].std(ddof=1))} for key in endpoints}
                    for method, data in macro.groupby("method")}}
    hip.write_json(output, summary)
    for method, data in summary["probability_metrics"]["methods"].items():
        print(f"Frozen probability {method}: Brier {data['brier']['mean']:.4f}, ECE {data['ece_10_equal_width_bins']['mean']:.4f}, AUROC {data['auroc']['mean']:.4f}", flush=True)


def utility_metrics(cfg: dict, settings: dict, base: Path, study: Path) -> None:
    """First held-out conditional-mean assessment for continuous CT targets."""
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    output = study / "evaluation" / "summary.json"
    summary = json.loads(output.read_text(encoding="utf-8"))
    if "utility_metrics" in summary:
        return
    rows, bins = [], []
    for path in hip.hip_feature_paths(cfg, cfg["specimens"]):
        with np.load(hip.teacher_path(cfg, path)) as teacher:
            distance = teacher["target_surface_distance_mm"].astype(np.float64)
        bad = distance > settings["binary_tolerance_mm"]
        case = {"specimen": path.stem.split("_")[0], "anatomy": path.stem.split("_", 1)[1]}
        for method, cap in settings["target_distance_caps_mm"].items():
            with np.load(study / "predictions" / method / path.name) as prediction:
                p = prediction["probability"][:, 0].astype(np.float64)
            if not np.isfinite(p).all() or not np.isfinite(distance).all():
                raise RuntimeError(f"Nonfinite held-out utility: {path.stem}/{method}")
            target = np.minimum(distance / cap, 1.0)
            index = np.minimum((p * 10).astype(int), 9)
            calibration_gap = 0.0
            for b in range(10):
                member = index == b
                if not member.any():
                    continue
                predicted, observed = float(p[member].mean()), float(target[member].mean())
                calibration_gap += float(member.mean()) * abs(predicted - observed)
                bins.append({**case, "method": method, "distance_cap_mm": cap, "bin": b,
                             "points": int(member.sum()), "predicted_scaled_distance": predicted,
                             "observed_clipped_scaled_distance": observed})
            rows.append({**case, "method": method, "distance_cap_mm": cap,
                         "scaled_target_mse": float(np.mean((p - target) ** 2)),
                         "clipped_distance_mae_mm": float(cap * np.mean(np.abs(p - target))),
                         "conditional_mean_calibration_gap": calibration_gap,
                         "validity_auroc": float(roc_auc_score(bad, p)),
                         "valid_average_precision": float(average_precision_score(~bad, 1 - p))})
    table = pd.DataFrame(rows)
    table.to_csv(output.parent / "utility_cases.csv", index=False)
    pd.DataFrame(bins).to_csv(output.parent / "utility_calibration.csv", index=False)
    endpoints = ("scaled_target_mse", "clipped_distance_mae_mm", "conditional_mean_calibration_gap",
                 "validity_auroc", "valid_average_precision")
    macro = table.groupby(["specimen", "method"])[list(endpoints)].mean().reset_index()
    summary["utility_metrics"] = {"target": "fixed-cap clipped CT distance divided by the cap; not a hard-event probability",
        "method_caps_mm": settings["target_distance_caps_mm"], "calibration_fitted_on_test": False,
        "independent_unit": "specimen", "n_independent": len(cfg["specimens"]),
        "methods": {method: {key: {"mean": float(data[key].mean()), "sd": float(data[key].std(ddof=1))} for key in endpoints}
                    for method, data in macro.groupby("method")}}
    hip.write_json(output, summary)
    for method, data in summary["utility_metrics"]["methods"].items():
        print(f"Frozen utility {method}: scaled MSE {data['scaled_target_mse']['mean']:.4f}, "
              f"mean calibration gap {data['conditional_mean_calibration_gap']['mean']:.4f}, "
              f"validity AUROC {data['validity_auroc']['mean']:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "calibrate", "predict", "evaluate", "probability-metrics", "utility-metrics", "all"))
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/geometric_risk_distillation.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--specimen", action="append", help="Predict only these outer folds; may be repeated")
    parser.add_argument("--method", action="append", help="Predict only these configured methods; may be repeated")
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / settings["base_config"]).read_text(encoding="utf-8"))
    base, study = ROOT / cfg["output_root"], ROOT / settings["output_root"]
    if (args.specimen or args.method) and args.stage != "predict":
        parser.error("--specimen and --method apply only to frozen prediction")
    specimens = list(dict.fromkeys(args.specimen or cfg["specimens"]))
    methods = list(dict.fromkeys(args.method or settings["methods"]))
    if any(specimen not in cfg["specimens"] for specimen in specimens):
        parser.error("Every requested specimen must be an outer fold in the base configuration")
    if any(method not in settings["methods"] for method in methods):
        parser.error("Every requested method must be present in the study configuration")
    torch.set_num_threads(settings["workers"])
    device = hip.core.choose_device(args.device)
    if args.stage == "predict":
        for specimen in specimens:
            for method in methods:
                model = load_frozen_model(cfg, settings, study, specimen, method, device)
                predict(cfg, settings, base, study, specimen, method, model, device)
                print(f"Frozen inference {specimen}/{method}: predictions available", flush=True)
                del model
        return
    if args.stage == "probability-metrics":
        probability_metrics(cfg, settings, base, study)
        return
    if args.stage == "utility-metrics":
        utility_metrics(cfg, settings, base, study)
        return
    if settings.get("nested_policy") and args.stage in ("calibrate", "train", "all"):
        calibrate(cfg, settings, base, study, device)
    if args.stage in ("train", "all"):
        for specimen in cfg["specimens"]:
            for method in settings["methods"]:
                model = fit(cfg, settings, base, study, specimen, method, device)
                predict(cfg, settings, base, study, specimen, method, model, device)
                del model
                gc.collect()
                torch.cuda.empty_cache()
    if args.stage in ("evaluate", "all"):
        if settings.get("evaluation_primary"):
            primary = settings["evaluation_primary"]
            controls = [method for method in settings["methods"] if method != primary] + settings["evaluation_controls"] + [primary + "_sor_count_matched"]
            geometry.evaluate(cfg, settings, base, study, learned=settings["methods"], control_budgets=(primary,), comparisons={primary: controls})
        elif settings.get("nested_policy"):
            controls = ("risk_binary_balanced", "risk_set_transformer_binary", "set_transformer", "pfad_selection", "risk_binary_sor_count_matched")
            geometry.evaluate(cfg, settings, base, study, learned=settings["methods"], control_budgets=("risk_binary",),
                              comparisons={"risk_binary": controls})
        else:
            geometry.evaluate(cfg, settings, base, study, learned=settings["methods"], control_budgets=("risk_spectrum",),
                              comparisons={"risk_spectrum": ("risk_binary", "risk_mean", "set_transformer", "risk_spectrum_sor_count_matched")})
    if args.stage == "all" and settings.get("assess_fields"):
        if any(method in ("risk_binary", "risk_binary_balanced", "risk_set_transformer_binary") for method in settings["methods"]):
            probability_metrics(cfg, settings, base, study)
        if settings.get("target_distance_caps_mm"):
            utility_metrics(cfg, settings, base, study)


if __name__ == "__main__":
    main()

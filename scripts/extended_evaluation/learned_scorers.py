"""Nested driver for the learned point classifiers and the positional ablation: copy of
run_pfad_geometric_risk.py and run_pfad_posterior_coverage.py.

Changes against the originals (the originals are not modified):
  * an outer-fold filter (--outer) for training, inner calibration, prediction and evaluation;
  * a pluggable scorer per method (settings["method_model"]): the original masked Set
    Transformer, a context-only MLP, or an external backend module (PointNet++);
  * optional zeroing of query-context columns in training and inference
    (settings["method_zero_context"]), applied inside load_case;
  * spatial calibration/prediction copied from run_pfad_posterior_coverage.py with the same
    outer-fold filter, writing under <output_root>/spatial;
  * evaluation of only the new methods with the original surface pipeline (common.py).
All other code paths (targets, case weights, loss, optimizer, inner splits, policy grids,
selection criteria, tie rules) are copied unchanged.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import common as c

hip, gp, geometry, spatial = c.hip, c.gp, c.geometry, c.spatial
ROOT = c.ROOT


class ContextMLP(nn.Module):
    """Context MLP: the main output head applied to the 19 query-context features only."""

    def __init__(self, width: int = 19) -> None:
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(width, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.08),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, source, mask, query_context):
        return self.fusion(query_context)


def model_kind(settings: dict, method: str) -> str:
    return settings.get("method_model", {}).get(method, "set_transformer" if method.startswith("risk_set_transformer_") else "attentive")


def backend(settings: dict, method: str):
    kind = model_kind(settings, method)
    if kind in ("set_transformer", "attentive", "mlp_context"):
        return None
    return importlib.import_module(settings["backends"][kind])


def build_model(method: str, settings: dict, device: torch.device) -> nn.Module:
    kind = model_kind(settings, method)
    if kind == "mlp_context":
        return ContextMLP().to(device)
    model = hip.core.build_sweep_selector("set_transformer") if kind == "set_transformer" else hip.core.AttentiveSweepSelector()
    model.fusion[-1] = nn.Linear(model.fusion[-1].in_features, 1)
    return model.to(device)


def load_case(cfg: dict, settings: dict, method: str, path: Path, sources: int) -> dict:
    case = hip.core.load_student_case(path, sources, anatomy_free=False, anatomy_order=cfg["anatomies"])
    columns = settings.get("method_zero_context", {}).get(method)
    if columns:
        case["global"][:, columns] = 0.0
    return case


def checkpoint_model(output: Path, model: nn.Module, optimizer, epoch: int, history: list, settings: dict,
                     training: list[str], method: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.part")
    torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "history": history, "settings": settings, "training_specimens": training, "method": method,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "parameters": sum(p.numel() for p in model.parameters()), "inference_uses_CT": False}, temporary)
    temporary.replace(output)


def teacher_target(cfg: dict, settings: dict, method: str, paths: list[Path]) -> np.ndarray:
    distances = []
    for path in paths:
        with np.load(hip.teacher_path(cfg, path)) as teacher:
            d = teacher["target_surface_distance_mm"]
            if not np.isfinite(d).all():
                raise ValueError(f"Nonfinite geometric teacher distance: {path.name}")
            distances.append(np.clip(d, 0, settings["distance_cap_mm"]))
    distances = np.concatenate(distances).astype(np.float32)
    if method not in settings["target_distance_caps_mm"]:
        raise ValueError(f"{method} lacks an explicit target cap")
    return np.minimum(distances[:, None] / settings["target_distance_caps_mm"][method], 1.0).astype(np.float32)


def fit(cfg: dict, settings: dict, study: Path, held_out: str, method: str, device: torch.device,
        training_specimens: list[str] | None = None):
    training = training_specimens if training_specimens is not None else [s for s in cfg["specimens"] if s != held_out]
    external = backend(settings, method)
    if external is not None:
        return external.fit(cfg, settings, study, held_out, method, device, training)
    output = study / "checkpoints" / held_out / (method + ".pt")
    epochs = settings["method_epochs"][method]
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    model = build_model(method, settings, device)
    model.checkpoint_path = str(output)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    completed, history = 0, []
    if output.exists():
        saved = torch.load(output, map_location="cpu", weights_only=False)
        if saved["training_specimens"] != training or saved["method"] != method:
            raise ValueError("Checkpoint belongs to a different training split")
        model.load_state_dict(saved["state_dict"])
        completed, history = saved["epoch"], saved["history"]
        if completed >= epochs:
            return model.eval()
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
    paths = hip.hip_feature_paths(cfg, training)
    sources = hip.maximum_sources(paths)
    cases = [load_case(cfg, settings, method, p, sources) for p in paths]
    source = np.concatenate([case["source"] for case in cases])
    mask = np.concatenate([case["mask"] for case in cases])
    query = np.concatenate([case["global"] for case in cases])
    target = teacher_target(cfg, settings, method, paths)
    total = len(source)
    weights = np.concatenate([np.full(len(case["source"]), total / (len(cases) * len(case["source"])), dtype=np.float32)
                              for case in cases])
    tensors = [torch.from_numpy(x).to(device) for x in (source, mask, query, target, weights)]
    del cases, source, mask, query, target, weights
    for epoch in range(completed + 1, epochs + 1):
        model.train()
        order = torch.randperm(total, device=device)
        accumulated = 0.0
        for start in range(0, total, settings["batch_size"]):
            select = order[start:start + settings["batch_size"]]
            s, m, q, t, w = [tensor[select] for tensor in tensors]
            logits = model(s, m, q)
            if settings.get("method_loss", {}).get(method) == "mse":
                losses = (torch.sigmoid(logits) - t).square().squeeze(1)
            else:
                losses = F.binary_cross_entropy_with_logits(logits, t, reduction="none").mean(dim=1)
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


def risk_probability(cfg: dict, settings: dict, method: str, path: Path, model, device: torch.device) -> tuple[dict, np.ndarray]:
    external = backend(settings, method)
    if external is not None:
        return external.probability(cfg, settings, method, path, model, device)
    case = load_case(cfg, settings, method, path, hip.maximum_sources([path]))
    probability = hip.core.predict_sweep_set_selector(model, case, batch_size=settings["batch_size"], device=device)
    return case, probability


def calibrate(cfg: dict, settings: dict, study: Path, outers: list[str], device: torch.device) -> None:
    """Copy of run_pfad_geometric_risk.calibrate (point-Chamfer branch) with an outer filter."""
    for held_out in outers:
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
                    model = fit(cfg, settings, study, split, method, device, inner_training)
                    for path in paths:
                        if (prior_root / path.name).exists():
                            continue
                        _, probability = risk_probability(cfg, settings, method, path, model, device)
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
                    data = gp.case_geometry(cfg, path, ROOT / cfg["output_root"], settings["reference_neighbours"])
                    distances.append(gp.point_chamfer(data, keep))
                mean = np.mean(distances, axis=0)
                rows.append({"threshold": None if np.isinf(threshold) else threshold, "minimum_record_retention": floor,
                             "specimen_macro_joint_f1": float(np.mean(scores)), "mean_retained_fraction": float(np.mean(retentions)),
                             "score": "validity", "point_chamfer_mm": float(mean[0]), "accuracy_mm": float(mean[1]),
                             "completeness_mm": float(mean[2]), "joint_f1": float(np.mean(scores)),
                             "retained_fraction": float(np.mean(retentions))})
            best = min(rows, key=lambda row: (row["point_chamfer_mm"], -row["mean_retained_fraction"], -row["minimum_record_retention"]))
            hip.write_json(output, {"held_out": held_out, "training_specimens": training, "method": method, "selected": best,
                                   "candidates": rows, "criterion": "inner specimen macro point Chamfer",
                                   "test_CT_used_for_selection": False})
            print(f"Risk policy {held_out}/{method}: {best}", flush=True)
    gp.cached_geometry.cache_clear()


def train_and_predict(cfg: dict, settings: dict, study: Path, outers: list[str], device: torch.device) -> None:
    for held_out in outers:
        for method in settings["methods"]:
            pending = [p for p in hip.hip_feature_paths(cfg, [held_out]) if not (study / "predictions" / method / p.name).exists()]
            if not pending:
                continue
            model = fit(cfg, settings, study, held_out, method, device)
            policy = c.read_json(study / "policies" / f"{held_out}_{method}.json")["selected"]
            for path in pending:
                case, probability = risk_probability(cfg, settings, method, path, model, device)
                keep, _ = c.quota_mask(1 - probability[:, 0], case["counts"], policy)
                hip.save_arrays(study / "predictions" / method / path.name, probability=probability,
                                estimated_risk=probability[:, 0], selection_keep=keep,
                                feature_path=np.asarray(str(path)), inference_uses_CT=np.asarray(False),
                                checkpoint=np.asarray(str(getattr(model, "checkpoint_path", ""))),
                                budget_protocol=np.asarray("independent_nested_policy"), coordinate_update_mm=np.asarray(0.0))
                print(f"Risk support {held_out}/{method}/{path.stem}: retained {keep.mean():.3f}", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


# --------------------------- spatial allocation (copy of run_pfad_posterior_coverage) ---------------------------

def spatial_paths(settings: dict, study: Path) -> tuple[dict, Path]:
    sp = dict(settings["spatial"])
    sp.setdefault("engine", c.ENGINE)
    sp.setdefault("runtime_distribution", "Ubuntu")
    c.ensure_engine(sp)
    return sp, study / "spatial"


def register_methods(settings: dict) -> None:
    for method in settings["methods"]:
        gp.METHODS.setdefault(method, (method, None))


def spatial_calibrate(cfg: dict, settings: dict, study: Path, outers: list[str]) -> None:
    sp, sstudy = spatial_paths(settings, study)
    policy_settings = {"risk_root": str(study.relative_to(ROOT)), "output_root": str(study.relative_to(ROOT))}
    base, prior = ROOT / cfg["output_root"], study
    sp_full = {**sp, "methods": settings["methods"]}
    with ThreadPoolExecutor(max_workers=sp["workers"]) as pool:
        for outer in outers:
            if all((sstudy / "policies" / f"{outer}_{m}.json").exists() for m in settings["methods"]):
                continue
            training = [s for s in cfg["specimens"] if s != outer]
            futures = [pool.submit(spatial.measure_case, cfg, sp_full, policy_settings, base, prior, sstudy, outer, p)
                       for p in hip.hip_feature_paths(cfg, training)]
            results = [f.result() for f in futures]
            for method in settings["methods"]:
                destination = sstudy / "policies" / f"{outer}_{method}.json"
                if destination.exists():
                    continue
                source = spatial.source_policy(prior, outer, method)
                rows = [{"radius_mm": 0.0, "confidence_weight": 0.0,
                         **{k: source[k] for k in ("point_chamfer_mm", "accuracy_mm", "completeness_mm", "joint_f1", "retained_fraction")}}]
                for index in range(len(results[0][method])):
                    row = results[0][method][index]
                    rows.append({key: row[key] if key in ("radius_mm", "confidence_weight") else
                                 float(np.mean([result[method][index][key] for result in results])) for key in row})
                selected = min(rows, key=lambda row: (row["point_chamfer_mm"], row["radius_mm"], row["confidence_weight"]))
                hip.write_json(destination, {"held_out": outer, "training_specimens": training, "source_method": method,
                                             "selected": selected, "candidates": rows, "criterion": sp["inner_criterion"],
                                             "point_counts": "exact prior count separately in every sweep",
                                             "test_CT_used_for_selection": False})
                print(f"Coverage policy {outer}/{method}: {selected}", flush=True)
    gp.cached_geometry.cache_clear()


def spatial_predict(cfg: dict, settings: dict, study: Path, outers: list[str]) -> None:
    sp, sstudy = spatial_paths(settings, study)
    for path in hip.hip_feature_paths(cfg, outers):
        outer = path.stem.split("_")[0]
        for method in settings["methods"]:
            for operator in sp["operators"]:
                destination = sstudy / "predictions" / f"{method}_{operator}_coverage" / path.name
                if destination.exists():
                    continue
                policy = c.read_json(sstudy / "policies" / f"{outer}_{method}.json")["selected"]
                with np.load(study / "predictions" / method / path.name) as prediction, np.load(path) as feature:
                    utility, counts = 1 - prediction["probability"][:, 0], feature["counts"]
                geo = c.read_json(study / "policies" / f"{outer}_{method}.json")["selected"]
                identity, budget = c.quota_mask(utility, counts, geo)
                keep = c.spatial_mask(sp, sstudy, path.stem, utility, budget, identity, policy, operator)
                hip.save_arrays(destination, selection_keep=keep, sweep_budget=budget, inference_uses_CT=np.asarray(False),
                                coordinate_update_mm=np.asarray(0.0))
                print(f"Coverage support {path.stem}/{method}_{operator}: radius {policy['radius_mm']}, retained {keep.mean():.3f}", flush=True)


# --------------------------- evaluation ---------------------------

def evaluated_methods(settings: dict) -> list[tuple[str, str]]:
    result = []
    for method in settings["methods"]:
        result.append((method, f"predictions/{method}"))
        for operator in settings["spatial"]["operators"]:
            result.append((f"{method}_{operator}_coverage", f"spatial/predictions/{method}_{operator}_coverage"))
    return result


def evaluate(cfg: dict, settings: dict, study: Path, outers: list[str]) -> None:
    for path in hip.hip_feature_paths(cfg, outers):
        output = study / "evaluation" / (path.stem + ".json")
        result = c.read_json(output) if output.exists() else {"specimen": path.stem.split("_")[0],
                                                              "anatomy": path.stem.split("_", 1)[1], "metrics": {}}
        pending = [(m, r) for m, r in evaluated_methods(settings) if m not in result["metrics"]]
        if not pending:
            continue
        inputs = c.case_inputs(cfg, path)
        for method, root in pending:
            with np.load(study / root / path.name) as prediction:
                keep = prediction["selection_keep"].astype(bool)
            result["metrics"][method] = c.evaluate_mask(cfg, inputs, keep, study / "surfaces" / path.stem / (method + ".ply"))
            hip.write_json(output, result)
            surface = result["metrics"][method]["surface"]
            print(f"Surface {path.stem}/{method}: CD {surface['chamfer_l1_mm'] if surface else float('nan'):.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "train", "spatial", "evaluate", "all"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--outer", action="append", help="Outer folds to run; default all")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    settings = c.read_json(Path(args.config))
    cfg = c.load_cfg(settings["cohort"])
    study = ROOT / settings["output_root"]
    outers = list(dict.fromkeys(args.outer or cfg["specimens"]))
    if any(o not in cfg["specimens"] for o in outers):
        parser.error("unknown outer fold")
    for method in settings["methods"]:
        if method not in settings["target_distance_caps_mm"] or method not in settings["method_epochs"]:
            raise ValueError(f"{method} needs explicit cap and epochs")
    register_methods(settings)
    torch.set_num_threads(settings["workers"])
    device = hip.core.choose_device(args.device)
    study.mkdir(parents=True, exist_ok=True)
    (study / "config_used.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if args.stage in ("calibrate", "all"):
        calibrate(cfg, settings, study, outers, device)
    if args.stage in ("train", "all"):
        train_and_predict(cfg, settings, study, outers, device)
    if args.stage in ("spatial", "all"):
        spatial_calibrate(cfg, settings, study, outers)
        spatial_predict(cfg, settings, study, outers)
    if args.stage in ("evaluate", "all"):
        evaluate(cfg, settings, study, outers)


if __name__ == "__main__":
    main()

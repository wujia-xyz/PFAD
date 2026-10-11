"""Use the same continuous-utility observations with official reconstructors.

Completed raw/ST fits receive one new support condition without refitting.
The two new input-matched fits use the existing official iteration budgets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import run_pfad_hip as hip

ROOT = hip.ROOT


def evaluate_source(settings: dict, scheduled: bool) -> None:
    import run_pfad_lower_limb_sota as lower

    cfg = json.loads((ROOT / settings["source_config"]).read_text(encoding="utf-8"))
    dependencies = [ROOT / name for name in settings["wait_for"]]
    utility_dependency = ROOT / settings["source_utility_dependency"]
    if scheduled:
        if not utility_dependency.exists():
            print("Waiting for the complete source utility support", flush=True)
        while not utility_dependency.exists():
            time.sleep(20)
    elif not utility_dependency.exists() or not all(path.exists() for path in dependencies):
        raise FileNotFoundError("Source utility and the complete original official fits are required")
    cfg["utility_predictions"] = settings["source_utility_predictions"]
    study = ROOT / cfg["output_root"]
    paths = lower.feature_paths(cfg)
    original_supports = {"full", "raw_gate", "pfad_gate", "set_transformer_gate"}
    pending = [(reconstructor, condition, path)
               for reconstructor in cfg["reconstructors"]
               for condition in cfg["input_conditions"] for path in paths]
    cfg["support_conditions"] = ["utility_gate"]
    print("Evaluating the first utility gate as each original case finishes its four existing conditions", flush=True)
    while pending:
        remaining = []
        progressed = False
        for reconstructor, condition, path in pending:
            output = study / "evaluation" / (reconstructor + "_" + condition) / (path.stem + ".json")
            try:
                metrics = json.loads(output.read_text(encoding="utf-8"))["metrics"]
            except (FileNotFoundError, json.JSONDecodeError):
                metrics = {}
            if "utility_gate" in metrics:
                continue
            if original_supports.issubset(metrics):
                lower.evaluate(cfg, study, path, reconstructor, condition, summarize_result=False)
                progressed = True
            else:
                remaining.append((reconstructor, condition, path))
        pending = remaining
        if pending and not progressed:
            time.sleep(20)
    # The original process owns its partial CSVs. Aggregate the new condition
    # only after that process has written all four complete summaries.
    while not all(path.exists() for path in dependencies):
        time.sleep(20)
    del cfg["support_conditions"]
    for reconstructor in cfg["reconstructors"]:
        for condition in cfg["input_conditions"]:
            lower.summarize(cfg, study, reconstructor, condition)
    # Publication assembly reads stored metrics only; it does not re-evaluate a surface.
    import sys
    sys.path.insert(0, str(ROOT / "scripts/manuscript/tmi_heads_only"))
    import generate_geometric_selection_figures as paper
    paper.assemble_complete_manuscript()


def run_source(settings: dict, scheduled: bool, prepare_only: bool = False) -> None:
    """Fit official fields to the final source support at original positions."""
    import run_pfad_lower_limb_sota as lower

    cfg = json.loads((ROOT / settings["source_config"]).read_text(encoding="utf-8"))
    cfg["utility_predictions"] = settings["source_utility_predictions"]
    cfg["input_conditions"] = ["utility_spatial"]
    cfg["support_conditions"] = ["full", "raw_gate", "utility_gate"]
    cfg["iterations"] = settings["iterations"]
    study = ROOT / cfg["output_root"]
    paths = lower.feature_paths(cfg)
    lower.prepare(cfg, study, paths)
    if prepare_only:
        return
    dependencies = [ROOT / name for name in settings["source_fit_wait_for"]]
    dependencies.append(ROOT / settings["source_utility_dependency"])
    if scheduled:
        if not all(path.exists() for path in dependencies):
            print("Waiting for the complete Hip input-matched fits before the source input-matched fits", flush=True)
        while not all(path.exists() for path in dependencies):
            time.sleep(20)
    elif not all(path.exists() for path in dependencies):
        raise FileNotFoundError("Complete Hip matched-input fits and source utility support are required")
    for path in paths:
        for reconstructor in cfg["reconstructors"]:
            lower.fit(cfg, study, path, reconstructor, "utility_spatial")
            lower.evaluate(cfg, study, path, reconstructor, "utility_spatial")
    import sys
    sys.path.insert(0, str(ROOT / "scripts/manuscript/tmi_heads_only"))
    import generate_geometric_selection_figures as paper
    paper.assemble_complete_manuscript()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "prepare-source", "evaluate-existing", "evaluate-source", "run-source", "run", "all"))
    parser.add_argument("--config", default=str(ROOT / "configs/pfad/hip_utility_sota.json"))
    parser.add_argument("--scheduled", action="store_true")
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.stage == "evaluate-source":
        evaluate_source(settings, args.scheduled)
        return
    if args.stage in ("prepare-source", "run-source"):
        run_source(settings, args.scheduled, prepare_only=args.stage=="prepare-source")
        return
    cfg = json.loads((ROOT / settings["base_config"]).read_text(encoding="utf-8"))
    cfg["sota_prediction_roots"] = {**cfg.get("sota_prediction_roots", {}), **settings["prediction_roots"]}
    cfg["sota_support_radius_mm"] = settings["support_radius_mm"]
    for method, iterations in settings["iterations"].items():
        cfg["sota_udf_iterations" if method == "ultraboneudf" else "sota_funsr_iterations"] = iterations
    protocol, gate = settings["input_protocol"], settings["support_gate"]
    if args.stage in ("prepare", "run", "all"):
        hip.prepare_sota_inputs(cfg, cfg["specimens"], protocol)
    if args.stage in ("evaluate-existing", "all"):
        cfg["sota_additional_support_protocols"] = {gate: protocol}
        for reconstructor in settings["reconstructors"]:
            for prior_input in settings["existing_input_protocols"]:
                for path in hip.hip_feature_paths(cfg, cfg["specimens"]):
                    hip.evaluate_sota_case(cfg, path, reconstructor, prior_input)
                hip.summarize_sota(cfg, reconstructor, prior_input)
        del cfg["sota_additional_support_protocols"]
    if args.stage in ("run", "all"):
        if args.scheduled:
            dependencies = [ROOT / path for path in settings.get("hip_fit_wait_for", settings["wait_for"])]
            if not all(path.exists() for path in dependencies):
                print("Waiting for the full original-cohort official fits before the new input-matched Hip fits", flush=True)
            while not all(path.exists() for path in dependencies):
                time.sleep(20)
        cfg["sota_support_protocols"] = {gate: protocol}
        cfg["sota_count_matched_controls"] = False
        cfg["sota_primary_gate"] = gate
        for reconstructor in settings["reconstructors"]:
            hip.run_sota(cfg, cfg["specimens"], fit=True, reconstructor=reconstructor, input_protocol=protocol)


if __name__ == "__main__":
    main()

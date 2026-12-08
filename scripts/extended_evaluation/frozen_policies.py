"""Read-only exports: per-fold policies of the released models and the support conditions of the
official implicit fits.

policies.csv lists the geometric policy (threshold theta, minimum record retention f) and the
spatial policy (radius rho, coefficient lambda; rho = 0 is plain ranking) of every outer fold, read
from checkpoints/<cohort>_<model>/<specimen>/. implicit_support_conditions.csv lists every output
condition (complete surface, raw-support gate, utility-support gate) of the official implicit fits on
the utility-selected observations, read from paper_results/<cohort>/official.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "extended_evaluation" / "frozen_policies"
PAPER = ROOT / "paper_results"
CKPT = ROOT / "checkpoints"
SPECIMENS = {"lower_limb": [f"specimen{i:02d}" for i in range(1, 15)], "hip": [f"specimen{i:02d}" for i in range(5)]}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def policies() -> pd.DataFrame:
    rows = []
    for cohort, specimens in SPECIMENS.items():
        for model in ("utility", "hard"):
            for s in specimens:
                folder = CKPT / f"{cohort}_{model}" / s
                geo, spa = read(folder / "geometric_policy.json"), read(folder / "spatial_policy.json")
                g, p = geo["selected"], spa["selected"]
                rows.append({"cohort": cohort, "model": model, "method_key": geo.get("method") or geo.get("source_method"),
                             "outer_specimen": s, "score": g.get("score"),
                             "theta_threshold": g["threshold"], "f_minimum_record_retention": g["minimum_record_retention"],
                             "rho_mm": p["radius_mm"], "lambda": p["confidence_weight"],
                             "spatial_identity_selected": p["radius_mm"] == 0,
                             "inner_point_chamfer_geometric_mm": g.get("point_chamfer_mm"),
                             "inner_point_chamfer_spatial_mm": p.get("point_chamfer_mm"),
                             "inner_retained_fraction": g.get("retained_fraction", g.get("mean_retained_fraction")),
                             "geometric_policy_file": (folder / "geometric_policy.json").relative_to(ROOT).as_posix(),
                             "spatial_policy_file": (folder / "spatial_policy.json").relative_to(ROOT).as_posix()})
    return pd.DataFrame(rows)


def gate_rows(summary_path: Path, cohort: str, reconstructor: str, fitting_input: str) -> list[dict]:
    summary = read(summary_path)
    rows = []
    for condition, metrics in summary["methods"].items():
        row = {"cohort": cohort, "reconstructor": reconstructor, "fitting_input": fitting_input, "output_condition": condition,
               "source": summary_path.relative_to(ROOT).as_posix()}
        for key in ("chamfer_l1_mm", "hd95_mm", "fscore_1mm", "coverage_1mm", "normal_consistency"):
            if key in metrics:
                row[key + "_mean"] = metrics[key]["mean"]
                row[key + "_sd"] = metrics[key]["sd"]
        rows.append(row)
    return rows


def support_conditions() -> pd.DataFrame:
    rows = []
    for cohort in SPECIMENS:
        for folder in sorted((PAPER / cohort / "official").iterdir()):
            summary = folder / "summary.json"
            if not summary.exists():
                continue
            name = folder.name
            reconstructor = name.split("_")[0]
            fitting_input = name[len(reconstructor) + 1:]
            for row in gate_rows(summary, cohort, reconstructor, fitting_input):
                cases = folder / "cases.csv"
                row["n_cases"] = int((pd.read_csv(cases).method == row["output_condition"]).sum()) if cases.exists() else None
                rows.append(row)
    conditions = pd.DataFrame(rows)
    return conditions[conditions.fitting_input == "utility_spatial"].copy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = policies()
    table.to_csv(OUT / "policies.csv", index=False)
    print(table.groupby(["cohort", "model"])[["theta_threshold", "f_minimum_record_retention", "rho_mm", "lambda"]]
          .agg(lambda s: dict(collections.Counter(s.astype(str)))).to_string())
    gates = support_conditions()
    gates.to_csv(OUT / "implicit_support_conditions.csv", index=False)
    print(gates[["cohort", "reconstructor", "output_condition", "chamfer_l1_mm_mean", "hd95_mm_mean", "fscore_1mm_mean",
                 "coverage_1mm_mean", "n_cases"]].to_string())


if __name__ == "__main__":
    main()

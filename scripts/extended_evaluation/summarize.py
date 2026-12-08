"""Collect per-case evaluations of new methods, aggregate like the paper, and contrast with
the frozen final method (paired difference = control CD - frozen final CD; positive favours
the frozen method). Specimen-bootstrap 95% interval; exact two-sided sign-flip p for the
lower limb only (single comparisons, no Holm).

Reads the per-case evaluations of each study, or with --from-cases a packaged cases.csv, and
writes cases.csv, specimens.csv and summary.csv to --out."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as c

FROZEN = {"final": c.FINAL, "ranking": c.MAIN}


def collect(study: Path, methods: dict[str, str]) -> pd.DataFrame:
    rows = []
    for path in sorted((study / "evaluation").glob("specimen*.json")):
        result = c.read_json(path)
        for key, label in methods.items():
            if key not in result["metrics"]:
                continue
            metrics = result["metrics"][key]
            if metrics.get("surface") is None:
                rows.append({"specimen": result["specimen"], "anatomy": result["anatomy"], "method": label,
                             "geometry": "surface", "retained_fraction": metrics["retained_fraction"], "empty_surface": True})
                continue
            rows += c.metric_rows(result["specimen"], result["anatomy"], label, metrics)
    return pd.DataFrame(rows)


def frozen_rows(cohort: str) -> pd.DataFrame:
    paper = c.paper_cases(cohort)
    keep = paper[paper.method.isin([c.FINAL, c.MAIN])].copy()
    keep["method"] = keep.method.map({c.FINAL: "ours_frozen_final", c.MAIN: "ours_frozen_ranking"})
    return keep[[col for col in c.CASE_COLUMNS if col in keep.columns]]


def summarize(cohort: str, table: pd.DataFrame, ranking_labels: set[str]) -> tuple[pd.DataFrame, list[dict]]:
    frozen = frozen_rows(cohort)
    combined = pd.concat([table, frozen], ignore_index=True)
    surface = combined[combined.geometry == "surface"]
    complete = surface.groupby("method").specimen.count()
    specimens = surface.groupby(["specimen", "method"])[list(c.ENDPOINTS)].mean().reset_index()
    pivot = specimens.pivot(index="specimen", columns="method", values="chamfer_l1_mm")
    lines = []
    for method in list(dict.fromkeys(table.method)) + ["ours_frozen_ranking", "ours_frozen_final"]:
        data = specimens[specimens.method == method]
        row = {"cohort": cohort, "method": method, "n_cases": int(complete.get(method, 0)), "n_specimens": len(data)}
        for e in c.ENDPOINTS:
            row[e + "_mean"] = float(data[e].mean())
            row[e + "_sd"] = float(data[e].std(ddof=1))
        row["empty_surfaces"] = (int(table.loc[table.method == method, "empty_surface"].fillna(False).astype(bool).sum())
                                 if "empty_surface" in table else 0)
        if method.startswith("ours_frozen") or row["n_cases"] != 3 * len(pivot):
            lines.append(row)
            continue
        for tag, frozen_label in (("vs_final", "ours_frozen_final"), ("vs_ranking", "ours_frozen_ranking")):
            if tag == "vs_ranking" and method not in ranking_labels:
                continue
            effect = c.paired((pivot[method] - pivot[frozen_label]).to_numpy(), cohort)
            row[f"delta_{tag}_mm"] = effect["mean_chamfer_reduction_mm"]
            row[f"delta_{tag}_ci_low"], row[f"delta_{tag}_ci_high"] = effect["bootstrap_specimen_percentile_95_interval_mm"]
            row[f"{tag}_specimens_frozen_better"] = effect["specimens_improved"]
            if cohort == "lower_limb":
                row[f"{tag}_sign_flip_p"] = effect["exact_paired_sign_flip_two_sided_p"]
        lines.append(row)
    return specimens, lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="JSON file or string: {cohort: [[study_rel, method_key, label, is_ranking_only], ...]}")
    parser.add_argument("--from-cases", help="packaged cases.csv to summarize instead of the study evaluations")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8") if args.spec.endswith(".json") else args.spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases, specimens, summary = [], [], []
    packaged = pd.read_csv(args.from_cases) if args.from_cases else None
    for cohort, entries in spec.items():
        tables = []
        ranking = set()
        for study, key, label, is_ranking in entries:
            if packaged is None:
                tables.append(collect(c.ROOT / study, {key: label}))
            else:
                part = packaged[(packaged.cohort == cohort) & (packaged.method == label)].drop(columns=['cohort'])
                tables.append(part.dropna(axis=1, how='all'))
            if is_ranking:
                ranking.add(label)
        table = pd.concat(tables, ignore_index=True)
        table.insert(0, "cohort", cohort)
        spec_table, lines = summarize(cohort, table.drop(columns=["cohort"]), ranking)
        spec_table.insert(0, "cohort", cohort)
        cases.append(table)
        specimens.append(spec_table[~spec_table.method.str.startswith("ours_frozen")])
        summary += lines
    cases_table = pd.concat(cases, ignore_index=True)
    columns = ["cohort"] + [col for col in c.CASE_COLUMNS if col in cases_table.columns] + [col for col in cases_table.columns if col not in c.CASE_COLUMNS and col != "cohort"]
    cases_table[columns].to_csv(out / "cases.csv", index=False)
    pd.concat(specimens, ignore_index=True).to_csv(out / "specimens.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()

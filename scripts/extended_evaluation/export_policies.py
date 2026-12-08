"""Per-fold selected policies of a study next to the frozen main method (read-only on results/).

Geometric policy (threshold theta, minimum record retention f) from <study>/policies; spatial policy
(radius rho, confidence weight lambda; rho = 0 is identity) from <study>/spatial/policies.
Usage: python export_policies.py --cohort lower_limb --study results/extended_evaluation/no_position/lower_limb \
           --method risk_set_transformer_capped_8_nopos --out results/extended_evaluation/no_position/lower_limb_policies.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import common as c


def rows(cohort: str, geo_root: Path, sp_root: Path, method: str, label: str) -> list[dict]:
    out = []
    for path in sorted((geo_root / "policies").glob(f"*_{method}.json")):
        held_out = path.name[: -len(f"_{method}.json")]
        if not held_out.startswith("specimen") or "_" in held_out:
            continue
        geo = c.read_json(path)["selected"]
        sp = c.read_json(sp_root / "policies" / path.name)["selected"]
        out.append({"cohort": cohort, "method": label, "held_out": held_out,
                    "theta": geo["threshold"], "f": geo["minimum_record_retention"],
                    "inner_retained_fraction": geo["retained_fraction"], "inner_point_chamfer_rank_mm": geo["point_chamfer_mm"],
                    "rho_mm": sp["radius_mm"], "lambda": sp["confidence_weight"], "identity": sp["radius_mm"] == 0,
                    "inner_point_chamfer_spatial_mm": sp["point_chamfer_mm"]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=("lower_limb", "hip"))
    parser.add_argument("--study", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    study = c.ROOT / args.study
    names = c.COHORTS[args.cohort]
    table = pd.DataFrame(rows(args.cohort, study, study / "spatial", args.method, args.method)
                         + rows(args.cohort, c.ROOT / names["risk_root"], c.ROOT / names["spatial_root"], c.MAIN, c.MAIN + " (frozen)"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(table.groupby("method").agg(folds=("held_out", "size"), identity=("identity", "sum")).to_string())


if __name__ == "__main__":
    main()

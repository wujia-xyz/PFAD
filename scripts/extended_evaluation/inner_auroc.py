"""Inner-validation AUROC (convergence check of the learned classifiers; diagnostic only, never
used for selection).

Score: utility q = 1 - p of the inner model on its held-out training specimen. Label: near-surface
candidate (target_surface_distance_mm <= 2 mm, the hard tolerance of the teacher). AUROC per inner
validation case; reported as the mean over cases and over outer folds. The frozen main method's
inner predictions are scored the same way for reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import common as c


def scores(cohort: str, study: Path, method: str, label: str) -> pd.DataFrame:
    cfg = c.load_cfg(cohort)
    rows = []
    for folder in sorted((study / "inner_predictions").glob("*_val_*")):
        held_out, validation = folder.name.split("_val_")
        for path in sorted((folder / method).glob("*.npz")):
            feature = next(p for p in c.feature_paths(cfg, [validation]) if p.name == path.name)
            with np.load(path) as prediction, np.load(c.hip.teacher_path(cfg, feature)) as teacher:
                q = 1.0 - prediction["probability"][:, 0]
                near = teacher["target_surface_distance_mm"] <= 2.0
            auc = roc_auc_score(near, q) if 0 < near.sum() < len(near) else np.nan
            rows.append({"cohort": cohort, "method": label, "outer": held_out, "validation": validation,
                         "case": path.stem, "auroc_near_2mm": auc, "points": len(q)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=("lower_limb", "hip"))
    parser.add_argument("--study", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    new = scores(args.cohort, c.ROOT / args.study, args.method, args.method)
    reference = scores(args.cohort, c.ROOT / c.COHORTS[args.cohort]["risk_root"], c.MAIN, c.MAIN + " (frozen)")
    table = pd.concat([new, reference], ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    summary = table.groupby("method").agg(cases=("case", "size"), auroc_mean=("auroc_near_2mm", "mean"),
                                          auroc_min=("auroc_near_2mm", "min"), auroc_max=("auroc_near_2mm", "max"))
    folds = table.groupby(["method", "outer"]).auroc_near_2mm.mean().unstack(0)
    print(summary.to_string())
    print(folds.round(3).to_string())


if __name__ == "__main__":
    main()

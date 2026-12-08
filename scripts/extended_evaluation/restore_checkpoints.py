"""Copy the packaged baseline models and policies into the output layout of learned_scorers.py.

The packaged folders checkpoints/<cohort>_<model>/<specimen>/ hold the trained parameters of every
outer fold (model.pt) with its geometric and spatial policies. After restoring, learned_scorers.py
reuses them: the calibrate and train stages skip the inner and outer training, and the spatial stage
skips the policy search.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import common as c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="configs/pfad/extended/<model>_<cohort>.json")
    args = parser.parse_args()
    settings = c.read_json(Path(args.config))
    (method,) = settings["methods"]
    study = c.ROOT / settings["output_root"]
    packaged = c.ROOT / "checkpoints" / f"{settings['cohort']}_{study.parent.name}"
    specimens = c.load_cfg(settings["cohort"])["specimens"]
    for specimen in specimens:
        folder = packaged / specimen
        for source, destination in ((folder / "model.pt", study / "checkpoints" / specimen / f"{method}.pt"),
                                    (folder / "geometric_policy.json", study / "policies" / f"{specimen}_{method}.json"),
                                    (folder / "spatial_policy.json", study / "spatial" / "policies" / f"{specimen}_{method}.json")):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    print(f"Restored {len(specimens)} outer folds of {method} from {packaged.relative_to(c.ROOT).as_posix()} "
          f"to {study.relative_to(c.ROOT).as_posix()}")


if __name__ == "__main__":
    main()

"""Acquisition statistics from the raw tracking files (read only).

Per case: the sweeps (records) listed in the feature archive, frames, candidate points; per sweep
the duration from the first to the last frame timestamp (raw tracking.csv for the lower limb,
poses.csv for the hip). Timestamps are taken as milliseconds: consecutive frames differ by
33-51 ms (20-30 Hz). Gaps inside a sweep (interval between consecutive stored frames > 1 s) are listed so that
the first-to-last duration can be read against them; the files do not say why frames are missing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import common as c

GAP_S = 1.0


def tracking_file(cohort: str, cfg: dict, specimen: str, anatomy: str, record: str) -> Path:
    if cohort == "lower_limb":
        return c.ROOT / cfg["dataset_root"] / specimen / "ultrasound_records" / anatomy / record / "tracking.csv"
    return c.ROOT / cfg["dataset_root"] / specimen / "ultrasound_records" / record / "poses.csv"


def main() -> None:
    sweeps, cases = [], []
    for cohort in ("lower_limb", "hip"):
        cfg = c.load_cfg(cohort)
        for path in c.feature_paths(cfg, cfg["specimens"]):
            specimen, anatomy = path.stem.split("_", 1)
            with np.load(path) as feature:
                records = [str(r) for r in feature["records"]]
                frames = feature["record_frame_counts"].astype(int)
                counts = feature["counts"].astype(int)
            rows = []
            for record, frame_count, count in zip(records, frames, counts):
                table = pd.read_csv(tracking_file(cohort, cfg, specimen, anatomy, record), usecols=["timestamp"])
                t = np.sort(table.timestamp.to_numpy(dtype=np.float64)) / 1000.0
                dt = np.diff(t)
                gaps = dt[dt > GAP_S]
                if len(t) != frame_count:
                    raise ValueError(f"{path.stem}/{record}: raw {len(t)} frames vs archive {frame_count}")
                rows.append({"cohort": cohort, "specimen": specimen, "anatomy": anatomy, "record": record,
                             "frames": int(frame_count), "candidates": int(count),
                             "duration_s": float(t[-1] - t[0]),
                             "median_frame_interval_ms": float(np.median(dt) * 1000) if len(dt) else np.nan,
                             "gaps_over_1s": int(len(gaps)), "gap_total_s": float(gaps.sum()),
                             "duration_without_gaps_s": float(t[-1] - t[0] - gaps.sum())})
            sweeps += rows
            frame = pd.DataFrame(rows)
            cases.append({"cohort": cohort, "specimen": specimen, "anatomy": anatomy, "sweeps": len(rows),
                          "frames": int(frame.frames.sum()), "candidates": int(frame.candidates.sum()),
                          "total_duration_s": float(frame.duration_s.sum()),
                          "total_duration_without_gaps_s": float(frame.duration_without_gaps_s.sum())})
    out = c.OUT_ROOT / "runtime"
    out.mkdir(parents=True, exist_ok=True)
    sweeps_table, cases_table = pd.DataFrame(sweeps), pd.DataFrame(cases)
    sweeps_table.to_csv(out / "acquisition_sweeps.csv", index=False)
    cases_table.to_csv(out / "acquisition.csv", index=False)
    summary = []
    for cohort, group in cases_table.groupby("cohort", sort=False):
        for column in ("sweeps", "frames", "candidates", "total_duration_s", "total_duration_without_gaps_s"):
            summary.append({"cohort": cohort, "level": "case", "quantity": column, "median": group[column].median(),
                            "min": group[column].min(), "max": group[column].max(), "n": len(group)})
        sweep_group = sweeps_table[sweeps_table.cohort == cohort]
        for column in ("frames", "candidates", "duration_s", "duration_without_gaps_s", "median_frame_interval_ms", "gaps_over_1s"):
            summary.append({"cohort": cohort, "level": "sweep", "quantity": column, "median": sweep_group[column].median(),
                            "min": sweep_group[column].min(), "max": sweep_group[column].max(), "n": len(sweep_group)})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "acquisition_summary.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()

"""Failure-case material (reads frozen masks, surfaces and meshes; fits nothing).

Cases (fixed rule): lower-limb foot with the largest final-method surface CD and the foot case at
the median (14 cases: the lower middle, 7th of 14); hip pelvis with the largest CD and the median
(3rd of 5). Three transparent renders per view with the Fig. 8 colour scale (jet, 0-5 mm, bone
colour 0.90/0.89/0.86, 600,000 CT samples, seed 1): raw candidates over the CT bone, retained points
coloured by distance to the CT surface, reconstructed surface coloured by distance to the CT surface.
The pelvis is rendered as two views (left and right halves), as in Fig. 8.
Numbers per case: CD and its two terms, HD95, coverage, off-surface share of the retained set
(target_surface_distance_mm > 8 mm), near-surface retention (<= 2 mm), per-sweep retention, and a
breakdown of reference points more than 5 mm from the surface by whether any raw / retained
candidate lies within 2 mm.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as c
import failure_render as r

VMAX = 5.0
BONE = np.array([0.90, 0.89, 0.86])
WIDTH = 900
OUT = c.OUT_ROOT / "failure_cases"
SELECTION = {"lower_limb": "foot", "hip": "pelvis"}


def picks() -> list[tuple[str, str, pd.Series]]:
    out = []
    for cohort, anatomy in SELECTION.items():
        t = c.paper_cases(cohort)
        t = t[(t.method == c.FINAL) & (t.geometry == "surface") & (t.anatomy == anatomy)]
        t = t.sort_values("chamfer_l1_mm", kind="stable").reset_index(drop=True)
        out.append((cohort, "max", t.iloc[-1]))
        out.append((cohort, "median", t.iloc[(len(t) - 1) // 2]))
    return out


def case_data(cohort: str, case: str) -> dict:
    cfg = c.load_cfg(cohort)
    path = next(p for p in c.feature_paths(cfg, cfg["specimens"]) if p.stem == case)
    names = c.COHORTS[cohort]
    with np.load(path) as f:
        P = (f["ray_origins_mm"] + f["ray_depths_mm"][:, None] * f["ray_directions"]).astype(np.float64)
        dirs = f["ray_directions"].astype(np.float64)
        counts = f["counts"].astype(int)
        records = [str(x) for x in f["records"]]
    with np.load(c.ROOT / names["paper"] / "predictions" / path.name) as m:
        keep = m["selection_keep"].astype(bool)
    with np.load(c.hip.teacher_path(cfg, path)) as t:
        dist = t["target_surface_distance_mm"].astype(np.float64)
    inputs = c.case_inputs(cfg, path) if cohort == "lower_limb" else None
    if cohort == "lower_limb":
        reference = inputs["reference"]
        ct = inputs["mesh_path"]
    else:
        with np.load(path) as f, np.load(c.ROOT / cfg["output_root"] / "references" / path.name) as ref:
            vis = ref["visible"].astype(bool)
            reference = f["ray_origins_mm"][vis] + ref["target_depth_mm"][vis, None] * f["ray_directions"][vis]
        specimen, anatomy = case.split("_", 1)
        ct = c.ROOT / cfg["dataset_root"] / specimen / "CT_bone_segmentations" / (anatomy + ".stl")
    surface = c.ROOT / names["spatial_root"] / "surfaces" / case / (c.FINAL + ".ply")
    return {"P": P, "dirs": dirs, "counts": counts, "records": records, "keep": keep, "dist": dist,
            "reference": np.asarray(reference, dtype=np.float64), "ct": ct, "surface": surface}


def views(cohort: str, data: dict) -> list[tuple]:
    P, dirs = data["P"], data["dirs"]
    if cohort == "lower_limb":
        R, ctr = r.frame_from_rays(P, dirs)
        R = R @ r.rot_x(-22)
        return [("", R, ctr, r.limits(P, R, ctr, margin=0.04), None)]
    rec = np.repeat(np.arange(len(data["counts"])), data["counts"])
    left = np.isin(rec, [k for k, name in enumerate(data["records"]) if name.startswith("left")])
    xl, xr = P[left, 0].mean(), P[~left, 0].mean()
    mid = 0.5 * (xl + xr)
    out = []
    for side, m in (("left", left), ("right", ~left)):
        R, ctr = r.frame_from_rays(P[m], dirs[m])
        R = R @ r.rot_x(-15)
        lim = r.limits(P[m], R, ctr, margin=0.05)
        if side == "left":
            sel = lambda X, mid=mid, xl=xl: (X[:, 0] - mid) * np.sign(xl - mid) > 0
        else:
            sel = lambda X, mid=mid, xl=xl: (X[:, 0] - mid) * np.sign(xl - mid) <= 0
        out.append(("_" + side, R, ctr, lim, sel))
    return out


def render(cohort: str, case: str, tag: str, data: dict) -> list[Path]:
    import matplotlib.pyplot as plt
    jet = plt.get_cmap("jet")
    Vc, Fc = r.read_stl(data["ct"])
    S = r.sample_surface(Vc, Fc, 600000, seed=1)
    Vs, Fs = r.read_ply(data["surface"])
    P, keep = data["P"], data["keep"]
    point_error = r.nearest(P, S)
    files = []
    for side, R, ctr, lim, sel in views(cohort, data):
        v2 = r.project(Vc, R, ctr)
        cen = v2[Fc].mean(1)
        (x0, x1), (y0, y1) = lim
        mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
        inside = (cen[:, 0] > x0 - mx) & (cen[:, 0] < x1 + mx) & (cen[:, 1] > y0 - my) & (cen[:, 1] < y1 + my)
        if sel is not None:
            inside &= sel(Vc[Fc].mean(1))
        Fv = Fc[inside]
        mask = np.ones(len(P), dtype=bool) if sel is None else sel(P)
        rng = np.random.default_rng(0)
        allp = np.flatnonzero(mask)
        sub = rng.choice(allp, size=min(len(allp), 14000), replace=False)
        stem = f"{tag}_{case}{side}"
        fig, ax = r.canvas(lim, WIDTH)
        r.draw_mesh(ax, Vc, Fv, R, ctr, BONE, amb=0.55, z=0)
        r.draw_points(ax, P[sub], R, ctr, "#333333", s=0.35, z=2, alpha=0.8)
        files.append(r.save(fig, OUT / f"{stem}_1_input.png"))
        kept = np.flatnonzero(mask & keep)
        sub = np.random.default_rng(0).choice(kept, size=min(len(kept), 14000), replace=False)
        fig, ax = r.canvas(lim, WIDTH)
        r.draw_mesh(ax, Vc, Fv, R, ctr, BONE, amb=0.55, z=0)
        r.draw_points(ax, P[sub], R, ctr, np.minimum(point_error[sub], VMAX), s=0.6, z=2, cmap="jet", vmin=0, vmax=VMAX)
        files.append(r.save(fig, OUT / f"{stem}_2_retained_distance.png"))
        F = Fs if sel is None else Fs[sel(Vs[Fs].mean(1))]
        err = r.nearest(Vs, S)[F].mean(1)
        fig, ax = r.canvas(lim, WIDTH)
        r.draw_mesh(ax, Vc, Fv, R, ctr, BONE, amb=0.55, z=0)
        r.draw_mesh(ax, Vs, F, R, ctr, jet(np.clip(err / VMAX, 0, 1))[:, :3], amb=0.62, z=2)
        files.append(r.save(fig, OUT / f"{stem}_3_surface_distance.png"))
    return files


def numbers(cohort: str, case: str, row: pd.Series, data: dict) -> dict:
    paper = c.paper_cases(cohort)
    specimen, anatomy = case.split("_", 1)
    sel = paper[(paper.specimen == specimen) & (paper.anatomy == anatomy)]
    get = lambda method, geometry: sel[(sel.method == method) & (sel.geometry == geometry)].iloc[0]
    ours_s, ours_p, raw_s = get(c.FINAL, "surface"), get(c.FINAL, "pointset"), get("raw", "surface")
    keep, dist, counts = data["keep"], data["dist"], data["counts"]
    off, near = dist > 8, dist <= 2
    Vs, Fs = r.read_ply(data["surface"])
    T = Vs[Fs]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    Vc, Fc = r.read_stl(data["ct"])
    S = r.sample_surface(Vc, Fc, 600000, seed=1)
    face_err = r.nearest(Vs, S)[Fs].mean(1)
    ref = data["reference"]
    surface_pts = r.sample_surface(Vs, Fs, 200000, seed=2)
    d_ref_surface = r.nearest(ref, surface_pts)
    d_ref_raw = r.nearest(ref, data["P"])
    d_ref_kept = r.nearest(ref, data["P"][keep])
    far = d_ref_surface > 5
    split = np.r_[0, np.cumsum(counts)]
    sweeps = [{"record": name, "candidates": int(n), "retained": int(keep[a:b].sum()),
               "retained_fraction": float(keep[a:b].mean()), "off_surface_share_in_sweep": float(off[a:b].mean())}
              for name, n, a, b in zip(data["records"], counts, split[:-1], split[1:])]
    retained_ct_error = r.nearest(data["P"][keep], S)
    return {
        "cohort": cohort, "case": case, "rule": row["_rule"],
        "chamfer_l1_mm": float(ours_s.chamfer_l1_mm),
        "surface_to_ct_mm": float(ours_s.accuracy_mean_mm), "reference_to_surface_mm": float(ours_s.completeness_mean_mm),
        "hd95_mm": float(ours_s.hd95_mm), "coverage_1mm": float(ours_s.coverage_1mm),
        "retained_fraction": float(keep.mean()),
        "off_surface_share_retained": float((keep & off).sum() / keep.sum()),
        "near_surface_retention": float((keep & near).sum() / near.sum()),
        "off_surface_share_raw": float(off.mean()),
        "retained_points_over_5mm_from_ct": float((retained_ct_error > 5).mean()),
        "pointset_accuracy_mm": float(ours_p.accuracy_mean_mm),
        "raw_surface_chamfer_mm": float(raw_s.chamfer_l1_mm), "raw_surface_to_ct_mm": float(raw_s.accuracy_mean_mm),
        "raw_reference_to_surface_mm": float(raw_s.completeness_mean_mm),
        "surface_area_over_5mm_fraction": float(area[face_err > 5].sum() / area.sum()),
        "reference_points": int(len(ref)),
        "reference_over_5mm_from_surface_fraction": float(far.mean()),
        "of_those_no_raw_candidate_within_2mm": float((far & (d_ref_raw > 2)).sum() / max(far.sum(), 1)),
        "of_those_raw_within_2mm_but_no_retained": float((far & (d_ref_raw <= 2) & (d_ref_kept > 2)).sum() / max(far.sum(), 1)),
        "of_those_retained_within_2mm": float((far & (d_ref_kept <= 2)).sum() / max(far.sum(), 1)),
        "sweeps": sweeps,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results, files = [], []
    for cohort, rule, row in picks():
        case = f"{row.specimen}_{row.anatomy}"
        row = row.copy()
        row["_rule"] = rule
        data = case_data(cohort, case)
        tag = f"{'LL' if cohort == 'lower_limb' else 'HIP'}_{rule}"
        rendered = render(cohort, case, tag, data)
        files += [str(p) for p in rendered]
        results.append(numbers(cohort, case, row, data))
        print(json.dumps({k: v for k, v in results[-1].items() if k != "sweeps"}), flush=True)
    c.hip.write_json(OUT / "cases.json", results)
    flat = pd.DataFrame([{k: v for k, v in item.items() if k != "sweeps"} for item in results])
    flat.to_csv(OUT / "cases.csv", index=False)
    sweeps = pd.DataFrame([{"cohort": item["cohort"], "case": item["case"], **s} for item in results for s in item["sweeps"]])
    sweeps.to_csv(OUT / "sweeps.csv", index=False)
    print("\n".join(files))


if __name__ == "__main__":
    main()

"""Render stored Hip and lower-limb surfaces from fixed specimen examples.

This makes a common physical projection and reads already evaluated endpoints.
It performs no fitting, distance assessment or numerical mesh re-evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import matplotlib.colors as colors
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "results/pfad_hip"
METHOD = "risk_set_transformer_capped_8_posterior_coverage"


def render(matched_input: bool | None = None) -> None:
    if matched_input is None:
        matched_input = (HIP / "evaluation/sota_ultraboneudf_input_utility_spatial/summary.json").exists()
    protocol = "utility_spatial" if matched_input else "hip_loso_inner_policy_set_transformer"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    figure, axes = plt.subplots(3, 4, figsize=(7.16, 4.9), layout="constrained")
    official_title = "UDF, same input\n+ utility gate" if matched_input else "UDF, ST input\n+ utility gate"
    titles = ["SOR, same count", "Multihead ST\n+ spatial", official_title, "Continuous utility\n+ spatial"]
    for row, (anatomy, label) in enumerate((("left_femur", "Left femur"),
                                          ("right_femur", "Right femur"), ("pelvis", "Pelvis"))):
        case = "specimen00_" + anatomy
        with np.load(HIP / "features" / (case + ".npz")) as feature, np.load(HIP / "references" / (case + ".npz")) as reference:
            visible = reference["visible"]
            cortex = feature["ray_origins_mm"][visible] + reference["target_depth_mm"][visible, None] * feature["ray_directions"][visible]
        current = json.loads((HIP / "capped_posterior_coverage/evaluation" / (case + ".json")).read_text(encoding="utf-8"))
        prior = json.loads((HIP / "posterior_coverage/evaluation" / (case + ".json")).read_text(encoding="utf-8"))
        official = json.loads((HIP / ("evaluation/sota_ultraboneudf_input_" + protocol) / (case + ".json")).read_text(encoding="utf-8"))
        paths = [HIP / "capped_posterior_coverage/surfaces" / case / (METHOD + "_sor_count_matched.ply"),
                 HIP / "posterior_coverage/surfaces" / case / "set_transformer_geometric_policy_posterior_coverage.ply",
                 HIP / ("sota/ultraboneudf_input_" + protocol + "/surfaces") / case / "udf_utility_gate.ply",
                 HIP / "capped_posterior_coverage/surfaces" / case / (METHOD + ".ply")]
        metrics = [current["metrics"][METHOD + "_sor_count_matched"]["surface"],
                   prior["metrics"]["set_transformer_geometric_policy_posterior_coverage"]["surface"],
                   official["metrics"]["udf_utility_gate"], current["metrics"][METHOD]["surface"]]
        meshes = [o3d.io.read_triangle_mesh(str(path)) for path in paths]
        if any(not mesh.has_triangles() for mesh in meshes):
            raise IOError(f"Stored surface missing for {case}")
        centre = cortex.mean(axis=0)
        _, basis = np.linalg.eigh(np.cov((cortex - centre).T))
        view = basis[:, [2, 1, 0]]
        projected = [(np.asarray(mesh.vertices) - centre) @ view for mesh in meshes]
        reference = (cortex - centre) @ view
        bounds = np.concatenate([reference[:, :2]] + [points[:, :2] for points in projected])
        low, high = bounds.min(axis=0), bounds.max(axis=0)
        padding = 0.045 * np.maximum(high - low, 1)
        indices = np.linspace(0, len(reference) - 1, min(2200, len(reference)), dtype=int)
        for column, (axis, mesh, points, measured) in enumerate(zip(axes[row], meshes, projected, metrics)):
            triangles = np.asarray(mesh.triangles)
            vertices = points[triangles]
            normal = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
            light = np.asarray([0.25, 0.35, 1.0]); light /= np.linalg.norm(light)
            intensity = 0.42 + 0.58 * np.abs(normal @ light)
            colour = colors.to_rgb("#2489ae")
            facecolour = np.clip(intensity[:, None] * colour, 0, 1)
            order = np.argsort(vertices[:, :, 2].mean(axis=1))
            axis.scatter(reference[indices, 0], reference[indices, 1], s=0.45, color="#c4c4c4", rasterized=True)
            axis.add_collection(PolyCollection(vertices[order, :, :2], facecolors=facecolour[order],
                                               edgecolors="none", rasterized=True))
            axis.set(xlim=(low[0] - padding[0], high[0] + padding[0]),
                     ylim=(low[1] - padding[1], high[1] + padding[1]), aspect="equal")
            axis.set_xticks([]); axis.set_yticks([])
            for spine in axis.spines.values(): spine.set_visible(False)
            if row == 0: axis.set_title(titles[column], fontsize=8)
            if column == 0: axis.set_ylabel(label)
            axis.text(0.98, 0.01, f"CD {measured['chamfer_l1_mm']:.2f} mm\nCoverage {100*measured['coverage_1mm']:.1f}%",
                      transform=axis.transAxes, ha="right", va="bottom", fontsize=7,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1})
    figure.supxlabel("Specimen 00. Common view and bounds per row; grey: reference points, blue: reconstructed surface.", fontsize=7)
    output = HIP / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "utility_surfaces.pdf", dpi=220, bbox_inches="tight")
    figure.savefig(output / "utility_surfaces.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def render_source() -> None:
    """Draw specimen01 tibia and foot using saved clean and same-input results."""
    source = ROOT / "results/pfad_lower_limb_posterior_coverage"
    official_root = ROOT / "results/pfad_lower_limb_sota"
    tracking = ROOT / "results/pfad_utility_tracking_sensitivity/lower_limb"
    cfg = json.loads((ROOT / "configs/pfad/lower_limb_utility_base.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    figure, axes = plt.subplots(2, 5, figsize=(8.2, 6.3), layout="constrained")
    titles = ["SOR\nsame count", "Hard target\nmatched allocation",
              "UltraBoneUDF\nsame input", "FUNSR\nsame input", "Continuous utility\n+ spatial"]
    for row, (anatomy, label) in enumerate((("tibia", "Tibia"), ("foot", "Foot"))):
        case = "specimen01_" + anatomy
        current = json.loads((source / "evaluation" / (case + ".json")).read_text(encoding="utf-8"))
        clean = json.loads((tracking / "evaluation" / case / "clean.json").read_text(encoding="utf-8"))
        official = {name: json.loads((official_root / "evaluation" / (name + "_utility_spatial") /
                                     (case + ".json")).read_text(encoding="utf-8"))
                    for name in ("ultraboneudf", "funsr")}
        with np.load(ROOT / cfg["reference_archive_root"] / (case + "_reference.npz")) as archive:
            cortex = archive["points_mm"]
        sor = source / "surfaces" / case / (METHOD + "_sor_count_matched.ply")
        if not sor.exists():
            # Spatial selection preserves the geometric policy's sweep counts.
            sor = ROOT / "results/pfad_lower_limb_geometric_utility/surfaces" / case / (
                "risk_set_transformer_capped_8_sor_count_matched.ply")
        paths = [sor, tracking / "surfaces" / case / "clean/hard_matched.ply",
                 official_root / "ultraboneudf/utility_spatial/surfaces" / case / "utility_gate.ply",
                 official_root / "funsr/utility_spatial/surfaces" / case / "utility_gate.ply",
                 source / "surfaces" / case / (METHOD + ".ply")]
        measured = [current["metrics"][METHOD + "_sor_count_matched"]["surface"],
                    clean["metrics"]["hard_matched"]["surface"],
                    official["ultraboneudf"]["metrics"]["utility_gate"],
                    official["funsr"]["metrics"]["utility_gate"],
                    current["metrics"][METHOD]["surface"]]
        meshes = [o3d.io.read_triangle_mesh(str(path)) for path in paths]
        if any(not mesh.has_triangles() for mesh in meshes):
            raise IOError(f"Stored source surface missing for {case}")
        centre = cortex.mean(axis=0)
        _, basis = np.linalg.eigh(np.cov((cortex - centre).T))
        view = basis[:, [1, 2, 0]]
        projected = [(np.asarray(mesh.vertices) - centre) @ view for mesh in meshes]
        reference = (cortex - centre) @ view
        bounds = np.concatenate([reference[:, :2]] + [points[:, :2] for points in projected])
        low, high = bounds.min(axis=0), bounds.max(axis=0)
        padding = 0.045 * np.maximum(high - low, 1)
        indices = np.linspace(0, len(reference) - 1, min(2200, len(reference)), dtype=int)
        for column, (axis, mesh, points, metric) in enumerate(zip(axes[row], meshes, projected, measured)):
            vertices = points[np.asarray(mesh.triangles)]
            normal = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
            light = np.asarray([0.25, 0.35, 1.0]); light /= np.linalg.norm(light)
            intensity = 0.42 + 0.58 * np.abs(normal @ light)
            facecolour = np.clip(intensity[:, None] * colors.to_rgb("#2489ae"), 0, 1)
            order = np.argsort(vertices[:, :, 2].mean(axis=1))
            axis.scatter(reference[indices, 0], reference[indices, 1], s=0.45,
                         color="#c4c4c4", rasterized=True)
            axis.add_collection(PolyCollection(vertices[order, :, :2], facecolors=facecolour[order],
                                               edgecolors="none", rasterized=True))
            axis.set(xlim=(low[0] - padding[0], high[0] + padding[0]),
                     ylim=(low[1] - padding[1], high[1] + padding[1]), aspect="equal")
            axis.set_xticks([]); axis.set_yticks([])
            for spine in axis.spines.values(): spine.set_visible(False)
            if row == 0: axis.set_title(titles[column], fontsize=8)
            if column == 0: axis.set_ylabel(label)
            axis.text(0.5, -0.025, f"CD {metric['chamfer_l1_mm']:.2f} mm\n"
                      f"Coverage {100*metric['coverage_1mm']:.1f}%",
                      transform=axis.transAxes, ha="center", va="top", fontsize=7)
    figure.supxlabel(
        "Supplementary Figure S1. Saved tibia and foot reconstructions of specimen01.\n"
        "SOR uses the same sweep counts; the hard target uses the continuous model's counts, radius and coefficient.\n"
        "UDF and FUNSR fit identical utility observations with the corresponding 2-mm support gate.\n"
        "Common view and bounds per row; gray: visible CT reference, blue: reconstructed surface.", fontsize=7)
    output = source / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "utility_surfaces_lower_limb.pdf", dpi=220, bbox_inches="tight")
    figure.savefig(output / "utility_surfaces_lower_limb.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def render_rocosdf_fields() -> None:
    """Draw the fixed first-case component experiment from its stored surfaces."""
    settings=json.loads((ROOT/"configs/pfad/hip_rocosdf.json").read_text(encoding="utf-8"))
    case=settings["first_case"]
    study=HIP/("sota/rocosdf_input_"+settings["utility_input_protocol"])
    current=json.loads((HIP/"capped_posterior_coverage/evaluation"/(case+".json")).read_text(encoding="utf-8"))
    fields=json.loads((HIP/"evaluation/sota_rocosdf_field_diagnostic"/(case+".json")).read_text(encoding="utf-8"))
    with np.load(HIP/"features"/(case+".npz")) as feature, np.load(HIP/"references"/(case+".npz")) as archive:
        visible=archive["visible"]
        cortex=feature["ray_origins_mm"][visible]+archive["target_depth_mm"][visible,None]*feature["ray_directions"][visible]
    paths=[study/"surfaces"/case/("field_"+name+"_utility_gate.ply") for name in ("axial","coronal","csg_max")]
    paths.extend([study/"surfaces"/case/"rocosdf_utility_gate.ply",
        HIP/"capped_posterior_coverage/surfaces"/case/(METHOD+".ply")])
    metrics=[fields["metrics"][name+"_utility_gate"] for name in ("axial","coronal","csg_max")]
    metrics.extend([fields["existing_refined_metrics"]["rocosdf_utility_gate"],current["metrics"][METHOD]["surface"]])
    titles=["RoCoSDF\naxial field","RoCoSDF\ncoronal field","RoCoSDF\nmaximum fusion",
        "RoCoSDF\nrefined field","Continuous utility\n+ spatial"]
    meshes=[o3d.io.read_triangle_mesh(str(path)) for path in paths]
    if any(not mesh.has_triangles() for mesh in meshes):
        raise IOError(f"Stored field-control surface missing for {case}")
    centre=cortex.mean(axis=0)
    _,basis=np.linalg.eigh(np.cov((cortex-centre).T))
    view=basis[:,[1,2,0]]
    projected=[(np.asarray(mesh.vertices)-centre)@view for mesh in meshes]
    reference=(cortex-centre)@view
    bounds=np.concatenate([reference[:,:2]]+[points[:,:2] for points in projected])
    low,high=bounds.min(axis=0),bounds.max(axis=0)
    padding=.045*np.maximum(high-low,1)
    indices=np.linspace(0,len(reference)-1,min(2200,len(reference)),dtype=int)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
    figure,axes=plt.subplots(1,5,figsize=(8.2,4.9),layout="constrained")
    for axis,mesh,points,metric,title in zip(axes,meshes,projected,metrics,titles):
        vertices=points[np.asarray(mesh.triangles)]
        normal=np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0])
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-15)
        light=np.asarray([.25,.35,1.]); light/=np.linalg.norm(light)
        intensity=.42+.58*np.abs(normal@light)
        facecolour=np.clip(intensity[:,None]*colors.to_rgb("#2489ae"),0,1)
        order=np.argsort(vertices[:,:,2].mean(axis=1))
        axis.scatter(reference[indices,0],reference[indices,1],s=.45,color="#c4c4c4",rasterized=True)
        axis.add_collection(PolyCollection(vertices[order,:,:2],facecolors=facecolour[order],
            edgecolors="none",rasterized=True))
        axis.set(xlim=(low[0]-padding[0],high[0]+padding[0]),ylim=(low[1]-padding[1],high[1]+padding[1]),aspect="equal")
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values(): spine.set_visible(False)
        axis.set_title(title,fontsize=8)
        axis.text(.5,-.025,f"CD {metric['chamfer_l1_mm']:.2f} mm\nCoverage {100*metric['coverage_1mm']:.1f}%",
            transform=axis.transAxes,ha="center",va="top",fontsize=7)
    figure.supxlabel(
        "Supplementary Figure S2. Fixed specimen00 left femur; frozen fields from one completed RoCoSDF fit.\n"
        "Every implicit field uses the same 2-mm utility support gate. Common view and bounds across methods.\n"
        "Gray: visible CT reference; blue: reconstructed surface. Endpoints are the stored case measurements.",fontsize=7)
    output=HIP/"figures"
    output.mkdir(parents=True,exist_ok=True)
    figure.savefig(output/"rocosdf_field_controls.pdf",dpi=220,bbox_inches="tight")
    figure.savefig(output/"rocosdf_field_controls.png",dpi=220,bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("hip", "lower_limb", "both"), default="hip")
    parser.add_argument("--rocosdf-fields",action="store_true",help="draw the fixed first Hip case from saved frozen RoCoSDF fields")
    args = parser.parse_args()
    if args.rocosdf_fields:
        render_rocosdf_fields()
    else:
        if args.cohort in ("hip", "both"):
            render()
        if args.cohort in ("lower_limb", "both"):
            render_source()

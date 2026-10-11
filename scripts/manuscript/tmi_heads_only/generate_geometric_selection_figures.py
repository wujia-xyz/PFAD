"""Publication figures and paired effects from completed scientific outputs.

Read saved evaluations; never train, reconstruct or evaluate a mesh here.
Incomplete official cohorts are omitted until their summary exists.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import run_pfad_support_consensus as geometry
import run_pfad_hip as hip

HIP=ROOT/"results/pfad_hip"
MODEL="risk_set_transformer_capped_8"
METHOD=MODEL+"_posterior_coverage"
CURRENT="capped_posterior_coverage"
SAVED_STUDIES={
    ("hip",CURRENT):"geometric_utility",
    ("hip","geometric_policy"):"geometric_policy",
    ("hip","posterior_coverage"):"posterior_coverage",
    ("hip","capped_geometric_risk"):"capped_geometric_risk",
    ("lower_limb","pfad_lower_limb_posterior_coverage"):"geometric_utility",
    ("lower_limb","pfad_lower_limb_geometric_utility"):"geometric_stage",
}


def read_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def saved_results_root() -> Path:
    direct=ROOT/"paper_results"
    return direct if direct.exists() else ROOT/"deliverables/PFAD/paper_results"


def evaluation_root(cohort: str, study: str, saved: bool = False) -> Path:
    if saved:return saved_results_root()/cohort/SAVED_STUDIES[(cohort,study)]
    return (HIP/study if cohort=="hip" else ROOT/"results"/study)/"evaluation"


def official_root(algorithm: str, condition: str, saved: bool = False) -> Path:
    if saved:return saved_results_root()/"hip/official"/(algorithm+"_"+condition)
    directory=("sota" if algorithm=="ultraboneudf" else "sota_"+algorithm) if condition=="raw" else (
        f"sota_{algorithm}_input_hip_loso_inner_policy_set_transformer" if condition=="set_transformer_selected"
        else f"sota_{algorithm}_input_{condition}")
    return HIP/"evaluation"/directory


def export_completed_measurements() -> None:
    """Place full saved cohorts in the existing local code bundle."""
    destination=saved_results_root()
    if not destination.exists():return
    studies=[(evaluation_root(cohort,study),destination/cohort/name)
             for (cohort,study),name in SAVED_STUDIES.items()]
    for algorithm in ("ultraboneudf","funsr","rocosdf"):
        inputs=[("raw","sota" if algorithm=="ultraboneudf" else "sota_"+algorithm),
                ("set_transformer_selected",f"sota_{algorithm}_input_hip_loso_inner_policy_set_transformer"),
                ("utility_spatial",f"sota_{algorithm}_input_utility_spatial")]
        studies.extend((HIP/"evaluation"/name,destination/"hip/official"/(algorithm+"_"+condition))
                       for condition,name in inputs)
        if algorithm!="rocosdf":
            studies.extend((ROOT/"results/pfad_lower_limb_sota/evaluation"/(algorithm+"_"+condition),
                            destination/"lower_limb/official"/(algorithm+"_"+condition))
                           for condition in ("raw","set_transformer_selected","utility_spatial"))
    studies.append((HIP/"evaluation/sota_rocosdf_field_diagnostic",destination/"hip/official/rocosdf_fields_utility_spatial"))
    copied=0
    for source,target in studies:
        if not (source/"summary.json").exists():continue
        for name in ("summary.json","cases.csv","specimens.csv"):
            saved=source/name
            output=target/name
            if saved.exists() and (not output.exists() or saved.stat().st_mtime>output.stat().st_mtime):
                target.mkdir(parents=True,exist_ok=True)
                shutil.copy2(saved,output)
                copied+=1
    if copied:print(f"Copied {copied} completed measurement files into the local code bundle",flush=True)


def coverage_effect(gain: np.ndarray) -> dict:
    rename={"mean_chamfer_reduction_mm":"mean_coverage_gain",
            "sd_paired_reduction_mm":"sd_paired_coverage_gain",
            "bootstrap_specimen_percentile_95_interval_mm":"bootstrap_specimen_percentile_95_interval"}
    return {rename.get(name,name):value for name,value in geometry.paired_effect(gain).items()}


def adjust_holm_family(effects: dict) -> bool:
    """Adjust stored exact p values once per complete comparison family."""
    if not effects or all(effect.get("holm_family_size")==len(effects) for effect in effects.values()):
        return False
    ordered=sorted(effects,key=lambda key:effects[key]["exact_paired_sign_flip_two_sided_p"])
    previous=0.0
    for index,key in enumerate(ordered):
        previous=max(previous,min(1.0,(len(effects)-index)*effects[key]["exact_paired_sign_flip_two_sided_p"]))
        effects[key]["holm_adjusted_p"]=previous
        effects[key]["holm_family_size"]=len(effects)
    return True


def add_hip_selector_effects() -> None:
    """Add missing first coverage effects; retain all saved distance effects."""
    root=HIP/CURRENT/"evaluation"
    path=root/"summary.json"
    summary=read_summary(path)
    table=pd.read_csv(root/"specimens.csv")
    candidate=table[(table.geometry=="surface")&(table.method==METHOD)].set_index("specimen")
    prefix=METHOD+"_vs_"
    distance={key:effect for key,effect in summary["paired_surface_effects"].items() if key.startswith(prefix)}
    coverage=summary.setdefault("paired_coverage_effects",{})
    changed=False
    for key in distance:
        if key in coverage:continue
        control=key[len(prefix):]
        baseline=table[(table.geometry=="surface")&(table.method==control)].set_index("specimen").loc[candidate.index]
        coverage[key]=coverage_effect((candidate.coverage_1mm-baseline.coverage_1mm).to_numpy())
        changed=True
    changed=adjust_holm_family(distance) or changed
    changed=adjust_holm_family({key:coverage[key] for key in distance}) or changed
    if changed:hip.write_json(path,summary)


def add_official_effects() -> None:
    root=HIP/CURRENT/"evaluation"
    path=root/"summary.json"
    if not path.exists():
        export_completed_measurements()
        return
    summary=read_summary(path)
    table=pd.read_csv(root/"specimens.csv")
    candidate=table[(table.geometry=="surface")&(table.method==METHOD)].set_index("specimen")
    comparisons=summary.setdefault("official_pipeline_comparisons",{})
    mechanism=summary.setdefault("official_support_mechanism_comparisons",{})
    for algorithm,prefix in (("ultraboneudf","udf"),("funsr","funsr"),("rocosdf","rocosdf")):
        studies=[("raw_input", "sota" if algorithm=="ultraboneudf" else "sota_"+algorithm, "all ultrasound candidates"),
                 ("selected_input", f"sota_{algorithm}_input_hip_loso_inner_policy_set_transformer", "frozen CT-free nested Set Transformer observations"),
                 ("utility_input", f"sota_{algorithm}_input_utility_spatial", "the same frozen continuous-utility spatial observations as the candidate")]
        for condition,directory,description in studies:
            study=HIP/"evaluation"/directory
            if not (study/"summary.json").exists():continue
            baseline=pd.read_csv(study/"specimens.csv")
            controls=([prefix+"_utility_gate"] if condition=="raw_input" else sorted(baseline.method.unique()))
            for control in controls:
                if control not in set(baseline.method):continue
                key=algorithm+"_"+condition+"/"+control
                if key in comparisons:continue
                b=baseline[baseline.method==control].set_index("specimen").loc[candidate.index]
                reduction=(b.chamfer_l1_mm-candidate.chamfer_l1_mm).to_numpy()
                comparisons[key]={"candidate":METHOD,"control":control,"fitting_input":description,
                    "independent_unit":"specimen","n_specimens":len(candidate),"paired_chamfer":geometry.paired_effect(reduction),
                    "mean_coverage_change":float((candidate.coverage_1mm-b.coverage_1mm).mean()),
                    "specimens_with_higher_coverage":int((candidate.coverage_1mm>b.coverage_1mm).sum()),
                    "relative_mean_chamfer_reduction":float(reduction.mean()/b.chamfer_l1_mm.mean())}
            key=algorithm+"_"+condition
            old,new=prefix+"_set_transformer_inner_gate",prefix+"_utility_gate"
            if key not in mechanism and {old,new}.issubset(set(baseline.method)):
                a=baseline[baseline.method==new].set_index("specimen").loc[candidate.index]
                b=baseline[baseline.method==old].set_index("specimen").loc[candidate.index]
                mechanism[key]={"same_completed_implicit_fit":True,"candidate_gate":new,"control_gate":old,
                    "independent_unit":"specimen","n_specimens":len(candidate),
                    "paired_chamfer":geometry.paired_effect((b.chamfer_l1_mm-a.chamfer_l1_mm).to_numpy()),
                    "mean_coverage_change":float((a.coverage_1mm-b.coverage_1mm).mean()),
                    "specimens_with_higher_coverage":int((a.coverage_1mm>b.coverage_1mm).sum())}
    field_root=HIP/"evaluation/sota_rocosdf_field_diagnostic"
    if (field_root/"summary.json").exists():
        field_summary=read_summary(field_root/"summary.json")
        fields=pd.read_csv(field_root/"specimens.csv")
        for control in sorted(field_summary["methods"]):
            key="rocosdf_fields_utility_input/"+control
            if key in comparisons:continue
            baseline=fields[fields.method==control].set_index("specimen").loc[candidate.index]
            reduction=(baseline.chamfer_l1_mm-candidate.chamfer_l1_mm).to_numpy()
            coverage=(candidate.coverage_1mm-baseline.coverage_1mm).to_numpy()
            comparisons[key]={"candidate":METHOD,"control":control,
                "fitting_input":"frozen fields from the official final-utility fit; directional fields use their released acquisition group",
                "independent_unit":"specimen","n_specimens":len(candidate),
                "paired_chamfer":geometry.paired_effect(reduction),"paired_coverage":coverage_effect(coverage),
                "mean_coverage_change":float(coverage.mean()),
                "specimens_with_higher_coverage":int((coverage>0).sum()),
                "relative_mean_chamfer_reduction":float(reduction.mean()/baseline.chamfer_l1_mm.mean())}
    # First coverage intervals and multiplicity adjustment use saved specimen
    # measurements. Existing distance/coverage resamples are never repeated.
    for family in (comparisons,mechanism):
        for key,comparison in family.items():
            if "paired_coverage" in comparison:continue
            for name,prefix in (("ultraboneudf","udf"),("funsr","funsr"),("rocosdf","rocosdf")):
                if not key.startswith(name+"_"):continue
                condition=key[len(name)+1:].split("/",1)[0]
                directory={"raw_input":"sota" if name=="ultraboneudf" else "sota_"+name,
                           "selected_input":f"sota_{name}_input_hip_loso_inner_policy_set_transformer",
                           "utility_input":f"sota_{name}_input_utility_spatial",
                           "fields_utility_input":"sota_rocosdf_field_diagnostic"}[condition]
                baseline=pd.read_csv(HIP/"evaluation"/directory/"specimens.csv")
                if family is comparisons:
                    a=candidate
                    b=baseline[baseline.method==comparison["control"]].set_index("specimen").loc[a.index]
                else:
                    a=baseline[baseline.method==comparison["candidate_gate"]].set_index("specimen").loc[candidate.index]
                    b=baseline[baseline.method==comparison["control_gate"]].set_index("specimen").loc[a.index]
                comparison["paired_coverage"]=coverage_effect((a.coverage_1mm-b.coverage_1mm).to_numpy())
                break
        for endpoint in ("paired_chamfer","paired_coverage"):
            adjust_holm_family({key:comparison[endpoint] for key,comparison in family.items() if endpoint in comparison})
    hip.write_json(path,summary)
    export_completed_measurements()


def result_table() -> None:
    rows=[]
    for experiment in ("geometric_risk_nested_policy","geometric_policy","posterior_coverage","capped_geometric_risk","capped_posterior_coverage"):
        path=HIP/experiment/"evaluation/summary.json"
        if not path.exists():continue
        summary=read_summary(path)
        include={
            "geometric_risk_nested_policy":["risk_binary","risk_binary_balanced","risk_set_transformer_binary","pfad_selection","set_transformer"],
            "geometric_policy":["pfad_geometric_policy","set_transformer_geometric_policy","risk_binary_geometric_policy","risk_binary_balanced_geometric_policy","risk_set_transformer_geometric_policy"],
            "posterior_coverage":[m for m in summary["methods"]["surface"] if m.endswith("_coverage")],
            "capped_geometric_risk":["risk_capped_2","risk_capped_8","risk_capped_8_mse","risk_set_transformer_capped_8"],
            "capped_posterior_coverage":[m for m in summary["methods"]["surface"] if m.startswith("risk_capped_") or m.startswith("risk_set_transformer_capped_")],
        }[experiment]
        for method in include:
            endpoint=summary["methods"]["surface"][method]
            row={"experiment":experiment,"method":method,"n_independent_specimens":5,"geometry":"surface"}
            for metric,value in endpoint.items():
                row[metric+"_mean"]=value["mean"];row[metric+"_sd"]=value["sd"]
            rows.append(row)
    for algorithm,prefix in (("ultraboneudf","udf"),("funsr","funsr"),("rocosdf","rocosdf")):
        studies=[("raw_input", "sota" if algorithm=="ultraboneudf" else "sota_"+algorithm),
                 ("strong_selected_input", f"sota_{algorithm}_input_hip_loso_inner_policy_set_transformer"),
                 ("utility_input", f"sota_{algorithm}_input_utility_spatial")]
        for condition,directory in studies:
            path=HIP/"evaluation"/directory/"summary.json"
            if not path.exists():continue
            summary=read_summary(path)
            for method in sorted(summary["methods"]):
                row={"experiment":algorithm+"_"+condition,"method":method,"n_independent_specimens":5,"geometry":"surface"}
                for metric,value in summary["methods"][method].items():
                    row[metric+"_mean"]=value["mean"];row[metric+"_sd"]=value["sd"]
                rows.append(row)
    fields=HIP/"evaluation/sota_rocosdf_field_diagnostic/summary.json"
    if fields.exists():
        summary=read_summary(fields)
        for method,metrics in sorted(summary["methods"].items()):
            row={"experiment":"rocosdf_fields_utility_input","method":method,
                 "n_independent_specimens":5,"geometry":"surface"}
            for metric,value in metrics.items():
                row[metric+"_mean"]=value["mean"];row[metric+"_sd"]=value["sd"]
            rows.append(row)
    pd.DataFrame(rows).to_csv(HIP/"posterior_coverage/evaluation/paper_methods.csv",index=False)


def add_source_effects() -> None:
    root=ROOT/"results/pfad_lower_limb_posterior_coverage/evaluation"
    path=root/"summary.json"
    if not path.exists():return
    summary=read_summary(path)
    table=pd.read_csv(root/"specimens.csv")
    candidate=table[(table.geometry=="surface")&(table.method==METHOD)].set_index("specimen")
    comparisons=summary.setdefault("official_pipeline_comparisons",{})
    mechanism=summary.setdefault("official_support_mechanism_comparisons",{})
    changed=False
    cd_effects=summary["paired_surface_effects"]
    coverage_effects=summary.setdefault("paired_coverage_effects",{})
    controls=["raw","pfad_selection","set_transformer",MODEL,MODEL+"_uniform_coverage",
              "risk_set_transformer_binary_posterior_coverage","risk_capped_8_posterior_coverage"]
    controls.extend(METHOD+"_"+name+"_count_matched" for name in ("sor","plane","random"))
    prefix=METHOD+"_vs_"
    controls=list(dict.fromkeys(controls+[name[len(prefix):] for name in cd_effects if name.startswith(prefix)]))
    for control in controls:
        key=METHOD+"_vs_"+control
        baseline=table[(table.geometry=="surface")&(table.method==control)].set_index("specimen").loc[candidate.index]
        if key not in cd_effects:
            cd_effects[key]=geometry.paired_effect((baseline.chamfer_l1_mm-candidate.chamfer_l1_mm).to_numpy())
            changed=True
        if key not in coverage_effects:
            effect=geometry.paired_effect((candidate.coverage_1mm-baseline.coverage_1mm).to_numpy())
            rename={"mean_chamfer_reduction_mm":"mean_coverage_gain",
                    "sd_paired_reduction_mm":"sd_paired_coverage_gain",
                    "bootstrap_specimen_percentile_95_interval_mm":"bootstrap_specimen_percentile_95_interval"}
            coverage_effects[key]={rename.get(name,name):value for name,value in effect.items()}
            changed=True
    for effects in (cd_effects,coverage_effects):
        family=[key for key in effects if key.startswith(prefix)]
        if all(effects[key].get("holm_family_size")==len(family) for key in family):
            continue
        ordered=sorted(family,key=lambda key:effects[key]["exact_paired_sign_flip_two_sided_p"])
        previous=0.0
        for index,key in enumerate(ordered):
            previous=max(previous,min(1.0,(len(family)-index)*effects[key]["exact_paired_sign_flip_two_sided_p"]))
            effects[key]["holm_adjusted_p"]=previous
            effects[key]["holm_family_size"]=len(family)
        changed=True
    for algorithm in ("ultraboneudf","funsr"):
        for condition in ("raw","set_transformer_selected","utility_spatial"):
            study=ROOT/"results/pfad_lower_limb_sota/evaluation"/(algorithm+"_"+condition)
            if not (study/"summary.json").exists():continue
            completed=read_summary(study/"summary.json")["methods"]
            if "utility_gate" not in completed:continue
            baseline=pd.read_csv(study/"specimens.csv")
            for control in completed:
                key=algorithm+"_"+condition+"/"+control
                if key not in comparisons:
                    b=baseline[baseline.method==control].set_index("specimen").loc[candidate.index]
                    reduction=(b.chamfer_l1_mm-candidate.chamfer_l1_mm).to_numpy()
                    comparisons[key]={"candidate":METHOD,"control":control,"fitting_input":condition,
                        "independent_unit":"specimen","n_specimens":len(candidate),"paired_chamfer":geometry.paired_effect(reduction),
                        "mean_coverage_change":float((candidate.coverage_1mm-b.coverage_1mm).mean()),
                        "specimens_with_higher_coverage":int((candidate.coverage_1mm>b.coverage_1mm).sum()),
                        "relative_mean_chamfer_reduction":float(reduction.mean()/b.chamfer_l1_mm.mean()),
                        "candidate_coordinates":"unchanged observations; legacy PFAD/ST gates retain their common bounded update"}
                    changed=True
                if "paired_coverage" not in comparisons[key]:
                    b=baseline[baseline.method==control].set_index("specimen").loc[candidate.index]
                    comparisons[key]["paired_coverage"]=coverage_effect((candidate.coverage_1mm-b.coverage_1mm).to_numpy())
                    changed=True
            if "set_transformer_gate" not in completed:
                continue
            key=algorithm+"_"+condition
            if key not in mechanism:
                a=baseline[baseline.method=="utility_gate"].set_index("specimen").loc[candidate.index]
                b=baseline[baseline.method=="set_transformer_gate"].set_index("specimen").loc[candidate.index]
                mechanism[key]={"same_completed_implicit_fit":True,"candidate_gate":"utility_gate","control_gate":"set_transformer_gate",
                    "independent_unit":"specimen","n_specimens":len(candidate),
                    "paired_chamfer":geometry.paired_effect((b.chamfer_l1_mm-a.chamfer_l1_mm).to_numpy()),
                    "mean_coverage_change":float((a.coverage_1mm-b.coverage_1mm).mean()),
                    "specimens_with_higher_coverage":int((a.coverage_1mm>b.coverage_1mm).sum())}
                changed=True
            if "paired_coverage" not in mechanism[key]:
                a=baseline[baseline.method=="utility_gate"].set_index("specimen").loc[candidate.index]
                b=baseline[baseline.method=="set_transformer_gate"].set_index("specimen").loc[candidate.index]
                mechanism[key]["paired_coverage"]=coverage_effect((a.coverage_1mm-b.coverage_1mm).to_numpy())
                changed=True
    for family in (comparisons,mechanism):
        for endpoint in ("paired_chamfer","paired_coverage"):
            changed=adjust_holm_family({key:comparison[endpoint] for key,comparison in family.items() if endpoint in comparison}) or changed
    if changed:hip.write_json(path,summary)
    export_completed_measurements()


def latex_tables() -> None:
    """Write manuscript tables directly from saved specimen-level summaries."""
    if not (ROOT/"manuscript/tmi_heads_only/main.tex").exists():
        print("Completed measurements retained; this code bundle has no manuscript source",flush=True)
        return
    out=ROOT/"manuscript/tmi_heads_only/tables"
    out.mkdir(parents=True,exist_ok=True)
    current=read_summary(HIP/CURRENT/"evaluation/summary.json")["methods"]["surface"]
    prior=read_summary(HIP/"posterior_coverage/evaluation/summary.json")["methods"]["surface"]
    continuous=read_summary(HIP/"capped_geometric_risk/evaluation/summary.json")["methods"]["surface"]
    def row(label,values):
        cd=values["chamfer_l1_mm"]
        return label+f" & ${cd['mean']:.3f}\\pm{cd['sd']:.3f}$ & "+" & ".join(
            f"{values[name]['mean']:.3f}" for name in ("hd95_mm","fscore_1mm","coverage_1mm","normal_consistency"))+r" \\"
    def write(name,caption,label,entries):
        lines=[r"\begin{table*}[!t]",r"\centering",r"\caption{"+caption+"}",r"\label{"+label+"}",
               r"\small",r"\setlength{\tabcolsep}{5pt}",r"\begin{tabular}{lrrrrr}",r"\toprule",
               r"Method & CD (mm) $\downarrow$ & HD95 (mm) $\downarrow$ & F1@1 mm $\uparrow$ & Coverage $\uparrow$ & NC $\uparrow$ \\",r"\midrule"]
        lines.extend(row(text,metric) for text,metric in entries)
        lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
        (out/name).write_text("\n".join(lines),encoding="utf-8")
    entries=[("Raw observations",current["raw"])]
    entries.extend((label,current[METHOD+"_"+control+"_count_matched"]) for control,label in
                   (("sor","SOR, same sweep counts"),("plane","Plane ranking, same sweep counts"),("random","Random, same sweep counts")))
    entries.extend([("Multihead ST + spatial selection",prior["set_transformer_geometric_policy_posterior_coverage"]),
                    ("Hard-target ST + spatial selection",prior["risk_set_transformer_geometric_policy_posterior_coverage"]),
                    (r"\textbf{Continuous utility + spatial selection}",current[METHOD])])
    write("hip_utility.tex","Surface reconstruction on all 15 UltraBonesHip cases. Three anatomy cases are averaged within each of five specimens; CD reports the specimen mean and standard deviation. Geometric controls retain the exact number of observations in each sweep selected by the continuous method. All methods retain acquired coordinates.","tab:hip_utility",entries)
    entries=[("Continuous ST, geometric policy",continuous["risk_set_transformer_capped_8"]),
             ("Continuous ST, uniform spatial demand",current["risk_set_transformer_capped_8_uniform_coverage"]),
             ("Continuous ST, learned spatial demand",current[METHOD]),
             ("Hard-target ST, learned spatial demand",prior["risk_set_transformer_geometric_policy_posterior_coverage"]),
             ("Compact, 8-mm target, soft BCE",current["risk_capped_8_posterior_coverage"]),
             ("Compact, 8-mm target, MSE",current["risk_capped_8_mse_posterior_coverage"]),
             ("Compact, 2-mm target, soft BCE",current["risk_capped_2_posterior_coverage"])]
    tracking=ROOT/"results/pfad_utility_tracking_sensitivity/hip/evaluation/summary.json"
    allocation_caption=""
    if tracking.exists():
        matched=read_summary(tracking)["methods"]["0.0"]["hard_matched"]
        entries.insert(4,("Hard-target ST, continuous allocation",matched))
        allocation_caption=" The continuous-allocation hard-target row also shares the continuous model's exact counts, radius and coefficient."
    write("hip_utility_ablation.tex","Target, loss and spatial ablations with compact-model comparisons on UltraBonesHip. Each method uses the same training-only geometric policy candidates. The three continuous-ST rows share exact sweep counts; the uniform-demand row also shares the radius and confidence weight selected for the learned-demand condition. Compact loss and cap comparisons share the compact encoder and training budget."+allocation_caption,"tab:hip_utility_ablation",entries)
    entries=[]
    for algorithm,prefix,title in (("ultraboneudf","udf","UltraBoneUDF"),("funsr","funsr","FUNSR"),("rocosdf","rocosdf","RoCoSDF")):
        studies=[("Raw input", "sota" if algorithm=="ultraboneudf" else "sota_"+algorithm, prefix+"_set_transformer_inner_gate"),
                 ("ST input", f"sota_{algorithm}_input_hip_loso_inner_policy_set_transformer", prefix+"_set_transformer_inner_gate"),
                 ("Utility input", f"sota_{algorithm}_input_utility_spatial",prefix+"_utility_gate")]
        for input_name,directory,native in studies:
            path=HIP/"evaluation"/directory/"summary.json"
            if not path.exists():continue
            methods=read_summary(path)["methods"]
            if prefix+"_utility_gate" not in methods:continue
            if native!=prefix+"_utility_gate":entries.append((title+", "+input_name+", ST support",methods[native]))
            entries.append((title+", "+input_name+", utility support",methods[prefix+"_utility_gate"]))
    entries.append(("Continuous utility, acquisition topology",current[METHOD]))
    write("hip_utility_implicit.tex","Official implicit reconstruction and support selection on all UltraBonesHip cases. A common 2-mm face-centroid gate is used for every support condition. Within each fitted surface, changing the support does not refit the network. Input conditions refer to the complete frozen candidate set supplied for fitting. All reconstructors use their fixed full iteration budgets; CT is used only for evaluation.","tab:hip_utility_implicit",entries)
    source=ROOT/"results/pfad_lower_limb_posterior_coverage/evaluation/summary.json"
    spatial_complete=source.exists()
    if not spatial_complete:
        source=ROOT/"results/pfad_lower_limb_geometric_utility/evaluation/summary.json"
    if source.exists():
        lower=read_summary(source)["methods"]["surface"]
        entries=[("Raw observations",lower["raw"]),
                 ("Legacy multihead PFAD + bounded update",lower["pfad_selection"]),
                 ("Legacy multihead ST + bounded update",lower["set_transformer"])]
        if spatial_complete:
            additions=((METHOD+"_sor_count_matched","SOR, same sweep counts"),
                       (METHOD+"_plane_count_matched","Plane ranking, same sweep counts"),
                       (METHOD+"_random_count_matched","Random, same sweep counts"),
                       ("risk_set_transformer_binary_posterior_coverage","Hard-target ST + spatial selection"),
                       ("risk_capped_8_posterior_coverage","Compact continuous utility + spatial selection"),
                       (MODEL+"_uniform_coverage","Continuous ST, uniform spatial demand"),
                       (MODEL,"Continuous ST, geometric policy"),
                       (METHOD,"Continuous ST + spatial selection"))
        else:
            additions=((MODEL+"_sor_count_matched","SOR, same sweep counts"),
                       (MODEL+"_plane_count_matched","Plane ranking, same sweep counts"),
                       (MODEL+"_random_count_matched","Random, same sweep counts"),
                       ("risk_set_transformer_binary","Hard-target ST, geometric policy"),
                       ("risk_capped_8","Compact continuous utility, geometric policy"),
                       (MODEL,"Continuous ST, geometric policy"))
        entries.extend((label,lower[name]) for name,label in additions)
        tracking=ROOT/"results/pfad_utility_tracking_sensitivity/lower_limb/evaluation/summary.json"
        if tracking.exists():
            entries.append(("Hard-target ST, continuous allocation",read_summary(tracking)["methods"]["0.0"]["hard_matched"]))
        write("lower_limb_utility.tex","Surface reconstruction on all 42 lower-limb cases, averaged first across three anatomies and then across 14 specimens. New geometric-utility and hard-target conditions retain observed coordinates. The legacy implementations retain their original common bounded geometric update.","tab:lower_limb_utility",entries)
        entries=[]
        for algorithm,title in (("ultraboneudf","UltraBoneUDF"),("funsr","FUNSR")):
            for condition,input_name in (("raw","Raw input"),("set_transformer_selected","Legacy ST input"),
                                         ("utility_spatial","Utility input")):
                path=ROOT/"results/pfad_lower_limb_sota/evaluation"/(algorithm+"_"+condition)/"summary.json"
                if not path.exists():continue
                methods=read_summary(path)["methods"]
                if "utility_gate" not in methods:continue
                if "set_transformer_gate" in methods:
                    entries.append((title+", "+input_name+", ST support",methods["set_transformer_gate"]))
                entries.append((title+", "+input_name+", utility support",methods["utility_gate"]))
        if entries and spatial_complete:
            entries.append(("Continuous utility, acquisition topology",lower[METHOD]))
            write("lower_limb_utility_implicit.tex","Official reconstruction on all 42 lower-limb cases with a common 2-mm support gate. Each fitted surface is evaluated once for each new support condition. Raw inputs and new utility supports preserve acquired positions; the legacy selected input and legacy ST support retain the original shared bounded geometric update. CD is averaged across 14 specimen means.","tab:lower_limb_utility_implicit",entries)


def paired_table() -> None:
    """Format stored paired distance effects for the main manuscript."""
    if not (ROOT/"manuscript/tmi_heads_only/main.tex").exists():return
    out=ROOT/"manuscript/tmi_heads_only/tables/paired_utility.tex"
    official_complete=matched_implicit_summaries() is not None
    studies=[
        ("Lower limb",ROOT/"results/pfad_lower_limb_posterior_coverage/evaluation/summary.json",
         [("Earlier multihead ST","set_transformer"),
          ("SOR, matched counts",METHOD+"_sor_count_matched"),
          ("Hard-target ST + spatial","risk_set_transformer_binary_posterior_coverage"),
          ("Continuous geometric policy",MODEL),
          ("Uniform spatial demand",MODEL+"_uniform_coverage")]),
        ("Hip",HIP/CURRENT/"evaluation/summary.json",
         [("SOR, matched counts",METHOD+"_sor_count_matched"),
          ("Multihead ST + spatial","set_transformer_geometric_policy_posterior_coverage"),
          ("Hard-target ST + spatial","risk_set_transformer_geometric_policy_posterior_coverage"),
          ("Continuous geometric policy",MODEL),
          ("Uniform spatial demand",MODEL+"_uniform_coverage")])]
    caption=(r"Paired surface CD reductions of continuous utility with spatial selection. Positive values favor the method. "
             r"Intervals are 95\% specimen-bootstrap intervals; cohorts and selector/official endpoints retain their separate Holm families.")
    if official_complete:
        caption+=(r" Official reconstruction rows fit the identical continuous-utility observations and use the corresponding 2-mm implicit support gate.")
    lines=[r"\begin{table*}[!t]",r"\centering",
           r"\caption{"+caption+"}",
           r"\label{tab:paired_utility}",r"\small",r"\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular}{llrrr}",r"\toprule",
           r"Cohort & Comparator & CD reduction [95\% interval] (mm) & Improved specimens & $p_{\mathrm{Holm}}$ \\",
           r"\midrule"]
    for cohort,path,controls in studies:
        if not path.exists():continue
        summary=read_summary(path)
        effects=summary["paired_surface_effects"]
        for label,control in controls:
            effect=effects[METHOD+"_vs_"+control]
            low,high=effect["bootstrap_specimen_percentile_95_interval_mm"]
            lines.append(f"{cohort} & {label} & {effect['mean_chamfer_reduction_mm']:.3f} [{low:.3f}, {high:.3f}] & "
                         f"{effect['specimens_improved']}/{effect['n_specimens']} & {effect['holm_adjusted_p']:.4f}"+r" \\")
        if official_complete:
            comparisons=summary["official_pipeline_comparisons"]
            for algorithm,prefix,title in (("ultraboneudf","udf","UltraBoneUDF"),
                                           ("funsr","funsr","FUNSR"),("rocosdf","rocosdf","RoCoSDF")):
                if cohort=="Lower limb" and algorithm=="rocosdf":continue
                key=(algorithm+"_utility_spatial/utility_gate" if cohort=="Lower limb" else
                     algorithm+"_utility_input/"+prefix+"_utility_gate")
                effect=comparisons[key]["paired_chamfer"]
                low,high=effect["bootstrap_specimen_percentile_95_interval_mm"]
                lines.append(f"{cohort} & {title}, identical input & {effect['mean_chamfer_reduction_mm']:.3f} [{low:.3f}, {high:.3f}] & "
                             f"{effect['specimens_improved']}/{effect['n_specimens']} & {effect['holm_adjusted_p']:.4f}"+r" \\")
            if cohort=="Hip":
                for control,title in (("axial_utility_gate","RoCoSDF axial field"),("coronal_utility_gate","RoCoSDF coronal field"),
                                      ("csg_max_utility_gate","RoCoSDF maximum field")):
                    key="rocosdf_fields_utility_input/"+control
                    if key not in comparisons:continue
                    effect=comparisons[key]["paired_chamfer"]
                    low,high=effect["bootstrap_specimen_percentile_95_interval_mm"]
                    lines.append(f"{cohort} & {title}, fixed fit & {effect['mean_chamfer_reduction_mm']:.3f} [{low:.3f}, {high:.3f}] & "
                                 f"{effect['specimens_improved']}/{effect['n_specimens']} & {effect['holm_adjusted_p']:.4f}"+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    out.write_text("\n".join(lines),encoding="utf-8")


def pending_official_comparisons() -> list[str]:
    """Identify unfinished cohorts from their existing complete summaries."""
    requirements=[]
    for algorithm,prefix in (("ultraboneudf","udf"),("funsr","funsr"),("rocosdf","rocosdf")):
        for condition,directory in (
            ("raw","sota" if algorithm=="ultraboneudf" else "sota_"+algorithm),
            ("set_transformer",f"sota_{algorithm}_input_hip_loso_inner_policy_set_transformer"),
            ("utility",f"sota_{algorithm}_input_utility_spatial"),
        ):
            requirements.append((f"Hip/{algorithm}/{condition}",HIP/"evaluation"/directory/"summary.json",
                                 {prefix,prefix+"_raw_gate",prefix+"_utility_gate"}))
    for algorithm in ("ultraboneudf","funsr"):
        for condition in ("raw","set_transformer_selected","utility_spatial"):
            required={"full","raw_gate","utility_gate"}
            if condition!="utility_spatial":required.update(("pfad_gate","set_transformer_gate"))
            requirements.append((f"Lower limb/{algorithm}/{condition}",
                                 ROOT/"results/pfad_lower_limb_sota/evaluation"/f"{algorithm}_{condition}/summary.json",required))
    pending=[]
    for name,path,required in requirements:
        try:
            if not required.issubset(read_summary(path)["methods"]):pending.append(name)
        except (FileNotFoundError,json.JSONDecodeError):
            pending.append(name)
    if not (HIP/"evaluation/sota_rocosdf_field_diagnostic/summary.json").exists():
        pending.append("Hip/RoCoSDF/frozen fields")
    return pending


def matched_implicit_summaries() -> dict | None:
    if pending_official_comparisons():return None
    studies={"hip":{},"lower_limb":{}}
    for algorithm,prefix in (("ultraboneudf","udf"),("funsr","funsr"),("rocosdf","rocosdf")):
        path=HIP/"evaluation"/f"sota_{algorithm}_input_utility_spatial/summary.json"
        if not path.exists():return None
        summary=read_summary(path)
        if prefix+"_utility_gate" not in summary["methods"]:return None
        studies["hip"][algorithm]=summary["methods"][prefix+"_utility_gate"]
    for algorithm in ("ultraboneudf","funsr"):
        path=ROOT/"results/pfad_lower_limb_sota/evaluation"/f"{algorithm}_utility_spatial/summary.json"
        if not path.exists():return None
        summary=read_summary(path)
        if "utility_gate" not in summary["methods"]:return None
        studies["lower_limb"][algorithm]=summary["methods"]["utility_gate"]
    path=HIP/"evaluation/sota_rocosdf_field_diagnostic/summary.json"
    if not path.exists():return None
    fields=read_summary(path)
    for direction in ("axial","coronal","csg_max"):
        key=direction+"_utility_gate"
        if key in fields["methods"]:
            studies["hip"]["rocosdf_"+direction]=fields["methods"][key]
    return studies


def integrate_matched_results() -> bool:
    """Write the paper after all official cohorts and frozen RoCoSDF controls finish."""
    studies=matched_implicit_summaries()
    if studies is None:return False
    paper=ROOT/"manuscript/tmi_heads_only"
    if not (paper/"sections/geometric_results.tex").exists():return False
    primary={
        "hip":read_summary(HIP/CURRENT/"evaluation/summary.json"),
        "lower_limb":read_summary(ROOT/"results/pfad_lower_limb_posterior_coverage/evaluation/summary.json"),
    }
    def row(name,metric):
        cd=metric["chamfer_l1_mm"]
        return name+f" & ${cd['mean']:.3f}\\pm{cd['sd']:.3f}$ & "+" & ".join(
            f"{metric[key]['mean']:.3f}" for key in ("hd95_mm","fscore_1mm","coverage_1mm","normal_consistency"))+r" \\"
    lines=[r"\begin{table*}[!t]",r"\centering",
        r"\caption{Official reconstruction from identical continuous-utility observations. Fitting inputs retain their acquired positions. Implicit surfaces use the same 2-mm support gate; topology reconstruction uses those same selected points. RoCoSDF directional fields use their corresponding scan group in the same completed fit. CD is the mean and standard deviation across specimens.}",
        r"\label{tab:matched_utility_implicit}",r"\small",r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrr}",r"\toprule",
        r"Method & CD (mm) $\downarrow$ & HD95 (mm) $\downarrow$ & F1@1 mm $\uparrow$ & Coverage $\uparrow$ & NC $\uparrow$ \\"]
    for cohort,label in (("lower_limb","Lower limb: 14 specimens, 42 cases"),("hip","Hip: five specimens, 15 cases")):
        lines.extend([r"\midrule",r"\multicolumn{6}{l}{\textit{"+label+r"}} \\"])
        for algorithm,title in (("ultraboneudf","UltraBoneUDF"),("funsr","FUNSR"),("rocosdf","RoCoSDF"),
                                ("rocosdf_axial","RoCoSDF axial field"),("rocosdf_coronal","RoCoSDF coronal field"),
                                ("rocosdf_csg_max","RoCoSDF maximum field")):
            if algorithm in studies[cohort]:lines.append(row(title,studies[cohort][algorithm]))
        lines.append(row(r"\textbf{Continuous utility + topology}",primary[cohort]["methods"]["surface"][METHOD]))
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    (paper/"tables/matched_utility_implicit.tex").write_text("\n".join(lines),encoding="utf-8")
    lower_udf=studies["lower_limb"]["ultraboneudf"]["chamfer_l1_mm"]["mean"]
    lower_funsr=studies["lower_limb"]["funsr"]["chamfer_l1_mm"]["mean"]
    hip_udf=studies["hip"]["ultraboneudf"]["chamfer_l1_mm"]["mean"]
    hip_funsr=studies["hip"]["funsr"]["chamfer_l1_mm"]["mean"]
    hip_roco=studies["hip"]["rocosdf"]["chamfer_l1_mm"]["mean"]
    lower_topology=primary["lower_limb"]["methods"]["surface"][METHOD]["chamfer_l1_mm"]["mean"]
    hip_topology=primary["hip"]["methods"]["surface"][METHOD]["chamfer_l1_mm"]["mean"]
    paragraph=(r"Table~\ref{tab:matched_utility_implicit} holds the selected observations fixed and uses a common 2-mm support gate for the implicit outputs. "
        r"Official UltraBoneUDF and FUNSR fit the same continuous-utility observations used by acquisition-topology reconstruction; "
        r"RoCoSDF additionally retains the released axial/coronal Hip grouping. All candidates keep their acquired positions and all implicit fits retain their full iteration budgets."
        "\n\n"
        f"On the lower-limb cohort, topology reconstruction gives CD {lower_topology:.3f}~mm, compared with {lower_udf:.3f}~mm for UltraBoneUDF and {lower_funsr:.3f}~mm for FUNSR. "
        f"On Hip, the corresponding values are {hip_topology:.3f}, {hip_udf:.3f}, {hip_funsr:.3f} and {hip_roco:.3f}~mm for topology, UltraBoneUDF, FUNSR and RoCoSDF. "
        r"Figure~\ref{fig:utility_mechanism}(c) shows the Hip specimen pairs under identical input."
        "\n\n")
    field_means=[name+f" {studies['hip']['rocosdf_'+direction]['chamfer_l1_mm']['mean']:.3f}~mm"
                 for direction,name in (("axial","axial"),("coronal","coronal"),("csg_max","unrefined maximum"))
                 if "rocosdf_"+direction in studies["hip"]]
    if field_means:
        paragraph+="The frozen fields of the same RoCoSDF fits give CDs of "+", ".join(field_means)+". Supplementary Fig.~S2 illustrates their surface support in the predefined first case.\n\n"
    for cohort,key,name in (
        ("lower_limb","ultraboneudf_utility_spatial/utility_gate","lower-limb"),
        ("hip","ultraboneudf_utility_input/udf_utility_gate","Hip"),
    ):
        comparison=primary[cohort].get("official_pipeline_comparisons",{}).get(key)
        if comparison is None:continue
        effect=comparison["paired_chamfer"]
        interval=effect["bootstrap_specimen_percentile_95_interval_mm"]
        paragraph+=f"The paired UDF-minus-topology CD difference on {name} is {effect['mean_chamfer_reduction_mm']:.3f}~mm (95\\% interval $[{interval[0]:.3f}, {interval[1]:.3f}]$), with topology giving lower CD in {effect['specimens_improved']} of {effect['n_specimens']} specimens. "
    paragraph+=r"Table~\ref{tab:paired_utility} reports the paired effects for the identical-input comparisons."+"\n"
    paragraph+=(r"The complete raw, earlier-ST and continuous-utility input comparisons are reported in Supplementary Tables~S1--S3. "
        r"Across these prespecified conditions, the lowest observed official mean CD is 1.252~mm for UltraBoneUDF on lower limb and 4.751~mm for FUNSR on Hip. "
        r"The corresponding topology CDs are lower by 14.2\% and 26.2\%, respectively. These are cohort-level comparisons of fixed conditions; field and input choices remain fixed across test cases."+"\n\n")
    paragraph+="\n\n"+r"\input{tables/matched_utility_implicit.tex}"+"\n\n"
    paragraph+=(r"Support prediction also affects a fixed fitted representation. On the earlier strong ST input, replacing its ST gate with the continuous spatial support reduces UltraBoneUDF CD from 5.527 to 4.935~mm and FUNSR CD from 5.785 to 4.751~mm, improving four and five Hip specimens, respectively. These gate comparisons reuse the same fitted fields and separate support effects from the same-input reconstruction comparison."+"\n\n")
    path=paper/"sections/geometric_results.tex"
    text=path.read_text(encoding="utf-8")
    headings=(r"\subsection{Support Selection Within Official Implicit Reconstruction}",r"\subsection{Official Reconstruction From Identical Observations}")
    start=next(text.index(heading) for heading in headings if heading in text)
    end=text.index(r"\begin{figure*}",start)
    text=text[:start]+headings[1]+"\n\n"+paragraph+text[end:]
    text=text.replace("official UltraBoneUDF fitted to the earlier ST support and evaluated with the continuous utility gate.",
        "official UltraBoneUDF fitted to the identical continuous-utility observations and evaluated with their corresponding support gate.")
    path.write_text(text,encoding="utf-8")
    print("Integrated the complete same-input official comparisons and frozen RoCoSDF field controls into the original manuscript",flush=True)
    return True


def supplementary_results() -> bool:
    """Format complete saved input/gate cohorts in the existing supplement."""
    if pending_official_comparisons():return False
    paper=ROOT/"manuscript/tmi_heads_only"
    target=paper/"supplementary_theory.tex"
    if not target.exists():return False
    methods={"ultraboneudf":"UltraBoneUDF","funsr":"FUNSR","rocosdf":"RoCoSDF"}
    gates={"full":"Full surface","raw_gate":"Raw support","pfad_gate":"Legacy PFAD support",
           "set_transformer_gate":"Legacy ST support","utility_gate":"Continuous utility support",
           "pfad_fixed_gate":"PFAD fixed support","set_transformer_fixed_gate":"ST fixed support",
           "pfad_adaptive_gate":"PFAD adaptive support","set_transformer_adaptive_gate":"ST adaptive support",
           "pfad_inner_gate":"PFAD inner-selected support","set_transformer_inner_gate":"ST inner-selected support",
           "sor_count_matched_gate":"SOR matched-count support","plane_count_matched_gate":"Plane matched-count support",
           "random_count_matched_gate":"Random matched-count support"}
    def metric_row(label,values):
        cd=values["chamfer_l1_mm"]
        return label+f" & ${cd['mean']:.3f}\\pm{cd['sd']:.3f}$ & "+" & ".join(
            f"{values[k]['mean']:.3f}" for k in ("hd95_mm","fscore_1mm","coverage_1mm","normal_consistency"))+r" \\"
    def table(caption,rows):
        header=r"Condition & CD (mm) $\downarrow$ & HD95 (mm) $\downarrow$ & F1 $\uparrow$ & Coverage $\uparrow$ & NC $\uparrow$ \\"
        return [r"{\footnotesize",r"\setlength{\tabcolsep}{4pt}",r"\begin{longtable}{lrrrrr}",
                r"\caption{"+caption+r"}\\",r"\toprule",header,r"\midrule",r"\endfirsthead",
                r"\toprule",header,r"\midrule",r"\endhead",r"\bottomrule",r"\endfoot",*rows,
                r"\end{longtable}","}",""]
    text=[r"\clearpage",r"\section{Complete official reconstruction comparisons}",
          "Tables~S1 and~S2 retain all evaluated full-cohort input and support conditions. "
          "Raw, earlier-ST and continuous-utility fitting inputs are frozen ultrasound observations. "
          "Support conditions change the face-centroid gate of the same completed surface. "
          "A 2-mm support radius is shared by every gate. CT reference geometry enters the distance evaluation after reconstruction. "
          "Means and standard deviations use the independent specimen groups: three anatomies are averaged equally within each group.",
          "",
          "UltraBoneUDF and FUNSR retain their released 30,000 and 15,000 iteration budgets. "
          "RoCoSDF retains its axial/coronal scan groups and three 10,000-iteration stages. "
          "Each fixed field and each fitting-input condition is used throughout the cohort. "
          "The supplied code contains the complete case and specimen tables, frozen policies and paired statistics.",""]
    for cohort in ("lower_limb","hip"):
        if cohort=="hip":text.append(r"\clearpage")
        rows=[]
        for algorithm,title in methods.items():
            if cohort=="lower_limb" and algorithm=="rocosdf":continue
            for condition,label in (("raw","Raw input"),("set_transformer_selected","Earlier-ST input"),("utility_spatial","Continuous-utility input")):
                if cohort=="lower_limb":
                    study=ROOT/"results/pfad_lower_limb_sota/evaluation"/f"{algorithm}_{condition}/summary.json"
                    prefix=""
                else:
                    directory=("sota" if algorithm=="ultraboneudf" else "sota_"+algorithm) if condition=="raw" else (
                        f"sota_{algorithm}_input_hip_loso_inner_policy_set_transformer" if condition=="set_transformer_selected" else
                        f"sota_{algorithm}_input_utility_spatial")
                    study=HIP/"evaluation"/directory/"summary.json"
                    prefix="udf" if algorithm=="ultraboneudf" else algorithm
                rows.append(r"\multicolumn{6}{l}{\textit{"+title+"; "+label+r"}} \\*")
                saved=list(read_summary(study)["methods"].items())
                for index,(name,values) in enumerate(saved):
                    control=("full" if name==prefix else name[len(prefix)+1:]) if prefix else name
                    row=metric_row(gates[control],values)
                    if index<len(saved)-1:row+="*"
                    rows.append(row)
                rows.append(r"\addlinespace")
        caption=("Lower-limb official reconstruction: 14 released specimen groups and 42 anatomy cases." if cohort=="lower_limb" else
                 "Hip official reconstruction: five specimens and 15 anatomy cases.")
        text.extend(table(caption,rows))
    text.extend([r"\section{Frozen directional and fusion fields}",
                 "Table~S3 uses the phase-one and phase-two weights from the same 15 completed continuous-utility RoCoSDF fits. "
                 "Axial, coronal and unrefined maximum-fusion fields are extracted independently. "
                 "The final refined output remains in Table~S2. "
                 "Full surfaces and surfaces with the common continuous-utility gate are both retained. "
                 "No network is refitted for these field conditions.",""])
    fields=read_summary(HIP/"evaluation/sota_rocosdf_field_diagnostic/summary.json")["methods"]
    names={"axial":"Axial, full","axial_utility_gate":"Axial, utility support",
           "coronal":"Coronal, full","coronal_utility_gate":"Coronal, utility support",
           "csg_max":"Maximum fusion, full","csg_max_utility_gate":"Maximum fusion, utility support"}
    text.extend(table("All fixed directional and maximum-fusion conditions on the Hip cohort.",
                      [metric_row(names[name],values) for name,values in fields.items()]))
    text.extend([r"\clearpage",r"\section{Surface examples}",
                 r"\renewcommand{\thefigure}{S\arabic{figure}}",r"\setcounter{figure}{0}",
                 r"\begin{figure}[!ht]",r"\centering",
                 r"\includegraphics[width=\textwidth]{figures/utility_surfaces_lower_limb.pdf}",
                 r"\caption{The predefined specimen01 tibia and foot cases. Columns show SOR at the same sweep counts, the hard-target field at the continuous method's allocation, official UltraBoneUDF and FUNSR on identical utility inputs, and continuous utility. Gray points are the visible CT references. Each row shares its view and bounds. Annotations use the saved first case measurements.}",
                 r"\end{figure}",r"\clearpage",r"\begin{figure}[!ht]",r"\centering",
                 r"\includegraphics[width=\textwidth]{figures/rocosdf_field_controls.pdf}",
                 r"\caption{The predefined specimen00 left femur under identical continuous-utility inputs. The stored axial, coronal, maximum-fusion and final refined RoCoSDF surfaces use the same utility support gate. Continuous utility with acquisition-topology reconstruction uses those same selected observations. A common view and bounds show the observed support; the complete fixed-field cohort appears in Table~S3.}",
                 r"\end{figure}",""])
    source=target.read_text(encoding="utf-8")
    marker="% COMPLETE_SAVED_RESULTS"
    if marker in source:source=source[:source.index(marker)]+r"\end{document}"+"\n"
    source=source.replace(r"\end{document}",marker+"\n"+"\n".join(text)+"\n"+r"\end{document}")
    target.write_text(source,encoding="utf-8")
    return True


def assemble_complete_manuscript(*, scheduled: bool = False) -> bool:
    """Assemble one complete comparison from saved measurements only."""
    previous=None
    while pending:=pending_official_comparisons():
        if not scheduled:return False
        if pending!=previous:
            print("Waiting for complete official comparisons: "+"; ".join(pending),flush=True)
            previous=pending
        time.sleep(20)
    add_hip_selector_effects()
    add_official_effects()
    add_source_effects()
    result_table()
    latex_tables()
    paired_table()
    if not integrate_matched_results():return False
    supplementary_results()
    render(matched_input=True)
    render_source()
    return compile_and_sync_manuscript()


def sync_publication_frontmatter(paper: Path, target: Path | None = None) -> None:
    """Synchronize submission fields from the current compiled manuscript."""
    source=(paper/"main.tex").read_text(encoding="utf-8")
    title=re.search(r"\\title\{([^}]*)\}",source).group(1)
    abstract=" ".join(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}",source,re.S).group(1).split())
    keywords=" ".join(re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}",source,re.S).group(1).split()).rstrip(".")
    metadata=paper/"publication_metadata.json"
    if metadata.exists():
        values=read_summary(metadata)
        values["title"]=title
        values["keywords"]=[word.strip() for word in keywords.split(",")]
        manuscript=values.setdefault("manuscript",{})
        manuscript["revision_date"]=datetime.now(timezone.utc).date().isoformat()
        manuscript["abstract_words"]=len(abstract.split())
        aux=(paper/"main.aux").read_text(encoding="utf-8",errors="replace")
        pages=re.search(r"\\gdef\s*\\@abspage@last\{(\d+)\}",aux)
        if pages: manuscript["pages"]=int(pages.group(1))
        for kind,key in (("figure","figures"),("table","tables")):
            numbers=re.findall(r"\\contentsline\s*\{\s*"+kind+r"\s*\}\s*\{\\numberline\s*\{([^}]+)\}",aux)
            if numbers: manuscript[key]=len(numbers)
        references=(paper/"sections/geometric_references.tex").read_text(encoding="utf-8")
        manuscript["references"]=len(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{",references))
        supplementary_aux=paper/"supplementary_theory.aux"
        if supplementary_aux.exists():
            supplementary_pages=re.search(r"\\gdef\s*\\@abspage@last\{(\d+)\}",supplementary_aux.read_text(encoding="utf-8",errors="replace"))
            if supplementary_pages:
                manuscript["supplementary_material_pages"]=int(supplementary_pages.group(1))
                manuscript.pop("supplementary_theory_pages",None)
        metadata.write_text(json.dumps(values,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        if target is not None: shutil.copy2(metadata,target/metadata.name)
    if target is not None:
        fields=target.parent/"投稿填写资料"
        if fields.is_dir():
            (fields/"Abstract.txt").write_text(abstract+"\n",encoding="utf-8")
            (fields/"Title_and_Keywords.txt").write_text("Title\n"+title+"\n\nKeywords\n"+"\n".join(word.strip() for word in keywords.split(","))+"\n\nCode availability\nhttps://github.com/wujia-xyz/PFAD\n",encoding="utf-8")


def compile_and_sync_manuscript() -> bool:
    """Compile the existing multi-file paper and update its original local copy."""
    paper=ROOT/"manuscript/tmi_heads_only"
    if not (paper/"main.tex").exists():
        print("No manuscript source is configured in this code bundle",flush=True)
        return False
    export_completed_measurements()
    paired_table()
    for source,name in ((HIP/"figures/geometric_selection.pdf","geometric_selection.pdf"),
                        (ROOT/"results/pfad_lower_limb_posterior_coverage/figures/geometric_selection_lower_limb.pdf","geometric_selection_lower_limb.pdf")):
        shutil.copy2(source,paper/"figures"/name)
    compiler=shutil.which("pdflatex")
    if compiler is None:
        candidate=Path.home()/"AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
        if candidate.exists():compiler=str(candidate)
    if compiler is None:
        print("Paper source updated; no installed multi-file LaTeX compiler is configured",flush=True)
        return False
    for document in ("main.tex","supplementary_theory.tex"):
        if not (paper/document).exists():continue
        for _ in range(2):
            result=subprocess.run([compiler,"-interaction=nonstopmode","-halt-on-error","-file-line-error","-no-shell-escape",document],
                cwd=paper,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            if result.returncode:
                print(result.stdout[-2400:],flush=True)
                return False
    original_target=None
    workstream=ROOT/"configs/pfad/workstream.json"
    if workstream.exists():
        destination=read_summary(workstream).get("local_working_review_pdf")
        if destination:
            target=Path(destination).parent
            if target.exists():
                original_target=target
                for directory in ("sections","tables","figures"):
                    for source in (paper/directory).glob("*"):
                        if source.is_file():
                            output=target/directory/source.name
                            output.parent.mkdir(parents=True,exist_ok=True)
                            shutil.copy2(source,output)
                for name in ("main.tex","main.pdf","README.md","supplementary_theory.tex","supplementary_theory.pdf"):
                    if (paper/name).exists(): shutil.copy2(paper/name,target/name)
    sync_publication_frontmatter(paper,original_target)
    print("Compiled and synchronized the original working manuscript",flush=True)
    return True


def render_source(*, saved: bool = False, output_dir: Path | None = None) -> None:
    evaluation=evaluation_root("lower_limb","pfad_lower_limb_posterior_coverage",saved)
    selected=METHOD
    if not (evaluation/"summary.json").exists():
        evaluation=evaluation_root("lower_limb","pfad_lower_limb_geometric_utility",saved)
        selected=MODEL
    if not (evaluation/"summary.json").exists():
        return
    table=pd.read_csv(evaluation/"specimens.csv")
    table=table[table.geometry=="surface"]
    current=table[table.method==selected].set_index("specimen").sort_index()
    legacy=table[table.method=="set_transformer"].set_index("specimen").loc[current.index]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,
                         "axes.titlesize":8,"pdf.fonttype":42,"ps.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(5.8,2.6),layout="constrained")
    for index,specimen in enumerate(current.index):
        color=plt.get_cmap("viridis")(index/max(1,len(current)-1))
        axes[0].plot([0,1],[legacy.loc[specimen,"chamfer_l1_mm"],current.loc[specimen,"chamfer_l1_mm"]],
                     "o-",color=color,linewidth=.9,markersize=3.5)
        axes[1].plot([0,1],[legacy.loc[specimen,"coverage_1mm"]*100,current.loc[specimen,"coverage_1mm"]*100],
                     "o-",color=color,linewidth=.9,markersize=3.5)
    label="Continuous utility\n+ spatial" if selected==METHOD else "Continuous utility\ngeometry"
    for axis in axes:
        axis.set_xticks([0,1],["Legacy ST\n+ bounded update",label])
        axis.set_xlim(-.18,1.18)
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Surface Chamfer-L1 (mm)")
    axes[0].set_title("(a) Fourteen paired specimen groups")
    axes[1].set_ylabel("Reference coverage at 1 mm (%)")
    axes[1].set_title("(b) Same specimen pairs")
    destination=output_dir or evaluation.parent/"figures"
    destination.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination/"geometric_selection_lower_limb.pdf",bbox_inches="tight")
    fig.savefig(destination/"geometric_selection_lower_limb.png",dpi=220,bbox_inches="tight")
    plt.close(fig)
    manuscript=ROOT/"manuscript/tmi_heads_only/figures/geometric_selection_lower_limb.pdf"
    if not saved and manuscript.parent.exists():
        shutil.copy2(destination/"geometric_selection_lower_limb.pdf",manuscript)


def render(matched_input: bool | None = None, *, saved: bool = False, output_dir: Path | None = None) -> None:
    style={"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":8,"pdf.fonttype":42,"ps.fonttype":42}
    plt.rcParams.update(style)
    plain=read_summary(evaluation_root("hip","geometric_policy",saved)/"summary.json")
    spatial=read_summary(evaluation_root("hip","posterior_coverage",saved)/"summary.json")
    continuous=read_summary(evaluation_root("hip","capped_geometric_risk",saved)/"summary.json")
    current_root=evaluation_root("hip",CURRENT,saved)
    current=read_summary(current_root/"summary.json")
    targets=["Multihead", "Hard risk", "Continuous"]
    families=[("Geometry policy",[(plain,"set_transformer_geometric_policy"),
                                  (plain,"risk_set_transformer_geometric_policy"),
                                  (continuous,"risk_set_transformer_capped_8")],"#c45a24"),
              ("With spatial utility",[(spatial,"set_transformer_geometric_policy_posterior_coverage"),
                                       (spatial,"risk_set_transformer_geometric_policy_posterior_coverage"),
                                       (current,METHOD)],"#1779a6")]
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.35),layout="constrained")
    for name,methods,color in families:
        for ax,metric,scale in ((axes[0],"chamfer_l1_mm",1),(axes[1],"coverage_1mm",100)):
            value=[s["methods"]["surface"][method][metric]["mean"]*scale for s,method in methods]
            ax.plot(range(3),value,"o-",color=color,label=name,linewidth=1.4,markersize=4)
    for ax in axes[:2]:
        ax.set_xticks(range(3),targets)
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Surface Chamfer-L1 (mm)");axes[0].set_title("(a) Target and spatial selection")
    axes[1].set_ylabel("Coverage at 1 mm (%)");axes[1].set_title("(b) Same Set Transformer backbone")
    axes[0].legend(frameon=False,loc="lower left",fontsize=7)
    t=pd.read_csv(current_root/"specimens.csv")
    a=t[(t.geometry=="surface")&(t.method==METHOD)].set_index("specimen")
    if matched_input is None:
        matched_input=(official_root("ultraboneudf","utility_spatial",saved)/"summary.json").exists()
    official=official_root("ultraboneudf","utility_spatial" if matched_input else "set_transformer_selected",saved)/"specimens.csv"
    b=pd.read_csv(official);b=b[b.method=="udf_utility_gate"].set_index("specimen").loc[a.index]
    for index,specimen in enumerate(a.index):
        axes[2].plot([0,1],[a.loc[specimen,"chamfer_l1_mm"],b.loc[specimen,"chamfer_l1_mm"]],"o-",color=plt.get_cmap("tab10")(index),linewidth=1.1,markersize=4)
    label="UDF identical input\n+ utility gate" if matched_input else "UDF ST input\n+ utility gate"
    axes[2].set_xticks([0,1],["Continuous utility\n+ spatial",label])
    axes[2].set_ylabel("Surface Chamfer-L1 (mm)");axes[2].set_title("(c) Five paired specimens")
    axes[2].spines[["top","right"]].set_visible(False);axes[2].grid(axis="y",alpha=.15)
    out=output_dir or HIP/"figures";out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/"geometric_selection.pdf",bbox_inches="tight")
    fig.savefig(out/"geometric_selection.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


def saved_method_table(output: Path) -> None:
    rows=[]
    endpoints=("chamfer_l1_mm","hd95_mm","fscore_1mm","coverage_1mm","normal_consistency")
    def append(cohort,study,geometry,methods,n,level=None):
        for method,metrics in methods.items():
            if "chamfer_l1_mm" not in metrics:continue
            row={"cohort":cohort,"study":study,"geometry":geometry,"method":method,"n_specimen_groups":n}
            if level is not None:row["pose_level_degrees_and_mm"]=float(level)
            for endpoint in endpoints:
                for statistic,value in metrics[endpoint].items():
                    row[endpoint+"_"+statistic]=value
            rows.append(row)
    studies={cohort:[] for cohort in ("hip","lower_limb")}
    for (cohort,_),name in SAVED_STUDIES.items():
        studies[cohort].append(saved_results_root()/cohort/name)
    for cohort,paths in studies.items():
        paths.extend(sorted((saved_results_root()/cohort/"official").glob("*")))
        for root in paths:
            if not (root/"summary.json").exists():continue
            summary=read_summary(root/"summary.json")
            n=summary.get("n_independent",5 if cohort=="hip" else 14)
            methods=summary["methods"]
            if "surface" in methods:
                for geometry,values in methods.items():
                    append(cohort,root.name,geometry,values,n)
            else:append(cohort,root.name,"surface",methods,n)
        pose=saved_results_root()/cohort/"tracking_sensitivity/summary.json"
        if pose.exists():
            summary=read_summary(pose)
            for level,methods in summary["methods"].items():
                append(cohort,"tracking_sensitivity","surface",methods,summary["n_independent"],level)
    output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output,index=False)


def saved_effect_table(output: Path) -> None:
    """Expose the existing paired effects and intervals without resampling."""
    rows=[]
    def emit(cohort,study,family,key,endpoint,effect,candidate,control,geometry="surface"):
        coverage=endpoint=="coverage_1mm"
        mean="mean_coverage_gain" if coverage else "mean_chamfer_reduction_mm"
        sd="sd_paired_coverage_gain" if coverage else "sd_paired_reduction_mm"
        interval="bootstrap_specimen_percentile_95_interval"+("" if coverage else "_mm")
        low,high=effect[interval]
        rows.append({"cohort":cohort,"study":study,"family":family,"geometry":geometry,
                     "comparison":key,"candidate":candidate,"control":control,"endpoint":endpoint,
                     "units":"fraction" if coverage else "mm",
                     "difference_direction":"candidate_minus_control" if coverage else "control_minus_candidate",
                     "mean_difference":effect[mean],"sd_difference":effect[sd],
                     "ci95_lower":low,"ci95_upper":high,
                     "n_specimen_groups":effect["n_specimens"],"groups_improved":effect["specimens_improved"],
                     "exact_two_sided_p":effect["exact_paired_sign_flip_two_sided_p"],
                     "holm_p":effect.get("holm_adjusted_p"),"holm_family_size":effect.get("holm_family_size"),
                     "standardized_paired_effect_dz":effect.get("standardized_paired_effect_dz")})
    for cohort in ("hip","lower_limb"):
        roots=[saved_results_root()/cohort/name for (c,_),name in SAVED_STUDIES.items() if c==cohort]
        roots.append(saved_results_root()/cohort/"tracking_sensitivity")
        for root in roots:
            path=root/"summary.json"
            if not path.exists():continue
            summary=read_summary(path)
            for family,comparisons in summary.items():
                if not isinstance(comparisons,dict) or not (family.startswith("paired_") or family.endswith("_comparisons")):
                    continue
                for key,value in comparisons.items():
                    if not isinstance(value,dict):continue
                    if "_vs_" in key:candidate,control=key.split("_vs_",1)
                    else:
                        candidate=value.get("candidate",value.get("candidate_gate","utility_spatial"))
                        control=value.get("control",value.get("control_gate",key.split("/",1)[-1]))
                    geometry="pointset" if "point" in family else "surface"
                    if "mean_chamfer_reduction_mm" in value:
                        emit(cohort,root.name,family,key,"chamfer_l1_mm",value,candidate,control,geometry)
                    elif "mean_coverage_gain" in value:
                        emit(cohort,root.name,family,key,"coverage_1mm",value,candidate,control,geometry)
                    for name,endpoint in (("paired_chamfer","chamfer_l1_mm"),("paired_coverage","coverage_1mm")):
                        if name in value:emit(cohort,root.name,family,key,endpoint,value[name],candidate,control)
    output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output,index=False)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved",action="store_true",help="format the packaged saved measurements")
    parser.add_argument("--output-dir",type=Path,help="destination for saved-result figures and methods.csv")
    parser.add_argument("--tables-only",action="store_true",help="export saved tables without drawing figures")
    parser.add_argument("--assemble",action="store_true",help="assemble and compile the complete original working manuscript")
    parser.add_argument("--scheduled",action="store_true",help="wait for all complete official cohorts with --assemble")
    args=parser.parse_args()
    if args.assemble:
        if args.saved or args.output_dir or args.tables_only:parser.error("--assemble uses the original working manuscript")
        if not assemble_complete_manuscript(scheduled=args.scheduled):
            parser.exit(1,"Complete official comparisons are required before manuscript assembly\n")
        return
    if args.scheduled:parser.error("--scheduled applies to --assemble")
    if args.saved:
        out=ROOT/(args.output_dir or Path("results/paper_figures"))
        if not args.tables_only:
            render(saved=True,output_dir=out)
            render_source(saved=True,output_dir=out)
        saved_method_table(out/"methods.csv")
        saved_effect_table(out/"paired_effects.csv")
        print(f"Saved-measurement figures and methods table: {out}",flush=True)
        return
    if args.output_dir or args.tables_only:parser.error("--output-dir and --tables-only apply to --saved")
    add_hip_selector_effects()
    add_official_effects()
    add_source_effects()
    result_table()
    latex_tables()
    paired_table()
    integrated=integrate_matched_results()
    render(matched_input=True if integrated else None)
    render_source()


if __name__=="__main__":main()

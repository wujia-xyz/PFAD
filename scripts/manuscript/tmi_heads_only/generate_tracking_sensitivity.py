"""Format completed frozen-pose measurements without repeating evaluations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/pfad_utility_tracking_sensitivity"
PAPER = ROOT / "manuscript/tmi_heads_only"
sys.path.insert(0, str(ROOT / "scripts"))
LABELS = {
    "raw": ("Raw", "#7b7b7b", ":"),
    "sor_count_matched": ("SOR, same count", "#bc4749", "--"),
    "hard_spatial": ("Hard target", "#66934f", "-."),
    "hard_matched": ("Hard, same allocation", "#d79831", "--"),
    "utility_spatial": ("Continuous utility", "#2468b4", "-"),
}


def completed_cohorts() -> dict:
    result = {}
    for cohort in ("lower_limb", "hip"):
        path = STUDY / cohort / "evaluation/summary.json"
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            add_clean_allocation_effect(path, summary)
            result[cohort] = summary
    return result


def add_clean_allocation_effect(path: Path, summary: dict) -> None:
    """Add the first clean matched-hard contrast, retaining all pose resamples."""
    import run_pfad_support_consensus as geometry
    from generate_geometric_selection_figures import adjust_holm_family

    effects = summary["paired_effects"]
    changed = False
    key = "0.0/hard_matched"
    if key not in effects:
        table = pd.read_csv(path.parent / "specimens.csv")
        clean = table[(table.level == 0) & (table.geometry == "surface")]
        candidate = clean[clean.method == "utility_spatial"].set_index("specimen")
        control = clean[clean.method == "hard_matched"].set_index("specimen").loc[candidate.index]
        gain = geometry.paired_effect((control.chamfer_l1_mm - candidate.chamfer_l1_mm).to_numpy())
        cov = geometry.paired_effect((candidate.coverage_1mm - control.coverage_1mm).to_numpy())
        rename = {"mean_chamfer_reduction_mm": "mean_coverage_gain",
                  "sd_paired_reduction_mm": "sd_paired_coverage_gain",
                  "bootstrap_specimen_percentile_95_interval_mm": "bootstrap_specimen_percentile_95_interval"}
        effects[key] = {"paired_chamfer": gain, "paired_coverage": {rename.get(k, k): v for k, v in cov.items()}}
        changed = True
    for endpoint in ("paired_chamfer", "paired_coverage"):
        changed = adjust_holm_family({name: value[endpoint] for name, value in effects.items()}) or changed
    if changed:
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def write_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def render(summaries: dict, *, output_dir: Path | None = None,
           summary_paths: dict[str, Path] | None = None) -> Path:
    destination = (output_dir or STUDY / "figures") / "utility_tracking.pdf"
    paths = summary_paths or {cohort: STUDY / cohort / "evaluation/summary.json" for cohort in summaries}
    newest = max(path.stat().st_mtime for path in paths.values())
    newest = max(newest, Path(__file__).stat().st_mtime)
    if destination.exists() and destination.stat().st_mtime >= newest:
        return destination
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.titlesize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(len(summaries), 2, figsize=(6.8, 1.9 * len(summaries) + .45),
                             squeeze=False, layout="constrained")
    handles = []
    for row, (cohort, summary) in enumerate(summaries.items()):
        levels = summary["levels"]
        title = "Lower limb, 14 specimens" if cohort == "lower_limb" else "Hip, five specimens"
        for column, (endpoint, label, scale) in enumerate((
            ("chamfer_l1_mm", "Surface Chamfer-L1 (mm)", 1),
            ("coverage_1mm", "Reference coverage at 1 mm (%)", 100),
        )):
            axis = axes[row, column]
            for method, (name, color, style) in LABELS.items():
                values = [summary["methods"][str(float(level))][method][endpoint]["mean"] * scale for level in levels]
                line, = axis.plot(levels, values, color=color, linestyle=style,
                                  marker="o", markersize=3, linewidth=1.2, label=name)
                if row == 0 and column == 0:
                    handles.append(line)
            axis.set_xticks(levels, ["0", "0.5", "1", "2"])
            axis.set_xlabel("Sweep error (degrees and mm)")
            axis.set_ylabel(label)
            axis.set_title(f"({chr(97 + row*2 + column)}) {title}")
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(alpha=.16)
            if column == 0:
                axis.set_ylim(bottom=0)
            else:
                axis.set_ylim(0, 100)
    fig.legend(handles=handles, loc="outside upper center", ncol=5,
               frameon=False, handlelength=1.7, columnspacing=.8, fontsize=7)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return destination


def effect_text(summary: dict, level: float = 2.0) -> str:
    effect = summary["paired_effects"][f"{level}/sor_count_matched"]["paired_chamfer"]
    difference = effect["mean_chamfer_reduction_mm"]
    low, high = effect["bootstrap_specimen_percentile_95_interval_mm"]
    label = "reduction" if difference >= 0 else "increase"
    if difference < 0:
        low, high = -high, -low
    return (f"Against SOR at identical sweep counts, the paired CD {label} is {abs(difference):.3f}~mm "
            f"(95\\% interval {low:.3f}--{high:.3f}), with lower CD in "
            f"{effect['specimens_improved']} of {effect['n_specimens']} specimens. ")


def matched_field_text(summary: dict) -> str:
    effect = summary["paired_effects"]["2.0/hard_matched"]["paired_chamfer"]
    low, high = effect["bootstrap_specimen_percentile_95_interval_mm"]
    baseline = summary["methods"]["2.0"]["hard_matched"]["chamfer_l1_mm"]["mean"]
    interval = f"(95\\% interval {low:.3f}--{high:.3f}"
    if summary["n_independent"] == 14:
        interval += f"; $\\pholm={effect['holm_adjusted_p']:.4f}$"
    interval += ")"
    return (f"The hard-target field at identical allocation gives CD {baseline:.3f}~mm, "
            f"a paired CD reduction of {effect['mean_chamfer_reduction_mm']:.3f}~mm for continuous utility "
            + interval + f", with the continuous field giving lower CD in "
            f"{effect['specimens_improved']} of {effect['n_specimens']} specimens. ")


def integrate() -> bool:
    summaries = completed_cohorts()
    if not summaries:
        return False
    output = render(summaries)
    if not (PAPER / "sections/geometric_results.tex").exists():
        print(f"Completed tracking figure: {output}", flush=True)
        return False
    figure = PAPER / "figures/utility_tracking.pdf"
    if not figure.exists() or figure.stat().st_mtime < output.stat().st_mtime:
        shutil.copy2(output, figure)
    paragraphs = [r"\subsection{Sensitivity to Sweep Pose Error}", "",
        r"Figure~\ref{fig:utility_tracking} applies independent rigid errors to the sweeps while "
        r"preserving the frozen models, policies, per-sweep counts and acquired depths. "
        r"All methods are evaluated against the original visible interfaces.", ""]
    for cohort, summary in summaries.items():
        name = "On the lower-limb cohort" if cohort == "lower_limb" else "On Hip"
        cd = summary["methods"]["2.0"]["utility_spatial"]["chamfer_l1_mm"]["mean"]
        cov = summary["methods"]["2.0"]["utility_spatial"]["coverage_1mm"]["mean"] * 100
        paragraphs.extend([
            f"{name}, continuous utility gives CD {cd:.3f}~mm and reference coverage {cov:.1f}\\% "
            r"at $2^\circ/2$~mm. "
            + matched_field_text(summary) + effect_text(summary), ""])
    paragraphs.extend([
        r"\begin{figure*}[!t]", r"\centering",
        r"\includegraphics[width=0.90\textwidth]{figures/utility_tracking.pdf}",
        r"\caption{Frozen-model sensitivity to independent sweep rotation and translation. "
        r"Each nonzero level combines the labeled angle in degrees with translation in millimeters. "
        r"Curves average three realizations within each anatomy and then anatomies within each specimen. "
        r"The hard-target control is shown with its own frozen policy and with the continuous method's "
        r"exact counts, radius and coefficient. Acquired depths and reference interfaces remain fixed.}",
        r"\label{fig:utility_tracking}", r"\end{figure*}", ""])
    addition = "\n".join(paragraphs)
    results = PAPER / "sections/geometric_results.tex"
    text = results.read_text(encoding="utf-8")
    heading = paragraphs[0]
    if heading in text:
        start = text.index(heading)
        end = text.find("\n" + r"\subsection{", start + len(heading))
        end = len(text) if end < 0 else end
        text = text[:start].rstrip() + "\n\n" + addition + text[end:]
    else:
        text = text.rstrip() + "\n\n" + addition
    changed = write_changed(results, text)
    experiments = PAPER / "sections/geometric_experiments.tex"
    text = experiments.read_text(encoding="utf-8")
    heading = r"\subsection{Frozen-Model Tracking Sensitivity}"
    protocol = (heading + "\n\n" +
        r"We impose independent per-sweep rigid errors at paired rotation/translation levels of "
        r"$0.5^\circ/0.5$~mm, $1^\circ/1$~mm and $2^\circ/2$~mm, with three realizations at each level. "
        r"Rotations act about each sweep's query centroid; axes and translation directions are paired across levels. "
        r"The models, selected policies and clean per-sweep quotas are frozen; "
        r"ultrasound neighborhoods are recomputed from the perturbed acquisition geometry. "
        r"The reference remains the original unperturbed visible interfaces. "
        r"Besides raw and count-matched SOR, the hard-target model is evaluated both under its own "
        r"frozen spatial policy and under the continuous model's counts and spatial parameters. "
        r"Replicates are averaged within anatomy before specimen aggregation." + "\n\n")
    if heading in text:
        start = text.index(heading)
        end = text.find("\n" + r"\subsection{", start + len(heading))
        end = len(text) if end < 0 else end
        text = text[:start].rstrip() + "\n\n" + protocol + text[end:]
    else:
        marker = r"\subsection{Geometry Endpoints and Paired Statistics}"
        text = text.replace(marker, protocol + marker)
    text = text.replace(
        "selector comparisons, official reconstruction comparisons and fixed-fit support comparisons as separate families",
        "selector, official reconstruction, fixed-fit support and tracking comparisons as separate families")
    changed = write_changed(experiments, text) or changed
    destination = ROOT / "deliverables/PFAD/paper_results"
    if destination.exists():
        public_figure = destination / "figures/utility_tracking.pdf"
        if not public_figure.exists() or public_figure.stat().st_mtime < output.stat().st_mtime:
            public_figure.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output, public_figure)
        for cohort in summaries:
            target = destination / cohort / "tracking_sensitivity"
            target.mkdir(parents=True, exist_ok=True)
            for name in ("summary.json", "cases.csv", "specimens.csv"):
                source = STUDY / cohort / "evaluation" / name
                output = target / name
                if not output.exists() or output.stat().st_mtime < source.stat().st_mtime:
                    shutil.copy2(source, output)
    if changed:
        print("Integrated complete frozen-pose cohorts into the original manuscript", flush=True)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true", help="update the original multi-file manuscript")
    parser.add_argument("--saved", action="store_true", help="draw the packaged saved cohort measurements")
    parser.add_argument("--output-dir", type=Path, help="destination for saved tracking figures")
    args = parser.parse_args()
    if args.saved:
        if args.paper:
            parser.error("--saved formats figures; --paper updates live manuscript results")
        from generate_geometric_selection_figures import saved_results_root
        paths = {cohort: saved_results_root() / cohort / "tracking_sensitivity/summary.json"
                 for cohort in ("lower_limb", "hip")}
        paths = {cohort: path for cohort, path in paths.items() if path.exists()}
        if not paths:
            return
        summaries = {cohort: json.loads(path.read_text(encoding="utf-8")) for cohort, path in paths.items()}
        out = ROOT / (args.output_dir or Path("results/paper_figures"))
        print(render(summaries, output_dir=out, summary_paths=paths))
        return
    if args.output_dir:
        parser.error("--output-dir applies to --saved")
    summaries = completed_cohorts()
    if not summaries:
        return
    if args.paper:
        integrate()
    else:
        print(render(summaries))


if __name__ == "__main__":
    main()

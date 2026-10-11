# Reproducing geometric utility distillation

Run commands from the repository root after [installing the dependencies](ENVIRONMENT.md) and [preparing the datasets](DATA.md).

## Protocol

The study uses leave-one-specimen-out evaluation on 42 lower-limb cases from 14 specimens and 15 Hip cases from five specimens. Inner specimen folds select the geometric policy, coverage radius and utility coefficient. Each specimen contributes the mean of its three anatomy cases.

The student learns the bounded target `min(distance_to_training_CT, 8 mm) / 8 mm`; its complementary output is geometric utility. Selection preserves the acquired coordinates and the retained count in each sweep. Continuous and hard-target Set Transformers use 24 epochs. Compact controls use 12 epochs.

## Pretrained inference

Continuous-utility and hard-target checkpoints and policies are included under `checkpoints/{hip,lower_limb}_{utility,hard}/`. The [single-case example](../README.md#reconstruct-a-bone-surface) produces selected observations and an acquisition-topology mesh from a prepared feature archive.

Each checkpoint stores the trained parameters, model settings, anatomy order and excluded specimen. Geometric policies specify score thresholds and sweep-count floors; spatial policies specify the coverage radius and utility coefficient.

## Train and evaluate

```bash
# Hip: continuous targets, compact loss/cap controls and spatial selection.
python scripts/run_pfad_geometric_risk.py all --config configs/pfad/capped_geometric_risk.json --device cuda:0
python scripts/run_pfad_posterior_coverage.py all --config configs/pfad/capped_posterior_coverage.json

# Lower limb: specimen-held-out training and spatial selection.
python scripts/run_pfad_geometric_risk.py all --config configs/pfad/lower_limb_geometric_utility.json --device cuda:0
python scripts/run_pfad_posterior_coverage.py all --config configs/pfad/lower_limb_posterior_coverage.json
```

The configurations define the target, loss, architecture, specimen splits, optimizer and policy search. The spatial-identity and uniform-demand controls use the continuous model's sweep counts. Uniform demand also uses its selected radius and coefficient. New training outputs are written to the configured `results/` directories.

For prediction from a completed research run, use its checkpoint and policy directories:

```bash
python scripts/run_pfad_geometric_risk.py predict \
  --config configs/pfad/capped_geometric_risk.json \
  --specimen specimen00 --method risk_set_transformer_capped_8 --device cpu
python scripts/run_pfad_posterior_coverage.py predict \
  --config configs/pfad/capped_posterior_coverage.json \
  --specimen specimen00 --method risk_set_transformer_capped_8
```

These research commands read the training outputs under `results/`. The standalone example in the README reads the packaged inference checkpoints under `checkpoints/`.

## Official reconstruction comparisons

Install the official implementations and their CUDA extensions:

```bash
git clone https://github.com/luohwu/UltraBoneUDF third_party/UltraBoneUDF
git clone https://github.com/chenhbo/FUNSR third_party/FUNSR
git clone https://github.com/chenhbo/RoCoSDF third_party/RoCoSDF
```

Set `sota_runtime_python` and `sota_runtime_pythonpath` in the cohort configurations to the fitting environment. The fitting coordinators use the configured Ubuntu WSL runtime. The geometric-utility predictor and spatial helper also run directly on Linux.

Hip raw and multihead Set Transformer inputs:

```bash
python scripts/run_pfad_hip.py run-sota
python scripts/run_pfad_hip.py run-sota --sota-input-protocol hip_loso_inner_policy_set_transformer
python scripts/run_pfad_hip.py run-funsr
python scripts/run_pfad_hip.py run-funsr --sota-input-protocol hip_loso_inner_policy_set_transformer
```

Utility-selected inputs, lower-limb comparisons and Hip RoCoSDF:

```bash
python scripts/run_pfad_utility_sota.py all
python scripts/run_pfad_lower_limb_sota.py run
python scripts/run_pfad_utility_sota.py run-source
python scripts/run_pfad_utility_sota.py evaluate-source
python scripts/run_pfad_rocosdf_hip.py run
python scripts/run_pfad_rocosdf_hip.py field-controls
```

UltraBoneUDF uses 30,000 fitting iterations and FUNSR 15,000. RoCoSDF uses the released axial/coronal grouping with three 10,000-iteration stages. The final-utility conditions fit the same observations used by acquisition-topology reconstruction. Surface comparisons use a common 2-mm face-centroid support gate. Fixed-field support comparisons reuse the fitted field under each support condition.

The RoCoSDF component study evaluates the saved axial, coronal and unrefined maximum fields on all 15 Hip cases. Each directional field uses its corresponding released acquisition group. [ULTRABONEUDF.md](ULTRABONEUDF.md) describes the adapter and the earlier support-gate experiment.

## Tracking sensitivity

```bash
python scripts/run_pfad_utility_tracking.py run
```

Add `--cohort hip` or `--cohort lower_limb` to select a cohort. The study applies independent rigid perturbations to sweeps at 0.5, 1 and 2 degrees/mm, with three paired realizations per level. Models, clean sweep quotas, image depths and reference interfaces remain fixed; cross-sweep evidence is recomputed after perturbation. The hard-target controls use their own allocation and the continuous model's allocation. SOR uses the same sweep quotas.

## Figures and tables from saved results

Packaged measurements are in `paper_results/{hip,lower_limb}/`. Each cohort contains geometric-utility, official-comparison and tracking summaries, together with case/specimen tables and the supporting masks or references.

```bash
python scripts/manuscript/tmi_heads_only/generate_geometric_selection_figures.py --saved
python scripts/manuscript/tmi_heads_only/generate_tracking_sensitivity.py --saved
```

The commands format saved measurements into `results/paper_figures/`, including cohort comparisons, tracking curves, `methods.csv` and `paired_effects.csv`. Use `--output-dir` to select another destination. Add `--tables-only` to the first command to export the two tables. Example figures are also included in [paper_results/figures](../paper_results/figures).

With reconstructed meshes and reference points available, additional surface panels can be rendered with:

```bash
python scripts/manuscript/tmi_heads_only/generate_utility_surface_figures.py --cohort lower_limb
python scripts/manuscript/tmi_heads_only/generate_utility_surface_figures.py --rocosdf-fields
```

## Statistical aggregation

Results average realizations within anatomy where applicable, then anatomies within each specimen. Paired Chamfer-L1 effects, specimen-bootstrap intervals and exact two-sided sign-flip tests use the 14 lower-limb or five Hip specimen means. Holm adjustment is applied within each cohort and comparison family. Saved summaries contain the reported effects, intervals, improvement counts and adjusted p values.

Earlier factorized-model, acquisition and registration studies remain available with their configurations and measurements in `paper_results/`.

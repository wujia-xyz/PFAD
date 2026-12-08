# Reproducing geometric utility distillation

Run commands from the repository root after [installing the dependencies](ENVIRONMENT.md) and [preparing the datasets](DATA.md).

## Protocol

The study uses leave-one-specimen-out evaluation on 42 lower-limb cases from 14 specimens and 15 Hip cases from five specimens. Inner specimen folds select the geometric policy, coverage radius and utility coefficient. Each specimen contributes the mean of its three anatomy cases.

The student learns the bounded target `min(distance_to_training_CT, 8 mm) / 8 mm`; its complementary output is geometric utility. Selection preserves the acquired coordinates and the retained count in each sweep. Continuous and hard-target Set Transformers use 24 epochs. Compact controls use 12 epochs.

## Pretrained inference

Continuous-utility and hard-target checkpoints and policies are included under `checkpoints/{hip,lower_limb}_{utility,hard}/`. The models of the [extended evaluation](#extended-evaluation) are under `checkpoints/{hip,lower_limb}_{mlp_context,pointnet2,no_position}/`. The [single-case example](../README.md#reconstruct-a-bone-surface) produces selected observations and an acquisition-topology mesh from a prepared feature archive.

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

## Extended evaluation

The scripts in `scripts/extended_evaluation/` add cluster-based selectors, learned point classifiers, a positional ablation and post hoc analyses. They read the configurations and `results/` outputs of the lower-limb and Hip runs above without changing them, and write to `results/extended_evaluation/`. Set `PFAD_DATA_ROOT` when UltraBones100k is not under `data/UltraBones100k`.

```bash
# Cluster-based selectors: DBSCAN with retained clusters (radius and size fraction selected on the
# training specimens) and the NeuralBoneReg preprocessing (largest DBSCAN cluster, then SOR).
python scripts/extended_evaluation/cluster_selectors.py --cohort lower_limb
python scripts/extended_evaluation/cluster_selectors.py --cohort hip

# Context MLP, PointNet++ and the Set Transformer without positional context: nested training,
# policy selection, spatial allocation and evaluation with the protocol of the main method.
for name in mlp_context pointnet2 no_position; do
  for cohort in lower_limb hip; do
    python scripts/extended_evaluation/learned_scorers.py all \
      --config configs/pfad/extended/${name}_${cohort}.json --device cuda:0
  done
done

# Case, specimen and paired summaries against the released method.
for study in cluster_selectors learned_classifiers no_position; do
  python scripts/extended_evaluation/summarize.py --spec configs/pfad/extended/summary_${study}.json \
    --out results/extended_evaluation/summaries/${study}
done
```

The context MLP receives the 19 query-context entries without cross-sweep descriptors. PointNet++ receives the centered candidate positions with the response confidence, beam direction and requested anatomy. Its farthest-point sampling starts at a random point drawn from the torch random state, so repeated inference differs. In two further runs, the per-case correlation with the packaged network outputs had a median of 0.996 on the lower limb and at least 0.987 on the Hip (minimum 0.93), and the final selections agreed on a median of 99% and 95% of the candidates (minimum 94% and 89%). The packaged predictions are the evaluated run. The positional ablation sets the six positional entries of the query context to zero in training and inference.

The trained models and policies of every outer fold are included under `checkpoints/{hip,lower_limb}_{mlp_context,pointnet2,no_position}/`. To evaluate them without training, copy them into the output folders first; the driver then skips the inner and outer training and the policy search:

```bash
python scripts/extended_evaluation/restore_checkpoints.py --config configs/pfad/extended/mlp_context_hip.json
python scripts/extended_evaluation/learned_scorers.py all --config configs/pfad/extended/mlp_context_hip.json --device cuda:0
```

On an RTX 5090, the restored context MLP and positional ablation reproduce the packaged network outputs and final selections exactly; PointNet++ reproduces them within the run-to-run variation above. The packaged tables were computed from the packaged predictions.

Each `model.pt` stores the parameters, the configuration, the training specimens, the anatomy order and the training loss per epoch, and loads with `torch.load(path, weights_only=True)`. The parameters fit `ContextMLP` in `learned_scorers.py`, `PointNet2SemSeg` in `pointnet2_backend.py`, and for the positional ablation the model returned by `learned_scorers.build_model`.

```bash
# Off-target and near-surface rates of every selector, post hoc against the training-label distances.
python scripts/extended_evaluation/off_target_rates.py
# Per-fold policies of the released models and support conditions of the implicit fits.
python scripts/extended_evaluation/frozen_policies.py
# Acquisition statistics from the tracking files and runtime per case.
python scripts/extended_evaluation/acquisition.py
python scripts/extended_evaluation/runtime.py --cpu --baselines
# Sweep-count sensitivity: fixed subset draw, then frozen models and policies on every subset.
export PFAD_RAW_RAYS=<raw_rays folder of scripts/audits/pfad_tcsvt/generate_acquisition_features.py>
python scripts/extended_evaluation/sweep_count.py manifest
python scripts/extended_evaluation/sweep_count.py run
python scripts/extended_evaluation/sweep_count.py summarize
# Failure cases: the foot and pelvis cases with the largest and the median surface Chamfer-L1.
python scripts/extended_evaluation/failure_cases.py
```

The runtime script times cross-sweep evidence, input assembly, inference, quota and spatial selection and meshing from the candidates of each case, and the Hip response detector per frame. The detector timing needs the NeuralBoneReg code in `third_party/NeuralBoneReg`. The packaged timings come from one pass with `--cpu --baselines` on an RTX 5090; `timing.csv` keeps the GPU path of our method, and every final selection equals the packaged one.

Packaged results are in `paper_results/extended_evaluation/`:

| Folder | Contents |
|---|---|
| `cluster_selectors/` | Case, specimen and paired tables, selection masks and the per-fold DBSCAN policies |
| `learned_classifiers/` | Case, specimen and paired tables; network outputs and final selections of the context MLP and PointNet++ |
| `no_position/` | Case, specimen and paired tables; network outputs and final selections without positional context |
| `off_target/` | Off-target removal, near-surface retention and off-target share per case, anatomy and cohort |
| `frozen_policies/` | Per-fold policies of the released models; complete and gated surfaces of the implicit fits |
| `runtime/` | Runtime per case, acquisition statistics, parameter counts and detector timing |
| `sweep_count/` | Subset draw, subset results and the summary by number of sweeps |
| `failure_cases/` | Error breakdown of the failure cases per case and sweep |

The prediction archives use the format of `geometric_utility/predictions`: `probability` is the network output, utility is one minus it, and `selection_keep` is the final selection. The paired tables report the Chamfer-L1 distance of each method minus that of the released method, so positive values favor the released method, with 95% specimen-bootstrap intervals and, on the lower limb, exact two-sided sign-flip p values. They contain single comparisons without Holm adjustment. The summaries can be recomputed from the packaged case tables:

```bash
python scripts/extended_evaluation/summarize.py --spec configs/pfad/extended/summary_learned_classifiers.json \
  --from-cases paper_results/extended_evaluation/learned_classifiers/cases.csv --out results/extended_evaluation/check
```

## Statistical aggregation

Results average realizations within anatomy where applicable, then anatomies within each specimen. Paired Chamfer-L1 effects, specimen-bootstrap intervals and exact two-sided sign-flip tests use the 14 lower-limb or five Hip specimen means. Holm adjustment is applied within each cohort and comparison family. Saved summaries contain the reported effects, intervals, improvement counts and adjusted p values.

Earlier factorized-model, acquisition and registration studies remain available with their configurations and measurements in `paper_results/`.

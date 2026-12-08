# Geometric Utility Distillation

**Geometric Utility Distillation for CT-Free Bone Surface Reconstruction From Tracked Ultrasound**

This repository provides the implementation, trained models and experimental results for geometric utility distillation. A bounded distance target transfers CT geometry into a Set Transformer during training. At inference, the model estimates observation utility from tracked ultrasound, and utility-weighted spatial coverage selects observations under sweep quotas to reconstruct an open bone surface.

![Geometric utility distillation](assets/geometric_utility_method.png)

## Results

The study evaluates 42 lower-limb cases from 14 UltraBones100k specimens and 15 Hip cases from five UltraBonesHip specimens, using leave-one-specimen-out evaluation. Surface Chamfer-L1 distance is reported in millimeters; lower is better.

| Method | Lower limb | Hip |
|---|---:|---:|
| Raw observations | 1.921 | 8.267 |
| Statistical outlier removal | 1.816 | 5.142 |
| Plane ranking | 1.726 | 7.003 |
| Random selection | 1.880 | 7.730 |
| DBSCAN, retained clusters | 1.436 | 5.919 |
| DBSCAN, largest cluster + SOR | 4.115 | 24.914 |
| MLP on query context | 1.132 | 5.054 |
| PointNet++ | **1.052** | 4.160 |
| UltraBoneUDF | 1.252 | 4.883 |
| FUNSR | 1.641 | 4.973 |
| RoCoSDF | - | 8.101 |
| **Geometric utility distillation** | 1.074 | **3.509** |

SOR, plane ranking and random selection use the same per-sweep counts as our method, and the DBSCAN selectors set their own counts. The MLP and PointNet++ share the target, loss, policy selection and spatial allocation of our method. PointNet++ is comparable on the lower limb, where the paired difference in Chamfer-L1 distance has a 95% interval that includes zero. On Hip, our method has the lowest mean, by a margin that five specimens do not resolve. The official implicit reconstruction methods fit the same utility-selected observations. Case results, specimen summaries and paired statistics are available in [paper_results/hip](paper_results/hip) and [paper_results/lower_limb](paper_results/lower_limb), including target, loss, spatial-selection and tracking ablations. [paper_results/extended_evaluation](paper_results/extended_evaluation) holds the cluster selectors, learned point classifiers, positional ablation, off-target removal, runtime, sweep-count and failure-case results.

## Installation

Use Python 3.10 or later. Install the PyTorch build for your device, then install the package:

```bash
git clone https://github.com/wujia-xyz/PFAD.git
cd PFAD
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[geometry,hip]'
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. Spatial selection uses a C++17 compiler on Linux or the configured WSL distribution on Windows. [Environment setup](docs/ENVIRONMENT.md) gives the study software versions and dependencies for the official reconstruction methods.

## Data and pretrained models

Download [UltraBones100k](https://huggingface.co/datasets/luohwu/UltraBones100k) and [UltraBonesHip](https://huggingface.co/datasets/luohwu/UltraBonesHip), then follow [data preparation](docs/DATA.md) to generate ultrasound feature archives.

The repository includes continuous-utility and hard-target models for all 19 outer folds, together with their geometric and spatial policies:

| Cohort | Continuous utility | Hard target |
|---|---|---|
| Hip: five specimens | [checkpoints/hip_utility](checkpoints/hip_utility) | [checkpoints/hip_hard](checkpoints/hip_hard) |
| Lower limb: 14 specimens | [checkpoints/lower_limb_utility](checkpoints/lower_limb_utility) | [checkpoints/lower_limb_hard](checkpoints/lower_limb_hard) |

Each fold directory names the excluded specimen. Select that specimen's checkpoint for the reported held-out evaluation.

The learned baselines of the [extended evaluation](docs/REPRODUCIBILITY.md#extended-evaluation) are included for the same folds:

| Cohort | Context MLP | PointNet++ | Without positional context |
|---|---|---|---|
| Hip | [checkpoints/hip_mlp_context](checkpoints/hip_mlp_context) | [checkpoints/hip_pointnet2](checkpoints/hip_pointnet2) | [checkpoints/hip_no_position](checkpoints/hip_no_position) |
| Lower limb | [checkpoints/lower_limb_mlp_context](checkpoints/lower_limb_mlp_context) | [checkpoints/lower_limb_pointnet2](checkpoints/lower_limb_pointnet2) | [checkpoints/lower_limb_no_position](checkpoints/lower_limb_no_position) |

## Reconstruct a bone surface

With a prepared Hip feature archive, run:

```bash
python scripts/infer_geometric_utility.py \
  --features results/pfad_hip/features/specimen00_left_femur.npz \
  --checkpoint checkpoints/hip_utility/specimen00/model.pt \
  --policy checkpoints/hip_utility/specimen00/geometric_policy.json \
  --spatial-policy checkpoints/hip_utility/specimen00/spatial_policy.json \
  --output outputs/specimen00_left_femur_utility.npz \
  --mesh outputs/specimen00_left_femur_utility.ply
```

The command predicts utility, selects observations and exports an open surface in the tracked coordinate system. Its inputs are the ultrasound feature archive, model and two policies. Use `--device cuda:0` for GPU prediction or the default CPU setting. On Windows, `--wsl-distribution` selects the distribution used by the spatial helper.

For lower-limb inference, use a feature archive from `results/first_arrival_refinement/rebuild_v2/features/` and the matching fold under `checkpoints/lower_limb_utility/`.

## Training, comparisons and figures

The [reproduction guide](docs/REPRODUCIBILITY.md) covers feature preparation, nested training, official UltraBoneUDF/FUNSR/RoCoSDF comparisons, tracking sensitivity and the [extended evaluation](docs/REPRODUCIBILITY.md#extended-evaluation). [Implementation details](docs/IMPLEMENTATION.md) describe the features, model, selection objective and theoretical bounds.

Figures and comparison tables can be generated directly from the packaged measurements:

```bash
python scripts/manuscript/tmi_heads_only/generate_geometric_selection_figures.py --saved
python scripts/manuscript/tmi_heads_only/generate_tracking_sensitivity.py --saved
```

Outputs are written to `results/paper_figures/`. Add `--tables-only` to the first command to export `methods.csv` and `paired_effects.csv`.

```text
checkpoints/       Trained models of every outer fold with their policies
configs/pfad/      Training, selection and comparison configurations
paper_results/     Case measurements, specimen statistics and support masks
scripts/           Preparation, training, inference, evaluation and plotting
src/               Reconstruction and learned-model implementation
docs/              Data, environment and reproduction guides
```

## Citation and licenses

The accompanying manuscript is *Geometric Utility Distillation for CT-Free Bone Surface Reconstruction From Tracked Ultrasound*. Software citation metadata is provided in [CITATION.cff](CITATION.cff).

PFAD code is released under the [MIT License](LICENSE). [NOTICE.md](NOTICE.md) credits UltraBones100k, UltraBonesHip, Set Transformer, PointNet++, UltraBoneUDF, FUNSR and RoCoSDF and identifies the licenses for dataset-derived material and third-party components.

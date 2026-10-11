# Data preparation

## Cohorts

| Dataset | Specimens | Anatomy cases | Anatomy groups | Local root |
|---|---:|---:|---|---|
| [UltraBones100k](https://huggingface.co/datasets/luohwu/UltraBones100k) | 14 | 42 | Foot, tibia, fibula | `data/UltraBones100k` |
| [UltraBonesHip](https://huggingface.co/datasets/luohwu/UltraBonesHip) | 5 | 15 | Left femur, right femur, pelvis | `data/public/UltraBonesHip` |

The study uses the released bone-response predictions and calibration for the lower limb, and the released response checkpoint and calibration for Hip. Tracking maps the detected image responses into specimen coordinates. Training and evaluation additionally use the released CT surfaces. [NOTICE.md](../NOTICE.md) provides dataset attribution and licenses.

## UltraBones100k

Download and extract the required masks, tracking records and CT meshes:

```bash
python scripts/prepare_ultrabones_subset.py --output-root data/UltraBones100k
```

Use repeated `--specimen` and `--anatomy` arguments to select a subset, for example `--specimen specimen01 --anatomy foot`. Preserve the released specimen, anatomy and record names. The preparation code discovers the available records for each case.

```text
data/UltraBones100k/
  specimen01/
    CT_bone_segmentations/
      foot.stl
      tibia.stl
      fibula.stl
    ultrasound_records/
      foot/
        record05/
          tracking.csv
          Labels_pred/
            <timestamp>_label_pred.png
```

Generate acquisition features and training targets:

```bash
python scripts/reproduce.py prepare --dataset-root data/UltraBones100k
```

The output root is `results/first_arrival_refinement/rebuild_v2/`, with ultrasound features in `features/` and CT-derived targets in `teacher_labels/`. To use a dataset stored elsewhere, pass `--dataset-root` or set `PFAD_DATA_ROOT`.

## UltraBonesHip

Download the [released dataset](https://huggingface.co/datasets/luohwu/UltraBonesHip) to `data/public/UltraBonesHip`. Preserve its `specimen00` through `specimen04` directories, CT segmentations, `poses.csv` files and `UltrasoundImages` folders.

Install the official segmentation utilities:

```bash
git clone https://github.com/luohwu/NeuralBoneReg-implementation third_party/NeuralBoneReg
```

Place the [released response checkpoint](https://huggingface.co/luohwu/UltraBones100k_segmentation/resolve/main/epoch_30_leave_12_out.pth) at `cache/models/epoch_30_leave_12_out.pth`. The dataset root, checkpoint and acquisition grouping are configured in `configs/pfad/ultrabones_hip.json`.

```bash
python scripts/run_pfad_hip.py prepare --device cuda:0
```

This command generates bone candidates and cross-sweep feature archives under `results/pfad_hip/features/`. It merges the released axial and coronal acquisitions into left-femur, right-femur and pelvis cases. Add `--specimen specimen00` to prepare one specimen.

## Inference inputs and specimen splits

Each feature archive contains tracked candidate positions, ray geometry, image confidence, sweep evidence and the requested anatomy. The standalone reconstruction command uses this archive with its model and policies, as shown in the [README](../README.md#reconstruct-a-bone-surface).

All anatomies of the held-out specimen are excluded from model training and policy selection. Lower-limb inner validation uses three specimen groups; Hip inner validation holds out each of the four outer-training specimens in turn. Training targets and policy criteria use CT geometry from these training specimens. The checkpoint records its anatomy order and specimen split.

# UltraBoneUDF comparisons

The adapter uses the official UltraBoneUDF implementation at commit `b345daee9b6f01b625c979748745cf026bc5a9e9`:

```bash
git clone https://github.com/luohwu/UltraBoneUDF.git third_party/UltraBoneUDF
git -C third_party/UltraBoneUDF checkout b345daee9b6f01b625c979748745cf026bc5a9e9
```

Follow that repository's installation instructions, including its CUDA extensions and DualMesh-UDF dependencies. The official network, loss, configuration, and 30,000 fitting iterations are retained. The PFAD adapter prepares the point inputs, invokes the official fitting pipeline and evaluates its meshes.

## Current geometric-utility comparisons

The manuscript compares UltraBoneUDF with acquisition-topology reconstruction using identical utility-selected observations. The cohort coordinators also cover raw and multihead Set Transformer inputs:

```bash
python scripts/run_pfad_utility_sota.py all
python scripts/run_pfad_utility_sota.py run-source
python scripts/run_pfad_utility_sota.py evaluate-source
```

Results are packaged in `paper_results/hip/official/` and `paper_results/lower_limb/official/`. See [the reproduction guide](REPRODUCIBILITY.md#official-reconstruction-comparisons) for environment configuration and support-gate settings.

## Earlier single-record support experiment

This configuration evaluates a post-hoc support gate on the first fibula record of each lower-limb specimen. For one specimen, export the frozen fibula predictions:

```bash
python scripts/run_ultraboneudf_downstream.py export \
  --prediction-archive results/first_arrival_refinement/rebuild_v2/selector_attentive_loocv/nested_policy/specimen01_fibula.npz \
  --output-root outputs/udf/specimen01_fibula
```

Select the first entry of `records` in the generated `manifest.json`. For specimen01, this is `record01`:

```bash
python scripts/run_ultraboneudf_downstream.py run-manifest \
  --manifest outputs/udf/specimen01_fibula/manifest.json \
  --run-root outputs/udf/specimen01_fibula/official_i30000_d9 \
  --method raw --record record01 --maxiter 30000 --mesh-depth 9
python scripts/run_ultraboneudf_downstream.py evaluate \
  --manifest outputs/udf/specimen01_fibula/manifest.json \
  --run-root outputs/udf/specimen01_fibula/official_i30000_d9 \
  --dataset-root data/UltraBones100k \
  --method raw --method support_gated_raw --record record01 \
  --support-radius-mm 2 \
  --output outputs/udf/specimen01_fibula/official_i30000_d9/evaluation_first_record_support_gate_2mm.json
```

Repeat the first-record selection for all 14 specimens before aggregation. This comparison measures the effect of a post-hoc PFAD support gate on the same fitted raw mesh.

The saved per-specimen measurements are included with the earlier study results in `paper_results/`.

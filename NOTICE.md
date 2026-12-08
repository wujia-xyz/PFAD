# Attribution and material licenses

## PFAD code

The original PFAD implementation, experiment adapters, and documentation are licensed under MIT. See `LICENSE`.

## Set Transformer

`src/pfad_tcsvt/models.py` adapts the Set Transformer attention implementation by Juho Lee and collaborators. The reference is https://github.com/juho-lee/set_transformer at commit `73432c640ac78140496d6738416c54d32c686d65`. Its MIT license is retained in `third_party/set_transformer/LICENSE`, and `modules.py` is included for the numerical fidelity check.

## PointNet++

`scripts/extended_evaluation/pointnet2_backend.py` adapts the PointNet++ semantic-segmentation model by Xu Yan (benny). The reference is https://github.com/yanx27/Pointnet_Pointnet2_pytorch at commit `eb64fe0b4c24055559cea26299cb485dcb43d8dd`. Its MIT license is retained in `third_party/pointnet2/LICENSE`, and `third_party/pointnet2/UPSTREAM.json` lists the adapted files.

## UltraBones100k and dataset-derived artifacts

The dataset belongs to its original authors and is distributed under Creative Commons Attribution 4.0: https://github.com/luohwu/UltraBones100k and https://creativecommons.org/licenses/by/4.0/ .

The released prediction archives derive from this dataset and are distributed with attribution under CC BY 4.0. The predictions contain PFAD processing of the upstream released response masks and tracked geometry. The method illustration uses the stored geometric-utility labels, ultrasound predictions and reconstructed surfaces. Dataset-derived material retains the dataset license.

Dataset citation: L. Wu et al., “UltraBones100k: A reliable automated labeling method and large-scale dataset for ultrasound-based bone surface extraction,” *Computers in Biology and Medicine*, vol. 194, 2025, article 110435.

## UltraBoneUDF

The optional downstream adapter invokes an independently downloaded UltraBoneUDF installation. Its official code and license are at https://github.com/luohwu/UltraBoneUDF . Install it from the official repository under its license.

## UltraBonesHip and FUNSR

UltraBonesHip belongs to its authors and is distributed under CC BY-NC 4.0 at https://huggingface.co/datasets/luohwu/UltraBonesHip . Cite L. Wu et al., “NeuralBoneReg: An instance-specific label-free point cloud-based method for multi-modal bone surface registration,” *Medical Image Analysis*, 2026, doi:10.1016/j.media.2026.104133, for this dataset.

The Hip adapter invokes separately downloaded NeuralBoneReg reconstruction utilities and FUNSR code. Their official sources are https://github.com/luohwu/NeuralBoneReg-implementation and https://github.com/chenhbo/FUNSR . Their original terms apply to the separately installed implementations and dataset-derived Hip artifacts.

## RoCoSDF

The optional RoCoSDF adapter invokes its independently installed networks and fitting code from https://github.com/chenhbo/RoCoSDF . Its original source and license remain with that project. The PFAD package supplies the observation grouping and experiment adapter.

# Study environments

The original study used PyTorch 2.11.0. Training and feature work used Python 3.13; geometric evaluation used Python 3.10 because of the available Open3D wheel. Python 3.10 can run the complete public workflow.

| Package | Training environment | Geometry environment |
|---|---:|---:|
| Python | 3.13 | 3.10.20 |
| PyTorch | 2.11.0+cu128 | 2.11.0 |
| NumPy | 2.4.3 | 2.1.3 |
| SciPy | 1.17.1 | 1.15.3 |
| pandas | 3.0.2 | 2.2.3 |
| scikit-image | 0.26.0 | 0.25.2 |
| trimesh | 4.12.2 | 5.1.0 |
| Pillow | 12.1.1 | 11.0.0 |
| Matplotlib | 3.10.8 | 3.10.0 |
| Open3D | — | 0.19.0 |

`pyproject.toml` specifies the package dependency ranges. The table records the software used for training and geometric evaluation.

Install the appropriate PyTorch CPU or CUDA build before PFAD when controlling accelerator dependencies. The model checks run on CPU. Full nested training benefits from a CUDA device; geometric evaluation is largely CPU work.

For UltraBoneUDF fitting and meshing, follow the official project's installation instructions and use the reference version in [ULTRABONEUDF.md](ULTRABONEUDF.md).

The Hip study used Python 3.13, PyTorch 2.11 with CUDA 12.8, Open3D 0.20, and segmentation-models-pytorch 0.3.3 for candidate processing, student training, and evaluation. Official implicit fitting ran under Python 3.10.20 and PyTorch 2.11 with CUDA 13.0 on an RTX4090. It additionally requires the official Chamfer-distance and DualMesh-UDF extensions. Build the CUDA extensions for the GPU used for fitting.

The [extended evaluation](REPRODUCIBILITY.md#extended-evaluation) ran under Python 3.10.20 and PyTorch 2.11 with CUDA 13.0 on an RTX 5090. Its PointNet++ backend is pure PyTorch and needs no compiled extension.

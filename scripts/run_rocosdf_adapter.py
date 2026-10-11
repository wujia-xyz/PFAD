"""Released RoCoSDF networks/losses with bounded-memory preprocessing.

Two directions share an input-only world transform. Nearest-neighbor queries
are exact; fused samples follow the released iterative acceptance procedure.
No CT or target mesh is opened during any fitting phase.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def process_cloud(self, data_dir, dataname):
    destination = Path(data_dir) / (dataname + ".pt")
    if destination.exists():
        return
    import open3d as o3d
    raw = np.asarray(trimesh.load(Path(data_dir) / (dataname + ".ply")).vertices)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(raw))
    if len(raw) > 20000:
        points = np.concatenate((np.asarray(cloud.farthest_point_down_sample(5000).points),
                                 np.asarray(cloud.farthest_point_down_sample(15000).points)))
    else:
        points = raw
    if len(points) < 50:
        raise ValueError("A scan direction has fewer than 50 observations")
    tensor = torch.from_numpy(points.astype(np.float32)).cuda()
    tree = cKDTree(points.astype(np.float32))
    std = tree.query(points.astype(np.float32), k=50, workers=8)[0][:, -1].astype(np.float32)
    local = tensor[:, None, :] + torch.randn((len(points), 20, 3), device="cuda") * torch.from_numpy(std).cuda()[:, None, None]
    grids = []
    for extent, count in ((0.5, 70), (1.0, 50)):
        coordinates = np.linspace(-extent, extent, count)
        grids.append(np.column_stack([x.ravel() for x in np.meshgrid(coordinates, coordinates, coordinates)]))
    grid = torch.from_numpy(np.concatenate(grids).astype(np.float32)).cuda()
    queries = torch.cat((local.reshape(-1, 3), grid[torch.randperm(len(grid), device="cuda")[:30000]]))
    index = tree.query(queries.detach().cpu().numpy(), workers=8)[1]
    near = tensor[torch.from_numpy(index).cuda()]
    temporary = destination.with_suffix(".pt.part")
    torch.save({"pointcloud": tensor.cpu(), "query_points": queries.cpu(), "sample_near": near.cpu()}, temporary)
    temporary.replace(destination)
    print(f"Prepared {dataname}: {len(points)} points, {len(queries)} queries", flush=True)


def make_sampler(runner, sampler_class, destination: Path):
    sample_path = destination / "fused_samples.pt"
    if not sample_path.exists():
        coordinates = [np.linspace(-extent, extent, 120) for extent in (0.5, 1.0)]
        grid = np.concatenate([np.column_stack([x.ravel() for x in np.meshgrid(c, c, c)]) for c in coordinates]).astype(np.float32)
        grid = torch.from_numpy(grid).cuda()
        grid = grid[torch.randperm(len(grid), device="cuda")[:200000]]
        with torch.no_grad():
            sdf = torch.cat([torch.maximum(runner.sdf_network.sdf(points), runner.sdf_network2.sdf(points))
                             for points in grid.split(8192)])
            weight = (torch.exp(-sdf[:, 0].square() / (2 * 0.01 ** 2)) / np.sqrt(2 * np.pi * 0.01)).clamp(max=1)
            if not torch.isfinite(weight).all() or float(weight.sum()) == 0:
                raise ValueError("The released fused field has no finite near-surface sampling mass")
            # The release repeatedly filters the surviving pool, rather than
            # resampling a fixed proposal. Retain that law; cached field values
            # avoid rebuilding the same network graph at every acceptance step.
            active = torch.arange(len(grid), device="cuda")
            accepted, accumulated, replenishments = [], 0, 0
            while accumulated < 150000:
                active = active[torch.rand((len(active),), device="cuda") < weight[active]]
                if not len(active):
                    # An empty survivor pool makes the released loop permanent.
                    # Replenish only for this exceptional case, preserving its
                    # Gaussian acceptance rule and required sample count.
                    active = torch.arange(len(grid), device="cuda")
                    replenishments += 1
                    if replenishments > 100:
                        raise RuntimeError("RoCoSDF acceptance repeatedly exhausted its proposal pool")
                    continue
                accepted.append(active)
                accumulated += len(active)
            accepted = torch.cat(accepted)
            near = accepted[torch.randperm(len(accepted), device="cuda")[:150000]]
        temporary = sample_path.with_suffix(".pt.part")
        torch.save({"query_points": torch.cat((grid, grid[near])).cpu(),
                    "query_points_sdf": torch.cat((sdf, sdf[near])).cpu(),
                    "acceptance_pool_replenishments": replenishments}, temporary)
        temporary.replace(sample_path)
    data = torch.load(sample_path, map_location="cpu", weights_only=False)
    sampler = sampler_class.__new__(sampler_class)
    sampler.device = torch.device("cuda")
    sampler.sample = data["query_points"].cuda()
    sampler.sample_sdf = data["query_points_sdf"].cuda()
    sampler.sample_points_num = len(sampler.sample) - 1
    return sampler


def phase_objects(runner, phase: int):
    suffix = "" if phase == 1 else str(phase)
    return getattr(runner, "sdf_network" + suffix), getattr(runner, "optimizer" + suffix), "iter_step" + suffix


def extract_saved_fields(inputs: Path, output: Path, fields: list[str]) -> None:
    """Extract new diagnostic fields from completed phases without fitting."""
    result=json.loads((output/"run.json").read_text(encoding="utf-8"))
    if result["status"]!="complete":
        raise ValueError("Saved-field diagnostics require a completed RoCoSDF fit")
    pending=[field for field in fields if not (output/("field_"+field+".obj")).exists()]
    if not pending:
        return
    sys.path.insert(0,str(ROOT/"third_party/RoCoSDF"))
    from models.model import RoCoSDFNetwork
    from pyhocon import ConfigFactory
    import mcubes
    conf=ConfigFactory.parse_file(str(output/"fit.conf"))
    models={}
    directions=set()
    for field in pending:
        directions.update(("axial","coronal") if field=="csg_max" else (field,))
    for direction in sorted(directions):
        phase=1 if direction=="axial" else 2
        saved=torch.load(output/f"phase{phase}.pt",map_location="cpu",weights_only=False)
        if saved["iteration"]!=result["iterations_per_phase"]:
            raise ValueError(f"Incomplete saved {direction} phase")
        network=RoCoSDFNetwork(**conf["model.sdf_network"]).cuda()
        network.load_state_dict(saved["state_dict"])
        network.eval()
        models[direction]=network
    resolution=int(result["resolution"])
    arrays={field:np.empty(resolution**3,dtype=np.float32) for field in pending}
    with torch.no_grad():
        for start in range(0,resolution**3,65536):
            index=np.arange(start,min(start+65536,resolution**3),dtype=np.int64)
            coordinates=np.column_stack((index//resolution**2,(index//resolution)%resolution,index%resolution))
            points=torch.from_numpy((coordinates*(2/(resolution-1))-1).astype(np.float32)).cuda()
            values={direction:network.sdf(points).squeeze() for direction,network in models.items()}
            for field in pending:
                value=torch.maximum(values["axial"],values["coronal"]) if field=="csg_max" else values[field]
                arrays[field][start:start+len(index)]=-value.cpu().numpy()
    normalization=json.loads((inputs/"normalization.json").read_text(encoding="utf-8"))
    for field,array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite saved {field} field")
        vertices,faces=mcubes.marching_cubes(array.reshape((resolution,)*3),0.0)
        vertices=(vertices*(2/(resolution-1))-1)*normalization["scale_mm"]+normalization["center_mm"]
        mesh=trimesh.Trimesh(vertices,faces,process=False)
        mesh.export(output/("field_"+field+".obj"))
        print(f"Saved-field extraction {field}: {len(vertices)} vertices, {len(faces)} faces; no fitting",flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--extract-fields", nargs="+", choices=("axial","coronal","csg_max"))
    args = parser.parse_args()
    inputs, output = Path(args.input_dir), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "run.json"
    if args.extract_fields:
        torch.cuda.set_device(args.gpu)
        torch.set_num_threads(8)
        extract_saved_fields(inputs,output,args.extract_fields)
        return
    if result_path.exists() and json.loads(result_path.read_text())["status"] == "complete":
        print(f"Reusing completed {result_path}", flush=True)
        return
    torch.cuda.set_device(args.gpu)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(8)
    torch.set_default_device("cuda")
    sys.path.insert(0, str(ROOT / "third_party/RoCoSDF"))
    import runRoCoSDF as official
    from models.datasetRoCo import DatasetRoCo
    from models.sdfSampler import SDFSampler
    DatasetRoCo.process_data = process_cloud
    original_train_data = DatasetRoCo.train_data

    def train_small_direction(self, batch_size):
        population = self.sample_points_num // 10
        if population >= batch_size:
            return original_train_data(self, batch_size)
        if not population:
            raise ValueError("A scan direction has no stratified training queries")
        # Preserve the released ten-stratum rule and its uniform expected loss
        # when a selected sparse direction cannot fill a batch without repeats.
        coarse = np.random.choice(10, 1)
        fine = np.random.choice(population, batch_size, replace=True)
        index = fine * 10 + coarse
        return self.point[index], self.sample[index], self.point_gt

    DatasetRoCo.train_data = train_small_direction
    conf_text = (ROOT / "third_party/RoCoSDF/confs/conf.conf").read_text()
    from pyhocon import ConfigFactory
    conf = ConfigFactory.parse_string(conf_text)
    conf.put("general.base_exp_dir", str(output / "phases") + "/")
    for key in ("dataset", "dataset2"):
        conf.put(key + ".data_dir", str(inputs) + "/")
    conf.put("train.maxiter", args.iterations)
    conf.put("train.val_freq", args.iterations + 1)
    conf.put("train.report_freq", 2500)
    conf_path = output / "fit.conf"
    conf_path.write_text(__import__("pyhocon").HOCONConverter.to_hocon(conf))
    namespace = SimpleNamespace(dir="axial", dir2="coronal", dir3="refined", dataname="axial", dataname2="coronal", gpu=args.gpu)
    runner = official.Runner(namespace, str(conf_path), "train")
    starts = {}
    original_schedule = runner.update_learning_rate_np
    runner.update_learning_rate_np = lambda iteration, netNumber=1: original_schedule(iteration + starts.get(netNumber, 0), netNumber)

    def save_checkpoint(netNumber=1):
        model, optimizer, iteration_key = phase_objects(runner, netNumber)
        checkpoint = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "iteration": getattr(runner, iteration_key), "numpy_rng": np.random.get_state(),
                      "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
        if netNumber != 3:
            suffix = "" if netNumber == 1 else "2"
            checkpoint.update(discriminator=getattr(runner, "discriminator" + suffix).state_dict(),
                              discriminator_optimizer=getattr(runner, "dis_optimizer" + suffix).state_dict())
        path = output / (f"phase{netNumber}.pt")
        temporary = path.with_suffix(".pt.part")
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    runner.save_checkpoint = save_checkpoint
    for phase in (1, 2, 3):
        model, optimizer, iteration_key = phase_objects(runner, phase)
        path = output / (f"phase{phase}.pt")
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["state_dict"])
            optimizer.load_state_dict(saved["optimizer"])
            setattr(runner, iteration_key, saved["iteration"])
            np.random.set_state(saved["numpy_rng"])
            torch.set_rng_state(saved["torch_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            if phase != 3:
                suffix = "" if phase == 1 else "2"
                getattr(runner, "discriminator" + suffix).load_state_dict(saved["discriminator"])
                getattr(runner, "dis_optimizer" + suffix).load_state_dict(saved["discriminator_optimizer"])
        starts[phase] = getattr(runner, iteration_key)
        if starts[phase] >= args.iterations:
            continue
        if phase == 3:
            runner.dataset_roco3 = make_sampler(runner, SDFSampler, output)
        print(f"RoCoSDF phase {phase}: {starts[phase]}/{args.iterations}", flush=True)
        getattr(runner, f"train{phase}")()
        save_checkpoint(phase)
    import mcubes
    resolution = 256
    field = np.empty(resolution ** 3, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(field), 65536):
            index = np.arange(start, min(start + 65536, len(field)), dtype=np.int64)
            coordinates = np.column_stack((index // resolution ** 2, (index // resolution) % resolution, index % resolution))
            points = torch.from_numpy((coordinates * (2 / (resolution - 1)) - 1).astype(np.float32)).cuda()
            field[start:start + len(index)] = -runner.sdf_network3.sdf(points).squeeze().cpu().numpy()
    vertices, faces = mcubes.marching_cubes(field.reshape((resolution,) * 3), 0.0)
    if not len(faces):
        raise ValueError("RoCoSDF returned an empty refined zero-level surface")
    normalization = json.loads((inputs / "normalization.json").read_text())
    vertices = ((vertices * (2 / (resolution - 1)) - 1) * normalization["scale_mm"] + normalization["center_mm"])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.export(output / "mesh.obj")
    write_json(result_path, {"status": "complete", "method": "official_RoCoSDF", "iterations_per_phase": args.iterations,
                "CT_used_during_fit": False, "seed": args.seed, "vertices": len(vertices), "faces": len(faces),
                "normalization": normalization, "sampling": "released FPS/local50NN Gaussian and iterative fused acceptance; exact nearest neighbours; empty pool replenished only if needed",
                "small_direction_sampling": "ten released strata; replacement only if a stratum has fewer queries than the fixed 5000-query batch",
                "loss": "released two self-supervised fields and CSG maximum field refinement", "resolution": resolution})


if __name__ == "__main__":
    main()

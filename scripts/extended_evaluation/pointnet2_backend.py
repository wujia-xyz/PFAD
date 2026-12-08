"""PointNet++ (SSG semantic segmentation) backend for learned_scorers.py.

Model code copied from https://github.com/yanx27/Pointnet_Pointnet2_pytorch, commit
eb64fe0b4c24055559cea26299cb485dcb43d8dd (MIT), files models/pointnet2_sem_seg.py and
models/pointnet2_utils.py. Pure PyTorch, no CUDA extensions. Changes, all marked "PFAD":
  * sa1 input channels 9+3 -> 10+3 (xyz + 7 features: confidence, beam xyz, anatomy one-hot);
  * final conv outputs one logit per point; log_softmax removed (soft BCE on logits).
Ball-query radii (0.1/0.2/0.4/0.8), npoints (1024/256/64/16), nsample 32, dropout 0.5 are the
implementation defaults.

Training: per epoch 8 random groups of 8192 points from every training case,
random scaling U(0.9, 1.1) and xyz jitter N(0, 0.01), AdamW 1e-3 / 1e-4, cosine annealing,
60 epochs, batch 16, soft BCE against the same clipped 8-mm target. Every training case
contributes the same number of points per epoch, so plain point means give equal case weights.
Inference: three random partitions of all candidates into 8192-point groups (last group padded
by resampling), one prediction per point per partition, probabilities averaged.
"""
from __future__ import annotations

import gc
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as c

GROUP = 8192
GROUPS_PER_CASE = 8
EPOCHS = 60
BATCH = 16


# ----------------------------- copied from yanx27 pointnet2_utils.py -----------------------------

def square_distance(src, dst):
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points, idx):
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


def farthest_point_sample(xyz, npoint):
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def query_ball_point(radius, nsample, xyz, new_xyz):
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


def sample_and_group(npoint, radius, nsample, xyz, points):
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint)
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx)
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)
    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
    else:
        new_points = grouped_xyz_norm
    return new_xyz, new_points


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        self.mlp_convs, self.mlp_bns = nn.ModuleList(), nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)
        new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)
        new_points = new_points.permute(0, 3, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            new_points = F.relu(self.mlp_bns[i](conv(new_points)))
        new_points = torch.max(new_points, 2)[0]
        return new_xyz.permute(0, 2, 1), new_points


class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs, self.mlp_bns = nn.ModuleList(), nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        xyz1, xyz2 = xyz1.permute(0, 2, 1), xyz2.permute(0, 2, 1)
        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape
        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]
            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)
        if points1 is not None:
            new_points = torch.cat([points1.permute(0, 2, 1), interpolated_points], dim=-1)
        else:
            new_points = interpolated_points
        new_points = new_points.permute(0, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            new_points = F.relu(self.mlp_bns[i](conv(new_points)))
        return new_points


# ----------------------------- copied from yanx27 pointnet2_sem_seg.py -----------------------------

class PointNet2SemSeg(nn.Module):
    def __init__(self, in_features: int = 10):
        super().__init__()
        self.sa1 = PointNetSetAbstraction(1024, 0.1, 32, in_features + 3, [32, 32, 64], False)  # PFAD: 9 -> 10 inputs
        self.sa2 = PointNetSetAbstraction(256, 0.2, 32, 64 + 3, [64, 64, 128], False)
        self.sa3 = PointNetSetAbstraction(64, 0.4, 32, 128 + 3, [128, 128, 256], False)
        self.sa4 = PointNetSetAbstraction(16, 0.8, 32, 256 + 3, [256, 256, 512], False)
        self.fp4 = PointNetFeaturePropagation(768, [256, 256])
        self.fp3 = PointNetFeaturePropagation(384, [256, 256])
        self.fp2 = PointNetFeaturePropagation(320, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, 1, 1)  # PFAD: one logit per point

    def forward(self, xyz):
        l0_points = xyz
        l0_xyz = xyz[:, :3, :]
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)
        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)
        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        return self.conv2(x)[:, 0, :]  # PFAD: logits [B, N]; no log_softmax


# ----------------------------- data -----------------------------

def point_features(cfg: dict, path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as feature:
        points = feature["ray_origins_mm"].astype(np.float64) + feature["ray_depths_mm"].astype(np.float64)[:, None] * feature["ray_directions"].astype(np.float64)
        centre = np.median(points, axis=0)
        scale = np.maximum(np.percentile(points, 90, axis=0) - np.percentile(points, 10, axis=0), 1.0)
        xyz = (points - centre) / scale  # same centring/scaling as task_x/y/z, no clipping
        anatomy = np.zeros((len(points), 3), dtype=np.float32)
        anatomy[:, cfg["anatomies"].index(str(feature["anatomy"]))] = 1.0
        matrix = np.column_stack([xyz, feature["ray_confidence"], feature["ray_directions"], anatomy]).astype(np.float32)
        counts = feature["counts"].astype(np.int64)
    return matrix, counts


def load_target(cfg: dict, settings: dict, method: str, path: Path) -> np.ndarray:
    with np.load(c.hip.teacher_path(cfg, path)) as teacher:
        d = teacher["target_surface_distance_mm"]
    if not np.isfinite(d).all():
        raise ValueError(f"Nonfinite teacher distance: {path.name}")
    d = np.clip(d, 0, settings["distance_cap_mm"])
    return np.minimum(d / settings["target_distance_caps_mm"][method], 1.0).astype(np.float32)


def fit(cfg: dict, settings: dict, study: Path, held_out: str, method: str, device: torch.device, training: list[str]):
    output = study / "checkpoints" / held_out / (method + ".pt")
    epochs = settings["method_epochs"][method]
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    model = PointNet2SemSeg().to(device)
    model.checkpoint_path = str(output)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    completed, history = 0, []
    if output.exists():
        saved = torch.load(output, map_location="cpu", weights_only=False)
        if saved["training_specimens"] != training or saved["method"] != method:
            raise ValueError("Checkpoint belongs to a different split")
        model.load_state_dict(saved["state_dict"])
        completed, history = saved["epoch"], saved["history"]
        if completed >= epochs:
            return model.eval()
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        rng.bit_generator.state = saved["numpy_rng"]
    paths = c.hip.hip_feature_paths(cfg, training)
    data = []
    for path in paths:
        features, _ = point_features(cfg, path)
        data.append((torch.from_numpy(features).to(device), torch.from_numpy(load_target(cfg, settings, method, path)).to(device)))
    started = time.time()
    for epoch in range(completed + 1, epochs + 1):
        model.train()
        groups = [(case, rng.choice(len(data[case][0]), GROUP, replace=len(data[case][0]) < GROUP))
                  for case in range(len(data)) for _ in range(GROUPS_PER_CASE)]
        order = rng.permutation(len(groups))
        accumulated, seen = 0.0, 0
        for start in range(0, len(order), BATCH):
            chosen = [groups[i] for i in order[start:start + BATCH]]
            x = torch.stack([data[case][0][torch.from_numpy(index).to(device)] for case, index in chosen])
            t = torch.stack([data[case][1][torch.from_numpy(index).to(device)] for case, index in chosen])
            scale = torch.empty(len(chosen), 1, 1, device=device).uniform_(0.9, 1.1)
            x = x.clone()
            x[:, :, :3] = x[:, :, :3] * scale + torch.randn_like(x[:, :, :3]) * 0.01
            logits = model(x.permute(0, 2, 1))
            loss = F.binary_cross_entropy_with_logits(logits, t)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite PointNet++ loss: {held_out}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            accumulated += float(loss.detach()) * len(chosen)
            seen += len(chosen)
        scheduler.step()
        history.append(accumulated / seen)
        print(f"Train {held_out}/{method}: epoch {epoch}/{epochs}, loss {history[-1]:.6f}, {time.time() - started:.0f}s", flush=True)
        if epoch % 10 == 0 or epoch == epochs:
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".pt.part")
            torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "epoch": epoch, "history": history, "training_specimens": training, "method": method,
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "numpy_rng": rng.bit_generator.state,
                        "parameters": sum(p.numel() for p in model.parameters()), "inference_uses_CT": False,
                        "source": "yanx27/Pointnet_Pointnet2_pytorch@eb64fe0b4c24055559cea26299cb485dcb43d8dd"}, temporary)
            temporary.replace(output)
            c.hip.write_json(output.with_suffix(".loss.json"), {"epoch_loss": history})
    del data
    gc.collect()
    return model.eval()


@torch.no_grad()
def probability(cfg: dict, settings: dict, method: str, path: Path, model, device: torch.device) -> tuple[dict, np.ndarray]:
    features, counts = point_features(cfg, path)
    n = len(features)
    x_all = torch.from_numpy(features).to(device)
    rng = np.random.default_rng(settings["seed"] + int.from_bytes(path.stem.encode(), "little") % 100003)
    total = np.zeros(n, dtype=np.float64)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.time()
    for _ in range(3):
        order = rng.permutation(n)
        groups = math.ceil(n / GROUP)
        pad = groups * GROUP - n
        index = np.concatenate([order, rng.choice(n, pad, replace=True)]) if pad else order
        index = index.reshape(groups, GROUP)
        result = np.empty(groups * GROUP, dtype=np.float64)
        for start in range(0, groups, BATCH):
            batch = torch.from_numpy(index[start:start + BATCH].ravel()).to(device)
            x = x_all[batch].view(-1, GROUP, features.shape[1])
            result[start * GROUP:(start * GROUP + x.shape[0] * GROUP)] = torch.sigmoid(model(x.permute(0, 2, 1))).double().cpu().numpy().ravel()
        flat = index.ravel()
        total[flat[:n]] += result[:n]  # every candidate appears exactly once among the first n slots
    if device.type == "cuda":
        torch.cuda.synchronize()
    model.last_inference_seconds = time.time() - started
    return {"counts": counts}, (total / 3.0).astype(np.float32)[:, None]

#!/usr/bin/env python3
"""
End-to-end toy training script for Temporal Gaussian Splatting (TGS).
Creates a synthetic orbiting-blob dataset, trains a `GaussianSplatModel`
with an attached `NeuralCorrespondenceField`, and dumps PNG + JSON
assets for an ablation "frame 120".

Run from repo root or the code/ directory. The script appends its
parent directory to sys.path so imports work when executed from here.
"""

import os
import sys
import math
import json
from pathlib import Path
from typing import List, Dict

# Ensure `code` directory modules importable when running from repo root
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from neural_gaussian_splats import GaussianSplatModel
from neural_correspondence import NeuralCorrespondenceField


def make_orbit_dataset(
    num_frames: int = 180,
    height: int = 128,
    width: int = 256,
    focal_length: float = 200.0,
    radius: float = 0.3,
    depth: float = 1.5,
    sigma_px: float = 5.0,
    device: torch.device = torch.device("cpu"),
) -> List[Dict]:
    """Create a toy dynamic dataset: a single bright Gaussian blob orbiting in 3D.

    Returns a list of samples, each a dict containing time, camera, and gt_rgb tensor.
    """
    ys = torch.arange(height, device=device).float()
    xs = torch.arange(width, device=device).float()
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    dataset = []
    cam_pos = torch.zeros(3, device=device)
    cam_mat = torch.eye(4, device=device)

    for t_idx in range(num_frames):
        t_norm = t_idx / max(1, num_frames - 1)
        angle = 2.0 * math.pi * t_norm
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = depth

        x_proj = focal_length * x / z + width / 2.0
        y_proj = focal_length * y / z + height / 2.0

        dist2 = (xx - x_proj) ** 2 + (yy - y_proj) ** 2
        blob = torch.exp(-dist2 / (2.0 * sigma_px ** 2))
        blob = blob / blob.max().clamp(min=1e-6)
        gt_rgb = blob.unsqueeze(-1).repeat(1, 1, 3)

        dataset.append(
            {
                "time": float(t_norm),
                "frame_index": int(t_idx),
                "camera_position": cam_pos.clone(),
                "camera_matrix": cam_mat.clone(),
                "gt_rgb": gt_rgb,
                "height": height,
                "width": width,
                "focal_length": float(focal_length),
            }
        )

    return dataset


def temporal_smoothness(
    motion_t: torch.Tensor,
    motion_tp1: torch.Tensor,
    conf_t: torch.Tensor,
    conf_tp1: torch.Tensor,
    tau: float = 0.2,
    lambda_conf: float = 0.1,
) -> torch.Tensor:
    """Simple temporal regularizer on NCF outputs."""
    device = motion_t.device if motion_t is not None else (
        conf_t.device if conf_t is not None else torch.device("cpu")
    )

    if motion_t is None or motion_tp1 is None or conf_t is None or conf_tp1 is None:
        return torch.zeros((), device=device)

    N = min(motion_t.shape[0], motion_tp1.shape[0])
    if N == 0:
        return torch.zeros((), device=device)

    mt = motion_t[:N]
    mtp1 = motion_tp1[:N]
    ct = conf_t[:N]
    ctp1 = conf_tp1[:N]

    motion_term = F.mse_loss(mtp1, mt)
    conf_smooth = F.mse_loss(ctp1, ct)
    conf_floor = (F.relu(tau - ct).mean() + F.relu(tau - ctp1).mean())

    return motion_term + lambda_conf * (conf_smooth + conf_floor)


def save_png_tensor(img_tensor: torch.Tensor, path: str):
    arr = img_tensor.detach().clamp(0.0, 1.0).cpu().numpy()
    arr8 = (arr * 255.0).astype('uint8')
    img = Image.fromarray(arr8)
    img.save(path)


def train_tgs_toy(
    out_dir: str = "tgs_toy_outputs",
    num_gaussians: int = 1024,
    feature_dim: int = 16,
    num_frames: int = 180,
    image_height: int = 128,
    image_width: int = 256,
    focal_length: float = 200.0,
    num_iters: int = 400,
    batch_timesteps: int = 2,
    lambda_temp: float = 0.1,
    device: torch.device = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    dataset = make_orbit_dataset(
        num_frames=num_frames,
        height=image_height,
        width=image_width,
        focal_length=focal_length,
        device=device,
    )

    model = GaussianSplatModel(
        num_gaussians=num_gaussians,
        feature_dim=feature_dim,
        color_dim=3,
        adaptive_density=False,
        device=device,
        backend='python',
    )

    # Attach trainable NCF using the implemented API
    model.enable_ncf(
        ncf_module=NeuralCorrespondenceField,
        ncf_kwargs={
            "pos_freqs": 6,
            "time_freqs": 4,
            "hidden_dim": 128,
            "num_layers": 4,
            "use_attention": False,
        },
    )

    # Build optimizer for both model and NCF
    params = list(model.parameters())
    if getattr(model, 'ncf', None) is not None:
        params += list(model.ncf.parameters())

    # Deduplicate parameters (avoid PyTorch optimizer duplicate-parameter warning)
    unique_params = list({id(p): p for p in params}.values())
    optimizer = torch.optim.Adam(unique_params, lr=1e-3)

    # Training loop
    for it in range(1, num_iters + 1):
        model.train()
        optimizer.zero_grad()

        # sample random adjacent pair
        t0 = np.random.randint(0, num_frames - 1)
        t1 = t0 + 1
        s0 = dataset[t0]
        s1 = dataset[t1]

        out0 = model.render_image(
            camera_position=s0["camera_position"].to(device),
            camera_matrix=s0["camera_matrix"].to(device),
            width=image_width,
            height=image_height,
            focal_length=focal_length,
            time=float(s0["time"]),
        )
        out1 = model.render_image(
            camera_position=s1["camera_position"].to(device),
            camera_matrix=s1["camera_matrix"].to(device),
            width=image_width,
            height=image_height,
            focal_length=focal_length,
            time=float(s1["time"]),
        )

        pred0 = out0["rgb"]
        pred1 = out1["rgb"]

        gt0 = s0["gt_rgb"].to(device)
        gt1 = s1["gt_rgb"].to(device)

        L_img = 0.5 * (F.l1_loss(pred0, gt0) + F.l1_loss(pred1, gt1))

        mv0 = out0.get("motion_vectors", None)
        mv1 = out1.get("motion_vectors", None)
        c0 = out0.get("ncf_confidence", None)
        c1 = out1.get("ncf_confidence", None)

        L_temp = temporal_smoothness(mv0, mv1, c0, c1)

        loss = L_img + lambda_temp * L_temp

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if it % 50 == 0 or it == 1:
            print(f"iter {it}/{num_iters}: L_img={L_img.item():.6f} L_temp={L_temp.item():.6f} total={loss.item():.6f}")
            # save preview images for current iteration
            with torch.no_grad():
                # pick a mid-sequence frame to preview
                mid_idx = min(120, num_frames - 1)
                sample = dataset[mid_idx]
                out_full = model.render_image(
                    camera_position=sample["camera_position"].to(device),
                    camera_matrix=sample["camera_matrix"].to(device),
                    width=image_width,
                    height=image_height,
                    focal_length=focal_length,
                    time=float(sample["time"]),
                )
                preview = out_full["rgb"]
                save_png_tensor(preview, str(out_dir / "figures" / f"preview_iter{it}_frame{mid_idx}.png"))

    # Dump ablation assets for frame 120
    model.eval()
    with torch.no_grad():
        target_frame = min(120, num_frames - 1)
        sample = dataset[target_frame]

        out_tgs = model.render_image(
            camera_position=sample["camera_position"].to(device),
            camera_matrix=sample["camera_matrix"].to(device),
            width=image_width,
            height=image_height,
            focal_length=focal_length,
            time=float(sample["time"]),
            gate_confidence=True,
        )
        pred_tgs = out_tgs["rgb"]
        # Ablation: NCF warping but NO confidence gating
        out_no_gate = model.render_image(
            camera_position=sample["camera_position"].to(device),
            camera_matrix=sample["camera_matrix"].to(device),
            width=image_width,
            height=image_height,
            focal_length=focal_length,
            time=float(sample["time"]),
            gate_confidence=False,
        )
        pred_no_gate = out_no_gate["rgb"]

        out_base = model.render_image(
            camera_position=sample["camera_position"].to(device),
            camera_matrix=sample["camera_matrix"].to(device),
            width=image_width,
            height=image_height,
            focal_length=focal_length,
            time=None,
        )
        pred_base = out_base["rgb"]

        gt = sample["gt_rgb"].to(device)

        gt_path = str(out_dir / "ablation_frame120_gt.png")
        tgs_path = str(out_dir / "ablation_frame120_tgs.png")
        no_gate_path = str(out_dir / "ablation_frame120_no_gate.png")
        base_path = str(out_dir / "ablation_frame120_no_ncf.png")

        save_png_tensor(gt, gt_path)
        save_png_tensor(pred_tgs, tgs_path)
        save_png_tensor(pred_no_gate, no_gate_path)
        save_png_tensor(pred_base, base_path)

        l1_tgs = F.l1_loss(pred_tgs, gt).item()
        l1_no_gate = F.l1_loss(pred_no_gate, gt).item()
        l1_base = F.l1_loss(pred_base, gt).item()

        meta = {
            "frame_index": int(target_frame),
            "time": float(sample["time"]),
            "image_height": int(image_height),
            "image_width": int(image_width),
            "variants": {
                "ground_truth": {"path": gt_path},
                "tgs_full": {"path": tgs_path, "l1_error": float(l1_tgs)},
                "no_gate": {"path": no_gate_path, "l1_error": float(l1_no_gate)},
                "no_ncf": {"path": base_path, "l1_error": float(l1_base)},
            },
        }

        json_path = str(out_dir / "ablation_frame120_meta.json")
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=2)

        print(f"Saved ablation assets to: {out_dir}")
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    train_tgs_toy()

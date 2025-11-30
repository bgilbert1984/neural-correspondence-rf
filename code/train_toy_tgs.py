#!/usr/bin/env python3
"""
Tiny training script (toy) for Temporal Gaussian Splatting with NCF.
Generates a synthetic dynamic scene (orbiting blob), creates a GT model
with an analytic NCF, and trains a fresh model+NCF to reconstruct two
frames using photometric + temporal smoothness losses.

Outputs:
 - figures/toy_gt_t{:.2f}.png (ground-truth frames)
 - figures/toy_pred_iter{iter}_t{:.2f}.png (pred frames during training)
 - results/toy_run.json (summary)

Run from repository root:
python3 code/train_toy_tgs.py
"""

import os
import sys
import json
import time
from pathlib import Path

# Make sure local `code` modules are importable
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(SCRIPT_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

from neural_gaussian_splats import GaussianSplatModel
from neural_correspondence import NeuralCorrespondenceField

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Ground-truth analytic NCF ---
class GTNCF(nn.Module):
    """Analytic ground-truth motion: small circular/orbital displacement."""
    def __init__(self, amplitude: float = 0.3, freq: float = 1.0):
        super().__init__()
        self.amplitude = float(amplitude)
        self.freq = float(freq)

    def forward(self, positions: torch.Tensor, times: torch.Tensor):
        # positions: (N,3), times: (N,1) or (N,)
        if times.dim() == 2 and times.shape[1] == 1:
            t = times[:, 0]
        elif times.dim() == 1:
            t = times
        else:
            t = times.view(-1)

        # motion: small rotation around Y-axis combined with vertical bob
        # compute angle per sample
        # center of positions
        center = positions.mean(dim=0, keepdim=True)
        rel = positions - center
        angles = (self.freq * 2.0 * np.pi * t).unsqueeze(-1)  # (N,1)

        sin = torch.sin(angles)
        cos = torch.cos(angles)

        # orbital displacement in x-z plane
        dx = self.amplitude * (rel[:, 2:3] * 0.0 + sin)
        dz = self.amplitude * (cos - 1.0)
        dy = 0.05 * torch.sin(2.0 * angles).squeeze(-1)

        motion = torch.cat([dx, dy.unsqueeze(-1), dz], dim=1)
        confidence = torch.ones(positions.shape[0], 1, device=positions.device)
        return {"motion_vector": motion, "confidence": confidence}


# --- Utilities ---

def save_image_from_tensor(tensor, path):
    # tensor: H x W x 3 with values in [0,1]
    arr = tensor.detach().clamp(0., 1.).cpu().numpy()
    arr = (arr * 255).astype(np.uint8)
    img = Image.fromarray(arr)
    img.save(path)


def ensure_dirs():
    (SCRIPT_DIR / '..' / 'figures').mkdir(parents=True, exist_ok=True)
    (SCRIPT_DIR / '..' / 'results').mkdir(parents=True, exist_ok=True)


# --- Build GT model and generate target frames ---

def build_gt_model(num_gaussians=300, device=DEVICE):
    model = GaussianSplatModel(num_gaussians=num_gaussians, feature_dim=16, device=device, backend='python')
    # initialize positions on a small sphere/ring
    theta = torch.linspace(0, 2 * np.pi, steps=num_gaussians, device=device)
    r = 0.6
    x = r * torch.cos(theta)
    y = 0.0 * theta
    z = r * torch.sin(theta)
    positions = torch.stack([x, y, z], dim=1)
    with torch.no_grad():
        model.positions.data[:num_gaussians] = positions
        model.features.data[:num_gaussians] = torch.randn(num_gaussians, model.feature_dim, device=device) * 0.01
        model.opacity.data[:num_gaussians] = torch.logit(torch.ones(num_gaussians, 1, device=device) * 0.5)
        model.scales.data[:num_gaussians] = torch.log(torch.ones(num_gaussians, 3, device=device) * 0.05)
        # keep rotations identity
        model.rotations.data[:, 0] = 1.0

    # Attach GT NCF
    gt_ncf = GTNCF(amplitude=0.25, freq=1.0).to(device)
    model.ncf = gt_ncf
    model.use_ncf = True
    return model


def make_camera(width, height, focal=100.0, device=DEVICE):
    # simple identity camera-to-world
    cam = torch.eye(4, device=device)
    return cam


def render_frame(model, t, width=128, height=128, focal=100.0):
    cam = make_camera(width, height, focal, device=model.device)
    cam_pos = torch.tensor([0.0, 0.0, -1.5], device=model.device)  # camera position for completeness
    out = model.render_image(
        camera_position=cam_pos,
        camera_matrix=cam,
        width=width,
        height=height,
        focal_length=focal,
        time=float(t),
    )
    rgb = out['rgb'] if 'rgb' in out else out['image']
    # Ensure HxWx3
    if rgb.dim() == 3 and rgb.shape[2] == 3:
        return rgb
    elif rgb.dim() == 3 and rgb.shape[0] == 3:
        # maybe 3xHxW
        return rgb.permute(1, 2, 0)
    else:
        raise RuntimeError('Unexpected RGB tensor shape from renderer: ' + str(rgb.shape))


# --- Training harness ---

def train_toy(num_iters=80, lr=1e-3, device=DEVICE):
    ensure_dirs()
    width, height = 128, 128

    # Ground truth
    gt = build_gt_model(num_gaussians=300, device=device)
    times = [0.0, 0.5]
    gt_frames = {}
    for t in times:
        img = render_frame(gt, t, width=width, height=height)
        path = SCRIPT_DIR / '..' / 'figures' / f'toy_gt_t{t:.2f}.png'
        save_image_from_tensor(img, path)
        gt_frames[t] = img

    # Trainable model
    model = GaussianSplatModel(num_gaussians=300, feature_dim=16, device=device, backend='python')
    # enable NCF (trainable)
    ncf = NeuralCorrespondenceField(pos_freqs=6, time_freqs=4, hidden_dim=128, num_layers=4, use_attention=False)
    model.enable_ncf(NeuralCorrespondenceField, ncf_kwargs={'pos_freqs':6, 'time_freqs':4, 'hidden_dim':128, 'num_layers':4, 'use_attention':False})

    # optimizer for both model params and its NCF
    params = list(model.parameters())
    if getattr(model, 'ncf', None) is not None:
        params += list(model.ncf.parameters())
    unique_params = list({id(p): p for p in params}.values())
    opt = torch.optim.Adam(unique_params, lr=lr)

    loss_record = []
    start_time = time.time()
    for it in range(1, num_iters + 1):
        t = times[it % len(times)]
        pred = render_frame(model, t, width=width, height=height)
        target = gt_frames[t]

        img_loss = F.l1_loss(pred, target)

        # temporal loss: encourage NCF smoothness between the two times on active positions
        # sample a subset of active positions
        active_pos = model.positions[model.active_mask]
        K = min(512, active_pos.shape[0])
        idx = torch.randperm(active_pos.shape[0], device=active_pos.device)[:K]
        pos_sample = active_pos[idx]
        times_tensor_0 = torch.full((K, 1), times[0], device=device)
        times_tensor_1 = torch.full((K, 1), times[1], device=device)

        ncf_out0 = model.ncf(pos_sample, times_tensor_0)
        ncf_out1 = model.ncf(pos_sample, times_tensor_1)
        mv0 = ncf_out0['motion_vector']
        mv1 = ncf_out1['motion_vector']
        conf0 = ncf_out0['confidence']
        conf1 = ncf_out1['confidence']

        smooth_loss = F.mse_loss(mv1, mv0)
        conf_reg = torch.mean(torch.relu(0.1 - conf0) + torch.relu(0.1 - conf1))

        total_loss = img_loss + 0.1 * smooth_loss + 0.01 * conf_reg

        opt.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(unique_params, 1.0)
        opt.step()

        loss_record.append(total_loss.item())

        if it % 10 == 0 or it == 1:
            elapsed = time.time() - start_time
            print(f"Iter {it}/{num_iters}: loss={total_loss.item():.6f} img={img_loss.item():.6f} smooth={smooth_loss.item():.6f} time={elapsed:.1f}s")

            # save prediction for both times
            for tt in times:
                pred_img = render_frame(model, tt, width=width, height=height)
                outp = SCRIPT_DIR / '..' / 'figures' / f'toy_pred_iter{it}_t{tt:.2f}.png'
                save_image_from_tensor(pred_img, outp)

    # Save results
    results = {
        'device': str(device),
        'num_iters': num_iters,
        'final_loss': loss_record[-1] if loss_record else None,
        'loss_history': loss_record,
    }
    with open(SCRIPT_DIR / '..' / 'results' / 'toy_run.json', 'w') as f:
        json.dump(results, f, indent=2)

    print('Training complete. Outputs in figures/ and results/toy_run.json')


if __name__ == '__main__':
    train_toy(num_iters=80, lr=8e-4, device=DEVICE)

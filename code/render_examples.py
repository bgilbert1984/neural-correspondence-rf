import os
import torch
from PIL import Image
import numpy as np

from neural_gaussian_splats import GaussianSplatModel

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

def to_uint8(img_tensor):
    # img_tensor: H x W x 3, float in [0,1]
    # Detach in case tensor requires grad
    img = img_tensor.detach().clamp(0.0, 1.0).cpu().numpy()
    img = (img * 255.0).astype(np.uint8)
    return img


def make_camera_matrix(translation=(0.0, 0.0, 0.0), rotation=None):
    # camera-to-world matrix (4x4)
    mat = torch.eye(4)
    if rotation is not None:
        mat[:3, :3] = rotation
    mat[:3, 3] = torch.tensor(translation, dtype=torch.float32)
    return mat


def simple_scene_and_render(device, out_paths):
    # Create a small model with a few thousand gaussians for a quick render
    model = GaussianSplatModel(num_gaussians=3000, feature_dim=32, device=device, backend='python')
    model.to(device)

    # Set positions in front of camera at z in [1.0, 6.0]
    with torch.no_grad():
        # Spread in x,y [-2,2], z [1,6]
        N = model.num_gaussians
        xs = (torch.rand(N, device=device) * 4.0) - 2.0
        ys = (torch.rand(N, device=device) * 4.0) - 2.0
        zs = torch.rand(N, device=device) * 5.0 + 1.0
        model.positions.data[:] = torch.stack([xs, ys, zs], dim=1)

        # scales: make some spread
        scales = torch.rand(N, 3, device=device) * 0.3 + 0.02
        model.scales.data[:] = torch.log(scales)

        # rotations: identity
        model.rotations.data[:] = 0.0
        model.rotations.data[:, 0] = 1.0

        # opacity: random moderate
        model.opacity.data[:] = torch.logit(torch.ones(N, 1, device=device) * 0.2)

        # features: random
        model.features.data[:] = torch.randn_like(model.features.data) * 0.1

        model.active_mask = torch.ones(N, dtype=torch.bool, device=device)
        model.num_active = N

    # Camera matrix: place camera at origin looking down +z (identity camera-to-world), so objects at positive z
    cam_mat = make_camera_matrix(translation=(0.0, 0.0, 0.0)).to(device)

    # Render 3 outputs with different sizes/crops
    render_configs = [
        (1200, 600, 800.0),
        (800, 800, 800.0),
        (600, 300, 600.0)
    ]

    for (w, h, f), out_path in zip(render_configs, out_paths):
        print(f"Rendering {out_path}: {w}x{h}, f={f}")
        out = model.render_image(
            camera_position=torch.zeros(3, device=device),
            camera_matrix=cam_mat,
            width=w,
            height=h,
            focal_length=f
        )
        rgb = out['rgb']
        img = to_uint8(rgb)
        pil = Image.fromarray(img)
        pil.save(out_path)
        print(f"Saved {out_path}")


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_teaser = os.path.join(OUT_DIR, 'teaser.png')
    out_qual = os.path.join(OUT_DIR, 'qualitative.png')
    out_temp = os.path.join(OUT_DIR, 'temporal_plots.png')
    simple_scene_and_render(device, [out_teaser, out_qual, out_temp])

#!/usr/bin/env python3
"""
Evaluation scaffold for real-data ablations.

This script is a scaffold that renders three variants for each frame of a
scene and computes per-frame and temporal metrics, then writes per-scene
JSON and example PNGs following the schema used by the toy script.

You must implement `RealDataset.get_scenes()` to return SceneData objects
containing FrameData entries for your dataset. See the README in this
repo for how to save checkpoints (example at end of the file).

Run example (after implementing RealDataset and saving a checkpoint):

python code/evaluate_real_ablation.py \
  --data-root /path/to/dataset \
  --checkpoint /path/to/checkpoint.pt \
  --out-dir real_ablation_outputs

"""

import os
import json
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
import sys

# Ensure `code` directory modules importable when running from repo root
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

# Optional metrics - ensure these packages are available in your environment
try:
    from skimage.metrics import structural_similarity as skimage_ssim
    from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
except Exception:
    skimage_ssim = None
    skimage_psnr = None

try:
    import lpips
except Exception:
    lpips = None

# Adjust imports to match your repo layout
from neural_gaussian_splats import GaussianSplatModel
from neural_correspondence import NeuralCorrespondenceField


# -------------------------------
# Dataset dataclasses / stub
# -------------------------------

@dataclass
class FrameData:
    frame_index: int
    time: float
    camera_position: torch.Tensor
    camera_matrix: torch.Tensor
    gt_rgb: torch.Tensor  # (H, W, 3) float32 in [0,1]
    height: int
    width: int
    focal_length: float
    view_id: Optional[str] = None


@dataclass
class SceneData:
    scene_id: str
    frames: List[FrameData]


class RealDataset:
    """
    Stub for a real dataset loader. Implement get_scenes() to return a
    list of SceneData objects matching your dataset structure.
    """

    def __init__(self, root: str, device: torch.device):
        self.root = root
        self.device = device

    def _load_image_as_tensor(self, path: str) -> torch.Tensor:
        """
        Load an RGB image and convert to (H, W, 3) float32 tensor in [0,1].
        """
        img = Image.open(path).convert("RGB")
        arr = np.array(img).astype("float32") / 255.0
        return torch.from_numpy(arr)

    def get_scenes(self) -> List[SceneData]:
        """
        Concrete implementation expecting the folder layout:

          data_root/
            scene_01/
              scene_meta.json
              images/
                frame_000.png
                frame_001.png
            scene_02/
              ...

        Each `scene_meta.json` should follow the schema described in the repo
        documentation (see conversation): contains `scene_id`, `height`,
        `width`, `focal_length`, and a `frames` list with per-frame entries
        containing `frame_index`, `time`, `image_path` (relative to scene dir),
        `camera_position` and `camera_matrix` (16 floats, row-major).
        """
        scenes: List[SceneData] = []

        root = os.path.abspath(self.root)
        if not os.path.isdir(root):
            raise RuntimeError(f"DATA_ROOT not found: {root}")

        for entry in sorted(os.listdir(root)):
            scene_dir = os.path.join(root, entry)
            if not os.path.isdir(scene_dir):
                continue
            meta_path = os.path.join(scene_dir, "scene_meta.json")
            if not os.path.isfile(meta_path):
                # skip directories without a scene_meta.json
                continue
            with open(meta_path, "r") as f:
                meta = json.load(f)

            scene_id = meta.get("scene_id", entry)
            H = int(meta["height"]) if "height" in meta else None
            W = int(meta["width"]) if "width" in meta else None
            f_len = float(meta.get("focal_length", 0.0))

            frames_data: List[FrameData] = []
            for frame_info in meta.get("frames", []):
                frame_index = int(frame_info["frame_index"])
                time_val = float(frame_info.get("time", 0.0))
                rel_img_path = frame_info["image_path"]
                img_path = os.path.join(scene_dir, rel_img_path)
                if not os.path.isfile(img_path):
                    raise RuntimeError(f"Image not found: {img_path}")

                img_tensor = self._load_image_as_tensor(img_path)  # (H,W,3)

                cam_pos = torch.tensor(frame_info.get("camera_position", [0.0, 0.0, 0.0]), dtype=torch.float32, device=self.device)
                cam_mat_flat = torch.tensor(frame_info.get("camera_matrix", np.eye(4).reshape(-1).tolist()), dtype=torch.float32, device=self.device)
                cam_mat = cam_mat_flat.view(4, 4)

                # Allow per-frame override of H/W if not specified at meta root
                h = int(frame_info.get("height", H if H is not None else img_tensor.shape[0]))
                w = int(frame_info.get("width", W if W is not None else img_tensor.shape[1]))

                frames_data.append(
                    FrameData(
                        frame_index=frame_index,
                        time=time_val,
                        camera_position=cam_pos,
                        camera_matrix=cam_mat,
                        gt_rgb=img_tensor.to(self.device),
                        height=h,
                        width=w,
                        focal_length=f_len,
                        view_id=frame_info.get("view_id", None),
                    )
                )

            frames_data = sorted(frames_data, key=lambda fd: fd.frame_index)

            scenes.append(SceneData(scene_id=scene_id, frames=frames_data))

        if not scenes:
            raise RuntimeError(f"No scenes found under {root}. Make sure your dataset follows the expected layout and has scene_meta.json files.")

        return scenes


# -------------------------------
# Metric helpers
# -------------------------------


def tensor_to_np(img: torch.Tensor) -> np.ndarray:
    img = img.detach().cpu().clamp(0.0, 1.0).numpy()
    return img


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    if skimage_psnr is None:
        return float(F.mse_loss(pred, gt).item())
    pred_np = tensor_to_np(pred)
    gt_np = tensor_to_np(gt)
    return float(skimage_psnr(gt_np, pred_np, data_range=1.0))


def compute_ssim(pred: torch.Tensor, gt: torch.Tensor) -> float:
    if skimage_ssim is None:
        return 0.0
    pred_np = tensor_to_np(pred)
    gt_np = tensor_to_np(gt)
    return float(skimage_ssim(gt_np, pred_np, data_range=1.0, channel_axis=-1))


def compute_lpips_metric(lpips_model, pred: torch.Tensor, gt: torch.Tensor, device: torch.device) -> float:
    if lpips is None:
        return 0.0
    # Convert to (1,3,H,W) in [-1,1]
    img_pred = pred.permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
    img_gt = gt.permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
    with torch.no_grad():
        d = lpips_model(img_pred, img_gt)
    return float(d.item())


def compute_tlpips_and_flicker(lpips_model, variant_frames: List[torch.Tensor], gt_frames: List[torch.Tensor], device: torch.device) -> Tuple[float, float]:
    T = len(variant_frames)
    if T < 2:
        return 0.0, 0.0
    tlpips_vals = []
    flicker_vals = []
    for t in range(T - 1):
        pred_t = variant_frames[t]
        pred_tp1 = variant_frames[t + 1]
        gt_t = gt_frames[t]
        gt_tp1 = gt_frames[t + 1]
        d_pred = compute_lpips_metric(lpips_model, pred_t, pred_tp1, device)
        d_gt = compute_lpips_metric(lpips_model, gt_t, gt_tp1, device)
        tlpips_vals.append(abs(d_pred - d_gt))
        residual = (pred_tp1 - pred_t) - (gt_tp1 - gt_t)
        flicker_vals.append(float((residual ** 2).mean().item()))
    return float(np.mean(tlpips_vals)), float(np.mean(flicker_vals))


# -------------------------------
# Rendering variants
# -------------------------------


def render_variants_for_frame(model: GaussianSplatModel, frame: FrameData) -> Dict[str, torch.Tensor]:
    H, W, f = frame.height, frame.width, frame.focal_length
    cam_pos = frame.camera_position
    cam_mat = frame.camera_matrix
    t_val = frame.time
    with torch.no_grad():
        out_full = model.render_image(camera_position=cam_pos, camera_matrix=cam_mat, width=W, height=H, focal_length=f, time=t_val, gate_confidence=True)
        rgb_full = out_full["rgb"]
        out_no_gate = model.render_image(camera_position=cam_pos, camera_matrix=cam_mat, width=W, height=H, focal_length=f, time=t_val, gate_confidence=False)
        rgb_no_gate = out_no_gate["rgb"]
        out_no_ncf = model.render_image(camera_position=cam_pos, camera_matrix=cam_mat, width=W, height=H, focal_length=f, time=None)
        rgb_no_ncf = out_no_ncf["rgb"]
    return {"tgs_full": rgb_full, "no_gate": rgb_no_gate, "no_ncf": rgb_no_ncf}


# -------------------------------
# Evaluation driver
# -------------------------------


def evaluate_scene(model: GaussianSplatModel, scene: SceneData, lpips_model, eval_frame_indices: Optional[List[int]] = None, out_dir: str = "real_ablation_outputs", device: torch.device = torch.device("cpu")) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    frames = scene.frames
    num_frames = len(frames)
    if eval_frame_indices is None:
        start = num_frames // 4
        end = num_frames - num_frames // 4
        eval_frame_indices = list(range(start, end))
    eval_frame_indices = sorted(i for i in eval_frame_indices if 0 <= i < num_frames)
    if not eval_frame_indices:
        raise ValueError(f"No valid eval frames for scene {scene.scene_id}")
    per_variant_metrics = {"tgs_full": {"psnr": [], "ssim": [], "lpips": []}, "no_gate": {"psnr": [], "ssim": [], "lpips": []}, "no_ncf": {"psnr": [], "ssim": [], "lpips": []}}
    gt_seq = []
    variant_seqs = {"tgs_full": [], "no_gate": [], "no_ncf": []}
    for idx in eval_frame_indices:
        frame = frames[idx]
        gt = frame.gt_rgb.to(device)
        variants = render_variants_for_frame(model, frame)
        for name in variants:
            variants[name] = variants[name].to(device)
        for name, pred in variants.items():
            psnr_val = compute_psnr(pred, gt)
            ssim_val = compute_ssim(pred, gt)
            lpips_val = compute_lpips_metric(lpips_model, pred, gt, device)
            per_variant_metrics[name]["psnr"].append(psnr_val)
            per_variant_metrics[name]["ssim"].append(ssim_val)
            per_variant_metrics[name]["lpips"].append(lpips_val)
        gt_seq.append(gt)
        for name in variants:
            variant_seqs[name].append(variants[name])
    variants_summary = {}
    for name, stats in per_variant_metrics.items():
        variants_summary[name] = {"psnr_mean": float(np.mean(stats["psnr"])), "psnr_std": float(np.std(stats["psnr"])), "ssim_mean": float(np.mean(stats["ssim"])), "ssim_std": float(np.std(stats["ssim"])), "lpips_mean": float(np.mean(stats["lpips"])), "lpips_std": float(np.std(stats["lpips"]))}
    temporal_metrics = {"tLPIPS": {}, "flicker": {}}
    for name, seq in variant_seqs.items():
        tlp, flick = compute_tlpips_and_flicker(lpips_model, seq, gt_seq, device)
        temporal_metrics["tLPIPS"][name] = tlp
        temporal_metrics["flicker"][name] = flick
    rep_idx = eval_frame_indices[len(eval_frame_indices) // 2]
    rep_frame = frames[rep_idx]
    rep_time = rep_frame.time
    rep_gt = rep_frame.gt_rgb.to(device)
    rep_variants = render_variants_for_frame(model, rep_frame)
    def to_uint8(img: torch.Tensor) -> np.ndarray:
        img_clamped = img.detach().cpu().clamp(0.0, 1.0)
        return (img_clamped.numpy() * 255.0).astype(np.uint8)
    scene_dir = os.path.join(out_dir, scene.scene_id)
    os.makedirs(scene_dir, exist_ok=True)
    gt_path = os.path.join(scene_dir, f"{scene.scene_id}_frame{rep_idx:04d}_gt.png")
    tgs_path = os.path.join(scene_dir, f"{scene.scene_id}_frame{rep_idx:04d}_tgs.png")
    no_gate_path = os.path.join(scene_dir, f"{scene.scene_id}_frame{rep_idx:04d}_no_gate.png")
    no_ncf_path = os.path.join(scene_dir, f"{scene.scene_id}_frame{rep_idx:04d}_no_ncf.png")
    Image.fromarray(to_uint8(rep_gt)).save(gt_path)
    Image.fromarray(to_uint8(rep_variants["tgs_full"])).save(tgs_path)
    Image.fromarray(to_uint8(rep_variants["no_gate"])).save(no_gate_path)
    Image.fromarray(to_uint8(rep_variants["no_ncf"])).save(no_ncf_path)
    l1_tgs = float(F.l1_loss(rep_variants["tgs_full"], rep_gt).item())
    l1_no_gate = float(F.l1_loss(rep_variants["no_gate"], rep_gt).item())
    l1_no_ncf = float(F.l1_loss(rep_variants["no_ncf"], rep_gt).item())
    H, W = rep_frame.height, rep_frame.width
    json_dict = {"scene_id": scene.scene_id, "frame_index": int(rep_idx), "time": float(rep_time), "image_height": int(H), "image_width": int(W), "variants": {"ground_truth": {"path": gt_path}, "tgs_full": {"path": tgs_path, "l1_error": l1_tgs, **variants_summary["tgs_full"]}, "no_gate": {"path": no_gate_path, "l1_error": l1_no_gate, **variants_summary["no_gate"]}, "no_ncf": {"path": no_ncf_path, "l1_error": l1_no_ncf, **variants_summary["no_ncf"]}}, "temporal_metrics": temporal_metrics}
    json_path = os.path.join(scene_dir, f"{scene.scene_id}_ablation_meta.json")
    with open(json_path, "w") as f:
        json.dump(json_dict, f, indent=2)
    print(f"[{scene.scene_id}] saved ablation JSON to {json_path}")
    return json_dict


# -------------------------------
# Model loading + CLI
# -------------------------------


def load_trained_tgs_model(checkpoint_path: str, device: torch.device, num_gaussians: int, feature_dim: int) -> GaussianSplatModel:
    model = GaussianSplatModel(num_gaussians=num_gaussians, feature_dim=feature_dim, color_dim=3, adaptive_density=False, device=device).to(device)
    model.enable_ncf(ncf_module=NeuralCorrespondenceField, ncf_kwargs={"pos_freqs": 6, "time_freqs": 4, "hidden_dim": 128, "num_layers": 4, "use_attention": False})
    ckpt = torch.load(checkpoint_path, map_location=device)
    # Expect ckpt contains 'model_state_dict'
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True, help="Root folder of the real dataset.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained TGS checkpoint.")
    parser.add_argument("--out-dir", type=str, default="real_ablation_outputs")
    parser.add_argument("--num-gaussians", type=int, default=50000)
    parser.add_argument("--feature-dim", type=int, default=32)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = RealDataset(root=args.data_root, device=device)
    scenes = dataset.get_scenes()
    model = load_trained_tgs_model(checkpoint_path=args.checkpoint, device=device, num_gaussians=args.num_gaussians, feature_dim=args.feature_dim)
    if lpips is not None:
        lpips_model = lpips.LPIPS(net="vgg").to(device).eval()
    else:
        lpips_model = None
    os.makedirs(args.out_dir, exist_ok=True)
    all_results = []
    for scene in scenes:
        print(f"Evaluating scene: {scene.scene_id}")
        res = evaluate_scene(model=model, scene=scene, lpips_model=lpips_model, eval_frame_indices=None, out_dir=args.out_dir, device=device)
        all_results.append(res)
    summary_path = os.path.join(args.out_dir, "ablation_summary_all_scenes.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved global summary to {summary_path}")


if __name__ == "__main__":
    main()

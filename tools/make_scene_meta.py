#!/usr/bin/env python3
"""
Generate scene_meta.json for a scene directory containing an `images/` folder.

See repository conversation for details and the schema produced.
"""
import os
import json
import argparse
from typing import List, Tuple

import numpy as np
from PIL import Image


def list_image_files(images_dir: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg"}
    files = [f for f in os.listdir(images_dir) if os.path.splitext(f.lower())[1] in exts]
    files.sort()
    return files


def parse_vec3(s: str) -> Tuple[float, float, float]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated values, got: {s}")
    return tuple(float(p) for p in parts)


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-8:
        return v
    return v / n


def make_look_at_matrix(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = normalize(target - cam_pos)
    right = normalize(np.cross(forward, up))
    up_prime = normalize(np.cross(right, forward))
    R = np.stack([right, up_prime, forward], axis=1)
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R
    M[:3, 3] = cam_pos
    return M


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=str, required=True, help="Path to a scene directory (containing images/).")
    parser.add_argument("--scene-id", type=str, default=None, help="Scene ID to store in JSON (default: basename of scene-dir).")
    parser.add_argument("--focal-length", type=float, required=True, help="Focal length in pixels (used by the renderer).")
    parser.add_argument("--cam-mode", type=str, default="static", choices=["static", "circle"], help="Camera path mode: static or circle.")
    parser.add_argument("--cam-pos", type=str, default="0,0,0", help="Static camera position for cam-mode=static, as 'x,y,z'.")
    parser.add_argument("--radius", type=float, default=2.0, help="Orbit radius for cam-mode=circle (XZ plane).")
    parser.add_argument("--cam-height", type=float, default=0.0, help="Camera height (Y) for cam-mode=circle.")
    parser.add_argument("--target", type=str, default="0,0,0", help="Look-at target for cam-mode=circle, as 'x,y,z'.")
    parser.add_argument("--up", type=str, default="0,1,0", help="Up vector for look-at, as 'x,y,z'.")
    parser.add_argument("--time-mode", type=str, default="normalized", choices=["normalized", "seconds"], help="How to set frame 'time': normalized in [0,1], or seconds via fps.")
    parser.add_argument("--fps", type=float, default=30.0, help="Frames per second if time-mode=seconds.")
    args = parser.parse_args()

    scene_dir = os.path.abspath(args.scene_dir)
    images_dir = os.path.join(scene_dir, "images")
    if not os.path.isdir(images_dir):
        raise RuntimeError(f"images/ directory not found under: {scene_dir}")

    scene_id = args.scene_id or os.path.basename(scene_dir)
    image_files = list_image_files(images_dir)
    if not image_files:
        raise RuntimeError(f"No RGB frames found under: {images_dir}")

    first_img_path = os.path.join(images_dir, image_files[0])
    with Image.open(first_img_path) as im:
        W, H = im.size

    up_vec = np.array(parse_vec3(args.up), dtype=np.float32)
    target_vec = np.array(parse_vec3(args.target), dtype=np.float32)
    static_cam_pos = np.array(parse_vec3(args.cam_pos), dtype=np.float32)

    num_frames = len(image_files)
    frames = []
    for idx, fname in enumerate(image_files):
        if args.time_mode == "normalized":
            t = idx / max(1, num_frames - 1)
        else:
            t = idx / args.fps

        if args.cam_mode == "static":
            cam_pos = static_cam_pos.copy()
            M = np.eye(4, dtype=np.float32)
            M[:3, 3] = cam_pos
        else:
            angle = 2.0 * np.pi * (idx / max(1, num_frames))
            x = args.radius * np.cos(angle)
            z = args.radius * np.sin(angle)
            y = args.cam_height
            cam_pos = np.array([x, y, z], dtype=np.float32)
            M = make_look_at_matrix(cam_pos, target_vec, up_vec)

        frame_entry = {
            "frame_index": idx,
            "time": float(t),
            "image_path": os.path.join("images", fname),
            "camera_position": cam_pos.tolist(),
            "camera_matrix": M.reshape(-1).tolist(),
        }
        frames.append(frame_entry)

    scene_meta = {
        "scene_id": scene_id,
        "height": H,
        "width": W,
        "focal_length": float(args.focal_length),
        "frames": frames,
    }

    out_path = os.path.join(scene_dir, "scene_meta.json")
    with open(out_path, "w") as f:
        json.dump(scene_meta, f, indent=2)
    print(f"[make_scene_meta] Wrote {out_path}")


if __name__ == "__main__":
    main()

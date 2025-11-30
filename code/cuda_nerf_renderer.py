import torch
import cupy as cp
import numpy as np
from numba import cuda
import math
from typing import Dict, List, Tuple, Optional

class CUDANeRFRenderer:
    """
    CUDA-accelerated volumetric renderer for RF-NeRF model.
    Provides GPU-optimized ray marching and volumetric rendering.
    """
    
    def __init__(
        self,
        model,                    # PyTorch NeRF model
        num_samples: int = 64,    # Number of samples along each ray
        near_bound: float = 0.1,  # Near boundary for sampling
        far_bound: float = 10.0,  # Far boundary for sampling
        chunk_size: int = 32768,  # Chunk size for batched inference
    ):
        self.model = model
        self.num_samples = num_samples
        self.near_bound = near_bound
        self.far_bound = far_bound
        self.chunk_size = chunk_size
    
    @staticmethod
    @cuda.jit
    def _generate_rays_kernel(
        camera_position,     # Shape: (3,)
        pixels,              # Shape: (height*width, 2)
        directions,          # Output: (height*width, 3)
        height, width,
        focal_length,
        pixel_aspect_ratio
    ):
        """CUDA kernel for generating rays from camera parameters"""
        idx = cuda.grid(1)
        if idx < pixels.shape[0]:
            # Get pixel coordinates
            y, x = pixels[idx, 0], pixels[idx, 1]
            
            # Calculate ray direction in camera space
            # Map pixel coordinates to [-1, 1] range
            u = (x - width / 2) / focal_length
            v = (y - height / 2) / focal_length * pixel_aspect_ratio
            
            # Direction from camera to pixel (normalized)
            direction_length = math.sqrt(u*u + v*v + 1.0)
            directions[idx, 0] = u / direction_length
            directions[idx, 1] = v / direction_length
            directions[idx, 2] = -1.0 / direction_length  # -Z is forward
    
    def generate_rays(
        self,
        camera_position: torch.Tensor,      # Shape: (3,)
        camera_to_world: torch.Tensor,      # Shape: (3, 3) or (4, 4)
        height: int,
        width: int,
        focal_length: float = None          # Focal length in pixels
    ) -> torch.Tensor:
        """Generate rays from camera parameters using CUDA"""
        if focal_length is None:
            # Default focal length based on a reasonable field of view
            focal_length = width / 2  # Approximately 90 degree FOV
        
        # Convert to numpy for CUDA kernel
        camera_position_np = camera_position.cpu().numpy()
        
        # Create pixel coordinates
        y, x = np.mgrid[0:height, 0:width]
        pixels = np.stack([y.flatten(), x.flatten()], axis=-1).astype(np.float32)
        
        # Create output array for directions
        directions = np.zeros((height * width, 3), dtype=np.float32)
        
        # Prepare for CUDA kernel
        device_pixels = cuda.to_device(pixels)
        device_camera_position = cuda.to_device(camera_position_np)
        device_directions = cuda.to_device(directions)
        
        # Configure CUDA kernel
        threads_per_block = 256
        blocks_per_grid = (height * width + threads_per_block - 1) // threads_per_block
        
        # Launch kernel
        self._generate_rays_kernel[blocks_per_grid, threads_per_block](
            device_camera_position,
            device_pixels,
            device_directions,
            height, width,
            focal_length,
            height / width  # pixel_aspect_ratio
        )
        
        # Copy result back
        directions = device_directions.copy_to_host()
        
        # Transform directions to world space
        if camera_to_world.shape == (4, 4):
            rotation = camera_to_world[:3, :3]
        else:
            rotation = camera_to_world
            
        # Apply rotation to directions
        rotation_np = rotation.cpu().numpy()
        world_directions = np.einsum('ij,nj->ni', rotation_np, directions)
        
        # Create rays: origin and direction
        ray_origins = np.broadcast_to(camera_position_np, (height * width, 3))
        rays = np.stack([ray_origins, world_directions], axis=1)
        
        # Convert back to torch tensor
        rays_tensor = torch.tensor(rays, device=camera_position.device)
        
        # Reshape to image dimensions
        rays_tensor = rays_tensor.reshape(height, width, 2, 3)
        
        return rays_tensor
    
    @staticmethod
    @cuda.jit
    def _sample_points_kernel(
        rays,               # Shape: (batch_size, 2, 3)
        t_vals,             # Shape: (batch_size, num_samples)
        sample_points,      # Output: (batch_size, num_samples, 3)
        randomize,          # Boolean flag
        random_offsets      # Shape: (batch_size, num_samples) - Random values [0,1]
    ):
        """CUDA kernel for sampling points along rays"""
        ray_idx, sample_idx = cuda.grid(2)
        
        if ray_idx < rays.shape[0] and sample_idx < t_vals.shape[1]:
            # Get ray origin and direction
            origin_x = rays[ray_idx, 0, 0]
            origin_y = rays[ray_idx, 0, 1]
            origin_z = rays[ray_idx, 0, 2]
            
            direction_x = rays[ray_idx, 1, 0]
            direction_y = rays[ray_idx, 1, 1]
            direction_z = rays[ray_idx, 1, 2]
            
            # Get sample distance
            t = t_vals[ray_idx, sample_idx]
            
            # Add randomization if enabled
            if randomize and sample_idx > 0:
                t_prev = t_vals[ray_idx, sample_idx-1]
                t_curr = t
                t = t_prev + (t_curr - t_prev) * random_offsets[ray_idx, sample_idx]
                
            # Compute sample point: origin + t * direction
            sample_points[ray_idx, sample_idx, 0] = origin_x + t * direction_x
            sample_points[ray_idx, sample_idx, 1] = origin_y + t * direction_y
            sample_points[ray_idx, sample_idx, 2] = origin_z + t * direction_z
    
    def sample_points_along_rays(
        self,
        rays: torch.Tensor,           # Shape: (N, 2, 3) or (H, W, 2, 3)
        num_samples: Optional[int] = None,
        randomized: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample points along rays using CUDA kernel for acceleration"""
        if num_samples is None:
            num_samples = self.num_samples
            
        # Prepare rays
        original_shape = rays.shape
        if len(original_shape) == 4:  # (H, W, 2, 3)
            H, W = original_shape[:2]
            rays = rays.reshape(-1, 2, 3)  # (H*W, 2, 3)
        
        # Create sampling points on CPU first
        batch_size = rays.shape[0]
        device = rays.device
        
        # Create t values (sampling distances)
        t_vals = np.linspace(self.near_bound, self.far_bound, num_samples, dtype=np.float32)
        t_vals = np.broadcast_to(t_vals, (batch_size, num_samples))
        
        # Create random offsets for stratified sampling
        random_offsets = None
        if randomized:
            random_offsets = np.random.rand(batch_size, num_samples).astype(np.float32)
        else:
            # Use dummy values
            random_offsets = np.ones((batch_size, num_samples), dtype=np.float32) * 0.5
        
        # Prepare output array
        sample_points_np = np.zeros((batch_size, num_samples, 3), dtype=np.float32)
        
        # Prepare for CUDA kernel
        device_rays = cuda.to_device(rays.cpu().numpy())
        device_t_vals = cuda.to_device(t_vals)
        device_sample_points = cuda.to_device(sample_points_np)
        device_random_offsets = cuda.to_device(random_offsets)
        
        # Configure CUDA kernel
        threads_per_block = (16, 16)  # 2D thread blocks
        blocks_per_grid_x = (batch_size + threads_per_block[0] - 1) // threads_per_block[0]
        blocks_per_grid_y = (num_samples + threads_per_block[1] - 1) // threads_per_block[1]
        blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)
        
        # Launch kernel
        self._sample_points_kernel[blocks_per_grid, threads_per_block](
            device_rays,
            device_t_vals,
            device_sample_points,
            randomized,
            device_random_offsets
        )
        
        # Copy results back
        sample_points_np = device_sample_points.copy_to_host()
        t_vals_np = device_t_vals.copy_to_host()
        
        # Convert to torch tensors
        sample_points = torch.tensor(sample_points_np, device=device)
        t_vals = torch.tensor(t_vals_np, device=device)
        
        # Reshape if needed
        if len(original_shape) == 4:
            sample_points = sample_points.reshape(H, W, num_samples, 3)
            t_vals = t_vals.reshape(H, W, num_samples)
            
        return sample_points, t_vals
    
    @staticmethod
    @cuda.jit
    def _volumetric_render_kernel(
        rgb,                # Shape: (batch_size, num_samples, 3)
        densities,          # Shape: (batch_size, num_samples, 1)
        t_vals,             # Shape: (batch_size, num_samples)
        deltas,             # Shape: (batch_size, num_samples)
        rendered_rgb,       # Output: (batch_size, 3)
        rendered_depth,     # Output: (batch_size, 1)
        rendered_opacity    # Output: (batch_size, 1)
    ):
        """CUDA kernel for volumetric rendering"""
        ray_idx = cuda.grid(1)
        
        if ray_idx < rgb.shape[0]:
            # Initialize accumulated values
            acc_color_r = 0.0
            acc_color_g = 0.0
            acc_color_b = 0.0
            acc_depth = 0.0
            acc_weight = 0.0
            
            # Transmittance starts at 1 (full transparency)
            transmittance = 1.0
            
            # Perform volumetric integration
            for i in range(densities.shape[1]):
                # Get values for this sample
                density = densities[ray_idx, i, 0]
                delta = deltas[ray_idx, i]
                
                # Calculate alpha (opacity) from density and delta
                alpha = 1.0 - math.exp(-density * delta)
                
                # Weight for this sample
                weight = transmittance * alpha
                
                # Accumulate color
                acc_color_r += weight * rgb[ray_idx, i, 0]
                acc_color_g += weight * rgb[ray_idx, i, 1]
                acc_color_b += weight * rgb[ray_idx, i, 2]
                
                # Accumulate depth
                acc_depth += weight * t_vals[ray_idx, i]
                
                # Accumulate weight
                acc_weight += weight
                
                # Update transmittance
                transmittance *= (1.0 - alpha)
                
                # Early termination for efficiency (nearly opaque)
                if transmittance < 0.001:
                    break
            
            # Store results
            rendered_rgb[ray_idx, 0] = acc_color_r
            rendered_rgb[ray_idx, 1] = acc_color_g
            rendered_rgb[ray_idx, 2] = acc_color_b
            
            rendered_depth[ray_idx, 0] = acc_depth
            rendered_opacity[ray_idx, 0] = acc_weight
    
    def render_rays(
        self,
        rays: torch.Tensor,              # Shape: (N, 2, 3)
        rf_features: torch.Tensor,       # Shape: (N, rf_feature_dim)
        randomized: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Render rays using CUDA-accelerated volumetric integration"""
        
        # Sample points along rays
        sample_points, t_vals = self.sample_points_along_rays(rays, randomized=randomized)
        
        # Reshape for model input
        batch_size, n_samples, _ = sample_points.shape
        sample_points_flat = sample_points.reshape(-1, 3)
        
        # Repeat RF features for each sample point
        rf_features_expanded = rf_features.unsqueeze(1).expand(-1, n_samples, -1)
        rf_features_flat = rf_features_expanded.reshape(-1, self.model.rf_feature_dim)
        
        # Forward pass through the model (using original PyTorch model)
        colors_flat = []
        densities_flat = []
        
        for i in range(0, sample_points_flat.shape[0], self.chunk_size):
            end_idx = min(i + self.chunk_size, sample_points_flat.shape[0])
            points_chunk = sample_points_flat[i:end_idx]
            rf_chunk = rf_features_flat[i:end_idx]
            
            # Forward pass through the model
            with torch.no_grad():
                color_chunk, density_chunk = self.model(points_chunk, rf_chunk)
            
            colors_flat.append(color_chunk)
            densities_flat.append(density_chunk)
        
        # Concatenate chunks
        colors_flat = torch.cat(colors_flat, dim=0)
        densities_flat = torch.cat(densities_flat, dim=0)
        
        # Reshape back
        colors = colors_flat.reshape(batch_size, n_samples, 3)
        densities = densities_flat.reshape(batch_size, n_samples, 1)
        
        # Calculate distances between samples for rendering
        deltas = t_vals[:, 1:] - t_vals[:, :-1]
        delta_inf = torch.ones_like(deltas[:, :1]) * 1e10
        deltas = torch.cat([deltas, delta_inf], dim=-1)
        
        # Apply ray direction normalization to deltas
        ray_directions = rays[:, 1, :]
        norm_dirs = torch.norm(ray_directions, dim=-1, keepdim=True)
        deltas = deltas * norm_dirs.unsqueeze(-1)
        
        # Prepare for CUDA kernel
        device = rays.device
        colors_np = colors.cpu().numpy()
        densities_np = densities.cpu().numpy()
        t_vals_np = t_vals.cpu().numpy()
        deltas_np = deltas.cpu().numpy()
        
        # Output arrays
        rgb_np = np.zeros((batch_size, 3), dtype=np.float32)
        depth_np = np.zeros((batch_size, 1), dtype=np.float32)
        opacity_np = np.zeros((batch_size, 1), dtype=np.float32)
        
        # Transfer to GPU
        device_colors = cuda.to_device(colors_np)
        device_densities = cuda.to_device(densities_np)
        device_t_vals = cuda.to_device(t_vals_np)
        device_deltas = cuda.to_device(deltas_np)
        device_rgb = cuda.to_device(rgb_np)
        device_depth = cuda.to_device(depth_np)
        device_opacity = cuda.to_device(opacity_np)
        
        # Configure CUDA kernel
        threads_per_block = 256
        blocks_per_grid = (batch_size + threads_per_block - 1) // threads_per_block
        
        # Launch kernel
        self._volumetric_render_kernel[blocks_per_grid, threads_per_block](
            device_colors,
            device_densities,
            device_t_vals,
            device_deltas,
            device_rgb,
            device_depth,
            device_opacity
        )
        
        # Copy results back
        rgb_np = device_rgb.copy_to_host()
        depth_np = device_depth.copy_to_host()
        opacity_np = device_opacity.copy_to_host()
        
        # Convert to torch tensors
        rgb = torch.tensor(rgb_np, device=device)
        depth = torch.tensor(depth_np, device=device)
        opacity = torch.tensor(opacity_np, device=device)
        
        return {
            'rgb': rgb,             # Rendered colors
            'depth': depth,         # Rendered depth
            'opacity': opacity,     # Opacity
            'sample_points': sample_points  # 3D sample points
        }
    
    def render_image(
        self,
        camera_position: torch.Tensor,      # Shape: (3,)
        camera_direction: torch.Tensor,     # Shape: (H, W, 3)
        rf_data: torch.Tensor,              # Shape: (H, W, rf_feature_dim) or broadcast
        height: int,
        width: int,
        chunk_size: int = 4096,             # Chunk size for batched rendering
        randomized: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Render a complete image using CUDA acceleration"""
        
        # Create view matrix from camera direction
        # Assuming camera_direction contains normalized directions
        
        # Create identity matrix for camera transform
        camera_to_world = torch.eye(4, device=camera_position.device)
        
        # Generate rays
        rays = self.generate_rays(camera_position, camera_to_world[:3, :3], height, width)
        
        # Reshape for batched processing
        rays_flat = rays.reshape(-1, 2, 3)
        
        # Prepare RF features
        if rf_data.dim() == 2:
            # Single RF feature for the entire scene
            rf_features = rf_data.expand(height * width, -1)
        else:
            # Per-pixel RF features
            rf_features = rf_data.reshape(-1, self.model.rf_feature_dim)
        
        # Process in chunks
        results_chunks = []
        for i in range(0, rays_flat.shape[0], chunk_size):
            end_idx = min(i + chunk_size, rays_flat.shape[0])
            rays_chunk = rays_flat[i:end_idx]
            rf_chunk = rf_features[i:end_idx]
            
            # Render chunk
            chunk_results = self.render_rays(rays_chunk, rf_chunk, randomized=randomized)
            results_chunks.append(chunk_results)
        
        # Combine chunks
        results = {}
        for k in results_chunks[0].keys():
            if k == 'sample_points':
                # Skip sample points in final output to save memory
                continue
            results[k] = torch.cat([chunk[k] for chunk in results_chunks], dim=0)
            
            # Reshape back to image dimensions
            if results[k].dim() == 1:
                results[k] = results[k].reshape(height, width)
            else:
                results[k] = results[k].reshape(height, width, -1)
        
        return results
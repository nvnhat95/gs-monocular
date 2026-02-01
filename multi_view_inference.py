"""Multi-view inference with global depth scale alignment.

Pipeline:
1. Sample K camera views using FPS (Farthest Point Sampling)
2. Predict monocular depth for all views
3. Convert to inverse depth
4. Solve global scale per camera via overlapping reprojection
5. Using the aligned depth to get base gaussians for each view then fuse all
6. Sample N final gaussians from those base gaussians
"""

import argparse
import struct
from collections import namedtuple
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from sharp.models import PredictorParams, RGBGaussianPredictor, create_predictor
from sharp.models.initializer import GaussianBaseValues
from sharp.utils import io
from sharp.utils.gaussians import (
    Gaussians3D,
    SceneMetaData,
    apply_transform,
    save_ply,
    unproject_gaussians,
)
from sharp.utils.gsplat import GSplatRenderer


# =============================================================================
# COLMAP Binary Readers
# =============================================================================

Camera = namedtuple("Camera", ["id", "model", "width", "height", "params"])

CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


class ImageData(NamedTuple):
    """COLMAP image data."""
    id: int
    qvec: np.ndarray  # quaternion (w, x, y, z)
    tvec: np.ndarray  # translation
    camera_id: int
    name: str
    point3D_ids: np.ndarray  # IDs of 3D points visible in this image
    xys: np.ndarray  # 2D coordinates of keypoints


class Point3D(NamedTuple):
    """COLMAP 3D point data."""
    id: int
    xyz: np.ndarray  # 3D position
    rgb: np.ndarray  # color
    error: float  # reprojection error
    image_ids: np.ndarray  # images that see this point
    point2D_idxs: np.ndarray  # index of 2D point in each image


def read_cameras_bin(path: Path) -> dict[int, Camera]:
    """Read COLMAP cameras.bin file."""
    cameras = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = CAMERA_MODELS[model_id]
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))
            cameras[camera_id] = Camera(
                id=camera_id,
                model=model_name,
                width=width,
                height=height,
                params=params,
            )
    return cameras


def read_images_bin(path: Path) -> dict[int, ImageData]:
    """Read COLMAP images.bin file for camera poses and 2D-3D correspondences."""
    images = {}
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            image_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)))  # w, x, y, z
            tvec = np.array(struct.unpack("<3d", f.read(24)))
            camera_id = struct.unpack("<i", f.read(4))[0]
            
            # Read image name (null-terminated string)
            name_chars = []
            while True:
                char = f.read(1)
                if char == b"\x00":
                    break
                name_chars.append(char.decode("utf-8"))
            name = "".join(name_chars)
            
            # Read points2D with their 3D correspondences
            num_points2D = struct.unpack("<Q", f.read(8))[0]
            xys = np.zeros((num_points2D, 2), dtype=np.float64)
            point3D_ids = np.zeros(num_points2D, dtype=np.int64)
            for j in range(num_points2D):
                x, y = struct.unpack("<2d", f.read(16))
                point3D_id = struct.unpack("<q", f.read(8))[0]
                xys[j] = [x, y]
                point3D_ids[j] = point3D_id
            
            images[image_id] = ImageData(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=name,
                point3D_ids=point3D_ids,
                xys=xys,
            )
    return images


def read_points3d_bin(path: Path) -> dict[int, Point3D]:
    """Read COLMAP points3D.bin file for sparse 3D points."""
    points3D = {}
    with open(path, "rb") as f:
        num_points = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_points):
            point3D_id = struct.unpack("<Q", f.read(8))[0]
            xyz = np.array(struct.unpack("<3d", f.read(24)))
            rgb = np.array(struct.unpack("<3B", f.read(3)))
            error = struct.unpack("<d", f.read(8))[0]
            track_length = struct.unpack("<Q", f.read(8))[0]
            image_ids = np.zeros(track_length, dtype=np.int32)
            point2D_idxs = np.zeros(track_length, dtype=np.int32)
            for j in range(track_length):
                image_id, point2D_idx = struct.unpack("<ii", f.read(8))
                image_ids[j] = image_id
                point2D_idxs[j] = point2D_idx
            
            points3D[point3D_id] = Point3D(
                id=point3D_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2D_idxs,
            )
    return points3D


def qvec_to_rotation_matrix(qvec: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = qvec
    R = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])
    return R


def get_extrinsics_from_image(image_data: ImageData) -> np.ndarray:
    """Get 4x4 extrinsics matrix (world-to-camera) from COLMAP image data."""
    R = qvec_to_rotation_matrix(image_data.qvec)
    t = image_data.tvec
    
    # COLMAP stores world-to-camera transform
    extrinsics = np.eye(4, dtype=np.float32)
    extrinsics[:3, :3] = R
    extrinsics[:3, 3] = t
    return extrinsics


def get_camera_position(extrinsics: np.ndarray) -> np.ndarray:
    """Get camera position in world coordinates from extrinsics matrix."""
    R = extrinsics[:3, :3]
    t = extrinsics[:3, 3]
    # Camera position = -R^T @ t
    return -R.T @ t


def get_camera_forward(extrinsics: np.ndarray) -> np.ndarray:
    """Get camera forward direction in world coordinates.
    
    Camera looks along -Z in camera space, so forward = -R^T[:,2]
    """
    R = extrinsics[:3, :3]
    return -R.T[:, 2]


def intrinsic_4x4_from_camera(cam: Camera) -> np.ndarray:
    """Convert COLMAP camera to 4x4 intrinsics matrix."""
    if cam.model == "PINHOLE":
        fx, fy, cx, cy = cam.params
    elif cam.model == "SIMPLE_RADIAL":
        f, cx, cy, _ = cam.params
        fx = fy = f
    elif cam.model == "SIMPLE_PINHOLE":
        f, cx, cy = cam.params
        fx = fy = f
    else:
        raise ValueError(f"Unsupported camera model: {cam.model}")
    
    K4 = np.eye(4, dtype=np.float32)
    K4[0, 0] = fx
    K4[1, 1] = fy
    K4[0, 2] = cx
    K4[1, 2] = cy
    return K4


# =============================================================================
# Depth Prediction and Inverse Depth
# =============================================================================

@torch.no_grad()
def predict_inverse_depth(
    predictor: RGBGaussianPredictor,
    image: np.ndarray,
    intrinsics: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict monocular depth and convert to inverse depth (disparity).
    
    Args:
        predictor: The gaussian predictor model.
        image: Input RGB image as numpy array (H, W, 3).
        intrinsics: 4x4 camera intrinsics matrix.
        device: Torch device.
    
    Returns:
        Tuple of (inverse_depth, depth) tensors at internal resolution (H, W).
    """
    internal_shape = (1536, 1536)
    
    # Preprocess image
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    
    # Use average focal length for disparity factor
    f_px = (intrinsics[0, 0] + intrinsics[1, 1]) / 2
    disparity_factor = torch.tensor([f_px / width]).float().to(device)
    
    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )
    
    # Run monodepth - this returns disparity directly
    monodepth_output = predictor.monodepth_model(image_resized_pt)
    monodepth_disparity = monodepth_output.disparity  # This is inverse depth (disparity)
    
    # Convert disparity to metric depth
    disparity_factor_expanded = disparity_factor[:, None, None, None]
    depth = disparity_factor_expanded / monodepth_disparity.clamp(min=1e-4, max=1e4)
    
    # Depth alignment (passes through without GT)
    depth, _ = predictor.depth_alignment(depth, None, monodepth_output.decoder_features)
    
    # Inverse depth = 1 / depth
    inverse_depth = 1.0 / depth.clamp(min=1e-4)
    
    return inverse_depth[0, 0], depth[0, 0]  # Return (H, W) tensors


# =============================================================================
# Global Scale Alignment via Overlapping Reprojection
# =============================================================================

def compute_pairwise_scale(
    inv_depth_i: torch.Tensor,
    inv_depth_j: torch.Tensor,
    extrinsics_i: np.ndarray,
    extrinsics_j: np.ndarray,
    intrinsics_i: np.ndarray,
    intrinsics_j: np.ndarray,
    depth_map_shape: tuple[int, int],
    num_samples: int = 10000,
    inlier_threshold: float = 0.1,
) -> tuple[float | None, int]:
    """Compute relative scale between two views via overlapping reprojection.
    
    For overlapping pixels, we unproject from view i and project to view j.
    The scale relationship is: s_j * inv_depth_j = s_i * inv_depth_i_reprojected
    So relative scale = inv_depth_j / inv_depth_i_reprojected
    
    Args:
        inv_depth_i: Inverse depth map for view i (H, W)
        inv_depth_j: Inverse depth map for view j (H, W)
        extrinsics_i: 4x4 world-to-camera matrix for view i
        extrinsics_j: 4x4 world-to-camera matrix for view j
        intrinsics_i: 4x4 intrinsics for view i (at depth map resolution)
        intrinsics_j: 4x4 intrinsics for view j (at depth map resolution)
        depth_map_shape: (H, W) shape of depth maps
        num_samples: Number of pixels to sample for scale estimation
        inlier_threshold: Relative error threshold for RANSAC inliers
    
    Returns:
        Tuple of (relative_scale, num_inliers). relative_scale is s_j/s_i.
        Returns (None, 0) if estimation fails.
    """
    device = inv_depth_i.device
    H, W = depth_map_shape
    
    # Convert depth to numpy for computation
    depth_i = (1.0 / inv_depth_i.clamp(min=1e-4)).cpu().numpy()
    inv_depth_j_np = inv_depth_j.cpu().numpy()
    
    # Create pixel grid
    u = np.arange(W)
    v = np.arange(H)
    uu, vv = np.meshgrid(u, v)
    
    # Sample random pixels
    np.random.seed(42)
    total_pixels = H * W
    sample_indices = np.random.choice(total_pixels, min(num_samples, total_pixels), replace=False)
    u_samples = uu.flatten()[sample_indices]
    v_samples = vv.flatten()[sample_indices]
    
    # Get depth at sampled locations
    depth_samples = depth_i[v_samples, u_samples]
    
    # Filter out invalid depths
    valid_mask = depth_samples > 0.01
    u_samples = u_samples[valid_mask]
    v_samples = v_samples[valid_mask]
    depth_samples = depth_samples[valid_mask]
    
    if len(depth_samples) < 100:
        return None, 0
    
    # Unproject to 3D (camera i coordinates)
    fx_i, fy_i = intrinsics_i[0, 0], intrinsics_i[1, 1]
    cx_i, cy_i = intrinsics_i[0, 2], intrinsics_i[1, 2]
    
    x_cam_i = (u_samples - cx_i) * depth_samples / fx_i
    y_cam_i = (v_samples - cy_i) * depth_samples / fy_i
    z_cam_i = depth_samples
    
    # Stack into homogeneous coordinates
    points_cam_i = np.stack([x_cam_i, y_cam_i, z_cam_i, np.ones_like(x_cam_i)], axis=1)
    
    # Transform to world coordinates
    cam_to_world_i = np.linalg.inv(extrinsics_i)
    points_world = (cam_to_world_i @ points_cam_i.T).T
    
    # Transform to camera j coordinates
    points_cam_j = (extrinsics_j @ points_world.T).T
    
    # Project to image j
    x_j = points_cam_j[:, 0]
    y_j = points_cam_j[:, 1]
    z_j = points_cam_j[:, 2]
    
    # Filter points behind camera j
    valid_depth = z_j > 0.01
    
    fx_j, fy_j = intrinsics_j[0, 0], intrinsics_j[1, 1]
    cx_j, cy_j = intrinsics_j[0, 2], intrinsics_j[1, 2]
    
    u_j = fx_j * x_j / z_j + cx_j
    v_j = fy_j * y_j / z_j + cy_j
    
    # Filter points within image bounds
    valid_bounds = (u_j >= 0) & (u_j < W - 1) & (v_j >= 0) & (v_j < H - 1) & valid_depth
    
    if np.sum(valid_bounds) < 100:
        return None, 0
    
    u_j = u_j[valid_bounds]
    v_j = v_j[valid_bounds]
    z_j = z_j[valid_bounds]  # True depth in camera j
    
    # Sample inverse depth from view j at projected locations (bilinear)
    u_floor = np.floor(u_j).astype(int)
    v_floor = np.floor(v_j).astype(int)
    u_ceil = np.minimum(u_floor + 1, W - 1)
    v_ceil = np.minimum(v_floor + 1, H - 1)
    
    u_frac = u_j - u_floor
    v_frac = v_j - v_floor
    
    inv_depth_j_sampled = (
        inv_depth_j_np[v_floor, u_floor] * (1 - u_frac) * (1 - v_frac) +
        inv_depth_j_np[v_floor, u_ceil] * u_frac * (1 - v_frac) +
        inv_depth_j_np[v_ceil, u_floor] * (1 - u_frac) * v_frac +
        inv_depth_j_np[v_ceil, u_ceil] * u_frac * v_frac
    )
    
    # Compute inverse depth from reprojected points (true inverse depth in j)
    inv_depth_true_j = 1.0 / z_j
    
    # Filter invalid samples
    valid_inv = (inv_depth_j_sampled > 1e-4) & (inv_depth_true_j > 1e-4)
    inv_depth_j_sampled = inv_depth_j_sampled[valid_inv]
    inv_depth_true_j = inv_depth_true_j[valid_inv]
    
    if len(inv_depth_j_sampled) < 50:
        return None, 0
    
    # RANSAC for robust scale estimation
    # scale = inv_depth_j_sampled / inv_depth_true_j = s_j / s_i (when s_i = 1)
    # But we want the scale to apply to predicted inv_depth to match true
    # true_inv_depth = scale * predicted_inv_depth
    # scale = true_inv_depth / predicted_inv_depth
    scale_samples = inv_depth_true_j / inv_depth_j_sampled
    
    best_scale = None
    best_inliers = 0
    
    for _ in range(100):
        idx = np.random.randint(len(scale_samples))
        scale = scale_samples[idx]
        
        # Count inliers
        scaled_pred = inv_depth_j_sampled * scale
        relative_errors = np.abs(scaled_pred - inv_depth_true_j) / inv_depth_true_j
        inliers = np.sum(relative_errors < inlier_threshold)
        
        if inliers > best_inliers:
            best_inliers = inliers
            best_scale = scale
    
    # Refine scale using all inliers
    if best_scale is not None and best_inliers >= 30:
        scaled_pred = inv_depth_j_sampled * best_scale
        relative_errors = np.abs(scaled_pred - inv_depth_true_j) / inv_depth_true_j
        inlier_mask = relative_errors < inlier_threshold
        
        # Least squares refinement
        refined_scale = (
            np.sum(inv_depth_true_j[inlier_mask] * inv_depth_j_sampled[inlier_mask]) /
            np.sum(inv_depth_j_sampled[inlier_mask] ** 2)
        )
        return refined_scale, best_inliers
    
    return None, 0


def solve_global_scales(
    num_views: int,
    pairwise_scales: list[tuple[int, int, float, int]],
    anchor_view: int = 0,
) -> np.ndarray:
    """Solve for global scales given pairwise relative scale constraints.
    
    We solve in log-space: log(s_j) - log(s_i) = log(relative_scale_ij)
    
    Args:
        num_views: Total number of views
        pairwise_scales: List of (i, j, relative_scale, num_inliers) tuples
            where relative_scale = s_j / s_i
        anchor_view: View to anchor at scale = 1.0
    
    Returns:
        Array of global scales for each view
    """
    if len(pairwise_scales) == 0:
        return np.ones(num_views)
    
    # Build linear system in log space
    # For each constraint: log(s_j) - log(s_i) = log(relative_scale)
    rows = []
    cols = []
    data = []
    b = []
    
    for constraint_idx, (i, j, rel_scale, num_inliers) in enumerate(pairwise_scales):
        if rel_scale is None or rel_scale <= 0:
            continue
        
        # Weight by number of inliers
        weight = np.sqrt(num_inliers)
        
        # log(s_j) - log(s_i) = log(rel_scale)
        rows.extend([constraint_idx, constraint_idx])
        cols.extend([j, i])
        data.extend([weight, -weight])
        b.append(weight * np.log(rel_scale))
    
    if len(b) == 0:
        return np.ones(num_views)
    
    # Add anchor constraint: log(s_anchor) = 0 with high weight
    anchor_weight = 1000.0
    constraint_idx = len(b)
    rows.append(constraint_idx)
    cols.append(anchor_view)
    data.append(anchor_weight)
    b.append(0.0)
    
    # Solve using sparse least squares
    A = csr_matrix((data, (rows, cols)), shape=(len(b), num_views))
    b = np.array(b)
    
    result = lsqr(A, b)
    log_scales = result[0]
    
    # Convert back from log space
    scales = np.exp(log_scales)
    
    return scales


def align_depths_globally(
    inverse_depths: list[torch.Tensor],
    extrinsics_list: list[np.ndarray],
    intrinsics_list: list[np.ndarray],
    depth_shape: tuple[int, int],
    min_overlap_inliers: int = 50,
) -> list[float]:
    """Align depth scales globally across all views via overlapping reprojection.
    
    Args:
        inverse_depths: List of inverse depth maps (H, W) for each view
        extrinsics_list: List of 4x4 world-to-camera matrices
        intrinsics_list: List of 4x4 intrinsics matrices (at depth map resolution)
        depth_shape: (H, W) shape of depth maps
        min_overlap_inliers: Minimum inliers required to accept a pairwise constraint
    
    Returns:
        List of global scale factors for each view
    """
    num_views = len(inverse_depths)
    pairwise_scales = []
    
    print(f"  Computing pairwise scales for {num_views} views...")
    
    # Compute pairwise scales for all view pairs
    for i in range(num_views):
        for j in range(i + 1, num_views):
            # Scale from i to j: we reproject i's depth to j and compare with j's prediction
            rel_scale, num_inliers = compute_pairwise_scale(
                inverse_depths[i],
                inverse_depths[j],
                extrinsics_list[i],
                extrinsics_list[j],
                intrinsics_list[i],
                intrinsics_list[j],
                depth_shape,
            )
            
            if rel_scale is not None and num_inliers >= min_overlap_inliers:
                pairwise_scales.append((i, j, rel_scale, num_inliers))
                print(f"    Views {i}-{j}: scale={rel_scale:.4f}, inliers={num_inliers}")
    
    print(f"  Found {len(pairwise_scales)} valid pairwise constraints")
    
    # Solve for global scales
    scales = solve_global_scales(num_views, pairwise_scales, anchor_view=0)
    
    return scales.tolist()


# =============================================================================
# Base Gaussian Generation with Aligned Depth
# =============================================================================

def base_values_to_gaussians3d(
    base_values: GaussianBaseValues,
    global_scale: torch.Tensor | None,
    composer,
) -> Gaussians3D:
    """Convert GaussianBaseValues to Gaussians3D using zero deltas.
    
    This extracts the Base Gaussians without any refinement from the decoder.
    """
    device = base_values.mean_x_ndc.device
    batch_size = base_values.mean_x_ndc.shape[0]
    num_layers = base_values.mean_x_ndc.shape[2]
    height = base_values.mean_x_ndc.shape[3]
    width = base_values.mean_x_ndc.shape[4]
    
    # Create zero deltas (14 channels: 3 mean + 3 scale + 4 quat + 3 color + 1 opacity)
    zero_delta = torch.zeros(
        batch_size, 14, num_layers, height, width,
        device=device, dtype=base_values.mean_x_ndc.dtype
    )
    
    # Use composer with zero deltas to get base gaussians
    gaussians = composer(
        delta=zero_delta,
        base_values=base_values,
        global_scale=global_scale,
        flatten_output=True,
    )
    return gaussians


@torch.no_grad()
def predict_base_gaussians_with_aligned_depth(
    predictor: RGBGaussianPredictor,
    image: np.ndarray,
    intrinsics: np.ndarray,
    aligned_depth: torch.Tensor,
    device: torch.device,
) -> Gaussians3D:
    """Predict Base Gaussians using pre-aligned depth.
    
    Args:
        predictor: The gaussian predictor model.
        image: Input RGB image as numpy array (H, W, 3).
        intrinsics: 4x4 camera intrinsics matrix.
        aligned_depth: Pre-aligned depth map (H, W) at internal resolution.
        device: Torch device.
    
    Returns:
        Gaussians in camera coordinates.
    """
    internal_shape = (1536, 1536)
    
    # Preprocess image
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    
    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )
    
    # Use the aligned depth directly (add batch and channel dims)
    aligned_depth_4d = aligned_depth[None, None]  # (1, 1, H, W)
    
    # Get base gaussians from initializer with aligned depth
    init_output = predictor.init_model(image_resized_pt, aligned_depth_4d)
    
    # Convert to Gaussians3D using zero deltas
    gaussians_ndc = base_values_to_gaussians3d(
        init_output.gaussian_base_values,
        init_output.global_scale,
        predictor.gaussian_composer,
    )
    
    # Use actual intrinsics for unprojection, scaled for internal shape
    intrinsics_pt = torch.from_numpy(intrinsics).float().to(device)
    intrinsics_resized = intrinsics_pt.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height
    
    # Unproject from NDC to camera space (with identity extrinsics = camera space)
    gaussians_camera = unproject_gaussians(
        gaussians_ndc, torch.eye(4).to(device), intrinsics_resized, internal_shape
    )
    
    return gaussians_camera


def transform_gaussians_to_world(
    gaussians: Gaussians3D,
    extrinsics: torch.Tensor,
) -> Gaussians3D:
    """Transform gaussians from camera space to world space.
    
    Args:
        gaussians: Gaussians in camera coordinates
        extrinsics: 4x4 world-to-camera matrix
    
    Returns:
        Gaussians in world coordinates
    """
    # Invert extrinsics to get camera-to-world transform
    camera_to_world = torch.linalg.inv(extrinsics)
    return apply_transform(gaussians, camera_to_world[:3])


def merge_gaussians(gaussians_list: list[Gaussians3D]) -> Gaussians3D:
    """Merge multiple Gaussians3D into one."""
    return Gaussians3D(
        mean_vectors=torch.cat([g.mean_vectors for g in gaussians_list], dim=1),
        singular_values=torch.cat([g.singular_values for g in gaussians_list], dim=1),
        quaternions=torch.cat([g.quaternions for g in gaussians_list], dim=1),
        colors=torch.cat([g.colors for g in gaussians_list], dim=1),
        opacities=torch.cat([g.opacities for g in gaussians_list], dim=1),
    )


# =============================================================================
# Final Gaussian Sampling (FPS)
# =============================================================================

def sample_gaussians_fps(
    gaussians: Gaussians3D,
    num_samples: int,
) -> Gaussians3D:
    """Sample N gaussians using Farthest Point Sampling on 3D positions.
    
    This ensures the sampled gaussians are spatially well-distributed.
    
    Args:
        gaussians: Input gaussians
        num_samples: Number of gaussians to sample
    
    Returns:
        Sampled gaussians
    """
    device = gaussians.mean_vectors.device
    N = gaussians.mean_vectors.shape[1]
    
    if num_samples >= N:
        return gaussians
    
    print(f"  Sampling {num_samples} gaussians from {N} using FPS...")
    
    # Get positions (1, N, 3) -> (N, 3)
    positions = gaussians.mean_vectors[0]  # (N, 3)
    
    # FPS algorithm
    selected = []
    
    # Start with the point farthest from centroid
    centroid = positions.mean(dim=0)
    distances_to_centroid = torch.norm(positions - centroid, dim=1)
    first_idx = distances_to_centroid.argmax().item()
    selected.append(first_idx)
    
    # Distance to nearest selected point for each point
    min_distances = torch.full((N,), float('inf'), device=device)
    
    for i in range(num_samples - 1):
        if (i + 1) % 10000 == 0:
            print(f"    FPS progress: {i + 1}/{num_samples}")
        
        # Update min distances based on last selected point
        last_selected = selected[-1]
        distances = torch.norm(positions - positions[last_selected], dim=1)
        min_distances = torch.minimum(min_distances, distances)
        
        # Mark already selected as -inf so they won't be picked
        min_distances[selected] = -float('inf')
        
        # Select point with maximum min distance
        next_idx = min_distances.argmax().item()
        selected.append(next_idx)
    
    indices = torch.tensor(selected, device=device)
    
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors[:, indices],
        singular_values=gaussians.singular_values[:, indices],
        quaternions=gaussians.quaternions[:, indices],
        colors=gaussians.colors[:, indices],
        opacities=gaussians.opacities[:, indices],
    )


def sample_gaussians_random(
    gaussians: Gaussians3D,
    num_samples: int,
    seed: int = 42,
) -> Gaussians3D:
    """Randomly sample N gaussians from the set.
    
    Args:
        gaussians: Input gaussians
        num_samples: Number of gaussians to sample
        seed: Random seed
    
    Returns:
        Sampled gaussians
    """
    N = gaussians.mean_vectors.shape[1]
    
    if num_samples >= N:
        return gaussians
    
    torch.manual_seed(seed)
    indices = torch.randperm(N)[:num_samples]
    
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors[:, indices],
        singular_values=gaussians.singular_values[:, indices],
        quaternions=gaussians.quaternions[:, indices],
        colors=gaussians.colors[:, indices],
        opacities=gaussians.opacities[:, indices],
    )


# =============================================================================
# Rendering
# =============================================================================

def render_view(
    gaussians: Gaussians3D,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    device: torch.device,
) -> np.ndarray:
    """Render gaussians from a specific view."""
    renderer = GSplatRenderer(color_space="linearRGB")
    
    output = renderer(
        gaussians.to(device),
        extrinsics=extrinsics[None].to(device),
        intrinsics=intrinsics[None].to(device),
        image_width=width,
        image_height=height,
    )
    
    # Convert to uint8 numpy array
    color = (output.color[0].permute(1, 2, 0).cpu() * 255.0).to(dtype=torch.uint8).numpy()
    return color


# =============================================================================
# Camera Selection (FPS)
# =============================================================================

def camera_distance(
    pos_i: np.ndarray, pos_j: np.ndarray,
    fwd_i: np.ndarray, fwd_j: np.ndarray,
    rad_i: np.ndarray, rad_j: np.ndarray,
    lambda1: float, lambda2: float,
) -> float:
    """Compute distance between two cameras for coverage selection."""
    d_pos = np.linalg.norm(pos_i - pos_j)
    cos_fwd = np.clip(np.dot(fwd_i, fwd_j), -1, 1)
    angle_fwd = np.arccos(cos_fwd)
    cos_rad = np.clip(np.dot(rad_i, rad_j), -1, 1)
    angle_rad = np.arccos(cos_rad)
    return d_pos + lambda1 * angle_fwd + lambda2 * angle_rad


def select_cameras_fps(
    images: dict[int, ImageData],
    num_select: int,
) -> list[ImageData]:
    """Select cameras using Farthest Point Sampling for maximal scene coverage."""
    image_list = list(images.values())
    n = len(image_list)
    
    if num_select >= n:
        return image_list
    
    extrinsics_list = [get_extrinsics_from_image(img) for img in image_list]
    positions = np.array([get_camera_position(ext) for ext in extrinsics_list])
    forwards = np.array([get_camera_forward(ext) for ext in extrinsics_list])
    
    forwards = forwards / np.linalg.norm(forwards, axis=1, keepdims=True)
    
    center = positions.mean(axis=0)
    radials = positions - center
    radial_norms = np.linalg.norm(radials, axis=1, keepdims=True)
    radials = radials / np.maximum(radial_norms, 1e-8)
    
    scene_scale = radial_norms.mean()
    lambda1 = 0.5 * scene_scale
    lambda2 = 1.0 * scene_scale
    
    selected = [int(np.argmax(radial_norms.flatten()))]
    remaining = set(range(n)) - {selected[0]}
    
    while len(selected) < num_select:
        best_idx, best_dist = -1, -1.0
        
        for j in remaining:
            min_dist = min(
                camera_distance(
                    positions[i], positions[j],
                    forwards[i], forwards[j],
                    radials[i], radials[j],
                    lambda1, lambda2,
                )
                for i in selected
            )
            if min_dist > best_dist:
                best_dist, best_idx = min_dist, j
        
        selected.append(best_idx)
        remaining.remove(best_idx)
    
    return [image_list[i] for i in selected]


# =============================================================================
# Main Pipeline
# =============================================================================

def load_mipnerf360_dataset(
    dataset_path: Path,
    images_folder: str = "images_2",
) -> tuple[dict[int, Camera], dict[int, ImageData], dict[int, Point3D], Path]:
    """Load MipNeRF360 dataset structure."""
    sparse_path = dataset_path / "sparse" / "0"
    cameras = read_cameras_bin(sparse_path / "cameras.bin")
    images = read_images_bin(sparse_path / "images.bin")
    points3D = read_points3d_bin(sparse_path / "points3D.bin")
    images_path = dataset_path / images_folder
    return cameras, images, points3D, images_path


def main():
    parser = argparse.ArgumentParser(
        description="Multi-view inference with global depth scale alignment"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=Path,
        required=True,
        help="Path to MipNeRF360 dataset directory",
    )
    parser.add_argument(
        "--num-views", "-k",
        type=int,
        default=5,
        help="Number of camera views to sample (K)",
    )
    parser.add_argument(
        "--num-gaussians", "-n",
        type=int,
        default=None,
        help="Number of final gaussians to sample (N). If not set, keeps all.",
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=Path,
        default=Path("./checkpoint/sharp_2572gikvuh.pt"),
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("./output"),
        help="Output directory",
    )
    parser.add_argument(
        "--images-folder",
        type=str,
        default="images_2",
        help="Name of images folder (e.g., 'images', 'images_2', 'images_4')",
    )
    parser.add_argument(
        "--sampling-method",
        choices=["fps", "random"],
        default="random",
        help="Method for final gaussian sampling: 'fps' (spatially distributed) or 'random'",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--skip-rendering",
        action="store_true",
        help="Skip rendering step (only save gaussians)",
    )
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("Loading model...")
    state_dict = torch.load(args.checkpoint, weights_only=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval()
    predictor.to(device)
    
    # Load dataset
    print(f"Loading dataset from {args.dataset}...")
    cameras, images, points3D, images_path = load_mipnerf360_dataset(
        args.dataset, args.images_folder
    )
    print(f"Found {len(cameras)} cameras, {len(images)} images")
    
    # ==========================================================================
    # Step 1: Sample K camera views using FPS
    # ==========================================================================
    print(f"\n[Step 1] Selecting {args.num_views} views using FPS...")
    sampled_images = select_cameras_fps(images, args.num_views)
    print(f"Selected views: {[img.name for img in sampled_images]}")
    
    # ==========================================================================
    # Step 2 & 3: Predict monocular depth and convert to inverse depth
    # ==========================================================================
    print(f"\n[Step 2-3] Predicting depth and converting to inverse depth...")
    
    internal_shape = (1536, 1536)
    inverse_depths = []
    depths = []
    view_data = []
    
    for i, img_data in enumerate(sampled_images):
        print(f"  Processing view {i+1}/{len(sampled_images)}: {img_data.name}")
        
        # Load image
        img_path = images_path / img_data.name
        if not img_path.exists():
            print(f"    Warning: Image not found at {img_path}, skipping...")
            continue
        
        image = np.array(Image.open(img_path).convert("RGB"))
        height, width = image.shape[:2]
        
        # Get camera parameters
        cam = cameras[img_data.camera_id]
        intrinsics_np = intrinsic_4x4_from_camera(cam)
        extrinsics_np = get_extrinsics_from_image(img_data)
        
        # Scale intrinsics if image was resized
        scale_x = width / cam.width
        scale_y = height / cam.height
        intrinsics_np[0, 0] *= scale_x
        intrinsics_np[0, 2] *= scale_x
        intrinsics_np[1, 1] *= scale_y
        intrinsics_np[1, 2] *= scale_y
        
        # Predict inverse depth
        inv_depth, depth = predict_inverse_depth(predictor, image, intrinsics_np, device)
        inverse_depths.append(inv_depth)
        depths.append(depth)
        
        # Intrinsics at internal resolution (for depth alignment)
        intrinsics_internal = intrinsics_np.copy()
        intrinsics_internal[0] *= internal_shape[0] / width
        intrinsics_internal[1] *= internal_shape[1] / height
        
        view_data.append({
            "name": img_data.name,
            "image": image,
            "intrinsics": intrinsics_np,
            "intrinsics_internal": intrinsics_internal,
            "extrinsics": extrinsics_np,
            "width": width,
            "height": height,
        })
    
    if len(view_data) < 2:
        print("Error: Need at least 2 valid views!")
        return
    
    # ==========================================================================
    # Step 4: Solve global scale per camera via overlapping reprojection
    # ==========================================================================
    print(f"\n[Step 4] Solving global scales via overlapping reprojection...")
    
    global_scales = align_depths_globally(
        inverse_depths,
        [v["extrinsics"] for v in view_data],
        [v["intrinsics_internal"] for v in view_data],
        internal_shape,
    )
    
    print(f"Global scales: {[f'{s:.4f}' for s in global_scales]}")
    
    # Apply scales to get aligned depths
    aligned_depths = []
    for i, (inv_depth, scale) in enumerate(zip(inverse_depths, global_scales)):
        # aligned_inv_depth = scale * inv_depth
        # aligned_depth = 1 / aligned_inv_depth = 1 / (scale * inv_depth)
        aligned_depth = 1.0 / (scale * inv_depth).clamp(min=1e-4)
        aligned_depths.append(aligned_depth)
        print(f"  View {i}: scale={scale:.4f}, "
              f"depth range=[{aligned_depth.min():.2f}, {aligned_depth.max():.2f}]")
    
    # ==========================================================================
    # Step 5: Generate base gaussians for each view and fuse
    # ==========================================================================
    print(f"\n[Step 5] Generating base gaussians with aligned depth...")
    
    all_gaussians_world = []
    
    for i, (view, aligned_depth) in enumerate(zip(view_data, aligned_depths)):
        print(f"  Generating gaussians for view {i+1}: {view['name']}")
        
        # Load image again (or use cached)
        image = view["image"]
        
        # Generate base gaussians using aligned depth
        gaussians_camera = predict_base_gaussians_with_aligned_depth(
            predictor, image, view["intrinsics"], aligned_depth, device
        )
        
        print(f"    Generated {gaussians_camera.mean_vectors.shape[1]} gaussians")
        
        # Transform to world coordinates
        extrinsics_pt = torch.from_numpy(view["extrinsics"]).float().to(device)
        gaussians_world = transform_gaussians_to_world(gaussians_camera, extrinsics_pt)
        
        all_gaussians_world.append(gaussians_world)
    
    # Merge all gaussians
    print(f"\n  Merging gaussians from {len(all_gaussians_world)} views...")
    merged_gaussians = merge_gaussians(all_gaussians_world)
    total_gaussians = merged_gaussians.mean_vectors.shape[1]
    print(f"  Total fused gaussians: {total_gaussians}")
    
    # ==========================================================================
    # Step 6: Sample N final gaussians
    # ==========================================================================
    if args.num_gaussians is not None and args.num_gaussians < total_gaussians:
        print(f"\n[Step 6] Sampling {args.num_gaussians} gaussians using {args.sampling_method}...")
        
        if args.sampling_method == "fps":
            final_gaussians = sample_gaussians_fps(merged_gaussians, args.num_gaussians)
        else:
            final_gaussians = sample_gaussians_random(
                merged_gaussians, args.num_gaussians, args.seed
            )
        
        print(f"  Final gaussians: {final_gaussians.mean_vectors.shape[1]}")
    else:
        final_gaussians = merged_gaussians
        print(f"\n[Step 6] Keeping all {total_gaussians} gaussians")
    
    # ==========================================================================
    # Save results
    # ==========================================================================
    print(f"\nSaving results...")
    
    # Save gaussians
    ply_path = args.output / "gaussians.ply"
    save_ply(
        final_gaussians,
        view_data[0]["intrinsics"][0, 0],
        (view_data[0]["height"], view_data[0]["width"]),
        ply_path,
    )
    print(f"  Saved gaussians to {ply_path}")
    
    # Save scale factors
    scales_path = args.output / "scales.txt"
    with open(scales_path, "w") as f:
        for i, (view, scale) in enumerate(zip(view_data, global_scales)):
            f.write(f"{view['name']}: {scale:.6f}\n")
    print(f"  Saved scales to {scales_path}")
    
    # Render views
    if not args.skip_rendering:
        print(f"\nRendering views...")
        rendered_path = args.output / "rendered"
        gt_path = args.output / "ground_truth"
        rendered_path.mkdir(exist_ok=True)
        gt_path.mkdir(exist_ok=True)
        
        for i, view in enumerate(view_data):
            print(f"  Rendering view {i+1}/{len(view_data)}: {view['name']}")
            
            extrinsics_pt = torch.from_numpy(view["extrinsics"]).float()
            intrinsics_pt = torch.from_numpy(view["intrinsics"]).float()
            
            rendered = render_view(
                final_gaussians,
                extrinsics_pt,
                intrinsics_pt,
                view["width"],
                view["height"],
                device,
            )
            
            stem = Path(view["name"]).stem
            Image.fromarray(rendered).save(rendered_path / f"{stem}.png")
            Image.fromarray(view["image"]).save(gt_path / f"{stem}.png")
    
    print(f"\nDone! Results saved to {args.output}")


if __name__ == "__main__":
    main()

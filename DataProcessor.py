# DataProcessor.py
"""
This script defines the PyTorch Dataset for loading and processing KITTI data.

The primary class, `KITTIDataset`, handles the loading of synchronized stereo
images, 3D LiDAR point clouds, and the associated calibration files. It has been
refactored to dynamically calculate the stereo baseline from the camera projection
matrices for higher accuracy.

Key functionalities include:
- Parsing KITTI calibration files.
- Dynamically calculating the stereo baseline.
- Loading and synchronizing left/right images and LiDAR scans.
- Transforming LiDAR points into the camera's coordinate frame.
- Filtering LiDAR points based on depth and camera frustum.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.interpolate import griddata
from torch.utils.data import Dataset, default_collate
import cv2


class KITTIDataset(Dataset):
    """
    Dataset class for loading and processing KITTI data for depth estimation.

    Handles loading synchronized stereo images, LiDAR point clouds, and all necessary
    calibration data for specified sequences. It dynamically calculates the stereo
    baseline from calibration files for improved accuracy.
    """

    def __init__(self, root_dir: str, sequences: List[str], min_depth: float = 0.1, max_depth: float = 80.0):
        """
        Args:
            root_dir (str): Path to the root of a KITTI date folder (e.g., 'data/2011_09_26').
            sequences (List[str]): List of sequence names to include (e.g., ['2011_09_26_drive_0005_sync']).
            min_depth (float): Minimum depth value to consider for LiDAR points.
            max_depth (float): Maximum depth value to consider for LiDAR points.
        """
        self.root_path = Path(root_dir)
        self.sequences = sequences
        self.min_depth = min_depth
        self.max_depth = max_depth

        self.image_paths: List[Tuple[Path, Path]] = []
        self.lidar_paths: List[Path] = []

        # Load calibration data once, as it's shared across all sequences for a given date.
        self._load_calibration_data()

        # Populate file paths for all specified sequences.
        self._populate_paths()

    def _load_calibration_data(self) -> None:
        """
        Loads essential calibration matrices and computes the stereo baseline dynamically.
        The baseline is the physical distance between the left and right camera centers.
        """
        cam_to_cam_path = self.root_path / 'calib_cam_to_cam.txt'
        velo_to_cam_path = self.root_path / 'calib_velo_to_cam.txt'

        cam_calib_raw = self._parse_calib_file(cam_to_cam_path)
        velo_calib_raw = self._parse_calib_file(velo_to_cam_path)

        # --- Load Projection Matrices ---
        # Projection matrix for the left color camera (image_02)
        self.P_rect_02 = np.array([float(x) for x in cam_calib_raw['P_rect_02'].split()]).reshape(3, 4)
        # Projection matrix for the right color camera (image_03)
        P_rect_03 = np.array([float(x) for x in cam_calib_raw['P_rect_03'].split()]).reshape(3, 4)

        # --- Transformation from Velodyne LiDAR to left camera frame ---
        R_velo_to_cam = np.array([float(x) for x in velo_calib_raw['R'].split()]).reshape(3, 3)
        T_velo_to_cam = np.array([float(x) for x in velo_calib_raw['T'].split()]).reshape(3, 1)
        self.V2C_transform = np.vstack((np.hstack((R_velo_to_cam, T_velo_to_cam)), [0, 0, 0, 1]))

        # --- Calculate baseline dynamically ---
        # The baseline is derived from the horizontal translation component (tx)
        # of the projection matrices for the left and right cameras.
        # Formula: b = (tx_left - tx_right) / fx
        fx = self.P_rect_02[0, 0]
        tx_left = self.P_rect_02[0, 3]
        tx_right = P_rect_03[0, 3]
        self.baseline = (tx_left - tx_right) / fx  # Result is in meters

        # Get image dimensions from calibration file
        size_key = 'S_rect_02' if 'S_rect_02' in cam_calib_raw else 'S_02'
        self.image_size = tuple(map(int, [float(x) for x in cam_calib_raw[size_key].split()]))

    def _populate_paths(self) -> None:
        """Finds and stores all corresponding image and LiDAR file paths for the sequences."""
        for seq in self.sequences:
            seq_path = self.root_path / seq
            image_02_dir = seq_path / "image_02" / "data"
            image_03_dir = seq_path / "image_03" / "data"
            lidar_dir = seq_path / "velodyne_points" / "data"

            image_files = sorted(image_02_dir.glob("*.png"))

            for img_path in image_files:
                # LiDAR and right image files share the same base name as the left image
                corresponding_lidar = lidar_dir / f"{img_path.stem}.bin"
                corresponding_right_img = image_03_dir / img_path.name

                if corresponding_lidar.exists() and corresponding_right_img.exists():
                    self.image_paths.append((img_path, corresponding_right_img))
                    self.lidar_paths.append(corresponding_lidar)

    def __len__(self) -> int:
        """Returns the total number of samples in the dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Loads and processes data for a single sample.

        Returns:
            A dictionary containing the left/right images, filtered LiDAR points,
            calibration matrices, metadata, and the calculated baseline.
        """
        left_img_path, right_img_path = self.image_paths[idx]
        lidar_path = self.lidar_paths[idx]

        left_image = Image.open(left_img_path).convert("RGB")
        right_image = Image.open(right_img_path).convert("RGB")

        # Load LiDAR points [x, y, z, reflectance]
        lidar_points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)

        # --- LiDAR Point Cloud Processing ---
        # 1. Keep only points in front of the camera (positive x-axis in LiDAR frame)
        lidar_points = lidar_points[lidar_points[:, 0] > 0]

        # 2. Transform LiDAR points from Velodyne frame to camera coordinate frame
        lidar_homogeneous = np.hstack((lidar_points[:, :3], np.ones((lidar_points.shape[0], 1))))
        lidar_in_cam_frame = np.dot(lidar_homogeneous, self.V2C_transform.T)

        # 3. Filter points outside the specified depth range
        depth_mask = (lidar_in_cam_frame[:, 2] > self.min_depth) & (lidar_in_cam_frame[:, 2] < self.max_depth)
        filtered_lidar_points = lidar_in_cam_frame[depth_mask]

        sample = {
            "left_image": np.array(left_image, dtype=np.float32) / 255.0,
            "right_image": np.array(right_image, dtype=np.float32) / 255.0,
            "lidar_points": filtered_lidar_points[:, :3],  # Store xyz only
            "P_rect_02": self.P_rect_02,
            "baseline": self.baseline,
            "filename": left_img_path.name,
        }

        # --- Convert to Tensors ---
        for key in ["left_image", "right_image", "lidar_points", "P_rect_02"]:
            sample[key] = torch.from_numpy(sample[key]).float()
        # Handle baseline separately as it's a single float value
        sample["baseline"] = torch.tensor(sample["baseline"]).float()

        # Permute image dimensions to [C, H, W] for PyTorch
        sample["left_image"] = sample["left_image"].permute(2, 0, 1)
        sample["right_image"] = sample["right_image"].permute(2, 0, 1)

        return sample

    @staticmethod
    def _parse_calib_file(filepath: Path) -> Dict[str, str]:
        """
        Parses a KITTI calibration file into a dictionary.
        This is robust to non-numerical header lines and formatting.
        """
        calib_data = {}
        with open(filepath, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    calib_data[key.strip()] = value.strip()
        return calib_data


def custom_collate(batch: List[Dict]) -> Dict[str, Any]:
    """
    Custom collate function to handle lists of LiDAR points with varying sizes.
    Standard collate would fail because the number of points is different for each sample.
    """
    elem = batch[0]
    collated_batch = {}
    for key in elem:
        if key == 'lidar_points':
            collated_batch[key] = [sample[key] for sample in batch]  # Keep as a list of tensors
        else:
            # Use default collate for all other keys (images, matrices, etc.)
            collated_batch[key] = default_collate([sample[key] for sample in batch])
    return collated_batch


# --- Utility Functions (can be called by other scripts) ---

def project_lidar_to_image(lidar_points: np.ndarray, P_rect: np.ndarray) -> np.ndarray:
    """
    Projects 3D LiDAR points in camera coordinates to 2D image pixel coordinates.

    Args:
        lidar_points (np.ndarray): LiDAR points (Nx3) in camera coordinate frame.
        P_rect (np.ndarray): Projection matrix (3x4) for the camera.

    Returns:
        np.ndarray: Projected points in pixel coordinates [u, v] (Nx2).
    """
    lidar_homogeneous = np.hstack((lidar_points, np.ones((lidar_points.shape[0], 1))))
    projected_homogeneous = np.dot(lidar_homogeneous, P_rect.T)

    # Normalize by the depth (z-coordinate) to get pixel coordinates [u, v]
    # Add a small epsilon to avoid division by zero
    projected_pixels = projected_homogeneous[:, :2] / (projected_homogeneous[:, 2, np.newaxis] + 1e-8)
    return projected_pixels


def generate_sgm_disparity(left_img_gray: np.ndarray, right_img_gray: np.ndarray) -> np.ndarray:
    """
    Generates a disparity map using the OpenCV StereoSGBM algorithm.

    Args:
        left_img_gray (np.ndarray): Left grayscale image (H, W).
        right_img_gray (np.ndarray): Right grayscale image (H, W).

    Returns:
        np.ndarray: Disparity map of type float32. Invalid disparities are set to 0.
    """
    # Parameters are empirically tuned for the KITTI dataset
    window_size = 3
    min_disp = 0
    num_disp = 128  # Must be divisible by 16

    stereo_sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=window_size,
        P1=8 * 3 * window_size ** 2,
        P2=32 * 3 * window_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    disparity_map = stereo_sgbm.compute(left_img_gray, right_img_gray).astype(np.float32) / 16.0
    disparity_map[disparity_map <= 0] = 0  # Set invalid disparities (<=0) to 0
    return disparity_map


def interpolate_lidar_depth(lidar_points: np.ndarray, P_rect: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    """
    Creates a dense depth map by interpolating sparse LiDAR points.

    Args:
        lidar_points (np.ndarray): LiDAR points (Nx3) in camera frame.
        P_rect (np.ndarray): Projection matrix (3x4).
        image_shape (tuple): (height, width) of the target depth map.

    Returns:
        np.ndarray: Interpolated LiDAR depth map. Returns an array of zeros if interpolation fails.
    """
    height, width = image_shape

    # Project LiDAR points onto the image plane to get their (u, v) coordinates
    projected_pixels = project_lidar_to_image(lidar_points, P_rect)
    lidar_depths = lidar_points[:, 2]

    # Filter out points that project outside the image boundaries
    mask = (projected_pixels[:, 0] >= 0) & (projected_pixels[:, 0] < width) & \
           (projected_pixels[:, 1] >= 0) & (projected_pixels[:, 1] < height)

    valid_pixels = projected_pixels[mask]
    valid_depths = lidar_depths[mask]

    # Need at least 3 points to form a triangle for linear interpolation
    if len(valid_pixels) < 3:
        return np.zeros(image_shape, dtype=np.float32)

    # Create a grid of (x, y) coordinates to interpolate onto
    grid_y, grid_x = np.mgrid[0:height, 0:width]

    # Interpolate using linear method to create a dense depth map
    interp_map = griddata(
        points=valid_pixels,
        values=valid_depths,
        xi=(grid_x, grid_y),
        method='linear',
        fill_value=0  # Fill areas with no data with 0
    )
    return interp_map.astype(np.float32)

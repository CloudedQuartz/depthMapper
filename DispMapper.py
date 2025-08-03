# DispMapper.py
"""
Main application script for generating and saving refined depth data for
neural network training.

This script orchestrates the entire data processing pipeline:
1.  Loads data using the KITTIDataset from DataProcessor.
2.  Generates a baseline depth map using the SGM stereo algorithm.
3.  Creates a confidence map based on the proximity of LiDAR points.
4.  Fuses the SGM and LiDAR depth maps using the confidence map as a weight.
5.  Defines a rectangular "region of interest" loss mask.
6.  Saves the final artifacts (images, fused depth, mask) into binary .pkl files
    for efficient loading during model training.
"""

import os
import pickle
from typing import Dict, Any, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

# Import the data processing module
import DataProcessor as dp


# --- Data Structure for Saving ---

class TrainingData:
    """A simple container class for storing the final processed data for a single sample."""

    def __init__(self, left_gray: np.ndarray, right_gray: np.ndarray, fused_depth: np.ndarray, loss_mask: np.ndarray):
        self.left_gray = left_gray
        self.right_gray = right_gray
        self.fused_depth = fused_depth
        self.loss_mask = loss_mask


# --- Core Logic Functions ---

def process_sample(batch: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs the full processing and fusion pipeline on a single data sample from the batch.
    """
    # 1. Extract data from the batch and convert to NumPy arrays
    left_image_tensor = batch["left_image"][0]
    right_image_tensor = batch["right_image"][0]
    lidar_points = batch["lidar_points"][0].numpy()
    P_rect_02 = batch["P_rect_02"][0].numpy()
    baseline = batch["baseline"][0].item()  # Get the dynamically calculated baseline

    # Convert images to NumPy format for OpenCV processing
    left_image_np = left_image_tensor.permute(1, 2, 0).numpy()
    right_image_np = right_image_tensor.permute(1, 2, 0).numpy()
    left_gray = cv2.cvtColor((left_image_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    right_gray = cv2.cvtColor((right_image_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # 2. Generate Baseline SGM Depth
    sgm_disparity_map = dp.generate_sgm_disparity(left_gray, right_gray)
    sgm_depth = disparity_to_depth(sgm_disparity_map, P_rect_02, baseline)

    # 3. Perform Confidence-Based Fusion
    interpolated_lidar_depth = dp.interpolate_lidar_depth(lidar_points, P_rect_02, left_gray.shape)
    confidence_map = create_lidar_confidence_map(
        lidar_points, P_rect_02, left_gray.shape, alpha=config['confidence_alpha']
    )
    final_fused_depth = fuse_with_confidence(sgm_depth, interpolated_lidar_depth, confidence_map)

    # 4. Create the rectangular loss mask
    loss_mask = create_bounding_box_loss_mask(sgm_depth, lidar_points, P_rect_02, left_gray.shape)

    return {
        "image": left_image_np,
        "left_gray": left_gray,
        "right_gray": right_gray,
        "sgm_depth": sgm_depth,
        "confidence_map": confidence_map,
        "final_fused_depth": final_fused_depth,
        "loss_mask": loss_mask,
        "filename": batch["filename"][0]
    }


def disparity_to_depth(disparity_map: np.ndarray, P_rect: np.ndarray, baseline: float) -> np.ndarray:
    """Converts a disparity map to a depth map using the stereo geometry formula."""
    focal_length = P_rect[0, 0]  # Focal length in pixels

    # Create a mask for valid disparity values (must be > 0)
    valid_mask = disparity_map > 0
    depth_map = np.zeros_like(disparity_map, dtype=np.float32)

    # Apply the formula: depth = (baseline * focal_length) / disparity
    depth_map[valid_mask] = (baseline * focal_length) / disparity_map[valid_mask]
    return depth_map


def create_lidar_confidence_map(
        lidar_points: np.ndarray,
        P_rect: np.ndarray,
        image_shape: Tuple[int, int],
        alpha: float
) -> np.ndarray:
    """
    Creates a smooth confidence map based on proximity to projected LiDAR points.
    Confidence is 1.0 at LiDAR points and decays exponentially with distance.
    """
    height, width = image_shape
    # Create a "seed map" with 1s at the exact pixel locations of LiDAR points
    seed_map = np.zeros(image_shape, dtype=np.uint8)

    projected_pixels = dp.project_lidar_to_image(lidar_points, P_rect).astype(int)

    # Filter points that fall within the image dimensions
    mask = (projected_pixels[:, 0] >= 0) & (projected_pixels[:, 0] < width) & \
           (projected_pixels[:, 1] >= 0) & (projected_pixels[:, 1] < height)
    u_coords, v_coords = projected_pixels[mask, 0], projected_pixels[mask, 1]

    # Set the seed map pixels to 255 (max value for uint8)
    seed_map[v_coords, u_coords] = 255

    # Calculate the distance from every pixel to the nearest seed point
    dist_transform = cv2.distanceTransform(255 - seed_map, cv2.DIST_L2, 5)
    cv2.normalize(dist_transform, dist_transform, 0, 1.0, cv2.NORM_MINMAX)

    # Convert distance to confidence using an exponential decay function
    confidence_map = np.exp(-alpha * dist_transform)
    return confidence_map.astype(np.float32)


def fuse_with_confidence(sgm_depth: np.ndarray, lidar_depth: np.ndarray, confidence_map: np.ndarray) -> np.ndarray:
    """Performs a weighted average fusion based on the LiDAR confidence map."""
    # Final depth is a combination of LiDAR and SGM, weighted by confidence
    return (confidence_map * lidar_depth) + ((1 - confidence_map) * sgm_depth)


def create_bounding_box_loss_mask(
        sgm_depth: np.ndarray,
        lidar_points: np.ndarray,
        P_rect: np.ndarray,
        image_shape: Tuple[int, int]
) -> np.ndarray:
    """Creates a rectangular loss mask from the intersection of valid data regions."""
    height, width = image_shape
    loss_mask = np.zeros(image_shape, dtype=np.uint8)

    # Find the valid region for SGM depth
    valid_sgm_cols = np.where(np.any(sgm_depth > 0, axis=0))[0]
    if not valid_sgm_cols.any(): return loss_mask
    sgm_x_min = valid_sgm_cols[0]

    # Find the bounding box of projected LiDAR points
    projected_pixels = dp.project_lidar_to_image(lidar_points, P_rect).astype(int)
    mask = (projected_pixels[:, 0] >= 0) & (projected_pixels[:, 0] < width) & \
           (projected_pixels[:, 1] >= 0) & (projected_pixels[:, 1] < height)
    valid_pixels = projected_pixels[mask]
    if valid_pixels.shape[0] == 0: return loss_mask
    lidar_x_min, lidar_y_min = valid_pixels.min(axis=0)
    lidar_x_max, lidar_y_max = valid_pixels.max(axis=0)

    # The final mask is the intersection of the two valid regions
    final_x_min = max(sgm_x_min, lidar_x_min)
    final_x_max = lidar_x_max
    final_y_min, final_y_max = lidar_y_min, lidar_y_max

    if final_x_min < final_x_max and final_y_min < final_y_max:
        loss_mask[final_y_min:final_y_max, final_x_min:final_x_max] = 1
    return loss_mask


# --- Visualization Function ---

def visualize_fusion_pipeline(results: Dict[str, Any]):
    """Visualizes the key steps of the fusion pipeline and the final result."""
    fig, axes = plt.subplots(2, 2, figsize=(20, 11))
    fig.suptitle(f"Confidence-Based Fusion Pipeline: {results['filename']}", fontsize=16)

    sgm_depth = results['sgm_depth']
    # Use a consistent color scale for depth maps
    vmax = np.percentile(sgm_depth[sgm_depth > 0], 98) if np.any(sgm_depth > 0) else 80.0

    # 1. Final Depth with Loss Mask Overlay
    ax_overlay = axes[0, 0]
    ax_overlay.imshow(results['image'])
    ax_overlay.set_title("Final Depth in Training Region (Overlay)")
    rows, cols = np.where(results['loss_mask'] == 1)
    depth_values = results['final_fused_depth'][rows, cols]
    scatter = ax_overlay.scatter(cols, rows, c=depth_values, cmap='viridis', s=1, vmax=vmax, alpha=0.1)
    fig.colorbar(scatter, ax=ax_overlay, label='Depth (m)', shrink=0.8)

    # 2. Baseline SGM Depth
    axes[0, 1].imshow(sgm_depth, cmap='viridis', vmax=vmax)
    axes[0, 1].set_title("SGM Depth (Baseline)")

    # 3. LiDAR Confidence Map
    im_conf = axes[1, 0].imshow(results['confidence_map'], cmap='magma', vmin=0, vmax=1)
    axes[1, 0].set_title("LiDAR Confidence Map (Weight)")
    fig.colorbar(im_conf, ax=axes[1, 0], label='Confidence Weight', shrink=0.8)

    # 4. Final Fused Depth
    axes[1, 1].imshow(results['final_fused_depth'], cmap='viridis', vmax=vmax)
    axes[1, 1].set_title("Final Fused Depth (Full View)")

    for ax in axes.ravel(): ax.axis('off')
    plt.show()


# --- Main Execution Block ---

if __name__ == "__main__":
    # --- Configuration ---
    config = {
        "dataset_root": "C:\\Users\\ayanp\\LocalDocuments\\depthMapper_dataset\\2011_09_28",
        "sequences": ["2011_09_28_drive_0016_sync"],
        "batch_size": 1,
        "confidence_alpha": 5.0,  # Controls how quickly confidence decays from LiDAR points
        "visualize_first_sample": True,
        "output_dir": "testing_output"
    }

    # --- Create Output Directory ---
    os.makedirs(config['output_dir'], exist_ok=True)

    # --- Dataset and DataLoader Setup ---
    kitti_dataset = dp.KITTIDataset(root_dir=config['dataset_root'], sequences=config['sequences'])
    kitti_dataloader = DataLoader(
        kitti_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=dp.custom_collate
    )

    print(f"Loaded {len(kitti_dataset)} samples. Starting processing...")

    # --- Main Processing Loop ---
    for i, batch in enumerate(kitti_dataloader):
        # 1. Run the full processing pipeline for the sample
        results = process_sample(batch, config)

        # 2. Package the final data into the TrainingData object for saving
        training_sample = TrainingData(
            left_gray=results['left_gray'],
            right_gray=results['right_gray'],
            fused_depth=results['final_fused_depth'],
            loss_mask=results['loss_mask']
        )

        # 3. Save the object to a binary .pkl file
        output_filename = os.path.join(config['output_dir'], f"{results['filename'].replace('.png', '.pkl')}")
        with open(output_filename, 'wb') as f:
            pickle.dump(training_sample, f)

        print(f"Processed and saved: {output_filename} ({i + 1}/{len(kitti_dataset)})")

        # 4. Visualize the first sample if enabled
        if i == 0 and config['visualize_first_sample']:
            visualize_fusion_pipeline(results)

    print("\n" + "-" * 35)
    print("Data generation complete!")
    print(f"All {len(kitti_dataset)} samples saved to '{config['output_dir']}'")
    print("-" * 35)

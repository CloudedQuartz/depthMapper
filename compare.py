# compare.py
"""
This script provides a side-by-side comparison of the trained neural network's
depth prediction against a classic computer vision method (Semi-Global Matching)
and the ground truth data.

This is crucial for research to quantitatively and qualitatively assess the
improvements made by the deep learning model.

It performs the following steps:
1.  Loads the trained DepthUNet model from the saved .pth file.
2.  Loads the test data from the .pkl files, which contain the stereo images,
    ground truth depth, and the loss mask.
3.  For each test sample:
    a. Runs the trained model to get its depth prediction.
    b. Runs the SGM algorithm to get a baseline depth prediction.
    c. Calculates error metrics (RMSE, MAE) for both SGM and the trained model
       against the ground truth, using the provided loss mask.
4.  Visualizes the results in a four-panel plot:
    - Original Image
    - Ground Truth Depth (with loss mask highlighted)
    - SGM Depth (Baseline)
    - Our Model's Depth (Predicted)
5.  Calculates and prints the average error metrics over all processed samples.
"""

import os
import pickle
import random
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2

# --- Import from project files ---
from DispMapper import TrainingData


# --- Model Definition (must match the trained model) ---
class DepthUNet(nn.Module):
    """
    A U-Net-like architecture for stereo depth estimation.
    It uses a pre-trained ResNet34 as the encoder.
    """

    def __init__(self):
        super().__init__()
        # --- Encoder ---
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.firstconv = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        # --- Decoder ---
        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder4 = self._make_decoder_block(256 + 256, 256)
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder3 = self._make_decoder_block(128 + 128, 128)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder2 = self._make_decoder_block(64 + 64, 64)
        self.upconv1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.decoder1 = self._make_decoder_block(64 + 64, 64)
        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)

    def _make_decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.firstconv(x);
        x1 = self.firstbn(x1);
        x1 = self.firstrelu(x1)
        x1_pool = self.firstmaxpool(x1)
        e1 = self.encoder1(x1_pool);
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2);
        e4 = self.encoder4(e3)
        d4 = self.upconv4(e4)
        d4 = nn.functional.interpolate(d4, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d4 = torch.cat((d4, e3), dim=1);
        d4 = self.decoder4(d4)
        d3 = self.upconv3(d4)
        d3 = nn.functional.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat((d3, e2), dim=1);
        d3 = self.decoder3(d3)
        d2 = self.upconv2(d3)
        d2 = nn.functional.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat((d2, e1), dim=1);
        d2 = self.decoder2(d2)
        d1 = self.upconv1(d2)
        d1 = nn.functional.interpolate(d1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat((d1, x1), dim=1);
        d1 = self.decoder1(d1)
        out = self.final_conv(d1)
        out = nn.functional.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
        return out


# --- Configuration ---
def get_device():
    if torch.cuda.is_available(): return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available(): return "xpu"
    return "cpu"


CONFIG = {
    "model_path": "best_stereo_depth_model.pth",
    # IMPORTANT: Change this to a directory of .pkl files you want to test on.
    # This should be a separate set from your training/validation data.
    "test_data_dir": "C:\\Users\\ayanp\\PycharmProjects\\DepthMapper\\testing_output",
    "device": get_device(),
    "num_visualizations": 15
}


# --- Helper Functions ---
def load_model(model_path, device):
    print(f"Loading model from {model_path}")
    model = DepthUNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def generate_sgm_depth(left_img, right_img, focal_length, baseline):
    """Generates a depth map using the SGM algorithm."""
    window_size = 3;
    min_disp = 0;
    num_disp = 128
    stereo_sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp, numDisparities=num_disp, blockSize=window_size,
        P1=8 * 3 * window_size ** 2, P2=32 * 3 * window_size ** 2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )
    disparity_map = stereo_sgbm.compute(left_img, right_img).astype(np.float32) / 16.0
    valid_mask = disparity_map > 0
    depth_map = np.zeros_like(disparity_map, dtype=np.float32)
    depth_map[valid_mask] = (baseline * focal_length) / disparity_map[valid_mask]
    return depth_map


def calculate_errors(pred, target, mask):
    """Calculates RMSE and MAE on the masked region."""
    mask = mask.astype(bool)
    if not np.any(mask):
        return float('nan'), float('nan')
    pred_masked = pred[mask]
    target_masked = target[mask]

    mae = np.mean(np.abs(pred_masked - target_masked))
    rmse = np.sqrt(np.mean((pred_masked - target_masked) ** 2))
    return mae, rmse


def visualize_comparison(original_image, gt_depth, sgm_depth, nn_depth, loss_mask):
    """Displays the original image and all three depth maps, highlighting the loss mask."""
    fig, axes = plt.subplots(2, 2, figsize=(20, 11))

    axes[0, 0].imshow(original_image, cmap='gray')
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')

    vmax = np.percentile(gt_depth[gt_depth > 0], 95) if np.any(gt_depth > 0) else 80.0

    axes[0, 1].imshow(gt_depth, cmap='magma', vmax=vmax)
    axes[0, 1].set_title("Ground Truth (Loss Mask Highlighted)")
    axes[0, 1].axis('off')

    # Find coordinates of the loss mask to draw a rectangle
    rows, cols = np.where(loss_mask == 1)
    if len(rows) > 0 and len(cols) > 0:
        y_min, y_max = np.min(rows), np.max(rows)
        x_min, x_max = np.min(cols), np.max(cols)
        rect = patches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                 linewidth=2, edgecolor='r', facecolor='r', alpha=0.2)
        axes[0, 1].add_patch(rect)

    axes[1, 0].imshow(sgm_depth, cmap='magma', vmax=vmax)
    axes[1, 0].set_title("SGM Depth (Baseline)")
    axes[1, 0].axis('off')

    im = axes[1, 1].imshow(nn_depth, cmap='magma', vmax=vmax)
    axes[1, 1].set_title("Our Model's Depth (Predicted)")
    axes[1, 1].axis('off')

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label='Depth (meters)')
    plt.show()


# --- Main Execution Block ---
def compare_models(config: Dict[str, Any]):
    device = torch.device(config["device"])
    model = load_model(config["model_path"], device)

    test_dir = Path(config["test_data_dir"])
    test_files = sorted(list(test_dir.glob("*.pkl")))

    if not test_files:
        print(f"Error: No .pkl test files found in {test_dir}")
        return

    # Shuffle the files to get a random selection
    random.shuffle(test_files)

    print(
        f"Found {len(test_files)} test files. Visualizing and evaluating {config['num_visualizations']} random samples.")

    # We need calibration data for SGM. We assume it's constant for the dataset.
    # This is a simplification; a robust implementation would find the exact calib for each image.
    # For now, we'll hardcode typical KITTI values.
    FOCAL_LENGTH = 721.5377
    BASELINE = 0.54

    # Lists to store errors for final averaging
    sgm_maes, sgm_rmses = [], []
    nn_maes, nn_rmses = [], []

    num_to_process = min(config["num_visualizations"], len(test_files))
    for i in range(num_to_process):
        pkl_path = test_files[i]
        print(f"\n--- Processing: {pkl_path.name} ({i + 1}/{num_to_process}) ---")

        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        # Prepare NN input
        left_img_norm = data.left_gray.astype(np.float32) / 255.0
        right_img_norm = data.right_gray.astype(np.float32) / 255.0
        stereo_image = np.stack([left_img_norm, right_img_norm], axis=0)
        input_tensor = torch.from_numpy(stereo_image).unsqueeze(0).to(device)

        # --- Neural Network Prediction ---
        with torch.no_grad():
            predicted_depth_tensor = model(input_tensor)
        nn_depth_np = predicted_depth_tensor.squeeze().cpu().numpy()

        # --- SGM Prediction ---
        sgm_depth_np = generate_sgm_depth(data.left_gray, data.right_gray, FOCAL_LENGTH, BASELINE)

        # --- Quantitative Evaluation ---
        gt_depth = data.fused_depth
        loss_mask = data.loss_mask

        mae_sgm, rmse_sgm = calculate_errors(sgm_depth_np, gt_depth, loss_mask)
        mae_nn, rmse_nn = calculate_errors(nn_depth_np, gt_depth, loss_mask)

        # Add errors to lists for averaging, skipping NaNs
        if not np.isnan(mae_sgm): sgm_maes.append(mae_sgm)
        if not np.isnan(rmse_sgm): sgm_rmses.append(rmse_sgm)
        if not np.isnan(mae_nn): nn_maes.append(mae_nn)
        if not np.isnan(rmse_nn): nn_rmses.append(rmse_nn)

        print(f"SGM (Baseline) -> MAE: {mae_sgm:.4f} | RMSE: {rmse_sgm:.4f}")
        print(f"Our Model      -> MAE: {mae_nn:.4f} | RMSE: {rmse_nn:.4f}")

        # --- Visualize the result ---
        original_image = Image.fromarray(data.left_gray)
        visualize_comparison(original_image, gt_depth, sgm_depth_np, nn_depth_np, loss_mask)

    # --- Final Summary ---
    print("\n" + "=" * 50)
    print("           AVERAGE METRICS SUMMARY")
    print("=" * 50)
    if sgm_maes and nn_maes:
        avg_mae_sgm = np.mean(sgm_maes)
        avg_rmse_sgm = np.mean(sgm_rmses)
        avg_mae_nn = np.mean(nn_maes)
        avg_rmse_nn = np.mean(nn_rmses)
        print(f"SGM (Baseline) -> Avg MAE: {avg_mae_sgm:.4f} | Avg RMSE: {avg_rmse_sgm:.4f}")
        print(f"Our Model      -> Avg MAE: {avg_mae_nn:.4f} | Avg RMSE: {avg_rmse_nn:.4f}")
    else:
        print("Not enough valid samples to calculate average metrics.")
    print("=" * 50)


if __name__ == "__main__":
    compare_models(CONFIG)

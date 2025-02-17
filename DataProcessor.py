# DataProcessor.py
import os
import torch
from torch.utils.data import Dataset, DataLoader, default_collate
from PIL import Image
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt
import cv2
from scipy.interpolate import griddata


# Your KITTIDataset class (keep it as is)
class KITTIDataset(Dataset):
    def __init__(self, root_dir, sequences):
        """
        Args:
            root_dir (string): Directory with all the KITTI data.
            sequences (list): List of sequence names (e.g., ['2011_09_28_drive_0016_sync', ...]).
        """
        self.root_dir = root_dir  # Should be 'depthmapper_dataset/2011_09_28/'
        self.sequences = sequences
        self.image_paths = []
        self.lidar_paths = []

        # Calibration data is now at the root_dir (date level)
        self.calib_cam_to_cam = {}
        self.calib_velo_to_cam = {}

        # Load calibration files from the root_dir (date level)
        calib_cam_to_cam_path = os.path.join(root_dir, 'calib_cam_to_cam.txt')
        calib_velo_to_cam_path = os.path.join(root_dir, 'calib_velo_to_cam.txt')

        cam_to_cam_calib = self.load_calib_file_cam(calib_cam_to_cam_path)
        velo_to_cam_calib = self.load_calib_file_velo(calib_velo_to_cam_path)

        # Store calibration data (shared across sequences for this date)
        self.P_rect_02 = cam_to_cam_calib['P_rect_02']
        self.R_rect_00 = cam_to_cam_calib['R_rect_00']
        self.S_02 = cam_to_cam_calib['S_02']
        self.R = velo_to_cam_calib['R']
        self.T = velo_to_cam_calib['T']
        self.V2C = np.vstack((np.hstack((self.R, self.T)), [0, 0, 0, 1]))

        # Store min and max depth for visualization
        self.min_depth = 0
        self.max_depth = 50

        # Collect file paths for each sequence
        for seq in self.sequences:
            # Construct paths to image and lidar directories within each sequence
            image_02_dir = os.path.join(root_dir, seq, "image_02", "data")
            image_03_dir = os.path.join(root_dir, seq, "image_03", "data")
            lidar_dir = os.path.join(root_dir, seq, "velodyne_points", "data")

            image_files = sorted(os.listdir(image_02_dir))
            lidar_files = sorted(os.listdir(lidar_dir))

            for img_file, lidar_file in zip(image_files, lidar_files):
                if img_file.endswith(".png") and lidar_file.endswith(".bin"):
                    self.image_paths.append(
                        (os.path.join(image_02_dir, img_file), os.path.join(image_03_dir, img_file), seq))
                    self.lidar_paths.append((os.path.join(lidar_dir, lidar_file), seq))

    def load_calib_file_velo(self, filepath):
        """
        Parses the velodyne to camera calibration data.
        """
        calib_data = {}
        with open(filepath, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    if key == 'R':
                        calib_data['R'] = np.array([float(x) for x in value.split()]).reshape(3, 3)
                    elif key == 'T':
                        calib_data['T'] = np.array([float(x) for x in value.split()]).reshape(3, 1)
        # If 'R' and 'T' are not found, raise an error
        if 'R' not in calib_data or 'T' not in calib_data:
            raise ValueError(f"R or T not found in calibration file {filepath}")
        return calib_data

    def load_calib_file_cam(self, filepath):
        """
        Parses the camera to camera calibration data.
        """
        calib_data = {}
        with open(filepath, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    # Extract P_rect_02 and R_rect_00
                    if key == 'P_rect_02':
                        calib_data['P_rect_02'] = np.array([float(x) for x in value.split()]).reshape(3, 4)
                    elif key == 'R_rect_00':
                        calib_data['R_rect_00'] = np.array([float(x) for x in value.split()]).reshape(3, 3)
                    elif key == 'S_02':
                        calib_data['S_02'] = np.array([float(x) for x in value.split()])
        # Check if the required keys are present
        if 'P_rect_02' not in calib_data or 'R_rect_00' not in calib_data or 'S_02' not in calib_data:
            raise ValueError(f"P_rect_02 or R_rect_00 or S_02 not found in calibration file {filepath}")
        return calib_data

    def __len__(self):
        """
        Returns the number of images in the dataset
        """
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        Loads data corresponding to a single index
        """
        left_img_path, right_img_path, seq = self.image_paths[idx]
        lidar_path, seq = self.lidar_paths[idx]

        left_image = Image.open(left_img_path).convert("RGB")
        right_image = Image.open(right_img_path).convert("RGB")
        left_image = np.array(left_image, dtype=np.float32) / 255.0
        right_image = np.array(right_image, dtype=np.float32) / 255.0

        lidar_points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)

        # 1. Transform LiDAR points to the camera coordinate frame
        lidar_homogeneous = np.hstack((lidar_points[:, :3], np.ones((lidar_points.shape[0], 1))))
        lidar_in_cam_frame = np.dot(lidar_homogeneous, self.V2C.T)

        # 2. Filter LiDAR points based on FOV and depth
        # Approximate focal length and field of view
        focal_length = self.P_rect_02[0, 0]
        horizontal_fov = 2 * np.arctan(self.S_02[0] / (2 * focal_length))
        vertical_fov = 2 * np.arctan(self.S_02[1] / (2 * focal_length))

        # Filter points in front of the camera
        valid_points = lidar_in_cam_frame[:, 2] > 0  # z > 0 (in front of camera)

        # Filter based on horizontal FOV
        valid_points &= (lidar_in_cam_frame[:, 0] > -lidar_in_cam_frame[:, 2] * np.tan(horizontal_fov / 2))
        valid_points &= (lidar_in_cam_frame[:, 0] < lidar_in_cam_frame[:, 2] * np.tan(horizontal_fov / 2))

        # Filter based on vertical FOV
        valid_points &= (lidar_in_cam_frame[:, 1] > -lidar_in_cam_frame[:, 2] * np.tan(vertical_fov / 2))
        valid_points &= (lidar_in_cam_frame[:, 1] < lidar_in_cam_frame[:, 2] * np.tan(vertical_fov / 2))

        # Filter based on depth range

        valid_points &= (lidar_in_cam_frame[:, 2] > self.min_depth)
        valid_points &= (lidar_in_cam_frame[:, 2] < self.max_depth)

        lidar_in_cam_frame = lidar_in_cam_frame[valid_points]
        # Store filtered lidar points for visualization
        filtered_lidar_points = lidar_in_cam_frame[:, :3]

        sample = {
            "left_image": torch.tensor(left_image).permute(2, 0, 1),
            "right_image": torch.tensor(right_image).permute(2, 0, 1),
            "lidar_points": filtered_lidar_points.tolist(), # Store filtered LiDAR points as a list of lists
            "P_rect_02": torch.tensor(self.P_rect_02),
            "R_rect_00": torch.tensor(self.R_rect_00),
            "V2C": torch.tensor(self.V2C),
            "S_02": torch.tensor(self.S_02),
            "filename": os.path.basename(left_img_path)
        }

        return sample

# Your custom_collate function (already defined in your DataProcessor.py - keep it as is)
def custom_collate(batch):
    elem = batch[0]
    elem_type = type(elem)
    if elem_type.__name__ == 'dict':
        out = {}
        for key in elem:
            if key == 'lidar_points':
                # Keep lidar_points as a list of lists
                out[key] = [d[key] for d in batch]
            else:
                # Use default collate for other elements
                out[key] = default_collate([d[key] for d in batch])
        return out
    else:
        return default_collate(batch)

# Your project_lidar_to_image function (already defined in your DataProcessor.py - keep it as is)
def project_lidar_to_image(lidar_points, P_rect):
    """
    Projects LiDAR points onto the image plane.

    Args:
        lidar_points (np.ndarray): LiDAR points (Nx3) in camera frame.
        P_rect (np.ndarray): Projection matrix (3x4).

    Returns:
        np.ndarray: Projected points in the image plane (Nx2).
    """
    lidar_homogeneous = np.hstack((lidar_points, np.ones((lidar_points.shape[0], 1))))
    projected_points = np.dot(lidar_homogeneous, P_rect.T)
    projected_points = projected_points[:, :2] / projected_points[:, 2:]  # Divide by z to get pixel coordinates
    return projected_points


# --- New functions (keep these as is) ---
def generate_sgm_disparity(left_image, right_image):
    """
    Generates a disparity map using the StereoSGBM algorithm.

    Args:
        left_image (np.ndarray): Left stereo image (BGR or grayscale).
        right_image (np.ndarray): Right stereo image (BGR or grayscale).

    Returns:
        np.ndarray: Disparity map (CV_16S).
    """
    # Convert images to grayscale if they are color
    if len(left_image.shape) == 3:
        left_gray = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)
    else:
        left_gray = left_image
        right_gray = right_image

    window_size = 3  # Window size for block matching
    min_disp = 0
    num_disp = 128 # Maximum disparity - min_disparity. Needs to be divisible by 16.
    stereo = cv2.StereoSGBM_create(minDisparity=min_disp,
                                    numDisparities=num_disp,
                                    blockSize=window_size,
                                    P1=8 * 3 * window_size**2, # penalty for disparity change by 1
                                    P2=32 * 3 * window_size**2, # penalty for disparity change more than 1
                                    disp12MaxDiff=1,
                                    uniquenessRatio=10,
                                    speckleWindowSize=100,
                                    speckleRange=32,
                                    preFilterCap=63,
                                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
                                    )

    disparity = stereo.compute(left_gray, right_gray)
    return disparity


def scale_disparity_with_lidar(disparity_map, lidar_points, P_rect, S_02):
    """
    Scales the disparity map based on LiDAR depth information, correcting for inverse depth relationship.

    Args:
        disparity_map (np.ndarray): Disparity map (CV_16S or float).
        lidar_points (np.ndarray): Filtered LiDAR points (Nx3) in camera frame.
        P_rect (np.ndarray): Projection matrix (3x4).
        S_02 (torch.Tensor): Image size [width, height].

    Returns:
        np.ndarray: Scaled disparity map (float32).
    """
    image_width = S_02[0].item()
    image_height = S_02[1].item()
    disparity_map_float = disparity_map.astype(np.float32) / 16.0
    disp_height, disp_width = disparity_map_float.shape[:2]

    projected_points = project_lidar_to_image(lidar_points, P_rect)
    valid_indices = (projected_points[:, 0] >= 0) & (projected_points[:, 0] < image_width) & \
                    (projected_points[:, 1] >= 0) & (projected_points[:, 1] < image_height)
    projected_points_valid = projected_points[valid_indices].astype(np.int32)
    lidar_depths_valid = lidar_points[valid_indices, 2]

    if projected_points_valid.size == 0:
        return disparity_map_float

    # Clip projected points to be within disparity map boundaries
    projected_points_valid[:, 0] = np.clip(projected_points_valid[:, 0], 0, disp_width - 1)
    projected_points_valid[:, 1] = np.clip(projected_points_valid[:, 1], 0, disp_height - 1)

    disparity_values_at_lidar = disparity_map_float[projected_points_valid[:, 1], projected_points_valid[:, 0]]

    # Calculate scaling based on inverse disparity relationship
    min_disparity_proxy_depth = np.min(disparity_values_at_lidar[disparity_values_at_lidar > 0]) if np.any(disparity_values_at_lidar > 0) else np.min(disparity_map_float[disparity_map_float > 0]) if np.any(disparity_map_float > 0) else 1.0 # Avoid zero and negative disparities, take min of positive disparities
    max_lidar_depth = np.max(lidar_depths_valid) if lidar_depths_valid.size > 0 else 10.0

    if min_disparity_proxy_depth <= 0: # Avoid division by zero or negative disparity
        return disparity_map_float

    scale_factor = max_lidar_depth / min_disparity_proxy_depth if min_disparity_proxy_depth > 0 else 1.0
    scaled_disparity_map = disparity_map_float * scale_factor

    return scaled_disparity_map

def interpolate_lidar_depth_map(lidar_points, P_rect, S_02, image_shape, interpolation_method='linear'):
    """
    Interpolates LiDAR depths to create a dense depth map.

    Args:
        lidar_points (np.ndarray): Filtered LiDAR points (Nx3) in camera frame.
        P_rect (np.ndarray): Projection matrix (3x4).
        S_02 (torch.Tensor): Image size [width, height].
        image_shape (tuple): (height, width) of the image.
        interpolation_method (str): 'nearest', 'linear', 'cubic' (methods for scipy.interpolate.griddata)

    Returns:
        np.ndarray: Interpolated LiDAR depth map (float32) of image_shape.
                    Returns None if no valid lidar points to interpolate.
    """
    image_width = S_02[0].item()
    image_height = S_02[1].item()

    projected_points = project_lidar_to_image(lidar_points, P_rect)
    valid_indices = (projected_points[:, 0] >= 0) & (projected_points[:, 0] < image_width) & \
                    (projected_points[:, 1] >= 0) & (projected_points[:, 1] < image_height)

    projected_points_valid = projected_points[valid_indices]
    lidar_depths_valid = lidar_points[valid_indices, 2]

    if projected_points_valid.size == 0: # No valid lidar points in image FOV
        return None # Or return np.zeros(image_shape, dtype=np.float32) if you want a zero-filled depth map


    # Create grid for interpolation
    grid_x, grid_y = np.meshgrid(np.arange(image_width), np.arange(image_height))

    try:
        interpolated_depth_map = griddata(projected_points_valid, lidar_depths_valid, (grid_x, grid_y), method=interpolation_method, fill_value=0) # fill_value=0 is important, consider np.nan if you want to mask no-data areas

        # If fill_value=np.nan, you might want to fill NaN values from the scaled disparity map later.
        # For now, filling with 0. You might want to experiment with other fill values or methods.

        return interpolated_depth_map.astype(np.float32)
    except ValueError as e: # Handle potential errors from griddata if not enough points for interpolation
        print(f"Interpolation error: {e}. Returning None for depth map.")
        return None


def fuse_depth_maps(scaled_disparity_map, interpolated_lidar_depth_map, lidar_weight=0.9):
    if interpolated_lidar_depth_map is None:
        return scaled_disparity_map

    fused_depth_map = scaled_disparity_map.copy()
    lidar_mask = interpolated_lidar_depth_map > 0

    print("--- Inside fuse_depth_maps ---") # Added print statement to mark entering the function
    print(f"Shape of fused_depth_map: {fused_depth_map.shape}")
    print(f"Shape of interpolated_lidar_depth_map: {interpolated_lidar_depth_map.shape if interpolated_lidar_depth_map is not None else None}")
    print(f"Shape of lidar_mask: {lidar_mask.shape}")
    print(f"Shape of scaled_disparity_map: {scaled_disparity_map.shape}")
    print("--- End fuse_depth_maps ---") # Added print statement to mark exiting the function


    fused_depth_map[lidar_mask] = (lidar_weight * interpolated_lidar_depth_map[lidar_mask] + (1 - lidar_weight) * scaled_disparity_map[lidar_mask])
    return fused_depth_map

def visualize_data_side_by_side(image, lidar_points, P_rect, filename, min_depth, max_depth, image_width, image_height):
    """
    Visualizes the image and projected LiDAR points side-by-side.
    Both subplots have the same limits as the image. LiDAR points are plotted on a blank canvas.

    Args:
        image (np.ndarray): The image (HxWx3).
        lidar_points (np.ndarray): The LiDAR points (Nx3) - Already in camera frame and filtered.
        P_rect (np.ndarray): Projection matrix (3x4).
        filename (str): The filename of the image.
        min_depth (float): Minimum depth for color scaling.
        max_depth (float): Maximum depth for color scaling.
        image_width (float): Width of the image.
        image_height (float): Height of the image.
    """
    image_width = image_width.item()
    image_height = image_height.item()

    # Project LiDAR points to image plane
    projected_points = project_lidar_to_image(lidar_points, P_rect)

    # Filter out points outside the image boundaries
    valid_indices = (projected_points[:, 0] >= 0) & (projected_points[:, 0] < image_width) & \
                    (projected_points[:, 1] >= 0) & (projected_points[:, 1] < image_height)
    projected_points = projected_points[valid_indices]
    depths = lidar_points[valid_indices, 2]  # Get the z-coordinate (depth) for valid points

    # Create a figure with two subplots, making the figure size relative to image size
    fig, axes = plt.subplots(1, 2, figsize=(image_width * 2 / 100, image_height / 100))  # Adjust 100 for desired DPI

    # Display the image in the left subplot
    axes[0].imshow(image)
    axes[0].set_title(f"Image: {filename}")
    axes[0].set_xlim([0, image_width])
    axes[0].set_ylim([image_height, 0])  # Invert y-axis
    axes[0].set_aspect('equal')

    # Scatter plot of projected LiDAR points (colored by depth) in the right subplot
    axes[1].set_xlabel("X Pixel")
    axes[1].set_ylabel("Y Pixel")
    axes[1].set_title("LiDAR Points Projected onto Image (Colored by Depth)")
    axes[1].set_xlim([0, image_width])
    axes[1].set_ylim([image_height, 0])  # Invert y-axis to match image coordinates
    axes[1].set_facecolor('black')  # Set the background to black
    scatter = axes[1].scatter(projected_points[:, 0], projected_points[:, 1], c=depths, cmap='jet', s=1, vmin=min_depth, vmax=max_depth)

    # Add colorbar
    fig.colorbar(scatter, ax=axes[1], label="Depth (Z-coordinate in camera frame)")

    # Remove whitespace around the figure
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Set aspect ratio for the LiDAR plot using set_box_aspect
    # axes[1].set_box_aspect(image_height / image_width)

    # fig.colorbar(scatter, ax=axes[1], label="Depth (Z-coordinate in camera frame)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage:
    root_directory = "C:\\Users\\ayanp\\LocalDocuments\\depthMapper_dataset\\2011_09_28"
    sequences_to_use = ["2011_09_28_drive_0016_sync"]

    kitti_dataset = KITTIDataset(root_dir=root_directory, sequences=sequences_to_use)

    # Use the custom collate function in your DataLoader
    kitti_dataloader = DataLoader(kitti_dataset, batch_size=2, shuffle=False, collate_fn=custom_collate)

    for batch in kitti_dataloader:
        left_images = batch["left_image"]
        right_images = batch["right_image"]
        lidar_points_batch = batch["lidar_points"]  # List of lists
        P_rect_02 = batch["P_rect_02"]
        R_rect_00 = batch["R_rect_00"]
        V2C = batch["V2C"]
        S_02 = batch["S_02"]
        filenames = batch["filename"]

        # Visualize each sample in the batch separately
        for i in range(len(filenames)):
            left_image = left_images[i].permute(1, 2, 0).numpy()  # Convert to HxWxC for matplotlib
            lidar_points = np.array(lidar_points_batch[i])

            # Visualize the image and LiDAR points side-by-side
            visualize_data_side_by_side(
                left_image,
                lidar_points,
                P_rect_02[i].numpy(),
                filenames[i],
                kitti_dataset.min_depth,
                kitti_dataset.max_depth,
                S_02[i][0].int(),
                S_02[i][1].int()
            )

        break  # Only visualize the first batch
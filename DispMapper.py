# run_depth_fusion.py
import os
import matplotlib.pyplot as plt
import numpy as np
import cv2  # Import cv2 here as well

# Import DataProcessor as a module
import DataProcessor as dp
from torch.utils.data import DataLoader

if __name__ == "__main__":
    # Example usage:
    root_directory = "C:\\Users\\ayanp\\LocalDocuments\\depthMapper_dataset\\2011_09_28" # <-- MODIFY THIS TO YOUR DATASET ROOT DIRECTORY
    sequences_to_use = ["2011_09_28_drive_0016_sync"] # <-- MODIFY THIS TO YOUR DESIRED SEQUENCES

    output_depth_map_dir = os.path.join(root_directory, "depth_maps_fused") # Directory to save depth maps
    os.makedirs(output_depth_map_dir, exist_ok=True) # Create output directory if it doesn't exist

    kitti_dataset = dp.KITTIDataset(root_dir=root_directory, sequences=sequences_to_use) # Use dp.KITTIDataset
    kitti_dataloader = DataLoader(kitti_dataset, batch_size=1, shuffle=False, collate_fn=dp.custom_collate) # Use dp.custom_collate

    print("Processing dataset and generating fused depth maps...")

    for batch_idx, batch in enumerate(kitti_dataloader):
        left_images = batch["left_image"]
        right_images = batch["right_image"]
        lidar_points_batch = batch["lidar_points"]
        P_rect_02 = batch["P_rect_02"]
        R_rect_00 = batch["R_rect_00"]
        V2C = batch["V2C"]
        S_02 = batch["S_02"]
        filenames = batch["filename"]

        for i in range(len(filenames)):
            left_image_np_float = left_images[i].permute(1, 2, 0).numpy() # Keep float version for visualization if needed
            right_image_np_float = right_images[i].permute(1, 2, 0).numpy()

            # Convert to uint8 and scale to 0-255 for OpenCV SGBM
            left_image_np = (left_image_np_float * 255).astype(np.uint8)
            right_image_np = (right_image_np_float * 255).astype(np.uint8)

            # Convert to grayscale explicitly BEFORE passing to SGM, just to be sure.
            left_gray = cv2.cvtColor(left_image_np, cv2.COLOR_RGB2GRAY) # Assuming input is RGB from PIL, even though loaded as RGB
            right_gray = cv2.cvtColor(right_image_np, cv2.COLOR_RGB2GRAY)

            image_shape = left_gray.shape[:2] # Get shape AFTER grayscale conversion
            lidar_points = np.array(lidar_points_batch[i]) # ADDED BACK - missed this in previous response

            # 1. Generate SGM Disparity Map
            disparity_map = dp.generate_sgm_disparity(left_gray, right_gray) # Use dp.generate_sgm_disparity, pass grayscale images

            # 2. Scale Disparity Map with LiDAR
            scaled_disparity_map = dp.scale_disparity_with_lidar( # Use dp.scale_disparity_with_lidar
                disparity_map,
                lidar_points,
                P_rect_02[i].numpy(),
                S_02[i]
            )

            # 3. Interpolate LiDAR Depth Map
            interpolated_lidar_depth_map = dp.interpolate_lidar_depth_map( # Use dp.interpolate_lidar_depth_map
                lidar_points,
                P_rect_02[i].numpy(),
                S_02[i],
                image_shape,
                interpolation_method='linear'
            )

            # --- Resize interpolated LiDAR depth map to match scaled disparity map ---
            if interpolated_lidar_depth_map is not None: # Resize only if interpolation was successful
                target_shape = scaled_disparity_map.shape # Get shape from scaled disparity map
                interpolated_lidar_depth_map_resized = cv2.resize(
                    interpolated_lidar_depth_map,
                    (target_shape[1], target_shape[0]), # cv2.resize expects (width, height)
                    interpolation=cv2.INTER_LINEAR
                )
            else:
                interpolated_lidar_depth_map_resized = None # Keep it None if interpolation failed


            # 4. Fuse Scaled Disparity and Interpolated LiDAR Depth
            print("\n--- Before calling fuse_depth_maps ---") # Added print statement
            print(f"Shape of scaled_disparity_map before fusion: {scaled_disparity_map.shape}")
            print(f"Shape of resized interpolated_lidar_depth_map before fusion: {interpolated_lidar_depth_map_resized.shape if interpolated_lidar_depth_map_resized is not None else None}") # Print shape of RESIZED map
            print(f"Shape of left_image_np: {left_image_np.shape}")
            print(f"S_02: {S_02}")
            print("--- End before fuse_depth_maps ---\n")


            fused_depth_map = dp.fuse_depth_maps(scaled_disparity_map, interpolated_lidar_depth_map_resized, lidar_weight=0.9) # Pass the RESIZED map to fusion

            # --- Save the fused depth map ---
            depth_map_filename = filenames[i].replace(".png", "_fused_depth.npy") # Save as .npy for numpy array
            depth_map_filepath = os.path.join(output_depth_map_dir, depth_map_filename)
            np.save(depth_map_filepath, fused_depth_map) # Save the numpy array

            print(f"Processed and saved depth map: {depth_map_filename}")


            # --- Visualization (optional - for debugging/checking) ---
            if batch_idx == 0 and i == 0: # Visualize only the first image of the first batch
                plt.figure(figsize=(15, 5))
                plt.subplot(1, 4, 1)
                plt.imshow(left_image_np) # Show the uint8 RGB image for visual reference
                plt.title("Left Image")

                plt.subplot(1, 4, 2)
                plt.imshow(scaled_disparity_map, cmap='jet', vmin=0, vmax=50)
                plt.colorbar(label="Scaled SGM Depth")
                plt.title("Scaled SGM Depth")

                plt.subplot(1, 4, 3)
                if interpolated_lidar_depth_map_resized is not None: # Use resized map for visualization
                    plt.imshow(interpolated_lidar_depth_map_resized, cmap='jet', vmin=0, vmax=50)
                    plt.colorbar(label="Resized Interpolated LiDAR Depth")
                else:
                    plt.imshow(np.zeros(image_shape), cmap='gray')
                    plt.title("No LiDAR Data Interpolated")
                plt.title("Interpolated LiDAR Depth (Resized)")

                plt.subplot(1, 4, 4)
                plt.imshow(fused_depth_map, cmap='jet', vmin=0, vmax=50)
                plt.colorbar(label="Fused Depth")
                plt.title("Fused Depth Map")

                plt.suptitle(f"Processing: {filenames[i]}")
                plt.tight_layout()
                plt.show()


    print("Finished processing dataset and saving fused depth maps.")
import os
# Suppress Qt console messages from OpenCV.
os.environ['QT_LOGGING_RULES'] = 'qt.qpa.*=false'

import zarr
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt
from typing import List, Optional

def ensure_grasp_success_metadata(store):
    """Ensure grasp_success metadata exists and is properly sized."""
    boundaries = get_episode_boundaries(store)
    num_episodes = len(boundaries)
    
    if 'meta/grasp_success' not in store:
        # Create new grasp_success array, defaulting to False
        print(f"Creating grasp_success metadata for {num_episodes} episodes (all initialized as FAILED)")
        store['meta/grasp_success'] = zarr.array(np.zeros(num_episodes, dtype=bool))
    else:
        # Check if size matches number of episodes
        current_size = store['meta/grasp_success'].shape[0]
        if current_size != num_episodes:
            print(f"Resizing grasp_success metadata from {current_size} to {num_episodes} episodes")
            old_data = store['meta/grasp_success'][:]
            
            # Create new array with proper size
            new_data = np.zeros(num_episodes, dtype=bool)
            
            # Copy old data up to the minimum of old and new sizes
            copy_size = min(current_size, num_episodes)
            if copy_size > 0:
                new_data[:copy_size] = old_data[:copy_size]
            
            # Update the store
            store['meta/grasp_success'].resize(num_episodes)
            store['meta/grasp_success'][:] = new_data

def get_episode_boundaries(store):
    """Returns episode start and end indices (inclusive).
    
    Note: episode_ends in the Zarr store uses exclusive indexing (Python slicing convention),
    so we subtract 1 to convert to inclusive indexing for display/iteration.
    """
    if 'meta/episode_ends' not in store:
        # Try to get total frames from any available data source
        total_frames = 0
        for key in ['camera', 'qysea_camera', 'depth', 'depth_cam0', 'mask', 'affordance', 'action']:
            if f'data/{key}' in store:
                total_frames = store[f'data/{key}'].shape[0]
                break
        if total_frames == 0:
            return []
        return [(0, total_frames - 1)]
    
    episode_ends = store['meta/episode_ends'][:]
    if len(episode_ends) == 0:
        return []
    
    # episode_ends uses exclusive indexing (e.g., episode_ends[0]=614 means frames 0-613)
    # Convert to inclusive indexing for iteration (e.g., start=0, end=613)
    starts = [0] + [int(end) for end in episode_ends[:-1]]  # No +1, as episode_ends is already exclusive
    ends = [int(end) - 1 for end in episode_ends]  # Subtract 1 to convert exclusive to inclusive
    return list(zip(starts, ends))

def delete_episode(store, episode_idx):
    """Deletes specified episode from Zarr store using memory-efficient chunked processing."""
    boundaries = get_episode_boundaries(store)
    if episode_idx < 0 or episode_idx >= len(boundaries):
        print("Invalid episode index!")
        return False
    
    start, end = boundaries[episode_idx]
    # Get total frames from any available data source
    total_frames = 0
    for key in ['camera', 'qysea_camera', 'depth', 'depth_cam0', 'mask', 'affordance', 'action']:
        if f'data/{key}' in store:
            total_frames = store[f'data/{key}'].shape[0]
            break
    episode_length = end - start + 1
    
    print(f"Deleting episode {episode_idx + 1}: frames {start+1}-{end+1} ({episode_length} frames)")
    print("This may take a few minutes for large datasets...")
    
    # Delete the episode using memory-efficient chunked processing
    for key in ['camera', 'qysea_camera', 'action', 'status', 'timestamps', 'depth', 'depth_cam0', 'mask',
                'affordance', 'tracked_gripper_pct', 'ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
        if f'data/{key}' not in store:
            continue
        
        print(f"Processing {key}...")
        arr = store[f'data/{key}']
        original_shape = arr.shape
        
        if start == 0 and end == total_frames - 1:
            # Deleting the only episode - just resize to empty
            arr.resize((0,) + original_shape[1:])
        elif start == 0:
            # Deleting first episode - shift everything after the deleted episode
            new_length = total_frames - episode_length
            
            # Process in chunks to avoid memory issues
            chunk_size = min(10000, end + 1)  # Reasonable chunk size
            chunks_processed = 0
            
            for chunk_start in range(end + 1, total_frames, chunk_size):
                chunk_end = min(chunk_start + chunk_size, total_frames)
                chunk_data = arr[chunk_start:chunk_end]
                
                # Write chunk to its new position
                new_start = chunks_processed * chunk_size
                new_end = new_start + (chunk_end - chunk_start)
                arr[new_start:new_end] = chunk_data
                chunks_processed += 1
            
            # Resize the array to remove the deleted frames
            arr.resize((new_length,) + original_shape[1:])
            
        elif end == total_frames - 1:
            # Deleting last episode - just truncate
            arr.resize((start,) + original_shape[1:])
        else:
            # Deleting middle episode - shift everything after the deleted episode
            new_length = total_frames - episode_length
            
            # Process in chunks to avoid memory issues
            chunk_size = min(10000, total_frames - (end + 1))
            chunks_processed = 0
            
            for chunk_start in range(end + 1, total_frames, chunk_size):
                chunk_end = min(chunk_start + chunk_size, total_frames)
                chunk_data = arr[chunk_start:chunk_end]
                
                # Write chunk to its new position (shifted back by episode_length)
                new_start = start + chunks_processed * chunk_size
                new_end = new_start + (chunk_end - chunk_start)
                arr[new_start:new_end] = chunk_data
                chunks_processed += 1
            
            # Resize the array to remove the deleted frames
            arr.resize((new_length,) + original_shape[1:])
    
    print("Updating episode metadata...")
    
    # Update episode_ends
    episode_ends = store['meta/episode_ends']
    new_ends = []
    
    for i, old_end in enumerate(episode_ends):
        if i == episode_idx:
            continue  # Skip the deleted episode
        elif i < episode_idx:
            new_ends.append(old_end)  # Episodes before deleted one stay the same
        else:
            new_ends.append(old_end - episode_length)  # Episodes after shift back
    
    episode_ends.resize(len(new_ends))
    if len(new_ends) > 0:
        episode_ends[:] = new_ends
    
    # Update grasp_success array if it exists
    if 'meta/grasp_success' in store:
        grasp_success = store['meta/grasp_success']
        if episode_idx < grasp_success.shape[0]:
            # Remove the deleted episode's grasp success record
            new_grasp_success = []
            for i, success in enumerate(grasp_success):
                if i != episode_idx:
                    new_grasp_success.append(success)
            
            grasp_success.resize(len(new_grasp_success))
            if len(new_grasp_success) > 0:
                grasp_success[:] = new_grasp_success
    
    # Update episode_type array if it exists
    if 'meta/episode_type' in store:
        episode_type = store['meta/episode_type']
        if episode_idx < episode_type.shape[0]:
            # Remove the deleted episode's type record
            new_episode_type = []
            for i, ep_type in enumerate(episode_type):
                if i != episode_idx:
                    new_episode_type.append(ep_type)
            
            episode_type.resize(len(new_episode_type))
            if len(new_episode_type) > 0:
                episode_type[:] = new_episode_type
    
    print(f"Successfully deleted episode {episode_idx + 1}. Remaining episodes: {len(new_ends)}")
    return True

def interactive_edit(store):
    """Allows user to select and delete episodes."""
    while True:
        boundaries = get_episode_boundaries(store)
        if not boundaries:
            print("No episodes found.")
            return
        
        print("\nEpisodes:")
        has_grasp_success = 'meta/grasp_success' in store
        for i, (start, end) in enumerate(boundaries):
            grasp_info = ""
            if has_grasp_success and i < store['meta/grasp_success'].shape[0]:
                grasp_success = store['meta/grasp_success'][i]
                grasp_info = f" - Grasp: {'SUCCESS' if grasp_success else 'FAILED'}"
            print(f"{i+1}: Frames {start+1}-{end+1} ({end-start+1} frames){grasp_info}")
        
        user_input = input("\nEnter episode number to delete, or 'q' to quit: ").strip()
        
        if user_input.lower() == 'q':
            break
        
        try:
            idx = int(user_input) - 1
            if 0 <= idx < len(boundaries):
                confirm = input(f"Are you sure you want to delete episode {idx + 1}? (y/n): ").strip().lower()
                if confirm == 'y':
                    if delete_episode(store, idx):
                        print("Episode deleted successfully!")
                    else:
                        print("Failed to delete episode.")
                else:
                    print("Deletion cancelled.")
            else:
                print(f"Invalid episode number! Please enter a number between 1 and {len(boundaries)}.")
        except ValueError:
            print("Invalid input! Please enter a number or 'q' to quit.")

def replay_zarr(zarr_path, fps=30):
    try:
        store = zarr.open(zarr_path, mode='r+')
    except Exception as e:
        print(f"Error opening Zarr file: {e}")
        return
    
    boundaries = get_episode_boundaries(store)
    if not boundaries:
        print("No episodes found in the Zarr file.")
        return

    # Check for depth data availability
    has_depth = 'data/depth' in store
    has_depth_cam0 = 'data/depth_cam0' in store
    print(f"Zarr file contains depth data: {'Yes' if has_depth else 'No'}")
    if has_depth:
        depth_shape = store['data/depth'].shape
        print(f"Depth data shape: {depth_shape}")
    print(f"Zarr file contains depth_cam0 data: {'Yes' if has_depth_cam0 else 'No'}")
    if has_depth_cam0:
        depth_cam0_shape = store['data/depth_cam0'].shape
        print(f"Depth_cam0 data shape: {depth_cam0_shape}")
    
    # Check for mask data availability
    has_mask = 'data/mask' in store
    print(f"Zarr file contains mask data: {'Yes' if has_mask else 'No'}")
    if has_mask:
        mask_shape = store['data/mask'].shape
        print(f"Mask data shape: {mask_shape}")
        
        # Show mask statistics
        total_frames = mask_shape[0]
        sample_size = min(1000, total_frames)
        sample_indices = np.linspace(0, total_frames-1, sample_size, dtype=int)
        
        non_empty_count = 0
        for idx in sample_indices:
            if np.any(store['data/mask'][idx]):
                non_empty_count += 1
        
        print(f"Mask statistics (sampled {sample_size} frames): {non_empty_count} frames with masks ({non_empty_count/sample_size*100:.1f}%)")
    
    # Check for affordance data availability
    has_affordance = 'data/affordance' in store
    print(f"Zarr file contains affordance data: {'Yes' if has_affordance else 'No'}")
    if has_affordance:
        affordance_shape = store['data/affordance'].shape
        print(f"Affordance data shape: {affordance_shape}")
        if len(affordance_shape) == 4:
            num_primitives = affordance_shape[3]
            print(f"Number of primitives: {num_primitives}")
    
    # Ensure grasp success metadata exists and is properly sized
    ensure_grasp_success_metadata(store)
    
    # Check for grasp success data availability
    has_grasp_success = 'meta/grasp_success' in store
    print(f"Zarr file contains grasp success data: {'Yes' if has_grasp_success else 'No'}")
    if has_grasp_success:
        grasp_success_shape = store['meta/grasp_success'].shape
        print(f"Grasp success data shape: {grasp_success_shape}")
        
        # Show current grasp success statistics
        success_count = np.sum(store['meta/grasp_success'][:])
        total_count = len(store['meta/grasp_success'])
        print(f"Current labels: {success_count} SUCCESS, {total_count - success_count} FAILED")
        
        # Count successful grasps and regrasps (excluding validation)
        if 'meta/episode_type' in store:
            episode_types = store['meta/episode_type'][:]
            grasp_success = store['meta/grasp_success'][:]
            
            # Decode byte strings if needed
            if len(episode_types) > 0 and isinstance(episode_types[0], bytes):
                episode_types = [ep.decode('utf-8') if isinstance(ep, bytes) else ep for ep in episode_types]
            
            # Count successful initial grasps (excluding validation)
            initial_mask = np.array(['initial' in str(ep).lower() and 'validation' not in str(ep).lower() 
                                    for ep in episode_types])
            successful_initial = np.sum(grasp_success & initial_mask)
            total_initial = np.sum(initial_mask)
            
            # Count successful regrasps (excluding validation)
            regrasp_mask = np.array(['regrasp' in str(ep).lower() and 'validation' not in str(ep).lower() 
                                     for ep in episode_types])
            successful_regrasp = np.sum(grasp_success & regrasp_mask)
            total_regrasp = np.sum(regrasp_mask)
            
            print(f"  Successful grasps: {successful_initial}/{total_initial}")
            print(f"  Successful regrasps: {successful_regrasp}/{total_regrasp}")

    # Interactive edit before replay
    edit_choice = input("Do you want to edit episodes? (y/n): ").strip().lower()
    if edit_choice == 'y':
        interactive_edit(store)
        boundaries = get_episode_boundaries(store)
        if not boundaries:
            print("No episodes remaining after editing.")
            return

    # Select episode to replay
    print("\nAvailable episodes:")
    for i, (start, end) in enumerate(boundaries):
        grasp_info = ""
        if has_grasp_success and i < store['meta/grasp_success'].shape[0]:
            grasp_success = store['meta/grasp_success'][i]
            grasp_info = f" - Grasp: {'SUCCESS' if grasp_success else 'FAILED'}"
        print(f"{i+1}: Frames {start+1}-{end+1} ({end-start+1} frames){grasp_info}")
    
    while True:
        user_input = input("\nEnter episode number (or 'a' to replay all, 'q' to quit): ").strip()
        
        if user_input.lower() == 'q':
            return
        elif user_input.lower() == 'a':
            # Replay all episodes
            total_changes = 0
            current_episode = 0
            current_speed = 1  # Remember speed across episodes
            
            while current_episode < len(boundaries):
                start, end = boundaries[current_episode]
                print(f"\nReplaying episode {current_episode + 1} (frames {start+1}-{end+1})")
                result, changes_made, current_speed = replay_single_episode(store, start, end, fps, current_episode + 1, current_speed)
                
                if changes_made:
                    total_changes += 1
                
                if result == 'next_episode':
                    current_episode += 1
                elif result == 'prev_episode':
                    current_episode = max(0, current_episode - 1)
                elif result == 'completed':
                    current_episode += 1
                    if current_episode < len(boundaries):
                        print("\nPress any key to continue to next episode, or 'q' to quit...")
                        key = cv2.waitKey(0) & 0xFF
                        if key == ord('q'):
                            break
                else:
                    # Unknown result, move to next episode
                    current_episode += 1
            
            if total_changes > 0:
                print(f"\nTotal episodes with label changes: {total_changes}")
                # Show updated statistics
                if has_grasp_success:
                    success_count = np.sum(store['meta/grasp_success'][:])
                    total_count = len(store['meta/grasp_success'])
                    print(f"Updated labels: {success_count} SUCCESS, {total_count - success_count} FAILED")
            break
        else:
            try:
                episode_choice = int(user_input)
                if 1 <= episode_choice <= len(boundaries):
                    current_episode = episode_choice - 1
                    current_speed = 1  # Remember speed across episodes
                    
                    # Interactive episode viewing with navigation
                    while True:
                        start, end = boundaries[current_episode]
                        print(f"\nViewing episode {current_episode + 1} (frames {start+1}-{end+1})")
                        result, changes_made, current_speed = replay_single_episode(store, start, end, fps, current_episode + 1, current_speed)
                        
                        if result == 'next_episode':
                            if current_episode < len(boundaries) - 1:
                                current_episode += 1
                            else:
                                print("Already at the last episode.")
                        elif result == 'prev_episode':
                            if current_episode > 0:
                                current_episode -= 1
                            else:
                                print("Already at the first episode.")
                        elif result == 'completed':
                            break
                        else:
                            break
                    
                    if changes_made and has_grasp_success:
                        # Show updated statistics for this episode
                        success_count = np.sum(store['meta/grasp_success'][:])
                        total_count = len(store['meta/grasp_success'])
                        print(f"Updated labels: {success_count} SUCCESS, {total_count - success_count} FAILED")
                    break
                else:
                    print(f"Invalid episode number! Please enter a number between 1 and {len(boundaries)}.")
            except ValueError:
                print("Invalid input! Please enter a number, 'a' to replay all, or 'q' to quit.")

def replay_single_episode(store, start, end, fps, episode_choice, initial_speed_multiplier=1):
    # Check if camera data exists (make it optional)
    has_camera = 'data/camera' in store
    camera = store['data/camera'] if has_camera else None
    
    action = store['data/action']
    status = store['data/status'] if 'data/status' in store else None
    # Check if depth data exists (backwards compatibility)
    has_depth = 'data/depth' in store
    depth = store['data/depth'] if has_depth else None
    
    # Check if depth_cam0 data exists (same as depth)
    has_depth_cam0 = 'data/depth_cam0' in store
    depth_cam0 = store['data/depth_cam0'] if has_depth_cam0 else None
    
    # Check if mask data exists
    has_mask = 'data/mask' in store
    mask = store['data/mask'] if has_mask else None
    
    # Check for affordance data
    has_affordance = 'data/affordance' in store
    affordance_maps = store['data/affordance'] if has_affordance else None
    num_primitives = affordance_maps.shape[3] if has_affordance else 0
    current_primitive = 0  # Track which primitive to display
    
    # Check for qysea camera data exists
    has_qysea = 'data/qysea_camera' in store
    qysea_camera = store['data/qysea_camera'] if has_qysea else None
    
    # Check for external cameras
    has_ext_back_left = 'data/ext_back_left' in store
    has_ext_back_right = 'data/ext_back_right' in store
    has_ext_front_left = 'data/ext_front_left' in store
    has_ext_front_right = 'data/ext_front_right' in store
    
    ext_back_left = store['data/ext_back_left'] if has_ext_back_left else None
    ext_back_right = store['data/ext_back_right'] if has_ext_back_right else None
    ext_front_left = store['data/ext_front_left'] if has_ext_front_left else None
    ext_front_right = store['data/ext_front_right'] if has_ext_front_right else None
    
    # Check if grasp success data exists and get current label
    has_grasp_success = 'meta/grasp_success' in store
    current_grasp_success = None
    episode_idx = episode_choice - 1  # Convert to 0-based index
    
    if has_grasp_success and episode_idx < store['meta/grasp_success'].shape[0]:
        current_grasp_success = bool(store['meta/grasp_success'][episode_idx])
    
    # Track if label was changed during viewing
    label_changed = False
    new_label = current_grasp_success
    changes_saved_during_playback = False
    
    # Speed control - use the passed initial speed
    speed_multiplier = initial_speed_multiplier
    current_fps = fps * speed_multiplier

    # Create windows in 3x3 grid layout
    # Row 1: Camera 0, Ext Front Left, Ext Front Right
    # Row 2: QYSEA, Ext Back Left, Ext Back Right  
    # Row 3: Depth, Depth Cam0, Mask
    # Row 4: Affordance (if available)
    camera_window = "Camera 0"
    depth_window = "Depth View"
    depth_cam0_window = "Depth Cam0 View"
    mask_window = "Mask View"
    affordance_window = "Affordance Heatmap"
    qysea_window = "QYSEA Camera"
    ext_fl_window = "Ext Front Left"
    ext_fr_window = "Ext Front Right"
    ext_bl_window = "Ext Back Left"
    ext_br_window = "Ext Back Right"
    
    # Window dimensions for 3x3 grid (smaller for better fit)
    window_width = 480
    window_height = 360
    spacing = 10  # Gap between windows
    
    # Calculate positions for 3x3 grid
    # Row 1
    camera_x, camera_y = 50, 50
    ext_fl_x, ext_fl_y = camera_x + window_width + spacing, camera_y
    ext_fr_x, ext_fr_y = ext_fl_x + window_width + spacing, camera_y
    
    # Row 2
    qysea_x, qysea_y = camera_x, camera_y + window_height + spacing
    ext_bl_x, ext_bl_y = qysea_x + window_width + spacing, qysea_y
    ext_br_x, ext_br_y = ext_bl_x + window_width + spacing, qysea_y
    
    # Row 3
    depth_x, depth_y = camera_x, qysea_y + window_height + spacing
    depth_cam0_x, depth_cam0_y = depth_x + window_width + spacing, depth_y
    mask_x, mask_y = depth_cam0_x + window_width + spacing, depth_y
    
    # Create camera window only if camera data exists
    if has_camera:
        cv2.namedWindow(camera_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(camera_window, window_width, window_height)
        cv2.moveWindow(camera_window, camera_x, camera_y)
    
    if has_depth:
        cv2.namedWindow(depth_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(depth_window, window_width, window_height)
        cv2.moveWindow(depth_window, depth_x, depth_y)
    
    if has_depth_cam0:
        cv2.namedWindow(depth_cam0_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(depth_cam0_window, window_width, window_height)
        cv2.moveWindow(depth_cam0_window, depth_cam0_x, depth_cam0_y)
    
    if has_mask:
        cv2.namedWindow(mask_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(mask_window, window_width, window_height)
        cv2.moveWindow(mask_window, mask_x, mask_y)
    
    if has_qysea:
        cv2.namedWindow(qysea_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(qysea_window, window_width, window_height)
        cv2.moveWindow(qysea_window, qysea_x, qysea_y)
    
    # External cameras
    if has_ext_front_left:
        cv2.namedWindow(ext_fl_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(ext_fl_window, window_width, window_height)
        cv2.moveWindow(ext_fl_window, ext_fl_x, ext_fl_y)
    
    if has_ext_front_right:
        cv2.namedWindow(ext_fr_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(ext_fr_window, window_width, window_height)
        cv2.moveWindow(ext_fr_window, ext_fr_x, ext_fr_y)
    
    if has_ext_back_left:
        cv2.namedWindow(ext_bl_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(ext_bl_window, window_width, window_height)
        cv2.moveWindow(ext_bl_window, ext_bl_x, ext_bl_y)
    
    if has_ext_back_right:
        cv2.namedWindow(ext_br_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(ext_br_window, window_width, window_height)
        cv2.moveWindow(ext_br_window, ext_br_x, ext_br_y)
    
    # Row 4: Affordance (positioned below Row 3)
    if has_affordance:
        affordance_x, affordance_y = camera_x, depth_y + window_height + spacing
        cv2.namedWindow(affordance_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(affordance_window, window_width, window_height)
        cv2.moveWindow(affordance_window, affordance_x, affordance_y)

    print(f"\nReplaying episode {episode_choice} (frames {start+1}-{end+1})")
    if initial_speed_multiplier != 1:
        print(f"Speed setting remembered: {initial_speed_multiplier}x")
    
    # Show 3x3 layout information
    windows_info = []
    row1 = []
    if has_camera:
        row1.append("Camera 0")
    if has_ext_front_left:
        row1.append("Ext Front Left")
    if has_ext_front_right:
        row1.append("Ext Front Right")
    if row1:
        windows_info.append("Row 1: " + ", ".join(row1))
    
    row2 = []
    if has_qysea:
        row2.append("QYSEA")
    if has_ext_back_left:
        row2.append("Ext Back Left")
    if has_ext_back_right:
        row2.append("Ext Back Right")
    if row2:
        windows_info.append("Row 2: " + ", ".join(row2))
    
    row3 = []
    if has_depth:
        row3.append("Depth")
    if has_depth_cam0:
        row3.append("Depth Cam0")
    if has_mask:
        row3.append("Mask")
    if row3:
        windows_info.append("Row 3: " + ", ".join(row3))
    
    row4 = []
    if has_affordance:
        row4.append(f"Affordance ({num_primitives} primitives)")
    if row4:
        windows_info.append("Row 4: " + ", ".join(row4))
    
    print(f"Windows arranged in grid: {', '.join(windows_info)}")
    print("Controls:")
    print("  'q' - quit episode")
    print("  'p' - pause/resume")
    print("  'i' - toggle 10x speed")
    print("  '[' - go to previous episode") 
    print("  ']' - go to next episode")
    if has_affordance:
        print(f"  'n' - next affordance primitive (total: {num_primitives})")
        print(f"  'm' - previous affordance primitive")
    if has_grasp_success:
        current_label_text = "SUCCESS" if current_grasp_success else "FAILED" if current_grasp_success is not None else "UNKNOWN"
        print(f"  't' - mark as TRUE/SUCCESS (current: {current_label_text})")
        print(f"  'f' - mark as FALSE/FAILED")
        print(f"  's' - save current label changes")
    print("  Any other key - continue")

    paused = False
    
    # Determine which data source to use for frame count
    frame_source = None
    if has_camera:
        frame_source = camera
    elif has_qysea:
        frame_source = qysea_camera
    elif has_depth:
        frame_source = depth
    elif has_depth_cam0:
        frame_source = depth_cam0
    elif has_mask:
        frame_source = mask
    else:
        # Use action as fallback
        frame_source = action
    
    # Frame skipping for high speeds
    frame_skip = max(1, int(speed_multiplier / 3)) if speed_multiplier > 1 else 1
    
    for i in range(start, end + 1, frame_skip):
        if i >= frame_source.shape[0]:
            break
            
        # Get camera image if available
        img = None
        if has_camera and i < camera.shape[0]:
            img = camera[i]
        
        act = action[i] if i < action.shape[0] else np.zeros(14)
        stat = status[i] if status is not None and i < status.shape[0] else np.zeros(3)
        
        # Get depth data if available
        depth_frame = None
        if has_depth and i < depth.shape[0]:
            depth_frame = depth[i]
        
        # Get depth_cam0 data if available
        depth_cam0_frame = None
        if has_depth_cam0 and i < depth_cam0.shape[0]:
            depth_cam0_frame = depth_cam0[i]
        
        # Get mask data if available
        mask_frame = None
        if has_mask and i < mask.shape[0]:
            mask_frame = mask[i]
        
        # Get affordance frame
        affordance_frame = None
        if has_affordance and i < len(affordance_maps):
            affordance_frame = affordance_maps[i]
        
        # Get qysea camera data if available
        qysea_frame = None
        if has_qysea and i < qysea_camera.shape[0]:
            qysea_frame = qysea_camera[i]
        
        # Get external camera data if available
        ext_fl_frame = None
        if has_ext_front_left and i < ext_front_left.shape[0]:
            ext_fl_frame = ext_front_left[i]
        
        ext_fr_frame = None
        if has_ext_front_right and i < ext_front_right.shape[0]:
            ext_fr_frame = ext_front_right[i]
        
        ext_bl_frame = None
        if has_ext_back_left and i < ext_back_left.shape[0]:
            ext_bl_frame = ext_back_left[i]
        
        ext_br_frame = None
        if has_ext_back_right and i < ext_back_right.shape[0]:
            ext_br_frame = ext_back_right[i]

        # Display camera image if available
        if has_camera and img is not None:
            camera_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            camera_img = cv2.resize(camera_img, (window_width, window_height))
            
            # Overlay action and status as text on camera image
            action_text = f"Action: {act.round(2)}"
            status_text = f"Status: {stat.round(3)}"
            frame_text = f"Frame: {i+1-start}/{end+1-start} (Global: {i+1}/{camera.shape[0]})"
            episode_text = f"Episode: {episode_choice}"
            
            # Add grasp success label if available
            grasp_text = ""
            if has_grasp_success:
                if label_changed:
                    label_status = "SUCCESS" if new_label else "FAILED"
                    grasp_text = f"Grasp: {label_status} (MODIFIED - press 's' to save)"
                elif current_grasp_success is not None:
                    label_status = "SUCCESS" if current_grasp_success else "FAILED"
                    grasp_text = f"Grasp: {label_status}"
                else:
                    grasp_text = "Grasp: UNKNOWN"
            
            # Add speed indicator
            speed_text = f"Speed: {speed_multiplier}x" if speed_multiplier != 1 else "Speed: Normal"
            
            cv2.putText(camera_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(camera_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(camera_img, "Camera View", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(camera_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            if grasp_text:
                color = (0, 255, 0) if (label_changed and new_label) or (not label_changed and current_grasp_success) else (0, 0, 255)
                if label_changed:
                    color = (0, 255, 255)  # Yellow for modified labels
                cv2.putText(camera_img, grasp_text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(camera_img, action_text, (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(camera_img, status_text, (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                cv2.putText(camera_img, action_text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(camera_img, status_text, (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if paused:
                pause_y = 310 if grasp_text else 270
                cv2.putText(camera_img, "PAUSED - Press 'p' to resume", (10, pause_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Show camera image
            cv2.imshow(camera_window, camera_img)
        
        # Common overlay text for all windows (use frame_source for total count)
        action_text = f"Action: {act.round(2)}"
        status_text = f"Status: {stat.round(3)}"
        frame_text = f"Frame: {i+1-start}/{end+1-start} (Global: {i+1}/{frame_source.shape[0]})"
        episode_text = f"Episode: {episode_choice}"
        
        # Add grasp success label if available
        grasp_text = ""
        if has_grasp_success:
            if label_changed:
                label_status = "SUCCESS" if new_label else "FAILED"
                grasp_text = f"Grasp: {label_status} (MODIFIED - press 's' to save)"
            elif current_grasp_success is not None:
                label_status = "SUCCESS" if current_grasp_success else "FAILED"
                grasp_text = f"Grasp: {label_status}"
            else:
                grasp_text = "Grasp: UNKNOWN"
        
        # Add speed indicator
        speed_text = f"Speed: {speed_multiplier}x" if speed_multiplier != 1 else "Speed: Normal"
        
        # Display depth image if available
        if has_depth and depth_frame is not None:
            # Handle RGB depth tensors and single-channel float depth maps.
            if depth_frame.ndim == 3 and depth_frame.shape[2] == 3:
                # Old format: RGB depth image, convert to BGR for OpenCV display
                depth_img = cv2.cvtColor(depth_frame, cv2.COLOR_RGB2BGR)
                depth_format = f"Depth RGB: {depth_frame.shape[1]}x{depth_frame.shape[0]}"
            elif depth_frame.ndim == 2 or (depth_frame.ndim == 3 and depth_frame.shape[2] == 1):
                # New format: Single-channel float depth, convert to colorized visualization
                if depth_frame.ndim == 3:
                    depth_data = depth_frame[:, :, 0]  # Remove singleton dimension
                else:
                    depth_data = depth_frame
                
                # Normalize depth to 0-255 range for visualization
                depth_min = np.nanmin(depth_data)
                depth_max = np.nanmax(depth_data)
                if depth_max > depth_min:
                    depth_normalized = ((depth_data - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
                else:
                    depth_normalized = np.zeros_like(depth_data, dtype=np.uint8)
                
                # Apply colormap for better visualization
                depth_img = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
                depth_format = f"Depth Float: {depth_data.shape[1]}x{depth_data.shape[0]} (min:{depth_min:.2f}, max:{depth_max:.2f})"
            else:
                # Fallback for unexpected formats
                depth_img = np.zeros((600, 800, 3), dtype=np.uint8)
                depth_format = f"Unknown depth format: {depth_frame.shape}"
            
            depth_img = cv2.resize(depth_img, (window_width, window_height))
            
            # Add depth info overlay
            cv2.putText(depth_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(depth_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(depth_img, "Depth View", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(depth_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            if grasp_text:
                color = (0, 255, 0) if (label_changed and new_label) or (not label_changed and current_grasp_success) else (0, 0, 255)
                if label_changed:
                    color = (0, 255, 255)  # Yellow for modified labels
                cv2.putText(depth_img, grasp_text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(depth_img, depth_format, (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                cv2.putText(depth_img, depth_format, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if paused:
                pause_y = 270 if grasp_text else 230
                cv2.putText(depth_img, "PAUSED - Press 'p' to resume", (10, pause_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(depth_window, depth_img)
        
        # Display depth_cam0 image if available
        if has_depth_cam0 and depth_cam0_frame is not None:
            # Handle RGB depth tensors and single-channel float depth maps (same as depth).
            if depth_cam0_frame.ndim == 3 and depth_cam0_frame.shape[2] == 3:
                # Old format: RGB depth image, convert to BGR for OpenCV display
                depth_cam0_img = cv2.cvtColor(depth_cam0_frame, cv2.COLOR_RGB2BGR)
                depth_cam0_format = f"Depth Cam0 RGB: {depth_cam0_frame.shape[1]}x{depth_cam0_frame.shape[0]}"
            elif depth_cam0_frame.ndim == 2 or (depth_cam0_frame.ndim == 3 and depth_cam0_frame.shape[2] == 1):
                # New format: Single-channel float depth, convert to colorized visualization
                if depth_cam0_frame.ndim == 3:
                    depth_cam0_data = depth_cam0_frame[:, :, 0]  # Remove singleton dimension
                else:
                    depth_cam0_data = depth_cam0_frame
                
                # Normalize depth to 0-255 range for visualization
                depth_cam0_min = np.nanmin(depth_cam0_data)
                depth_cam0_max = np.nanmax(depth_cam0_data)
                if depth_cam0_max > depth_cam0_min:
                    depth_cam0_normalized = ((depth_cam0_data - depth_cam0_min) / (depth_cam0_max - depth_cam0_min) * 255).astype(np.uint8)
                else:
                    depth_cam0_normalized = np.zeros_like(depth_cam0_data, dtype=np.uint8)
                
                # Apply colormap for better visualization
                depth_cam0_img = cv2.applyColorMap(depth_cam0_normalized, cv2.COLORMAP_JET)
                depth_cam0_format = f"Depth Cam0 Float: {depth_cam0_data.shape[1]}x{depth_cam0_data.shape[0]} (min:{depth_cam0_min:.2f}, max:{depth_cam0_max:.2f})"
            else:
                # Fallback for unexpected formats
                depth_cam0_img = np.zeros((600, 800, 3), dtype=np.uint8)
                depth_cam0_format = f"Unknown depth_cam0 format: {depth_cam0_frame.shape}"
            
            depth_cam0_img = cv2.resize(depth_cam0_img, (window_width, window_height))
            
            # Add depth_cam0 info overlay
            cv2.putText(depth_cam0_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(depth_cam0_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(depth_cam0_img, "Depth Cam0 View", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(depth_cam0_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            if grasp_text:
                color = (0, 255, 0) if (label_changed and new_label) or (not label_changed and current_grasp_success) else (0, 0, 255)
                if label_changed:
                    color = (0, 255, 255)  # Yellow for modified labels
                cv2.putText(depth_cam0_img, grasp_text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(depth_cam0_img, depth_cam0_format, (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                cv2.putText(depth_cam0_img, depth_cam0_format, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if paused:
                pause_y = 270 if grasp_text else 230
                cv2.putText(depth_cam0_img, "PAUSED - Press 'p' to resume", (10, pause_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(depth_cam0_window, depth_cam0_img)
        
        # Display mask image if available
        if has_mask and mask_frame is not None:
            # Convert boolean mask to 8-bit and apply a colormap for display.
            mask_data = mask_frame.astype(np.uint8) * 255
            mask_colored = cv2.applyColorMap(mask_data, cv2.COLORMAP_HOT)
            
            # Resize to display size.
            mask_img = cv2.resize(mask_colored, (window_width, window_height))
            
            # Calculate mask statistics
            total_pixels = mask_frame.size
            true_pixels = np.sum(mask_frame)
            mask_percentage = (true_pixels / total_pixels * 100) if total_pixels > 0 else 0
            mask_format = f"Mask: {mask_frame.shape[1]}x{mask_frame.shape[0]} ({true_pixels} pixels, {mask_percentage:.1f}%)"
            
            # Add mask info overlay
            cv2.putText(mask_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(mask_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(mask_img, "Mask View", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(mask_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            if grasp_text:
                color = (0, 255, 0) if (label_changed and new_label) or (not label_changed and current_grasp_success) else (0, 0, 255)
                if label_changed:
                    color = (0, 255, 255)  # Yellow for modified labels
                cv2.putText(mask_img, grasp_text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(mask_img, mask_format, (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                cv2.putText(mask_img, mask_format, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if paused:
                pause_y = 270 if grasp_text else 230
                cv2.putText(mask_img, "PAUSED - Press 'p' to resume", (10, pause_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(mask_window, mask_img)
        
        # Display qysea camera image if available
        if has_qysea and qysea_frame is not None:
            # QYSEA camera is stored as RGB image, convert to BGR for OpenCV display
            qysea_img = cv2.cvtColor(qysea_frame, cv2.COLOR_RGB2BGR)
            qysea_img = cv2.resize(qysea_img, (window_width, window_height))
            
            # Add qysea camera info overlay
            qysea_info = f"QYSEA RGB: {qysea_frame.shape[1]}x{qysea_frame.shape[0]}"
            cv2.putText(qysea_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(qysea_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(qysea_img, "QYSEA Camera View", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(qysea_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            if grasp_text:
                color = (0, 255, 0) if (label_changed and new_label) or (not label_changed and current_grasp_success) else (0, 0, 255)
                if label_changed:
                    color = (0, 255, 255)  # Yellow for modified labels
                cv2.putText(qysea_img, grasp_text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(qysea_img, qysea_info, (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                cv2.putText(qysea_img, qysea_info, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if paused:
                pause_y = 270 if grasp_text else 230
                cv2.putText(qysea_img, "PAUSED - Press 'p' to resume", (10, pause_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(qysea_window, qysea_img)
        
        # Display external camera: Front Left
        if has_ext_front_left and ext_fl_frame is not None:
            ext_fl_img = cv2.cvtColor(ext_fl_frame, cv2.COLOR_RGB2BGR)
            ext_fl_img = cv2.resize(ext_fl_img, (window_width, window_height))
            
            # Add info overlay
            cv2.putText(ext_fl_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(ext_fl_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_fl_img, "Ext Front Left", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_fl_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if paused:
                cv2.putText(ext_fl_img, "PAUSED", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(ext_fl_window, ext_fl_img)
        
        # Display external camera: Front Right
        if has_ext_front_right and ext_fr_frame is not None:
            ext_fr_img = cv2.cvtColor(ext_fr_frame, cv2.COLOR_RGB2BGR)
            ext_fr_img = cv2.resize(ext_fr_img, (window_width, window_height))
            
            # Add info overlay
            cv2.putText(ext_fr_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(ext_fr_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_fr_img, "Ext Front Right", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_fr_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if paused:
                cv2.putText(ext_fr_img, "PAUSED", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(ext_fr_window, ext_fr_img)
        
        # Display external camera: Back Left
        if has_ext_back_left and ext_bl_frame is not None:
            ext_bl_img = cv2.cvtColor(ext_bl_frame, cv2.COLOR_RGB2BGR)
            ext_bl_img = cv2.resize(ext_bl_img, (window_width, window_height))
            
            # Add info overlay
            cv2.putText(ext_bl_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(ext_bl_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_bl_img, "Ext Back Left", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_bl_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if paused:
                cv2.putText(ext_bl_img, "PAUSED", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(ext_bl_window, ext_bl_img)
        
        # Display external camera: Back Right
        if has_ext_back_right and ext_br_frame is not None:
            ext_br_img = cv2.cvtColor(ext_br_frame, cv2.COLOR_RGB2BGR)
            ext_br_img = cv2.resize(ext_br_img, (window_width, window_height))
            
            # Add info overlay
            cv2.putText(ext_br_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(ext_br_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_br_img, "Ext Back Right", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(ext_br_img, speed_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if paused:
                cv2.putText(ext_br_img, "PAUSED", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(ext_br_window, ext_br_img)
        
        # Display affordance heatmap
        if has_affordance and affordance_frame is not None and has_camera and img is not None:
            # Get current RGB frame for overlay
            rgb_frame = img.copy()
            
            # Extract affordance map for current primitive (shape: H, W, num_primitives)
            affordance_map = affordance_frame[:, :, current_primitive]
            
            # Normalize affordance map to [0, 1]
            aff_min, aff_max = affordance_map.min(), affordance_map.max()
            if aff_max - aff_min > 1e-8:
                affordance_norm = (affordance_map - aff_min) / (aff_max - aff_min)
            else:
                affordance_norm = np.zeros_like(affordance_map)
            
            # Create heatmap using jet colormap
            cmap = plt.get_cmap('jet')
            heatmap = cmap(affordance_norm)[:, :, :3]  # Remove alpha channel
            heatmap = (heatmap * 255).astype(np.uint8)
            
            # Resize heatmap to match RGB frame size if needed
            if heatmap.shape[:2] != rgb_frame.shape[:2]:
                heatmap = cv2.resize(heatmap, (rgb_frame.shape[1], rgb_frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            
            # Normalize RGB frame to [0, 1]
            rgb_normalized = rgb_frame.astype(np.float32)
            if rgb_normalized.max() > 1.0:
                rgb_normalized = rgb_normalized / 255.0
            
            # Create overlay (70% heatmap, 30% original image)
            alpha = 0.7
            overlay = rgb_normalized * (1 - alpha) + heatmap.astype(np.float32) / 255.0 * alpha
            overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)
            
            # Convert to BGR for OpenCV display
            affordance_img = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            affordance_img = cv2.resize(affordance_img, (window_width, window_height))
            
            # Add info overlay
            cv2.putText(affordance_img, episode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(affordance_img, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(affordance_img, f"Primitive {current_primitive + 1}/{num_primitives}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(affordance_img, f"Range: [{aff_min:.3f}, {aff_max:.3f}]", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(affordance_img, speed_text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(affordance_img, "Keys: n=next primitive, m=prev primitive", (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            if paused:
                cv2.putText(affordance_img, "PAUSED", (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(affordance_window, affordance_img)

        # Handle key presses
        # For high speeds, use minimal delay and rely on frame skipping
        if paused:
            delay = 1
        elif speed_multiplier > 10:
            delay = 1  # Minimal delay for high speed, frame skipping does the work
        else:
            delay = max(1, int(1000/current_fps))
        
        key = cv2.waitKey(delay) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('i'):
            # Toggle 10x speed
            if speed_multiplier == 1:
                speed_multiplier = 30
                current_fps = fps * 30
                frame_skip = max(1, int(speed_multiplier / 3))
                print(f"Speed increased to {speed_multiplier}x (skipping {frame_skip-1} frames)")
            else:
                speed_multiplier = 1
                current_fps = fps
                frame_skip = 1
                print(f"Speed reset to normal")
        elif key == ord('['):
            # Go to previous episode
            print("Switching to previous episode...")
            cv2.destroyAllWindows()
            return 'prev_episode', changes_saved_during_playback, speed_multiplier
        elif key == ord(']'):
            # Go to next episode  
            print("Switching to next episode...")
            cv2.destroyAllWindows()
            return 'next_episode', changes_saved_during_playback, speed_multiplier
        elif key == ord('t') and has_grasp_success:
            # Mark as true/success
            new_label = True
            if new_label != current_grasp_success:
                label_changed = True
                print(f"Episode {episode_choice} marked as SUCCESS")
            else:
                label_changed = False
        elif key == ord('f') and has_grasp_success:
            # Mark as false/failed
            new_label = False
            if new_label != current_grasp_success:
                label_changed = True
                print(f"Episode {episode_choice} marked as FAILED")
            else:
                label_changed = False
        elif key == ord('s') and has_grasp_success and label_changed:
            # Save the new label
            try:
                store['meta/grasp_success'][episode_idx] = new_label
                print(f"Episode {episode_choice} label saved as {'SUCCESS' if new_label else 'FAILED'}")
                current_grasp_success = new_label
                label_changed = False
                changes_saved_during_playback = True
            except Exception as e:
                print(f"Error saving label: {e}")
        elif key == ord('n') and has_affordance:
            # Next primitive
            current_primitive = (current_primitive + 1) % num_primitives
            print(f"Switched to primitive {current_primitive + 1}/{num_primitives}")
        elif key == ord('m') and has_affordance:
            # Previous primitive
            current_primitive = (current_primitive - 1) % num_primitives
            print(f"Switched to primitive {current_primitive + 1}/{num_primitives}")

    cv2.destroyAllWindows()
    
    # Ask if user wants to save changes before finishing
    if label_changed and has_grasp_success:
        save_choice = input(f"\nYou have unsaved changes for episode {episode_choice}. Save them? (y/n): ").strip().lower()
        if save_choice == 'y':
            try:
                store['meta/grasp_success'][episode_idx] = new_label
                print(f"Episode {episode_choice} label saved as {'SUCCESS' if new_label else 'FAILED'}")
                label_changed = False
                changes_made = True
            except Exception as e:
                print(f"Error saving label: {e}")
                changes_made = False
        else:
            print("Changes discarded.")
            changes_made = False
    else:
        # Check if any changes were made and saved during playback
        changes_made = changes_saved_during_playback
    
    print(f"Episode {episode_choice} finished.")
    return 'completed', changes_made, speed_multiplier

if __name__ == "__main__":
    # Default path - update this to your affordance zarr file
    # For affordance visualization, use a zarr file that contains data/affordance
    # Example: combined_rechunked.zarr (if it has affordance data)
    import sys
    from pathlib import Path
    if len(sys.argv) > 1:
        zarr_path = sys.argv[1]
    else:
        repo_root = Path(__file__).resolve().parent.parent
        zarr_path = str(repo_root / "data" / "policy_deploy_rgb.zarr")
    
    print(f"Opening zarr file: {zarr_path}")
    replay_zarr(zarr_path)

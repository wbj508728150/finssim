import zarr
import numpy as np
import sys
from pathlib import Path

def filter_successful_episodes(source_path, dest_path, include_validation=False):
    """
    Copy only successful grasp and regrasp episodes from source to destination.
    
    Args:
        source_path: Path to source zarr file
        dest_path: Path to destination zarr file
        include_validation: Whether to include validation episodes (default: False)
    """
    print(f"Opening source: {source_path}")
    source = zarr.open(source_path, mode='r')
    
    # Check for required metadata
    if 'meta/grasp_success' not in source:
        print("Error: Source zarr does not contain grasp_success metadata!")
        return False
    
    if 'meta/episode_type' not in source:
        print("Error: Source zarr does not contain episode_type metadata!")
        return False
    
    if 'meta/episode_ends' not in source:
        print("Error: Source zarr does not contain episode_ends metadata!")
        return False
    
    # Get metadata
    grasp_success = source['meta/grasp_success'][:]
    episode_types = source['meta/episode_type'][:]
    episode_ends = source['meta/episode_ends'][:]
    
    # Decode episode types if needed
    if len(episode_types) > 0 and isinstance(episode_types[0], bytes):
        episode_types = [ep.decode('utf-8') if isinstance(ep, bytes) else ep for ep in episode_types]
    
    # Calculate episode boundaries
    starts = [0] + [int(end) + 1 for end in episode_ends[:-1]]
    ends = [int(end) for end in episode_ends]
    boundaries = list(zip(starts, ends))
    
    # Find episodes to keep
    episodes_to_keep = []
    for i, (start, end) in enumerate(boundaries):
        episode_type = str(episode_types[i])
        is_successful = bool(grasp_success[i])
        
        # Check if it's a validation episode
        is_validation = 'validation' in episode_type.lower()
        
        # Check if it's a grasp or regrasp episode
        is_grasp_or_regrasp = ('initial' in episode_type.lower() or 'regrasp' in episode_type.lower())
        
        # Decide whether to keep this episode
        keep = is_successful and is_grasp_or_regrasp
        if not include_validation and is_validation:
            keep = False
        
        # Additional check: if this is a successful grasp/regrasp, check if next episode is a failed validation
        if keep and is_grasp_or_regrasp:
            # Check if there's a next episode
            if i + 1 < len(boundaries):
                next_episode_type = str(episode_types[i + 1])
                next_is_validation = 'validation' in next_episode_type.lower()
                
                # If next episode is a validation and it failed, exclude this grasp/regrasp
                if next_is_validation:
                    next_is_successful = bool(grasp_success[i + 1])
                    if not next_is_successful:
                        keep = False
                        print(f"  Excluding episode {i} ({episode_type}) - validation drag failed")
        
        if keep:
            episodes_to_keep.append({
                'index': i,
                'start': start,
                'end': end,
                'type': episode_type,
                'length': end - start + 1
            })
    
    print(f"\nFound {len(episodes_to_keep)} episodes to keep out of {len(boundaries)} total episodes")
    
    # Show statistics
    initial_count = sum(1 for ep in episodes_to_keep if 'initial' in ep['type'].lower() and 'regrasp' not in ep['type'].lower())
    regrasp_count = sum(1 for ep in episodes_to_keep if 'regrasp' in ep['type'].lower())
    print(f"  - {initial_count} initial grasps")
    print(f"  - {regrasp_count} regrasps")
    
    if len(episodes_to_keep) == 0:
        print("No episodes to copy!")
        return False
    
    # Calculate total frames to copy
    total_frames = sum(ep['length'] for ep in episodes_to_keep)
    print(f"\nTotal frames to copy: {total_frames}")
    
    # Create destination zarr store
    print(f"\nCreating destination: {dest_path}")
    if Path(dest_path).exists():
        response = input(f"Destination {dest_path} already exists. Overwrite? (y/n): ").strip().lower()
        if response != 'y':
            print("Aborted.")
            return False
        import shutil
        shutil.rmtree(dest_path)
    
    dest = zarr.open(dest_path, mode='w')
    
    # List of data arrays to copy
    data_keys = ['camera', 'qysea_camera', 'action', 'status', 'timestamps', 'depth', 'mask',
                 'ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']
    
    # Initialize destination arrays
    print("\nInitializing destination arrays...")
    for key in data_keys:
        if f'data/{key}' not in source:
            continue
        
        source_array = source[f'data/{key}']
        source_shape = source_array.shape
        
        # Create array with same shape except for first dimension (number of frames)
        dest_shape = (0,) + source_shape[1:]
        dest_dtype = source_array.dtype
        dest_chunks = source_array.chunks
        
        dest[f'data/{key}'] = zarr.zeros(dest_shape, dtype=dest_dtype, chunks=dest_chunks)
        print(f"  Initialized data/{key} with shape {dest_shape}, dtype {dest_dtype}")
    
    # Copy episodes one by one
    print("\nCopying episodes...")
    new_episode_ends = []
    current_frame = 0
    
    for ep_num, episode in enumerate(episodes_to_keep):
        print(f"  Copying episode {ep_num + 1}/{len(episodes_to_keep)}: "
              f"frames {episode['start']}-{episode['end']} ({episode['length']} frames) "
              f"[{episode['type']}]")
        
        # Copy each data array
        for key in data_keys:
            if f'data/{key}' not in source:
                continue
            
            source_array = source[f'data/{key}']
            dest_array = dest[f'data/{key}']
            
            # Get data for this episode
            episode_data = source_array[episode['start']:episode['end'] + 1]
            
            # Resize destination array to accommodate new data
            old_size = dest_array.shape[0]
            new_size = old_size + episode['length']
            dest_array.resize(new_size, *dest_array.shape[1:])
            
            # Copy data
            dest_array[old_size:new_size] = episode_data
        
        # Update episode end
        current_frame += episode['length']
        new_episode_ends.append(current_frame - 1)
    
    # Create metadata arrays
    print("\nCreating metadata...")
    num_episodes = len(episodes_to_keep)
    
    # Episode ends
    dest['meta/episode_ends'] = zarr.array(np.array(new_episode_ends, dtype=np.int64))
    print(f"  Created meta/episode_ends with {num_episodes} episodes")
    
    # Grasp success (all True since we only kept successful episodes)
    dest['meta/grasp_success'] = zarr.array(np.ones(num_episodes, dtype=bool))
    print(f"  Created meta/grasp_success (all True)")
    
    # Episode types
    episode_types_to_save = [ep['type'] for ep in episodes_to_keep]
    # Convert to bytes if needed
    if len(episode_types_to_save) > 0:
        episode_types_bytes = [ep.encode('utf-8') if isinstance(ep, str) else ep 
                               for ep in episode_types_to_save]
        dest['meta/episode_type'] = zarr.array(np.array(episode_types_bytes, dtype='|S32'))
        print(f"  Created meta/episode_type")
    
    # Episode attempts (copy from source if available)
    if 'meta/episode_attempt' in source:
        source_attempts = source['meta/episode_attempt'][:]
        new_attempts = [source_attempts[ep['index']] for ep in episodes_to_keep]
        dest['meta/episode_attempt'] = zarr.array(np.array(new_attempts, dtype=np.int32))
        print(f"  Created meta/episode_attempt")
    
    print(f"\nSuccessfully created filtered dataset!")
    print(f"  Source: {source_path}")
    print(f"  Destination: {dest_path}")
    print(f"  Episodes: {len(boundaries)} -> {num_episodes}")
    print(f"  Frames: {source['data/camera'].shape[0]} -> {total_frames}")
    
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        source_path = "../data/new_robot_filtered.zarr"
        dest_path = "../data/new_robot_filtered2.zarr"
        print(f"Using default paths:")
        print(f"  Source: {source_path}")
        print(f"  Destination: {dest_path}")
    elif len(sys.argv) == 2:
        source_path = sys.argv[1]
        # Generate destination path by adding _filtered
        dest_path = source_path.rstrip('/') + "_filtered.zarr"
        print(f"Source: {source_path}")
        print(f"Destination: {dest_path}")
    else:
        source_path = sys.argv[1]
        dest_path = sys.argv[2]
        print(f"Source: {source_path}")
        print(f"Destination: {dest_path}")
    
    print("\nThis will copy only SUCCESSFUL grasp and regrasp episodes (excluding validation).\n")
    
    success = filter_successful_episodes(source_path, dest_path, include_validation=False)
    
    if success:
        print("\n✓ Filtering complete!")
    else:
        print("\n✗ Filtering failed!")
        sys.exit(1)

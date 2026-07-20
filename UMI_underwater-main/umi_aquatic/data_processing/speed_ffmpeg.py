#!/usr/bin/env python3
"""
Speed up videos with FFmpeg, with optional hardware-accelerated encoding.
"""

import subprocess
import os
import sys
import time
import argparse
from pathlib import Path

def check_ffmpeg_gpu_support():
    """Check available FFmpeg encoders and decoders."""
    try:
        # Check for common hardware encoders exposed by FFmpeg.
        result = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], 
                              capture_output=True, text=True)
        encoders = result.stdout
        
        gpu_encoders = []
        if 'h264_nvenc' in encoders:
            gpu_encoders.append('h264_nvenc')
        if 'hevc_nvenc' in encoders:
            gpu_encoders.append('hevc_nvenc')
        if 'h264_vaapi' in encoders:
            gpu_encoders.append('h264_vaapi')
        
        return gpu_encoders
    except:
        return []

def speed_up_video_ffmpeg(input_path, output_path, speed_factor=10.0, use_gpu=True):
    """
    Speed up video using FFmpeg with optional GPU acceleration.
    
    Args:
        input_path (str): Path to input video file
        output_path (str): Path to output video file
        speed_factor (float): Speed multiplication factor
        use_gpu (bool): Whether to attempt GPU acceleration
    """
    
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found!")
        return False
    
    print(f"Processing video with FFmpeg: {input_path}")
    print(f"Speed factor: {speed_factor}x")
    
    # Check GPU support
    gpu_encoders = check_ffmpeg_gpu_support() if use_gpu else []
    
    if gpu_encoders:
        print(f"Available GPU encoders: {gpu_encoders}")
        encoder = gpu_encoders[0]  # Use first available
        hwaccel_args = ['-hwaccel', 'auto']
    else:
        print("No GPU encoders found, using CPU encoding")
        encoder = 'libx264'
        hwaccel_args = []
    
    # For speed-up, divide presentation timestamps by the speed factor.
    speed_filter = f"setpts=PTS/{speed_factor}"
    
    # Build FFmpeg command
    cmd = ['ffmpeg', '-y']  # Overwrite output file if it exists.
    
    # Add hardware acceleration if available
    cmd.extend(hwaccel_args)
    
    # Input file
    cmd.extend(['-i', input_path])
    
    # Video filters for speed adjustment
    cmd.extend(['-vf', speed_filter])
    
    # Encoding settings
    if encoder.endswith('_nvenc'):
        # NVIDIA GPU encoding
        cmd.extend(['-c:v', encoder, '-preset', 'fast', '-crf', '23'])
    elif encoder.endswith('_vaapi'):
        # Intel/AMD GPU encoding
        cmd.extend(['-c:v', encoder, '-qp', '23'])
    else:
        # CPU encoding
        cmd.extend(['-c:v', encoder, '-preset', 'fast', '-crf', '23'])
    
    # Audio handling - speed up audio too
    # Chain multiple atempo filters for speed > 2.0
    audio_filters = []
    remaining_speed = speed_factor
    while remaining_speed > 1.0:
        factor = min(remaining_speed, 2.0)
        audio_filters.append(f"atempo={factor}")
        remaining_speed /= factor
    
    if audio_filters:
        cmd.extend(['-af', ','.join(audio_filters)])
    
    # Output file
    cmd.append(output_path)
    
    print(f"FFmpeg command: {' '.join(cmd)}")
    print("Processing...")
    
    start_time = time.time()
    
    try:
        # Run FFmpeg
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            end_time = time.time()
            print(f"\nProcessing completed in {end_time - start_time:.2f} seconds")
            print(f"Output saved to: {output_path}")
            return True
        else:
            print(f"FFmpeg error: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"Error running FFmpeg: {e}")
        return False

def main():
    """Main function with multiple processing options."""
    parser = argparse.ArgumentParser(description="Speed up a video using FFmpeg.")
    parser.add_argument("--input", type=Path, default=Path("data/input.webm"), help="Input video path.")
    parser.add_argument("--output", type=Path, default=None, help="Output video path. Defaults to <input>_x<speed>.mp4")
    parser.add_argument("--speed-factor", type=float, default=20.0, help="Speed multiplication factor.")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU acceleration attempt.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it already exists.")
    args = parser.parse_args()

    input_file = args.input.expanduser()
    if not input_file.is_absolute():
        input_file = (Path.cwd() / input_file).resolve()

    if args.output is None:
        output_file = input_file.with_name(f"{input_file.stem}_x{args.speed_factor:g}.mp4")
    else:
        output_file = args.output.expanduser()
        if not output_file.is_absolute():
            output_file = (Path.cwd() / output_file).resolve()

    print("FFmpeg GPU-Accelerated Video Speed Enhancement")
    print("=" * 55)
    
    # Check if input file exists
    if not input_file.exists():
        print(f"Error: Input file not found at {input_file}")
        sys.exit(1)
    
    # Check if FFmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        print("FFmpeg found ✓")
    except:
        print("Error: FFmpeg not found. Please install FFmpeg.")
        sys.exit(1)
    
    # Check if output already exists
    if output_file.exists():
        if not args.overwrite:
            print(f"Output file already exists: {output_file}")
            print("Use --overwrite to replace it.")
            sys.exit(1)
        print(f"Overwriting existing output: {output_file}")
    
    # Process the video
    success = speed_up_video_ffmpeg(
        str(input_file), 
        str(output_file), 
        speed_factor=args.speed_factor,
        use_gpu=not args.no_gpu
    )
    
    if success:
        print(f"\nSuccess! Video processed and saved to:")
        print(f"{output_file}")
        
        # Show file sizes for comparison
        input_size = input_file.stat().st_size / (1024*1024)  # MB
        output_size = output_file.stat().st_size / (1024*1024)  # MB
        print(f"\nFile sizes:")
        print(f"  Input:  {input_size:.1f} MB")
        print(f"  Output: {output_size:.1f} MB")
        print(f"  Ratio:  {output_size/input_size:.2f}")
        
    else:
        print("\nProcessing failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()

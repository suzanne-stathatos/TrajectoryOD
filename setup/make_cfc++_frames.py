import numpy as np
import cv2
import os
from PIL import Image, ImageFile
from argparse import ArgumentParser
ImageFile.LOAD_TRUNCATED_IMAGES = True


def process_frames_to_3channel(frames):
    '''
    Creates 3-channel frames:
    - Channel 1: Original frame
    - Channel 2: Mean-frame-subtracted (frame - mean of all frames)
    - Channel 3: Frame-to-frame difference
    '''
    # Convert to float32 for better precision
    frames_float = frames.astype(np.float32)

    #apply gaussian blur to each frame
    for i in range(len(frames_float)):
        frames_float[i] = cv2.GaussianBlur(frames_float[i], (5,5), 0)
    
    # now compute mean of the blurred frames
    mean_frame = np.mean(frames_float, axis=0)
    
    # Channel 1: Original frames (normalized to 0-1)
    original_frames = frames_float / 255.0
    
    # Channel 2: Mean-frame-subtracted
    mean_subtracted_frames = frames_float - mean_frame
    # Normalize to 0-1 range
    mean_sub_min = np.min(mean_subtracted_frames)
    mean_sub_max = np.max(mean_subtracted_frames)
    if mean_sub_max > mean_sub_min:
        mean_subtracted_frames = (mean_subtracted_frames - mean_sub_min) / (mean_sub_max - mean_sub_min)
    else:
        mean_subtracted_frames = np.zeros_like(mean_subtracted_frames)
    
    # Channel 3: Frame-to-frame difference
    frame_diff_frames = np.zeros_like(frames_float)
    for i in range(len(frames_float)):
        if i == 0:
            # First frame: difference with itself (zeros)
            frame_diff_frames[i] = np.zeros_like(frames_float[i])
        else:
            # Difference with previous frame
            frame_diff_frames[i] = frames_float[i] - frames_float[i-1]
    
    # Normalize frame differences to 0-1 range
    frame_diff_min = np.min(frame_diff_frames)
    frame_diff_max = np.max(frame_diff_frames)
    if frame_diff_max > frame_diff_min:
        frame_diff_frames = (frame_diff_frames - frame_diff_min) / (frame_diff_max - frame_diff_min)
    else:
        frame_diff_frames = np.zeros_like(frame_diff_frames)
    
    # Stack into 3-channel images
    three_channel_frames = np.stack([
        original_frames,
        mean_subtracted_frames,
        frame_diff_frames
    ], axis=-1)  # Shape: (num_frames, height, width, 3)
    
    return three_channel_frames


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--input-dir', type=str, required=True, 
                       help='Path to the input folder containing frames')
    parser.add_argument('--output-dir', type=str, required=True, 
                       help='Path to save the 3-channel frames')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # Get all frame files from input directory
    frame_names = [f for f in os.listdir(args.input_dir) 
                   if os.path.isfile(os.path.join(args.input_dir, f)) 
                   and not f.startswith('.')]
    
    if not frame_names:
        print(f'No frames found in {args.input_dir}')
        exit(1)
    
    # Sort frames by frame number (assuming format like "000001.jpg" or "1.png")
    try:
        frame_names = sorted(frame_names, key=lambda x: int(os.path.splitext(x)[0]))
    except ValueError:
        print(f'Warning: Could not sort frames by number, using lexicographic sort')
        frame_names = sorted(frame_names)
    
    print(f'Found {len(frame_names)} frames in {args.input_dir}')
    
    # Load all frames
    frame_paths = [os.path.join(args.input_dir, f) for f in frame_names]
    raw_frames = []
    
    for frame_path in frame_paths:
        frame = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
        if frame is None:
            print(f'Warning: Could not load {frame_path}, skipping')
            continue
        raw_frames.append(frame)
    
    if not raw_frames:
        print(f'No valid frames could be loaded from {args.input_dir}')
        exit(1)
    
    # Stack frames into numpy array
    frames_array = np.stack(raw_frames)
    print(f'Loaded {len(frames_array)} frames with shape {frames_array.shape}')
    
    # Process frames to 3-channel
    three_channel_frames = process_frames_to_3channel(frames_array)
    print(f'Processed frames to 3-channel format with shape {three_channel_frames.shape}')
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save the 3-channel frames
    for i, frame_name in enumerate(frame_names):
        if i >= len(three_channel_frames):
            break
        
        # Convert to uint8 (0-255 range)
        frame_img = (three_channel_frames[i] * 255).astype(np.uint8)
        
        # Save using PIL
        output_path = os.path.join(args.output_dir, frame_name)
        Image.fromarray(frame_img).save(output_path, quality=95)
    
    print(f'Successfully saved {len(three_channel_frames)} 3-channel frames to {args.output_dir}')

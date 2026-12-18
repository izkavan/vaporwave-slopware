import cv2
import numpy as np
import argparse
import sys
import os

def process_mode1(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    # Get properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video loaded: {width}x{height}, {total_frames} frames.")
    
    accumulator = np.zeros((height, width, 3), dtype=np.float64)
    count = 0
    
    print("Processing Mode 1 (Temporal Averaging)...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        accumulator += frame.astype(np.float64)
        count += 1
        
        if count % 10 == 0:
            sys.stdout.write(f"\rProcessed {count}/{total_frames} frames")
            sys.stdout.flush()
            
    print("\nFinalizing...")
    cap.release()
    
    if count == 0:
        print("Error: No frames read.")
        return
        
    avg_img = accumulator / count
    
    # Convert to 16-bit PNG to retain sub-pixel precision from the float average.
    # standard 8-bit goes from 0-255. 16-bit goes from 0-65535.
    # Multiply by 257 to scale standard 8-bit range to 16-bit correctly (255 * 257 = 65535)
    img_16bit = np.clip(avg_img * 257.0, 0, 65535).astype(np.uint16)
    
    if not output_path.endswith('.png') and not output_path.endswith('.tiff'):
        output_path += '.png'
        
    cv2.imwrite(output_path, img_16bit)
    print(f"Saved 16-bit high-precision output to {output_path}")


def process_mode2(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video loaded: {width}x{height}, {total_frames} frames.")
    
    # We want a 2x super resolution image
    acc = np.zeros((height*2, width*2, 3), dtype=np.float64)
    counts = np.zeros((height*2, width*2, 1), dtype=np.float64)
    
    count = 0
    print("Processing Mode 2 (Super-Resolution Spatial Mapping)...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        f_idx = count % 4
        f_float = frame.astype(np.float64)
        
        if f_idx == 0:
            acc[0::2, 0::2] += f_float
            counts[0::2, 0::2] += 1
        elif f_idx == 1:
            acc[0::2, 1::2] += f_float
            counts[0::2, 1::2] += 1
        elif f_idx == 2:
            acc[1::2, 0::2] += f_float
            counts[1::2, 0::2] += 1
        elif f_idx == 3:
            acc[1::2, 1::2] += f_float
            counts[1::2, 1::2] += 1
            
        count += 1
        
        if count % 10 == 0:
            sys.stdout.write(f"\rProcessed {count}/{total_frames} frames")
            sys.stdout.flush()
            
    print("\nFinalizing...")
    cap.release()
    
    if count == 0:
        print("Error: No frames read.")
        return
        
    counts[counts == 0] = 1 # Avoid division by zero if count < 4
    
    avg_img = acc / counts
    img_16bit = np.clip(avg_img * 257.0, 0, 65535).astype(np.uint16)
    
    if not output_path.endswith('.png') and not output_path.endswith('.tiff'):
        output_path += '.png'
        
    cv2.imwrite(output_path, img_16bit)
    print(f"Saved 16-bit super-resolution output to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Process video to high quality images.")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--output", help="Output image path", default="output.png")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print("Error: Video file not found.")
        sys.exit(1)
        
    print("Select Mode:")
    print("1. Temporal Averaging (Denoise & 16-bit Precision)")
    print("2. Super-Resolution Spatial Mapping (2x Width/Height)")
    
    while True:
        choice = input("Enter choice (1 or 2): ").strip()
        if choice in ['1', '2']:
            break
        print("Invalid choice.")
            
    if choice == '1':
        process_mode1(args.video, args.output)
    else:
        process_mode2(args.video, args.output)

if __name__ == '__main__':
    main()

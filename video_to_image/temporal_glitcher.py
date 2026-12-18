import argparse
import sys
import cv2
import numpy as np
import os

def extract_frames_at_time(video_path, time_sec):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file {video_path}")
        return None
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        print("Error reading FPS.")
        return None
        
    frame_idx = int(time_sec * fps)
    
    # We want frame_idx, frame_idx+1, frame_idx+2
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    frames = []
    for i in range(3):
        ret, frame = cap.read()
        if not ret:
            print(f"Reached end of video before extracting 3 frames at {time_sec}s")
            break
        frames.append(frame)
        
    cap.release()
    
    if len(frames) == 3:
        return frames
    return None

def create_rgb_motion_trail(frames):
    # frames[0] -> Red, frames[1] -> Green, frames[2] -> Blue
    # Inputs are BGR
    out = np.zeros_like(frames[0])
    
    gray_r = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray_g = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frames[2], cv2.COLOR_BGR2GRAY)
    
    # Merge: B from frame 3, G from frame 2, R from frame 1
    out[:,:,0] = gray_b
    out[:,:,1] = gray_g
    out[:,:,2] = gray_r
    
    return out

def main():
    parser = argparse.ArgumentParser(description="Create RGB Motion Trails from a video by separating color channels across time.")
    parser.add_argument("video_file", help="Path to the input video file")
    parser.add_argument("--time", type=float, help="Specific time in seconds (e.g. 2.5). If omitted, generates 5 chapter snapshots.", default=None)
    parser.add_argument("--output", help="Base name for the output image(s)", default="temporal_glitch")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video_file):
        print("Input video not found.")
        sys.exit(1)
        
    if args.time is not None:
        print(f"Extracting glitch at {args.time} seconds...")
        frames = extract_frames_at_time(args.video_file, args.time)
        if frames:
            out = create_rgb_motion_trail(frames)
            out_path = f"{args.output}_{args.time}s.png"
            cv2.imwrite(out_path, out)
            print(f"Saved: {out_path}")
    else:
        # 5 chapters
        cap = cv2.VideoCapture(args.video_file)
        if not cap.isOpened():
            print("Error opening video.")
            sys.exit(1)
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        if duration == 0:
            print("Could not determine video duration.")
            sys.exit(1)
            
        print(f"Video duration: {duration:.2f} seconds. Generating 5 evenly spaced chapters...")
        percentages = [0.1, 0.3, 0.5, 0.7, 0.9]
        
        for pct in percentages:
            t = duration * pct
            frames = extract_frames_at_time(args.video_file, t)
            if frames:
                out = create_rgb_motion_trail(frames)
                out_path = f"{args.output}_{int(pct*100)}pct.png"
                cv2.imwrite(out_path, out)
                print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()

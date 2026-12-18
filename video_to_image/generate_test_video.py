import cv2
import numpy as np
import os

def generate_video(filename, width=640, height=480, frames=30): # 1 second at 30fps
    # Use standard mp4v codec
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, 30.0, (width, height))
    
    # Base image is a smooth color gradient with a sharp circle in the center
    base = np.zeros((height, width, 3), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            base[i, j] = [int(255 * (i/height)), int(255 * (j/width)), 128]
            
    cv2.circle(base, (width//2, height//2), 100, (255, 255, 255), -1)
            
    print(f"Generating {frames} frames with random sensor noise...")
    for f in range(frames):
        # Add significant random normal noise to simulate a very high-ISO or bad sensor
        noise = np.random.normal(0, 60, (height, width, 3))
        noisy_frame = np.clip(base + noise, 0, 255).astype(np.uint8)
        out.write(noisy_frame)
        
    out.release()
    print(f"Test video {filename} generated.")

if __name__ == '__main__':
    generate_video('test_video.mp4')

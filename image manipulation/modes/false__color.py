import cv2
import numpy as np

NAME = "False Color"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = []

def process(img_r, img_g, img_b):
    r = img_r.astype(np.float32)
    g = img_g.astype(np.float32)
    b = img_b.astype(np.float32)
    
    out_r = (r[:,:,2] * 0.5 + g[:,:,2] * 0.5)
    out_g = (g[:,:,1] * 0.5 + b[:,:,1] * 0.5)
    out_b = (b[:,:,0] * 0.5 + r[:,:,0] * 0.5)
    
    out = cv2.merge([out_b, out_g, out_r])
    return np.clip(out, 0, 255).astype(np.uint8)
import cv2
import numpy as np

NAME = "Direct RGB"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [
    ('r_weight', 'float_slider', (0.0, 1.0, 1.0), "Red channel weight (0.0 - 1.0)"),
    ('g_weight', 'float_slider', (0.0, 1.0, 1.0), "Green channel weight (0.0 - 1.0)"),
    ('b_weight', 'float_slider', (0.0, 1.0, 1.0), "Blue channel weight (0.0 - 1.0)")
]

def process(img_r, img_g, img_b, r_weight=100, g_weight=100, b_weight=100):
    rw = r_weight / 100.0
    gw = g_weight / 100.0
    bw = b_weight / 100.0
    
    r = (img_r[:, :, 2].astype(np.float32) * rw).clip(0, 255).astype(np.uint8)
    g = (img_g[:, :, 1].astype(np.float32) * gw).clip(0, 255).astype(np.uint8)
    b = (img_b[:, :, 0].astype(np.float32) * bw).clip(0, 255).astype(np.uint8)
    
    return cv2.merge([b, g, r])
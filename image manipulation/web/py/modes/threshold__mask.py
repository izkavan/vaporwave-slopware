import cv2
import numpy as np

NAME = "Threshold Mask"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = []

def process(img_r, img_g, img_b):
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    mask = gray_r > 127
    mask_3c = np.stack([mask]*3, axis=-1)
    
    out = np.where(mask_3c, img_b, img_g)
    return out.astype(np.uint8)
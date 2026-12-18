import cv2
import numpy as np
from modes.contrast__flips import process as composite_contrast_flips

NAME = "Chromatic Tear"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [('threshold', 'spin', (0, 100, 15), 'Cutoff value for the effect intensity.'), ('window', 'spin', (1, 20, 3), 'Size of the local neighborhood or kernel.')]

def process(img_r, img_g, img_b, threshold=15, window=3):
    flip_r = composite_contrast_flips(img_r, direction='vertical', threshold=threshold, window=window)
    flip_b = composite_contrast_flips(img_b, direction='horizontal', threshold=threshold, window=window)
    return cv2.merge([flip_b[:,:,0], img_g[:,:,1], flip_r[:,:,2]])
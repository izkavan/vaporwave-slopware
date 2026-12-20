import cv2
import numpy as np
from modes.contrast__flips import process as composite_contrast_flips

NAME = "Cross Hatch"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_source', 'source', 'R', "Which channel's image to use as the source."), ('threshold', 'spin', (0, 100, 15), 'Cutoff value for the effect intensity.'), ('window', 'spin', (1, 20, 3), 'Size of the local neighborhood or kernel.')]

def process(img, threshold=15, window=3):
    h_flip = composite_contrast_flips(img, direction='horizontal', threshold=threshold, window=window)
    return composite_contrast_flips(h_flip, direction='vertical', threshold=threshold, window=window)
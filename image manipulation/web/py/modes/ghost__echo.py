import cv2
import numpy as np
from modes.contrast__flips import process as composite_contrast_flips

NAME = "Ghost Echo"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_source', 'source', 'R', "Which channel's image to use as the source."), ('direction', 'combo', ['horizontal', 'vertical'], 'The axis along which to apply the effect.'), ('threshold', 'spin', (0, 100, 15), 'Cutoff value for the effect intensity.'), ('window', 'spin', (1, 20, 3), 'Size of the local neighborhood or kernel.'), ('opacity_pct', 'spin', (0, 100, 40), 'Opacity of the effect layer (0-100%).')]

def process(img, direction='horizontal', threshold=15, window=3, opacity_pct=40):
    flipped = composite_contrast_flips(img, direction=direction, threshold=threshold, window=window)
    alpha = opacity_pct / 100.0
    return cv2.addWeighted(flipped, alpha, img, 1.0 - alpha, 0)
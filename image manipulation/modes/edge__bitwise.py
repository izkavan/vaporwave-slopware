import cv2
import numpy as np
from modes.contrast__flips import process as composite_contrast_flips

NAME = "Edge Bitwise"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_source', 'source', 'R', "Which channel's image to use as the source."), ('direction', 'combo', ['horizontal', 'vertical'], 'The axis along which to apply the effect.'), ('threshold', 'spin', (0, 100, 15), 'Cutoff value for the effect intensity.'), ('window', 'spin', (1, 20, 3), 'Size of the local neighborhood or kernel.'), ('operator', 'combo', ['AND', 'OR', 'XOR'], 'The logical operation to apply.')]

def process(img, direction='horizontal', threshold=15, window=3, operator='XOR'):
    flipped = composite_contrast_flips(img, direction=direction, threshold=threshold, window=window)
    
    if operator == 'AND': return cv2.bitwise_and(img, flipped)
    elif operator == 'OR': return cv2.bitwise_or(img, flipped)
    elif operator == 'XOR': return cv2.bitwise_xor(img, flipped)
    elif operator == 'NAND': return cv2.bitwise_not(cv2.bitwise_and(img, flipped))
    elif operator == 'NOR': return cv2.bitwise_not(cv2.bitwise_or(img, flipped))
    elif operator == 'XAND': return cv2.bitwise_not(cv2.bitwise_xor(img, flipped))
    return cv2.bitwise_xor(img, flipped)
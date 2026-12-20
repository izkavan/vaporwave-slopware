import cv2
import numpy as np

NAME = "Pixel Sort"
REQUIRED_CHANNELS = ['dynamic']
sort_options = [
    'Valence (High-Low)', 'Valence (Low-High)',
    'Saturation (High-Low)', 'Saturation (Low-High)',
    'Hue (High-Low)', 'Hue (Low-High)',
    'Red (High-Low)', 'Red (Low-High)',
    'Green (High-Low)', 'Green (Low-High)',
    'Blue (High-Low)', 'Blue (Low-High)'
]
PARAMETERS = [('img_source', 'source', 'R', "Which channel's image to use as the source."), ('direction', 'combo', ['vertical', 'horizontal', 'vertical (reversed)', 'horizontal (reversed)'], 'The axis along which to apply the effect.'), ('sort_order', 'combo', sort_options, "Metric to use for sorting pixels.")]

def process(img, direction='vertical', sort_order='Valence (High-Low)'):
    if 'horizontal' in direction:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        
    b, g, r = cv2.split(img.astype(np.float32))
    dom = np.argmax(img, axis=2)
    dom_mapped = (2 - dom)
    
    if 'Valence' in sort_order:
        metric = 0.299*r + 0.587*g + 0.114*b
    elif 'Saturation' in sort_order or 'Hue' in sort_order:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        metric = hsv[:, :, 0].astype(np.float32) if 'Hue' in sort_order else hsv[:, :, 1].astype(np.float32)
    elif 'Red' in sort_order:
        metric = r
    elif 'Green' in sort_order:
        metric = g
    else:
        metric = b
        
    if 'High-Low' in sort_order:
        metric = -metric
        
    sorted_idx = np.lexsort((metric, dom_mapped), axis=0)
    if 'reversed' in direction:
        sorted_idx = sorted_idx[::-1, :]
    
    out = np.zeros_like(img)
    rows, cols = img.shape[:2]
    col_indices = np.arange(cols)
    out = img[sorted_idx, col_indices[None, :]]
    
    if 'horizontal' in direction:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
    return out
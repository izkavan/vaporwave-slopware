import cv2
import numpy as np

NAME = "Zonal Sort"
REQUIRED_CHANNELS = ['dynamic']
sort_options = [
    'Valence (High-Low)', 'Valence (Low-High)',
    'Saturation (High-Low)', 'Saturation (Low-High)',
    'Hue (High-Low)', 'Hue (Low-High)',
    'Red (High-Low)', 'Red (Low-High)',
    'Green (High-Low)', 'Green (Low-High)',
    'Blue (High-Low)', 'Blue (Low-High)'
]
PARAMETERS = [('img_source', 'source', 'R', "Which channel's image to use as the source."), ('shape', 'combo', ['circle', 'inverse_circle', 'square', 'inverse_square'], 'The geometric shape of the region to apply the effect.'), ('size_pct', 'spin', (10, 100, 50), 'Size of the effect region as a percentage of the image.'), ('left_offset_pct', 'spin', (0, 100, 50), 'Horizontal offset of the shape from the left edge (0-100%).'), ('top_offset_pct', 'spin', (0, 100, 50), 'Vertical offset of the shape from the top edge (0-100%).'), ('direction', 'combo', ['vertical', 'horizontal', 'vertical (reversed)', 'horizontal (reversed)'], 'The axis along which to apply the effect.'), ('sort_order', 'combo', sort_options, "Metric to use for sorting pixels.")]

def process(img, shape='circle', size_pct=50, left_offset_pct=50, top_offset_pct=50, direction='vertical', sort_order='Valence (High-Low)'):
    if 'horizontal' in direction:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        
    rows, cols = img.shape[:2]
    mask = np.zeros((rows, cols), dtype=bool)
    
    cy = int(rows * (top_offset_pct / 100.0))
    cx = int(cols * (left_offset_pct / 100.0))
    
    if shape in ['circle', 'inverse_circle']:
        r = min(rows, cols) * (size_pct / 200.0)
        y, x = np.ogrid[:rows, :cols]
        dist_sq = (x - cx)**2 + (y - cy)**2
        if shape == 'circle':
            mask = dist_sq <= r**2
        else:
            mask = dist_sq > r**2
            
    elif shape in ['square', 'inverse_square']:
        r = int(min(rows, cols) * (size_pct / 200.0))
        if shape == 'square':
            mask[cy-r:cy+r, cx-r:cx+r] = True
        else:
            mask[:] = True
            mask[cy-r:cy+r, cx-r:cx+r] = False

    out = img.copy()
    b, g, r_chan = cv2.split(img.astype(np.float32))
    dom = np.argmax(img, axis=2)
    dom_mapped = (2 - dom)
    
    if 'Valence' in sort_order:
        metric = 0.299*r_chan + 0.587*g + 0.114*b
    elif 'Saturation' in sort_order or 'Hue' in sort_order:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        metric = hsv[:, :, 0].astype(np.float32) if 'Hue' in sort_order else hsv[:, :, 1].astype(np.float32)
    elif 'Red' in sort_order:
        metric = r_chan
    elif 'Green' in sort_order:
        metric = g
    else:
        metric = b
        
    if 'High-Low' in sort_order:
        metric = -metric
    
    for c in range(cols):
        masked_idx = np.where(mask[:, c])[0]
        if len(masked_idx) > 0:
            dom_c = dom_mapped[masked_idx, c]
            metric_c = metric[masked_idx, c]
            sorted_order = np.lexsort((metric_c, dom_c))
            if 'reversed' in direction:
                sorted_order = sorted_order[::-1]
            out[masked_idx, c] = out[masked_idx[sorted_order], c]
            
    if 'horizontal' in direction:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
    return out
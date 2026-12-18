import cv2
import numpy as np

NAME = "Contrast Flips"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_source', 'source', 'R', "Which channel's image to use as the source."), ('direction', 'combo', ['horizontal', 'vertical'], 'The axis along which to apply the effect.'), ('threshold', 'spin', (0, 100, 15), 'Cutoff value for the effect intensity.'), ('window', 'spin', (1, 20, 3), 'Size of the local neighborhood or kernel.')]

def process(img, direction='horizontal', threshold=15, window=3):
    out = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int32)
    rows, cols = img.shape[:2]
    
    thresh_val = 255 * (threshold / 100.0)
    
    if direction == 'horizontal':
        diff = np.abs(np.diff(gray, axis=1))
        y_idx, x_idx = np.where(diff > thresh_val)
        
        last_x_for_y = {}
        for y, x in zip(y_idx, x_idx):
            if y in last_x_for_y and x < last_x_for_y[y]:
                continue
                
            start = max(0, x - window + 1)
            end = min(cols, x + window + 1)
            out[y, start:end] = out[y, start:end][::-1]
            last_x_for_y[y] = end
            
    elif direction == 'vertical':
        diff = np.abs(np.diff(gray, axis=0))
        y_idx, x_idx = np.where(diff > thresh_val)
        
        last_y_for_x = {}
        for y, x in zip(y_idx, x_idx):
            if x in last_y_for_x and y < last_y_for_x[x]:
                continue
                
            start = max(0, y - window + 1)
            end = min(rows, y + window + 1)
            out[start:end, x] = out[start:end, x][::-1]
            last_y_for_x[x] = end
            
    return out
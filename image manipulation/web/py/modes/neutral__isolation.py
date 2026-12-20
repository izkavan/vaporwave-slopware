import cv2
import numpy as np

NAME = "Neutral Isolation"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_source', 'source', 'R', "Which channel's image to use as the source."), ('threshold_pct', 'spin', (0, 100, 15), 'Cutoff threshold as a percentage.')]

def process(img, threshold_pct=15):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    avg_L = np.mean(gray)
    
    rng = 255 * (threshold_pct / 100.0)
    
    mask = (gray > (avg_L - rng)) & (gray < (avg_L + rng))
    mask_3c = np.stack([mask]*3, axis=-1)
    
    no_neutrals = img.copy()
    no_neutrals[mask_3c] = 0
    
    only_neutrals = img.copy()
    only_neutrals[~mask_3c] = 0
    
    return no_neutrals, only_neutrals
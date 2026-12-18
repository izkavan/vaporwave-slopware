import cv2
import numpy as np

NAME = "NDVI"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_nir_source', 'source', 'R', 'Near-Infrared (NIR) image source.'), ('img_red_source', 'source', 'G', 'Red channel image source.'), ('colormap', 'check', False, 'Apply a false-color colormap to the result.')]

def process(img_nir, img_red, colormap=False):
    nir = cv2.cvtColor(img_nir, cv2.COLOR_BGR2GRAY).astype(np.float32)
    red = cv2.cvtColor(img_red, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    num = nir - red
    den = nir + red + 1e-5
    ndvi = num / den
    
    ndvi_norm = ((ndvi + 1.0) / 2.0 * 255).astype(np.uint8)
    
    if colormap:
        return cv2.applyColorMap(ndvi_norm, cv2.COLORMAP_SUMMER)
    
    return np.stack([ndvi_norm]*3, axis=-1)
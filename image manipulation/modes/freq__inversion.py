import cv2
import numpy as np

NAME = "Freq Inversion"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [('target_channel', 'combo', ['R', 'G', 'B'], 'The specific color channel to modify.')]

def process(img_r, img_g, img_b, target_channel='R'):
    r = img_r[:,:,2].astype(np.int32)
    g = img_g[:,:,1].astype(np.int32)
    b = img_b[:,:,0].astype(np.int32)
    
    def invert_hf(chan):
        blur = cv2.GaussianBlur(chan.astype(np.uint8), (21, 21), 0).astype(np.int32)
        hf = chan - blur
        hf_inv = -hf
        return np.clip(blur + hf_inv, 0, 255).astype(np.uint8)
        
    if target_channel == 'R': r = invert_hf(r)
    else: r = r.astype(np.uint8)
    
    if target_channel == 'G': g = invert_hf(g)
    else: g = g.astype(np.uint8)
    
    if target_channel == 'B': b = invert_hf(b)
    else: b = b.astype(np.uint8)
    
    return cv2.merge([b, g, r])
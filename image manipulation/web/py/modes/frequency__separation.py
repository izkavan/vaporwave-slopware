import cv2
import numpy as np

NAME = "Frequency Separation"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [('hf_img_choice', 'combo', ['R', 'G', 'B'], 'Image source for the High Frequency (details) layer.'), ('mf_img_choice', 'combo', ['R', 'G', 'B'], 'Image source for the Mid Frequency layer.'), ('lf_img_choice', 'combo', ['R', 'G', 'B'], 'Image source for the Low Frequency (base) layer.')]

def process(img_r, img_g, img_b, hf_img_choice, mf_img_choice, lf_img_choice):
    blur_kernel = (21, 21)
    
    def get_lf_hf(img):
        lf = cv2.GaussianBlur(img, blur_kernel, 0)
        hf = img.astype(np.int16) - lf.astype(np.int16)
        return lf, hf

    img_map = {'R': img_r, 'G': img_g, 'B': img_b}
    
    if lf_img_choice in img_map:
        lf, _ = get_lf_hf(img_map[lf_img_choice])
        base = lf.astype(np.int16)
    else:
        base = np.zeros(img_r.shape, dtype=np.int16)
        
    if mf_img_choice in img_map:
        _, hf_mid = get_lf_hf(img_map[mf_img_choice])
        base = base + (hf_mid // 2)
        
    if hf_img_choice in img_map:
        _, hf = get_lf_hf(img_map[hf_img_choice])
        base = base + hf
        
    base = np.clip(base, 0, 255).astype(np.uint8)
    return base
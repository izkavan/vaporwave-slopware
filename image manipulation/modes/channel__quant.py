import cv2
import numpy as np

NAME = "Channel Quant"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [('map_R', 'combo', ['High', 'Mid', 'Low'], 'Quantization mapping for the Red channel.'), ('map_G', 'combo', ['High', 'Mid', 'Low'], 'Quantization mapping for the Green channel.'), ('map_B', 'combo', ['High', 'Mid', 'Low'], 'Quantization mapping for the Blue channel.')]

def process(img_r, img_g, img_b, map_R='High', map_G='High', map_B='High'):
    def quantize(img, level):
        if level == 'High': return img
        elif level == 'Mid': return (img // 16) * 16
        elif level == 'Low': return (img // 128) * 128
        return img
        
    out_r = quantize(img_r[:,:,2], map_R)
    out_g = quantize(img_g[:,:,1], map_G)
    out_b = quantize(img_b[:,:,0], map_B)
    return cv2.merge([out_b, out_g, out_r])
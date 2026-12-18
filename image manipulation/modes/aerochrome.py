import cv2
import numpy as np

NAME = "Aerochrome"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_ir_source', 'source', 'R', 'Infrared image source.'), ('img_red_source', 'source', 'G', 'Red channel image source.'), ('img_green_source', 'source', 'B', 'Green channel image source.')]

def process(img_ir, img_red, img_green):
    r_chan = cv2.cvtColor(img_ir, cv2.COLOR_BGR2GRAY)
    g_chan = cv2.cvtColor(img_red, cv2.COLOR_BGR2GRAY)
    b_chan = cv2.cvtColor(img_green, cv2.COLOR_BGR2GRAY)
    
    out = cv2.merge([b_chan, g_chan, r_chan])
    
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.2, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)
    
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
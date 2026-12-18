import cv2
import numpy as np

NAME = "Asymmetric Comp"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [('target_channel', 'combo', ['R', 'G', 'B'], 'The specific color channel to modify.'), ('quality', 'spin', (1, 100, 5), 'Compression quality (1-100). Lower is more compressed/glitchy.')]

def process(img_r, img_g, img_b, target_channel='G', quality=5):
    r = img_r[:,:,2]
    g = img_g[:,:,1]
    b = img_b[:,:,0]
    
    if target_channel == 'R':
        _, enc = cv2.imencode('.jpg', r, [cv2.IMWRITE_JPEG_QUALITY, quality])
        r = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    elif target_channel == 'G':
        _, enc = cv2.imencode('.jpg', g, [cv2.IMWRITE_JPEG_QUALITY, quality])
        g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    elif target_channel == 'B':
        _, enc = cv2.imencode('.jpg', b, [cv2.IMWRITE_JPEG_QUALITY, quality])
        b = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        
    return cv2.merge([b, g, r])
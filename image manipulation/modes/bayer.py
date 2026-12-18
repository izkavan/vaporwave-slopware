import cv2
import numpy as np

NAME = "Bayer"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = []

def process(img_r, img_g, img_b):
    h, w = img_r.shape[:2]
    bayer = np.zeros((h, w), dtype=np.uint8)

    r = img_r[:, :, 2]
    g = img_g[:, :, 1]
    b = img_b[:, :, 0]

    bayer[0::2, 0::2] = r[0::2, 0::2]
    bayer[0::2, 1::2] = g[0::2, 1::2]
    bayer[1::2, 0::2] = g[1::2, 0::2]
    bayer[1::2, 1::2] = b[1::2, 1::2]

    demosaiced = cv2.cvtColor(bayer, cv2.COLOR_BAYER_BG2BGR)
    return bayer, demosaiced
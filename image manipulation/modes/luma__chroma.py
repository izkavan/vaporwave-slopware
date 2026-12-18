import cv2
import numpy as np

NAME = "Luma Chroma"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = []

def process(img_r, img_g, img_b):
    lab_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2LAB)
    lab_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2LAB)
    lab_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2LAB)
    
    L = lab_g[:, :, 0]
    A = lab_r[:, :, 1]
    B_chan = lab_b[:, :, 2]
    
    merged = cv2.merge([L, A, B_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
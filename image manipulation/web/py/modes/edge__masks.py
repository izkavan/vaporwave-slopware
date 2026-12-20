import cv2
import numpy as np

NAME = "Edge Masks"
REQUIRED_CHANNELS = ['R', 'G', 'B']
PARAMETERS = [('edge_driver', 'combo', ['R', 'G', 'B'], 'The channel used to detect and drive the edges.'), ('keep_edges', 'check', True, 'If checked, preserves the original edges from the driver channel.')]

def process(img_r, img_g, img_b, edge_driver='R', keep_edges=True):
    r = img_r[:,:,2]
    g = img_g[:,:,1]
    b = img_b[:,:,0]
    
    if edge_driver == 'R': driver = r
    elif edge_driver == 'G': driver = g
    else: driver = b
    
    edges = cv2.Canny(driver, 100, 200)
    mask = edges > 0
    if not keep_edges:
        mask = ~mask
        
    out = cv2.merge([b, g, r])
    out[~mask] = 0
    return out
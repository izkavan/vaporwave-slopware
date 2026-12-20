import cv2
import numpy as np

def align_images(img_r, img_g, img_b):
    h_r, w_r = img_r.shape[:2]
    h_g, w_g = img_g.shape[:2]
    h_b, w_b = img_b.shape[:2]

    min_h = min(h_r, h_g, h_b)
    min_w = min(w_r, w_g, w_b)

    def crop_center(img, crop_h, crop_w):
        h, w = img.shape[:2]
        start_x = w // 2 - crop_w // 2
        start_y = h // 2 - crop_h // 2
        return img[start_y:start_y+crop_h, start_x:start_x+crop_w]

    return crop_center(img_r, min_h, min_w), crop_center(img_g, min_h, min_w), crop_center(img_b, min_h, min_w)
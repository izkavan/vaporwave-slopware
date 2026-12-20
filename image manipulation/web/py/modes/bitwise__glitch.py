import cv2
import numpy as np

NAME = "Bitwise Glitch"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_1_source', 'source', 'R', 'First image source for the operation.'), ('img_2_source', 'source', 'G', 'Second image source for the operation.'), ('operator', 'combo', ['AND', 'OR', 'XOR'], 'The logical operation to apply.')]

def process(img_1, img_2, operator):
    if operator == 'AND':
        return cv2.bitwise_and(img_1, img_2)
    elif operator == 'OR':
        return cv2.bitwise_or(img_1, img_2)
    elif operator == 'XOR':
        return cv2.bitwise_xor(img_1, img_2)
    return img_1
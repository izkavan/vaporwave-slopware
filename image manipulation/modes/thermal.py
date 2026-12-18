import cv2
import numpy as np

NAME = "Thermal"
REQUIRED_CHANNELS = ['dynamic']
PARAMETERS = [('img_target_source', 'source', 'R', 'Target image to process.')]

def process(img_target):
    gray = cv2.cvtColor(img_target, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
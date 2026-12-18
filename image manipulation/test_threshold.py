import cv2
import numpy as np
import sys
sys.path.append('.')
from modes.contrast__flips import process

img = cv2.imread('Charmera/R.png')
if img is None:
    print("Cannot read image")
    sys.exit(1)

out30 = process(img, threshold=30)
out100 = process(img, threshold=100)

diff = np.sum(np.abs(out30 - out100))
print(f"Diff between threshold 30 and 100: {diff}")

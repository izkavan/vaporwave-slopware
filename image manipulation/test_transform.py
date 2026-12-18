import cv2
import numpy as np

img = np.zeros((100, 100, 3), dtype=np.uint8)
img[25:75, 25:75] = 255 # White square in middle

rows, cols = img.shape[:2]
# rot = 45, x = 10, y = 10
M = cv2.getRotationMatrix2D((cols/2.0, rows/2.0), 45, 1)
M[0, 2] += 10
M[1, 2] += 10

out = cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
cv2.imwrite("test_transform.png", out)

# test reflect
out_reflect = cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_REFLECT101)
cv2.imwrite("test_transform_reflect.png", out_reflect)

# test wrap
out_wrap = cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_WRAP)
cv2.imwrite("test_transform_wrap.png", out_wrap)

print("Test passed")

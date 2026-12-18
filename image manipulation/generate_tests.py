import cv2
import numpy as np
import os

def create_test_images(output_dir):
    # Image sizes: we make them slightly different to test the alignment/cropping
    h1, w1 = 400, 400
    h2, w2 = 450, 400
    h3, w3 = 400, 450
    
    # 1. Red dominant image
    img_r = np.zeros((h1, w1, 3), dtype=np.uint8)
    for i in range(h1):
        for j in range(w1):
            img_r[i, j] = [50, 50, int(255 * (i/h1))] # BGR format: mostly red gradient
    cv2.circle(img_r, (200, 200), 100, (0, 0, 255), -1) # Red circle
    
    # 2. Green dominant image
    img_g = np.zeros((h2, w2, 3), dtype=np.uint8)
    for i in range(h2):
        for j in range(w2):
            img_g[i, j] = [50, int(255 * (j/w2)), 50] # BGR format: mostly green gradient
    cv2.rectangle(img_g, (100, 100), (300, 300), (0, 255, 0), -1) # Green rect
    
    # 3. Blue dominant image
    img_b = np.zeros((h3, w3, 3), dtype=np.uint8)
    for i in range(h3):
        for j in range(w3):
            val = int(255 * (i+j)/(h3+w3))
            img_b[i, j] = [val, 50, 50] # BGR format: mostly blue gradient
    cv2.line(img_b, (50, 50), (350, 350), (255, 0, 0), 20) # Blue line
    
    cv2.imwrite(os.path.join(output_dir, "red_test.png"), img_r)
    cv2.imwrite(os.path.join(output_dir, "green_test.png"), img_g)
    cv2.imwrite(os.path.join(output_dir, "blue_test.png"), img_b)
    print("Test images generated in", output_dir)

if __name__ == "__main__":
    create_test_images("testImages")

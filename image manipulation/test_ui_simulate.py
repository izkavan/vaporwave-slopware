import sys
from PyQt6.QtWidgets import QApplication, QSlider
import vapor_ui
import cv2
import numpy as np

app = QApplication(sys.argv)
ex = vapor_ui.VaporUI()
img = cv2.imread('Charmera/R.png')
ex.images['R'] = img
ex.image_paths['R'] = 'Charmera/R.png'

# Find Contrast Flips
row = -1
for i, mode in enumerate(ex.modes):
    if mode[0] == "Contrast Flips":
        row = i
        break

ex.mode_list.setCurrentRow(row)

# Get default output
ex.process_image()
out_default = ex.last_result.copy()

# Find the threshold slider and move it
for i in range(ex.options_form.count()):
    w = ex.options_form.itemAt(i).widget()
    if isinstance(w, QSlider) and w.objectName() == 'threshold':
        w.setValue(200)

out_changed = ex.last_result.copy()

diff = np.sum(np.abs(out_default - out_changed))
print(f"Difference when threshold changed: {diff}")


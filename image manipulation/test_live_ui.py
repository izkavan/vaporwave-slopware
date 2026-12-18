import sys
from PyQt6.QtWidgets import QApplication
import vapor_ui

app = QApplication(sys.argv)
ex = vapor_ui.VaporUI()
# load image
import cv2
img = cv2.imread('Charmera/R.png')
ex.images['R'] = img
ex.image_paths['R'] = 'Charmera/R.png'

ex.mode_list.setCurrentRow(0) # Channel Quant
ex.mode_list.setCurrentRow(3) # Contrast Flips
print(ex.get_param_values())

for w in ex.options_container.children():
    if w.objectName() == 'threshold':
        w.setValue(200)

print(ex.get_param_values())

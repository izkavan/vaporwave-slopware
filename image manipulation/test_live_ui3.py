import sys
from PyQt6.QtWidgets import QApplication, QSlider
import vapor_ui
import cv2

app = QApplication(sys.argv)
ex = vapor_ui.VaporUI()
img = cv2.imread('Charmera/R.png')
ex.images['R'] = img
ex.image_paths['R'] = 'Charmera/R.png'

row = -1
for i, mode in enumerate(ex.modes):
    if mode[0] == "Contrast Flips":
        row = i
        break

ex.mode_list.setCurrentRow(row)

for i in range(ex.options_form.count()):
    w = ex.options_form.itemAt(i).widget()
    if isinstance(w, QSlider) and w.objectName() == 'threshold':
        w.setValue(150)

print("KWARGS AFTER SLIDER MOVE:", ex.get_param_values())


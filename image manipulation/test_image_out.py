import sys
from PyQt6.QtWidgets import QApplication
import vapor_ui
import cv2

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

# process default (30)
ex.process_image()
cv2.imwrite('out_30.png', ex.last_result)

# change slider
for i in range(ex.options_form.count()):
    w = ex.options_form.itemAt(i).widget()
    if w and w.objectName() == 'threshold':
        w.setValue(200)

ex.process_image()
cv2.imwrite('out_200.png', ex.last_result)


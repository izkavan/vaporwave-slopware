import sys
from PyQt6.QtWidgets import QApplication
import vapor_ui

app = QApplication(sys.argv)
ex = vapor_ui.VaporUI()
import cv2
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

print("KWARGS:", ex.get_param_values())
for i in range(ex.options_form.count()):
    item = ex.options_form.itemAt(i)
    w = item.widget()
    print("Widget:", w, "ObjectName:", w.objectName() if w else None)


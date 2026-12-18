import sys
from PyQt6.QtWidgets import QApplication
import vapor_ui
import cv2

app = QApplication(sys.argv)
ex = vapor_ui.VaporUI()
img = cv2.imread('Charmera/R.png')
ex.images['R'] = img
ex.image_paths['R'] = 'Charmera/R.png'
ex.mode_list.setCurrentRow(3) # Contrast Flips
ex.show()
# we won't execute app.exec(), just check if slider is enabled
for i in range(ex.options_form.count()):
    w = ex.options_form.itemAt(i).widget()
    if w and w.objectName() == 'threshold':
        print("Slider enabled:", w.isEnabled())
        print("Slider visible:", w.isVisible())
        print("Slider size:", w.size().width(), "x", w.size().height())
        print("Slider range:", w.minimum(), w.maximum())
        

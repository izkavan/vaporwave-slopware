import sys
import os
import json

try:
    import cv2
    import numpy as np
    from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                                 QLabel, QListWidget, QFileDialog, QFormLayout, QComboBox, 
                                 QSlider, QDoubleSpinBox, QPushButton, QScrollArea, QCheckBox)
    from PyQt6.QtGui import QPixmap, QImage, QPainter, QColor, QFont
    from PyQt6.QtCore import Qt, pyqtSignal
except ImportError as e:
    print(f"Error: Missing required packages. The application could not start.", file=sys.stderr)
    print(f"Details: {e}", file=sys.stderr)
    print("\nPlease ensure you have installed the required dependencies:", file=sys.stderr)
    print("    pip install numpy opencv-python PyQt6", file=sys.stderr)
    print("\nIf you are using a virtual environment, make sure it is activated.", file=sys.stderr)
    sys.exit(1)

import compositor

# Vaporwave Stylesheet
VAPOR_QSS = """

QToolTip {
    background-color: #0d0417;
    color: #00ffff;
    border: 1px solid #ff00ff;
    padding: 5px;
    font-size: 12px;
}
QMainWindow {
    background-color: #1a0b2e;
}
QWidget {
    color: #00ffff;
    font-family: "Courier New", Courier, monospace;
    font-size: 14px;
}
QListWidget {
    background-color: #2b1b4d;
    border: 2px solid #ff00ff;
    border-radius: 5px;
    outline: none;
}
QListWidget::item {
    padding: 10px;
    border-bottom: 1px solid #4a2b7d;
}
QListWidget::item:selected {
    background-color: #ff00ff;
    color: #ffffff;
}
QLabel {
    border: 1px solid #4a2b7d;
}
#ImagePlaceholder {
    background-color: #0d0417;
    border: 2px dashed #00ffff;
    color: #ff00ff;
    font-weight: bold;
}
#ImagePlaceholder:hover {
    background-color: #2b1b4d;
    border-style: solid;
}
#ImagePlaceholder_Dark {
    background-color: #05020a;
    border: 2px solid #222222;
    color: #555555;
}
QComboBox, QSlider, QDoubleSpinBox, QCheckBox {
    background-color: #0d0417;
    border: 1px solid #ff00ff;
    border-radius: 3px;
    padding: 5px;
}
QSlider::groove:horizontal {
    border: 1px solid #4a2b7d;
    height: 8px;
    background: #0d0417;
    margin: 2px 0;
}
QSlider::handle:horizontal {
    background: #00ffff;
    border: 1px solid #ff00ff;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QPushButton {
    background-color: #2b1b4d;
    border: 2px solid #00ffff;
    color: #ff00ff;
    padding: 8px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #00ffff;
    color: #1a0b2e;
}
"""

class ImagePlaceholder(QLabel):
    clicked = pyqtSignal(str) # channel name

    def __init__(self, channel_name, text="Click to Load"):
        super().__init__(text)
        self.channel_name = channel_name
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setObjectName("ImagePlaceholder")
        self.setMinimumSize(200, 200)
        self.has_image = False
        self.is_active = True

    def mousePressEvent(self, event):
        if self.is_active and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.channel_name)

    def set_active(self, active):
        self.is_active = active
        if active:
            self.setObjectName("ImagePlaceholder")
            if not self.has_image:
                self.setText(f"Load {self.channel_name}")
        else:
            self.setObjectName("ImagePlaceholder_Dark")
            if not self.has_image:
                self.setText(f"{self.channel_name} (Unused)")
        self.style().unpolish(self)
        self.style().polish(self)

class VaporUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VAPOR COMPOSITOR")
        self.setGeometry(100, 100, 1200, 800)
        self.setStyleSheet(VAPOR_QSS)

        self.images = {'R': None, 'G': None, 'B': None}
        self.image_paths = {'R': None, 'G': None, 'B': None}
        self.settings_file = 'vapor_settings.json'
        
        # Load dynamic plugins from compositor
        plugins = compositor.load_plugins()
        # Convert list of dicts to the tuple format expected by the rest of the UI
        self.modes = [
            (p['name'], p['func'], p['req_channels'], p['params'])
            for p in plugins
        ]

        self.initUI()
        self.load_settings()

    def closeEvent(self, event):
        self.save_settings()
        event.accept()

    def save_settings(self):
        settings = {
            'image_paths': self.image_paths,
            'mode_index': self.mode_list.currentRow(),
            'params': {}
        }
        for i in range(self.options_form.count()):
            item = self.options_form.itemAt(i)
            widget = item.widget()
            if widget and widget.objectName():
                name = widget.objectName()
                if isinstance(widget, QComboBox):
                    settings['params'][name] = widget.currentText()
                elif isinstance(widget, QSlider):
                    settings['params'][name] = widget.value()
                elif isinstance(widget, QCheckBox):
                    settings['params'][name] = widget.isChecked()
                    
        try:
            with open(self.settings_file, 'w') as f:
                json.dump(settings, f)
        except Exception as e:
            print(f"Failed to save settings: {e}")

    def load_settings(self):
        if not os.path.exists(self.settings_file):
            if self.modes:
                self.mode_list.setCurrentRow(0)
            return
            
        try:
            with open(self.settings_file, 'r') as f:
                settings = json.load(f)
                
            idx = settings.get('mode_index', 0)
            if 0 <= idx < len(self.modes):
                self.mode_list.setCurrentRow(idx)
                
            params = settings.get('params', {})
            for i in range(self.options_form.count()):
                item = self.options_form.itemAt(i)
                widget = item.widget()
                if widget and widget.objectName():
                    name = widget.objectName()
                    if name in params:
                        val = params[name]
                        if isinstance(widget, QComboBox):
                            widget.setCurrentText(str(val))
                        elif isinstance(widget, QSlider):
                            widget.setValue(int(val))
                        elif isinstance(widget, QCheckBox):
                            widget.setChecked(bool(val))
                            
            paths = settings.get('image_paths', {})
            for ch, path in paths.items():
                if path and os.path.exists(path):
                    self.load_image_from_path(ch, path)
                    
        except Exception as e:
            print(f"Failed to load settings: {e}")
            if self.modes:
                self.mode_list.setCurrentRow(0)

    def initUI(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # Left Panel (Modes)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("MODES"))
        self.mode_list = QListWidget()
        for mode in self.modes:
            self.mode_list.addItem(mode[0])
        self.mode_list.currentRowChanged.connect(self.on_mode_changed)
        left_layout.addWidget(self.mode_list)
        left_panel.setFixedWidth(250)

        # Center Panel (Images)
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        
        top_images_layout = QHBoxLayout()
        self.img_r = ImagePlaceholder("R")
        self.img_g = ImagePlaceholder("G")
        self.img_b = ImagePlaceholder("B")
        self.img_r.clicked.connect(self.load_image)
        self.img_g.clicked.connect(self.load_image)
        self.img_b.clicked.connect(self.load_image)
        top_images_layout.addWidget(self.img_r)
        top_images_layout.addWidget(self.img_g)
        top_images_layout.addWidget(self.img_b)

        self.result_label = QLabel("NO SIGNAL")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("font-size: 36px; color: #ff00ff; border: 2px solid #00ffff; background: #000;")
        
        center_layout.addLayout(top_images_layout)
        center_layout.addWidget(self.result_label, stretch=1)

        # Right Panel (Options)
        right_panel = QWidget()
        self.right_layout = QVBoxLayout(right_panel)
        self.right_layout.addWidget(QLabel("PARAMETERS"))
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.options_container = QWidget()
        self.options_form = QVBoxLayout(self.options_container)
        scroll.setWidget(self.options_container)
        self.right_layout.addWidget(scroll)
        
        self.process_btn = QPushButton("REPROCESS")
        self.process_btn.clicked.connect(self.process_image)
        self.right_layout.addWidget(self.process_btn)
        
        self.export_btn = QPushButton("EXPORT")
        self.export_btn.clicked.connect(self.export_image)
        self.right_layout.addWidget(self.export_btn)
        
        right_panel.setFixedWidth(250)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(center_panel, stretch=1)
        main_layout.addWidget(right_panel)

        if self.modes:
            self.mode_list.setCurrentRow(0)

    def load_image(self, channel):
        path, _ = QFileDialog.getOpenFileName(self, f"Select Image for {channel}", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self.load_image_from_path(channel, path)
            
    def load_image_from_path(self, channel, path):
        img = cv2.imread(path)
        if img is not None:
            self.images[channel] = img
            self.image_paths[channel] = path
            self.display_thumbnail(channel, img)
            self.check_auto_process()

    def check_auto_process(self):
        row = self.mode_list.currentRow()
        if row < 0: return
        
        req_channels = self.get_dynamic_req_channels()
        for ch in req_channels:
            if self.images[ch] is None:
                return
        
        self.process_image()

    def display_thumbnail(self, channel, img):
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(200, 200, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        
        if channel == 'R':
            self.img_r.setPixmap(pixmap)
            self.img_r.has_image = True
        elif channel == 'G':
            self.img_g.setPixmap(pixmap)
            self.img_g.has_image = True
        elif channel == 'B':
            self.img_b.setPixmap(pixmap)
            self.img_b.has_image = True

    def get_dynamic_req_channels(self):
        row = self.mode_list.currentRow()
        if row < 0: return []
        mode_data = self.modes[row]
        if mode_data[2] != ['dynamic']:
            return mode_data[2]
            
        # Extract from 'source' type widgets
        req = []
        for i in range(self.options_form.count()):
            item = self.options_form.itemAt(i)
            widget = item.widget()
            if widget and widget.objectName().endswith('_source'):
                req.append(widget.currentText())
        return req

    def update_active_placeholders(self):
        req_channels = self.get_dynamic_req_channels()
        self.img_r.set_active('R' in req_channels)
        self.img_g.set_active('G' in req_channels)
        self.img_b.set_active('B' in req_channels)

    def on_mode_changed(self, row):
        # Clear options
        while self.options_form.count():
            item = self.options_form.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        
        if row < 0: return
        mode_data = self.modes[row]
        params = mode_data[3]
        
        if not params:
            lbl = QLabel("No details required")
            self.options_form.addWidget(lbl)
        else:
            for p in params:
                name, ptype = p[0], p[1]
                if ptype == 'combo':
                    cb = QComboBox()
                    cb.addItems(p[2])
                    cb.setObjectName(name)
                    cb.currentTextChanged.connect(lambda text: self.check_auto_process())
                    lbl = QLabel(name)
                    if len(p) > 3:
                        lbl.setToolTip(p[3])
                    self.options_form.addWidget(lbl)
                    self.options_form.addWidget(cb)
                elif ptype == 'spin':
                    sb = QSlider(Qt.Orientation.Horizontal)
                    sb.setRange(p[2][0], p[2][1])
                    sb.setValue(p[2][2])
                    sb.setObjectName(name)
                    
                    lbl = QLabel(f"{name}: {p[2][2]}")
                    if len(p) > 3:
                        lbl.setToolTip(p[3])
                        
                    def on_slider_changed(val, l=lbl, n=name):
                        l.setText(f"{n}: {val}")
                        self.check_auto_process()
                        
                    sb.valueChanged.connect(on_slider_changed)
                    
                    self.options_form.addWidget(lbl)
                    self.options_form.addWidget(sb)
                elif ptype == 'check':
                    chk = QCheckBox()
                    chk.setChecked(p[2])
                    chk.setObjectName(name)
                    chk.stateChanged.connect(lambda state: self.check_auto_process())
                    lbl = QLabel(name)
                    if len(p) > 3:
                        lbl.setToolTip(p[3])
                    self.options_form.addWidget(lbl)
                    self.options_form.addWidget(chk)
                    
                elif ptype == 'source':
                    cb = QComboBox()
                    cb.addItems(['R', 'G', 'B'])
                    cb.setCurrentText(p[2])
                    cb.setObjectName(name)
                    cb.currentTextChanged.connect(lambda text: self.update_active_placeholders())
                    cb.currentTextChanged.connect(lambda text: self.check_auto_process())
                    lbl = QLabel(name)
                    if len(p) > 3:
                        lbl.setToolTip(p[3])
                    self.options_form.addWidget(lbl)
                    self.options_form.addWidget(cb)
                    
        self.options_form.addStretch(1)
        self.update_active_placeholders()
        self.check_auto_process()

    def get_param_values(self):
        row = self.mode_list.currentRow()
        if row < 0: return {}
        mode_data = self.modes[row]
        params = mode_data[3]
        
        kwargs = {}

        for i in range(self.options_form.count()):
            item = self.options_form.itemAt(i)
            widget = item.widget()
            if widget and widget.objectName():
                name = widget.objectName()
                if name.endswith('_source'):
                    continue
                    
                if isinstance(widget, QComboBox):
                    val = widget.currentText()
                    # Try to cast to int if it's a number
                    if val.isdigit(): val = int(val)
                    kwargs[name] = val
                elif isinstance(widget, QSlider):
                    kwargs[name] = widget.value()
                elif isinstance(widget, QCheckBox):
                    kwargs[name] = widget.isChecked()
                    

            
        return kwargs

    def process_image(self):
        row = self.mode_list.currentRow()
        if row < 0: return
        mode_data = self.modes[row]
        func = mode_data[1]
        
        # Reconstruct imgs_to_use from dynamic sources or static
        imgs_to_use = []
        if mode_data[2] == ['dynamic']:
            # Pull directly from widgets in order of parameters
            for p in mode_data[3]:
                if p[1] == 'source':
                    # Search through the form layout to find the widget
                    widget = None
                    for i in range(self.options_form.count()):
                        item = self.options_form.itemAt(i)
                        w = item.widget()
                        if w and w.objectName() == p[0]:
                            widget = w
                            break
                            
                    if widget:
                        ch = widget.currentText()
                        if self.images[ch] is None:
                            self.result_label.setText(f"Missing Image: {ch}")
                            return
                        imgs_to_use.append(self.images[ch])
        else:
            for ch in mode_data[2]:
                if self.images[ch] is None:
                    self.result_label.setText(f"Missing Image: {ch}")
                    return
                imgs_to_use.append(self.images[ch])
            
        # Align images if multiple
        from utils import align_images
        if len(imgs_to_use) == 3:
            aligned = align_images(imgs_to_use[0], imgs_to_use[1], imgs_to_use[2])
            imgs_to_use = list(aligned)
        elif len(imgs_to_use) == 2:
            # We don't have a 2-image align in compositor, let's borrow the logic temporarily
            h1, w1 = imgs_to_use[0].shape[:2]
            h2, w2 = imgs_to_use[1].shape[:2]
            min_h, min_w = min(h1, h2), min(w1, w2)
            def crop(img, ch, cw):
                h, w = img.shape[:2]
                sy, sx = h//2 - ch//2, w//2 - cw//2
                return img[sy:sy+ch, sx:sx+cw]
            imgs_to_use = [crop(imgs_to_use[0], min_h, min_w), crop(imgs_to_use[1], min_h, min_w)]

        kwargs = self.get_param_values()
        
        try:
            result = print('KWARGS:', kwargs); func(*imgs_to_use, **kwargs)
            if isinstance(result, tuple):
                result = result[-1] # e.g. Bayer returns (bayer, demosaiced)
                
            self.last_result = result
            self.display_result(result)
        except Exception as e:
            self.result_label.setText(f"Error: {str(e)}")

    def display_result(self, img):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
        h, w, ch = img.shape
        bytes_per_line = ch * w
        qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        lbl_size = self.result_label.size()
        pixmap = QPixmap.fromImage(qimg).scaled(lbl_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.result_label.setPixmap(pixmap)

    def export_image(self):
        if not hasattr(self, 'last_result') or self.last_result is None:
            return
            
        path, _ = QFileDialog.getSaveFileName(self, "Export Image", "output.png", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            cv2.imwrite(path, self.last_result)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = VaporUI()
    ex.show()
    sys.exit(app.exec())

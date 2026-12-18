import sys
import os
import json

try:
    import cv2
    import numpy as np
    from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                                 QLabel, QListWidget, QFileDialog, QFormLayout, QComboBox,
                                 QSlider, QSpinBox, QDoubleSpinBox, QPushButton, QScrollArea, QCheckBox,
                                 QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QTabWidget, QSplitter)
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
from core.pipeline import transform_channel
from ui_pixelshift import PixelShiftTab
from ui_lens import LensLabTab
from ui_patchbay import PatchbayTab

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
QTabWidget::pane {
    border: 2px solid #ff00ff;
    background-color: #1a0b2e;
}
QTabBar::tab {
    background-color: #0d0417;
    color: #00ffff;
    border: 1px solid #4a2b7d;
    padding: 8px 18px;
    font-weight: bold;
}
QTabBar::tab:selected {
    background-color: #2b1b4d;
    color: #ff00ff;
    border-bottom: 2px solid #00ffff;
}
QGroupBox {
    border: 1px solid #ff00ff;
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
    color: #ff00ff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
QLineEdit, QTableWidget {
    background-color: #0d0417;
    border: 1px solid #ff00ff;
    color: #00ffff;
    gridline-color: #4a2b7d;
}
QHeaderView::section {
    background-color: #2b1b4d;
    color: #ff00ff;
    border: 1px solid #4a2b7d;
    padding: 4px;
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
                self.setText("")
        self.style().unpolish(self)
        self.style().polish(self)

class ChannelControlWidget(QWidget):
    changed = pyqtSignal(str)
    clicked = pyqtSignal(str)

    def __init__(self, channel_name):
        super().__init__()
        self.channel_name = channel_name
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        self.placeholder = ImagePlaceholder(channel_name)
        self.placeholder.clicked.connect(self.clicked.emit)
        self.layout.addWidget(self.placeholder)
        
        self.controls_layout = QVBoxLayout()
        
        x_layout = QHBoxLayout()
        x_layout.addWidget(QLabel("X Off:"))
        self.x_spin = QSpinBox()
        self.x_spin.setRange(-100, 100)
        self.x_spin.setValue(0)
        x_layout.addWidget(self.x_spin)
        
        self.x_slider = QSlider(Qt.Orientation.Horizontal)
        self.x_slider.setRange(-100, 100)
        self.x_slider.setValue(0)
        x_layout.addWidget(self.x_slider)
        
        self.x_spin.valueChanged.connect(self.x_slider.setValue)
        self.x_slider.valueChanged.connect(self.x_spin.setValue)
        self.x_slider.valueChanged.connect(self.on_change)
        self.controls_layout.addLayout(x_layout)
        
        y_layout = QHBoxLayout()
        y_layout.addWidget(QLabel("Y Off:"))
        self.y_spin = QSpinBox()
        self.y_spin.setRange(-100, 100)
        self.y_spin.setValue(0)
        y_layout.addWidget(self.y_spin)
        
        self.y_slider = QSlider(Qt.Orientation.Horizontal)
        self.y_slider.setRange(-100, 100)
        self.y_slider.setValue(0)
        y_layout.addWidget(self.y_slider)
        
        self.y_spin.valueChanged.connect(self.y_slider.setValue)
        self.y_slider.valueChanged.connect(self.y_spin.setValue)
        self.y_slider.valueChanged.connect(self.on_change)
        self.controls_layout.addLayout(y_layout)
        
        rot_layout = QHBoxLayout()
        rot_layout.addWidget(QLabel("Rot:"))
        self.rot_spin = QSpinBox()
        self.rot_spin.setRange(-360, 360)
        self.rot_spin.setValue(0)
        rot_layout.addWidget(self.rot_spin)
        
        self.rot_slider = QSlider(Qt.Orientation.Horizontal)
        self.rot_slider.setRange(-360, 360)
        self.rot_slider.setValue(0)
        rot_layout.addWidget(self.rot_slider)
        
        self.rot_spin.valueChanged.connect(self.rot_slider.setValue)
        self.rot_slider.valueChanged.connect(self.rot_spin.setValue)
        self.rot_slider.valueChanged.connect(self.on_change)
        self.controls_layout.addLayout(rot_layout)
        
        form = QFormLayout()
        self.fill_combo = QComboBox()
        self.fill_combo.addItems(["Black", "Reflect", "Wrap"])
        self.fill_combo.currentTextChanged.connect(self.on_change)
        form.addRow("Fill:", self.fill_combo)
        self.controls_layout.addLayout(form)
        
        self.layout.addLayout(self.controls_layout)
        
    def set_image_dimensions(self, w, h):
        self.x_slider.blockSignals(True)
        self.y_slider.blockSignals(True)
        self.x_spin.blockSignals(True)
        self.y_spin.blockSignals(True)
        
        self.x_slider.setRange(-w, w)
        self.y_slider.setRange(-h, h)
        self.x_spin.setRange(-w, w)
        self.y_spin.setRange(-h, h)
        
        self.x_slider.blockSignals(False)
        self.y_slider.blockSignals(False)
        self.x_spin.blockSignals(False)
        self.y_spin.blockSignals(False)
        
    def on_change(self):
        self.changed.emit(self.channel_name)

    def set_active(self, active):
        self.placeholder.set_active(active)
        
    def setPixmap(self, pixmap):
        self.placeholder.setPixmap(pixmap)
        
    @property
    def has_image(self):
        return self.placeholder.has_image
        
    @has_image.setter
    def has_image(self, val):
        self.placeholder.has_image = val

class InteractiveGraphicsView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontSavePainterState, True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setStyleSheet("background-color: #000; border: 2px solid #00ffff;")
        self.scene_obj = QGraphicsScene(self)
        self.setScene(self.scene_obj)
        self.set_text("NO SIGNAL")
        
    def set_image(self, pixmap):
        self.scene_obj.clear()
        self._pixmap_item = self.scene_obj.addPixmap(pixmap)
        self.scene_obj.setSceneRect(self._pixmap_item.boundingRect())
        
    def set_text(self, text):
        self.scene_obj.clear()
        text_item = self.scene_obj.addText(text)
        text_item.setDefaultTextColor(QColor("#ff00ff"))
        text_item.setFont(QFont("Courier New", 24))
        
    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)

class VaporUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vaporwave Image Processing Suite")
        self.resize(1200, 800)
        self.setStyleSheet(VAPOR_QSS)

        self.images = {'R': None, 'G': None, 'B': None}
        self.raw_images = {'R': None, 'G': None, 'B': None}
        self.image_paths = {'R': None, 'G': None, 'B': None}
        
        plugins = compositor.load_plugins()
        self.modes = [
            (p['name'], p['func'], p['req_channels'], p['params'], p['module'])
            for p in plugins
        ]

        self.initUI()
        self.load_settings()

    # Param values extracted later in process_image()

    def closeEvent(self, event):
        self.save_settings()
        event.accept()

    def save_settings(self):
        settings = {
            'image_paths': self.image_paths,
            'mode_index': self.mode_list.currentRow(),
            'params': self.get_param_values(),
            'transforms': {
                'R': {'x': self.img_r.x_slider.value(), 'y': self.img_r.y_slider.value(), 'rot': self.img_r.rot_slider.value(), 'fill': self.img_r.fill_combo.currentText()},
                'G': {'x': self.img_g.x_slider.value(), 'y': self.img_g.y_slider.value(), 'rot': self.img_g.rot_slider.value(), 'fill': self.img_g.fill_combo.currentText()},
                'B': {'x': self.img_b.x_slider.value(), 'y': self.img_b.y_slider.value(), 'rot': self.img_b.rot_slider.value(), 'fill': self.img_b.fill_combo.currentText()}
            }
        }
        try:
            with open('vapor_settings.json', 'w') as f:
                json.dump(settings, f)
        except Exception as e:
            print(f"Failed to save settings: {e}")

    def load_settings(self):
        if not os.path.exists('vapor_settings.json'):
            if self.modes:
                self.mode_list.setCurrentRow(0)
            return
            
        try:
            with open('vapor_settings.json', 'r') as f:
                settings = json.load(f)
                
            idx = settings.get('mode_index', 0)
            if 0 <= idx < self.mode_list.count():
                self.mode_list.setCurrentRow(idx)
                
            params = settings.get('params', {})
            
            for widget in self.options_container.findChildren(QWidget):
                name = widget.objectName()
                if name and name in params:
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
                    
            # Restore transforms after images are loaded
            transforms = settings.get('transforms', {})
            for ch, t in transforms.items():
                if ch in ['R', 'G', 'B']:
                    widget = getattr(self, f"img_{ch.lower()}")
                    widget.x_slider.setValue(int(t.get('x', 0)))
                    widget.y_slider.setValue(int(t.get('y', 0)))
                    widget.rot_slider.setValue(int(t.get('rot', 0)))
                    widget.fill_combo.setCurrentText(t.get('fill', 'Black'))
                    
        except Exception as e:
            print(f"Failed to load settings: {e}")
            if self.modes:
                self.mode_list.setCurrentRow(0)

    def initUI(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        compositor_tab = QWidget()
        main_layout = QHBoxLayout(compositor_tab)

        # Left Panel (Modes)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("MODES"))
        self.mode_list = QListWidget()
        for mode in self.modes:
            self.mode_list.addItem(mode[0])
        self.mode_list.currentRowChanged.connect(self.on_mode_changed)
        left_layout.addWidget(self.mode_list)
        left_panel.setMinimumWidth(180)

        # Center Panel (Images)
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        
        top_images_layout = QHBoxLayout()
        self.img_r = ChannelControlWidget("R")
        self.img_g = ChannelControlWidget("G")
        self.img_b = ChannelControlWidget("B")
        self.img_r.clicked.connect(self.load_image)
        self.img_g.clicked.connect(self.load_image)
        self.img_b.clicked.connect(self.load_image)
        self.img_r.changed.connect(self.apply_transform)
        self.img_g.changed.connect(self.apply_transform)
        self.img_b.changed.connect(self.apply_transform)
        top_images_layout.addWidget(self.img_r)
        top_images_layout.addWidget(self.img_g)
        top_images_layout.addWidget(self.img_b)

        self.result_view = InteractiveGraphicsView()
        
        center_layout.addLayout(top_images_layout)
        center_layout.addWidget(self.result_view, stretch=1)

        # Right Panel (Options)
        right_panel = QWidget()
        self.right_layout = QVBoxLayout(right_panel)
        self.right_layout.addWidget(QLabel("PARAMETERS"))
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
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
        
        right_panel.setMinimumWidth(240)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([220, 700, 280])
        main_layout.addWidget(splitter)

        self.tabs.addTab(compositor_tab, "COMPOSITOR")

        self.patchbay_tab = PatchbayTab(get_compositor_images=lambda: self.images)
        self.tabs.addTab(self.patchbay_tab, "PATCHBAY")

        self.pixelshift_tab = PixelShiftTab(InteractiveGraphicsView)
        self.tabs.addTab(self.pixelshift_tab, "PIXEL-SHIFT")

        self.lens_tab = LensLabTab(InteractiveGraphicsView)
        self.tabs.addTab(self.lens_tab, "LENS LAB")

        self.tabs.currentChanged.connect(self._on_tab_changed)

        if self.modes:
            self.mode_list.setCurrentRow(0)

    def _on_tab_changed(self, index):
        if self.tabs.widget(index) is self.patchbay_tab:
            self.patchbay_tab.schedule_evaluation(delay_ms=10)

    def load_image(self, channel):
        path, _ = QFileDialog.getOpenFileName(self, f"Select Image for {channel}", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self.load_image_from_path(channel, path)
            
    def load_image_from_path(self, channel, path):
        img = cv2.imread(path)
        if img is not None:
            self.raw_images[channel] = img
            self.image_paths[channel] = path
            h, w = img.shape[:2]
            widget = getattr(self, f"img_{channel.lower()}")
            widget.set_image_dimensions(w, h)
            self.apply_transform(channel)

    def apply_transform(self, channel):
        if self.raw_images[channel] is None:
            return
            
        img = self.raw_images[channel]
        widget = getattr(self, f"img_{channel.lower()}")
        
        x_off = widget.x_slider.value()
        y_off = widget.y_slider.value()
        rot = widget.rot_slider.value()
        fill_mode = widget.fill_combo.currentText()

        self.images[channel] = transform_channel(img, x_off=x_off, y_off=y_off, rot=rot, fill_mode=fill_mode)

        self.display_thumbnail(channel, self.images[channel])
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

    def clear_layout(self, layout):
        if layout is not None:
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
                else:
                    sub_layout = item.layout()
                    if sub_layout is not None:
                        self.clear_layout(sub_layout)
                        sub_layout.deleteLater()

    def on_mode_changed(self, row):
        # Clear options recursively
        self.clear_layout(self.options_form)
        
        if row < 0: return
        mode_data = self.modes[row]
        module = mode_data[4] if len(mode_data) > 4 else None
        if module is not None and hasattr(module, 'refresh_parameters'):
            module.refresh_parameters()
        params = mode_data[3]
        
        if not params:
            lbl = QLabel("No details required")
            self.options_form.addWidget(lbl)
        else:
            for p in params:
                name, ptype = p[0], p[1]
                if ptype == 'combo':
                    cb = QComboBox()
                    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                    cb.setMinimumContentsLength(10)
                    cb.addItems(p[2])
                    cb.setObjectName(name)
                    cb.currentTextChanged.connect(lambda text: self.check_auto_process())
                    lbl = QLabel(name)
                    if len(p) > 3:
                        lbl.setToolTip(p[3])
                    self.options_form.addWidget(lbl)
                    self.options_form.addWidget(cb)
                elif ptype == 'spin':
                    v_layout = QVBoxLayout()
                    top_h_layout = QHBoxLayout()
                    lbl = QLabel(name)
                    if len(p) > 3:
                        lbl.setToolTip(p[3])
                        
                    sp = QSpinBox()
                    sp.setRange(p[2][0], p[2][1])
                    sp.setValue(p[2][2])
                    
                    top_h_layout.addWidget(lbl)
                    top_h_layout.addWidget(sp)
                    v_layout.addLayout(top_h_layout)
                    
                    sb = QSlider(Qt.Orientation.Horizontal)
                    sb.setRange(p[2][0], p[2][1])
                    sb.setValue(p[2][2])
                    sb.setObjectName(name)
                    
                    sp.valueChanged.connect(sb.setValue)
                    sb.valueChanged.connect(sp.setValue)
                    sb.valueChanged.connect(lambda val: self.check_auto_process())
                    
                    v_layout.addWidget(sb)
                    self.options_form.addLayout(v_layout)
                elif ptype == 'float_slider':
                    v_layout = QVBoxLayout()
                    top_h_layout = QHBoxLayout()
                    lbl = QLabel(name)
                    if len(p) > 3:
                        lbl.setToolTip(p[3])
                        
                    sp = QDoubleSpinBox()
                    sp.setRange(p[2][0], p[2][1])
                    sp.setSingleStep(0.01)
                    sp.setValue(p[2][2])
                    
                    top_h_layout.addWidget(lbl)
                    top_h_layout.addWidget(sp)
                    v_layout.addLayout(top_h_layout)
                    
                    sb = QSlider(Qt.Orientation.Horizontal)
                    sb.setRange(int(p[2][0] * 100), int(p[2][1] * 100))
                    sb.setValue(int(p[2][2] * 100))
                    sb.setObjectName(name)
                    
                    def on_sb_changed(val, spin=sp):
                        v = val / 100.0
                        if abs(spin.value() - v) > 0.001:
                            spin.setValue(v)
                        self.check_auto_process()
                        
                    def on_sp_changed(val, slider=sb):
                        v = int(val * 100)
                        if slider.value() != v:
                            slider.setValue(v)
                            
                    sb.valueChanged.connect(on_sb_changed)
                    sp.valueChanged.connect(on_sp_changed)
                    
                    v_layout.addWidget(sb)
                    self.options_form.addLayout(v_layout)
                elif ptype == 'check':
                    chk = QCheckBox(name)
                    chk.setChecked(p[2])
                    chk.setObjectName(name)
                    if len(p) > 3:
                        chk.setToolTip(p[3])
                    chk.stateChanged.connect(lambda state: self.check_auto_process())
                    
                    h_layout = QHBoxLayout()
                    h_layout.addWidget(chk)
                    h_layout.addStretch()
                    self.options_form.addLayout(h_layout)
                    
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
        expected_names = [p[0] for p in mode_data[3]]
        
        kwargs = {}
        for widget in self.options_container.findChildren(QWidget):
            name = widget.objectName()
            if name and name in expected_names:
                if name.endswith('_source'):
                    continue
                    
                if isinstance(widget, QComboBox):
                    val = widget.currentText()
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
                            self.result_view.set_text(f"Missing Image: {ch}")
                            return
                        imgs_to_use.append(self.images[ch])
        else:
            for ch in mode_data[2]:
                if self.images[ch] is None:
                    self.result_view.set_text(f"Missing Image: {ch}")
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
            result = func(*imgs_to_use, **kwargs)
            if isinstance(result, tuple):
                result = result[-1] # e.g. Bayer returns (bayer, demosaiced)
                
            self.last_result = result
            self.display_result(result)
        except Exception as e:
            self.result_view.set_text(f"Error: {str(e)}")

    def display_result(self, img):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
        h, w, ch = img.shape
        bytes_per_line = ch * w
        qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        pixmap = QPixmap.fromImage(qimg)
        self.result_view.set_image(pixmap)

    def export_image(self):
        if not hasattr(self, 'last_result') or self.last_result is None:
            return
            
        row = self.mode_list.currentRow()
        mode_name = "output"
        if row >= 0:
            mode_name = self.modes[row][0].lower().replace(" ", "_")
            
        default_name = f"{mode_name}_output.png"
        path, _ = QFileDialog.getSaveFileName(self, "Export Image", default_name, "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            cv2.imwrite(path, self.last_result)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = VaporUI()
    ex.show()
    sys.exit(app.exec())

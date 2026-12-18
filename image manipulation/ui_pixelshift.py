"""PyQt6 tab widget for the Sony 4-Shot Pixel-Shift Combiner."""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.pixelshift import (
    combine_4shot,
    load_arw_set,
    save_pixelshift_image,
    to_preview_rgb8,
)

OUTPUT_PRESETS = {
    "32-bit Float Linear (EXR / TIFF)": (32, True, ".exr", "OpenEXR 32-bit Float (*.exr);;TIFF 32-bit Float (*.tif *.tiff);;PNG 16-bit sRGB (*.png)"),
    "16-bit sRGB (PNG / TIFF)": (16, False, ".png", "PNG Image (*.png);;TIFF Image (*.tif *.tiff);;OpenEXR (*.exr)"),
    "16-bit Linear (TIFF)": (16, True, ".tif", "TIFF 16-bit Linear (*.tif *.tiff);;PNG Image (*.png);;OpenEXR (*.exr)"),
    "8-bit sRGB (PNG)": (8, False, ".png", "PNG Image (*.png);;TIFF Image (*.tif *.tiff)"),
}


class PixelShiftWorker(QThread):
    finished = pyqtSignal(object, object, bool)  # (rgb_result, frame_set, is_linear)
    failed = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(self, paths, frame_set, wb_mode, exposure_ev, auto_bright, bit_depth, is_linear):
        super().__init__()
        self.paths = paths
        self.frame_set = frame_set
        self.wb_mode = wb_mode
        self.exposure_ev = exposure_ev
        self.auto_bright = auto_bright
        self.bit_depth = bit_depth
        self.is_linear = is_linear

    def run(self):
        try:
            fs = self.frame_set
            if fs is None:
                self.status.emit("Loading 4 ARW files & detecting shifts...")
                fs = load_arw_set(self.paths)
            self.status.emit(f"Combining 4-shot pixel-shift (shifts: {fs.shifts})...")
            rgb = combine_4shot(
                fs,
                wb_mode=self.wb_mode,
                exposure_ev=self.exposure_ev,
                auto_bright=self.auto_bright,
                bit_depth=self.bit_depth,
                linear=self.is_linear,
            )
            self.finished.emit(rgb, fs, self.is_linear)
        except Exception as exc:
            self.failed.emit(str(exc))


class PixelShiftTab(QWidget):
    """Multi-image Sony 4-shot pixel-shift workspace tab."""

    def __init__(self, graphics_view_cls):
        super().__init__()
        self.paths: List[str] = []
        self.frame_set = None
        self.last_rgb: Optional[np.ndarray] = None
        self.last_is_linear: bool = False
        self._worker: Optional[PixelShiftWorker] = None

        layout = QHBoxLayout(self)

        # Left control panel
        controls = QWidget()
        controls.setFixedWidth(320)
        ctrl_layout = QVBoxLayout(controls)

        ctrl_layout.addWidget(QLabel("SONY 4-SHOT PIXEL-SHIFT"))

        self.select_btn = QPushButton("SELECT 4 ARW FILES")
        self.select_btn.clicked.connect(self.select_files)
        ctrl_layout.addWidget(self.select_btn)

        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(150)
        ctrl_layout.addWidget(self.file_list)

        self.status_label = QLabel("Select 4 .ARW files from a 4-shot set.")
        self.status_label.setWordWrap(True)
        ctrl_layout.addWidget(self.status_label)

        form = QFormLayout()
        self.wb_combo = QComboBox()
        self.wb_combo.addItems(["camera", "daylight", "auto"])
        form.addRow("White Balance:", self.wb_combo)

        self.ev_spin = QDoubleSpinBox()
        self.ev_spin.setRange(-4.0, 4.0)
        self.ev_spin.setSingleStep(0.25)
        self.ev_spin.setValue(0.0)
        form.addRow("Exposure (EV):", self.ev_spin)

        self.auto_bright_chk = QCheckBox("Auto-Brightness")
        self.auto_bright_chk.setChecked(True)
        form.addRow(self.auto_bright_chk)

        self.depth_combo = QComboBox()
        self.depth_combo.addItems(list(OUTPUT_PRESETS.keys()))
        self.depth_combo.setCurrentText("16-bit sRGB (PNG / TIFF)")
        form.addRow("Output Mode:", self.depth_combo)

        ctrl_layout.addLayout(form)

        self.combine_btn = QPushButton("COMBINE PIXEL-SHIFT")
        self.combine_btn.setEnabled(False)
        self.combine_btn.clicked.connect(self.run_combine)
        ctrl_layout.addWidget(self.combine_btn)

        self.export_btn = QPushButton("EXPORT IMAGE")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_result)
        ctrl_layout.addWidget(self.export_btn)

        ctrl_layout.addStretch(1)

        # Right preview canvas
        self.preview_view = graphics_view_cls()
        self.preview_view.set_text("LOAD 4 SONY .ARW FILES")

        layout.addWidget(controls)
        layout.addWidget(self.preview_view, stretch=1)

    def _current_preset(self) -> Tuple[int, bool, str, str]:
        return OUTPUT_PRESETS[self.depth_combo.currentText()]

    def select_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select 4 Sony Pixel-Shift ARW Files",
            "",
            "Sony RAW (*.ARW *.arw);;All RAW (*.ARW *.arw *.DNG *.dng *.RAF *.CR2 *.NEF);;All Files (*)",
        )
        if not paths:
            return
        if len(paths) != 4:
            QMessageBox.warning(
                self,
                "4 Files Required",
                f"Please select exactly 4 .ARW files for a 4-shot pixel-shift set (selected {len(paths)}).",
            )
            return

        self.paths = sorted(paths)
        self.frame_set = None  # Force reload
        self.file_list.clear()
        for p in self.paths:
            self.file_list.addItem(Path(p).name)

        self.combine_btn.setEnabled(True)
        self.status_label.setText("4 files selected. Click COMBINE PIXEL-SHIFT.")
        self.run_combine()

    def run_combine(self):
        if len(self.paths) != 4:
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self.combine_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        bit_depth, is_linear, _, _ = self._current_preset()

        self._worker = PixelShiftWorker(
            paths=self.paths,
            frame_set=self.frame_set,
            wb_mode=self.wb_combo.currentText(),
            exposure_ev=self.ev_spin.value(),
            auto_bright=self.auto_bright_chk.isChecked(),
            bit_depth=bit_depth,
            is_linear=is_linear,
        )
        self._worker.status.connect(self.status_label.setText)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_finished(self, rgb: np.ndarray, frame_set, is_linear: bool):
        self.frame_set = frame_set
        self.last_rgb = rgb
        self.last_is_linear = is_linear
        self.combine_btn.setEnabled(True)
        self.export_btn.setEnabled(True)

        h, w = rgb.shape[:2]
        if rgb.dtype == np.float32:
            depth_str = f"32-bit float linear (peak={float(rgb.max()):.2f})"
        elif rgb.dtype == np.uint16:
            depth_str = "16-bit linear" if is_linear else "16-bit sRGB"
        else:
            depth_str = "8-bit sRGB"

        self.status_label.setText(f"Combined {w}x{h} | {depth_str} | Shifts: {frame_set.shifts}")

        preview_rgb = to_preview_rgb8(rgb, is_linear=is_linear)
        qimg = QImage(preview_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.preview_view.set_image(QPixmap.fromImage(qimg.copy()))

    def _on_failed(self, msg: str):
        self.combine_btn.setEnabled(True)
        self.status_label.setText(f"Error: {msg}")
        self.preview_view.set_text(f"ERROR:\n{msg}")

    def export_result(self):
        if self.last_rgb is None:
            return
        _, _, default_ext, file_filter = self._current_preset()
        stem = Path(self.paths[0]).stem if self.paths else "pixelshift"
        default_name = f"{stem}_pixelshift{default_ext}"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Pixel-Shift Image",
            default_name,
            file_filter,
        )
        if not path:
            return
        try:
            saved = save_pixelshift_image(self.last_rgb, path)
            self.status_label.setText(f"Exported -> {saved.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))

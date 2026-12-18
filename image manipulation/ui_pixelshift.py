"""PyQt6 tab widget for the Sony 4-Shot Pixel-Shift Combiner."""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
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
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.pixelshift import (
    combine_4shot,
    combine_non_raw_4shot,
    load_arw_set,
    overlay_motion_mask,
    save_pixelshift_image,
    to_preview_rgb8,
)

NON_RAW_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

OUTPUT_PRESETS = {
    "32-bit Float Linear (EXR / TIFF)": (32, True, ".exr", "OpenEXR 32-bit Float (*.exr);;TIFF 32-bit Float (*.tif *.tiff);;PNG 16-bit sRGB (*.png)"),
    "16-bit sRGB (PNG / TIFF)": (16, False, ".png", "PNG Image (*.png);;TIFF Image (*.tif *.tiff);;OpenEXR (*.exr)"),
    "16-bit Linear (TIFF)": (16, True, ".tif", "TIFF 16-bit Linear (*.tif *.tiff);;PNG Image (*.png);;OpenEXR (*.exr)"),
    "8-bit sRGB (PNG)": (8, False, ".png", "PNG Image (*.png);;TIFF Image (*.tif *.tiff)"),
}


class PixelShiftWorker(QThread):
    finished = pyqtSignal(object, object, object, bool, bool)  # (rgb, mask, frame_set, is_linear, is_non_raw)
    failed = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(
        self,
        paths,
        frame_set,
        wb_mode,
        manual_wb_rgb,
        exposure_ev,
        auto_bright,
        bit_depth,
        is_linear,
        motion_sensitivity,
    ):
        super().__init__()
        self.paths = paths
        self.frame_set = frame_set
        self.wb_mode = wb_mode
        self.manual_wb_rgb = manual_wb_rgb
        self.exposure_ev = exposure_ev
        self.auto_bright = auto_bright
        self.bit_depth = bit_depth
        self.is_linear = is_linear
        self.motion_sensitivity = motion_sensitivity

    def run(self):
        try:
            exts = {Path(p).suffix.lower() for p in self.paths}
            if exts.issubset(NON_RAW_EXTS):
                self.status.emit("Aligning & stacking 4 non-RAW images...")
                rgb, mask = combine_non_raw_4shot(
                    self.paths,
                    motion_sensitivity=self.motion_sensitivity,
                    exposure_ev=self.exposure_ev,
                    return_mask=True,
                )
                self.finished.emit(rgb, mask, None, False, True)
                return

            fs = self.frame_set
            if fs is None:
                self.status.emit("Loading 4 ARW files & detecting shifts...")
                fs = load_arw_set(self.paths)
            self.status.emit(
                f"Combining 4-shot pixel-shift (shifts: {fs.shifts}, motion={int(self.motion_sensitivity * 100)}%)..."
            )
            rgb, mask = combine_4shot(
                fs,
                wb_mode=self.wb_mode,
                manual_wb_rgb=self.manual_wb_rgb,
                exposure_ev=self.exposure_ev,
                auto_bright=self.auto_bright,
                bit_depth=self.bit_depth,
                linear=self.is_linear,
                motion_sensitivity=self.motion_sensitivity,
                return_mask=True,
            )
            self.finished.emit(rgb, mask, fs, self.is_linear, False)
        except Exception as exc:
            self.failed.emit(str(exc))


class PixelShiftTab(QWidget):
    """Multi-image Sony 4-shot pixel-shift workspace tab."""

    def __init__(self, graphics_view_cls):
        super().__init__()
        self.paths: List[str] = []
        self.frame_set = None
        self.last_rgb: Optional[np.ndarray] = None
        self.last_mask: Optional[np.ndarray] = None
        self.last_is_linear: bool = False
        self._worker: Optional[PixelShiftWorker] = None

        layout = QHBoxLayout(self)

        # Left scrollable control panel (no horizontal scrollbar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(300)
        controls = QWidget()
        ctrl_layout = QVBoxLayout(controls)

        ctrl_layout.addWidget(QLabel("SONY 4-SHOT PIXEL-SHIFT"))

        self.select_btn = QPushButton("SELECT 4 ARW / IMAGE FILES")
        self.select_btn.clicked.connect(self.select_files)
        ctrl_layout.addWidget(self.select_btn)

        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(130)
        ctrl_layout.addWidget(self.file_list)

        self.status_label = QLabel("Select 4 .ARW files (or 4 PNG/TIFF/JPG frames).")
        self.status_label.setWordWrap(True)
        ctrl_layout.addWidget(self.status_label)

        form = QFormLayout()
        self.wb_combo = QComboBox()
        self.wb_combo.addItems(["camera", "daylight", "auto", "manual"])
        self.wb_combo.currentTextChanged.connect(self._on_wb_mode_changed)
        form.addRow("White Balance:", self.wb_combo)

        self.wb_r_spin = QDoubleSpinBox()
        self.wb_r_spin.setRange(0.2, 5.0)
        self.wb_r_spin.setSingleStep(0.05)
        self.wb_r_spin.setValue(2.50)
        self.wb_r_spin.setEnabled(False)
        form.addRow("Manual R Gain:", self.wb_r_spin)

        self.wb_b_spin = QDoubleSpinBox()
        self.wb_b_spin.setRange(0.2, 5.0)
        self.wb_b_spin.setSingleStep(0.05)
        self.wb_b_spin.setValue(1.60)
        self.wb_b_spin.setEnabled(False)
        form.addRow("Manual B Gain:", self.wb_b_spin)

        self.ev_spin = QDoubleSpinBox()
        self.ev_spin.setRange(-4.0, 4.0)
        self.ev_spin.setSingleStep(0.25)
        self.ev_spin.setValue(0.0)
        form.addRow("Exposure (EV):", self.ev_spin)

        self.auto_bright_chk = QCheckBox("Auto-Brightness")
        self.auto_bright_chk.setChecked(True)
        form.addRow(self.auto_bright_chk)

        # Motion masking sensitivity slider (0 = off, 100 = max)
        motion_row = QHBoxLayout()
        self.motion_slider = QSlider(Qt.Orientation.Horizontal)
        self.motion_slider.setRange(0, 100)
        self.motion_slider.setValue(0)
        self.motion_val_lbl = QLabel("Off")
        self.motion_val_lbl.setFixedWidth(40)
        self.motion_slider.valueChanged.connect(
            lambda v: self.motion_val_lbl.setText("Off" if v == 0 else f"{v}%")
        )
        motion_row.addWidget(self.motion_slider)
        motion_row.addWidget(self.motion_val_lbl)
        form.addRow("Motion Mask:", motion_row)

        self.overlay_chk = QCheckBox("Show Motion Mask Overlay")
        self.overlay_chk.setChecked(False)
        self.overlay_chk.stateChanged.connect(self._refresh_preview)
        form.addRow(self.overlay_chk)

        self.depth_combo = QComboBox()
        self.depth_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.depth_combo.setMinimumContentsLength(12)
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
        scroll.setWidget(controls)

        # Right preview canvas
        self.preview_view = graphics_view_cls()
        self.preview_view.set_text("LOAD 4 SONY .ARW FILES")

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(scroll)
        splitter.addWidget(self.preview_view)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 840])
        layout.addWidget(splitter)

    def _on_wb_mode_changed(self, text: str):
        is_manual = text == "manual"
        self.wb_r_spin.setEnabled(is_manual)
        self.wb_b_spin.setEnabled(is_manual)

    def _current_preset(self) -> Tuple[int, bool, str, str]:
        return OUTPUT_PRESETS[self.depth_combo.currentText()]

    def select_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select 4 Sony Pixel-Shift ARW or Image Files",
            "",
            "Sony RAW (*.ARW *.arw);;All RAW (*.ARW *.arw *.DNG *.dng *.RAF *.CR2 *.NEF);;Images (*.png *.tif *.tiff *.jpg *.jpeg);;All Files (*)",
        )
        if not paths:
            return
        if len(paths) != 4:
            QMessageBox.warning(
                self,
                "4 Files Required",
                f"Please select exactly 4 files for a 4-shot set (selected {len(paths)}).",
            )
            return

        self.paths = sorted(paths)
        self.frame_set = None  # Force reload
        self.file_list.clear()
        for p in self.paths:
            self.file_list.addItem(Path(p).name)

        self.combine_btn.setEnabled(True)
        self.status_label.setText("4 files selected. Combining...")
        self.run_combine()

    def run_combine(self):
        if len(self.paths) != 4:
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self.combine_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        bit_depth, is_linear, _, _ = self._current_preset()
        wb_mode = self.wb_combo.currentText()
        manual_wb = (self.wb_r_spin.value(), 1.0, self.wb_b_spin.value()) if wb_mode == "manual" else None
        motion_sens = self.motion_slider.value() / 100.0

        self._worker = PixelShiftWorker(
            paths=self.paths,
            frame_set=self.frame_set,
            wb_mode=wb_mode,
            manual_wb_rgb=manual_wb,
            exposure_ev=self.ev_spin.value(),
            auto_bright=self.auto_bright_chk.isChecked(),
            bit_depth=bit_depth,
            is_linear=is_linear,
            motion_sensitivity=motion_sens,
        )
        self._worker.status.connect(self.status_label.setText)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_finished(self, rgb: np.ndarray, mask: np.ndarray, frame_set, is_linear: bool, is_non_raw: bool):
        self.frame_set = frame_set
        self.last_rgb = rgb
        self.last_mask = mask
        self.last_is_linear = is_linear
        self.combine_btn.setEnabled(True)
        self.export_btn.setEnabled(True)

        # Populate manual WB spinboxes from camera metadata on first RAW load
        if frame_set is not None and frame_set.camera_wb[1] > 0 and self.wb_combo.currentText() != "manual":
            wb = frame_set.camera_wb / frame_set.camera_wb[1]
            self.wb_r_spin.setValue(float(wb[0]))
            self.wb_b_spin.setValue(float(wb[2]))

        h, w = rgb.shape[:2]
        masked_pct = 100.0 * float((mask > 0.1).mean()) if mask is not None else 0.0
        if is_non_raw:
            self.status_label.setText(f"Stacked {w}x{h} (non-RAW) | Motion masked: {masked_pct:.2f}%")
        else:
            if rgb.dtype == np.float32:
                depth_str = f"32-bit float linear (peak={float(rgb.max()):.2f})"
            elif rgb.dtype == np.uint16:
                depth_str = "16-bit linear" if is_linear else "16-bit sRGB"
            else:
                depth_str = "8-bit sRGB"
            motion_str = f" | Masked: {masked_pct:.2f}%" if self.motion_slider.value() > 0 else ""
            self.status_label.setText(f"Combined {w}x{h} | {depth_str}{motion_str}")

        self._refresh_preview()

    def _refresh_preview(self):
        if self.last_rgb is None:
            return
        preview_rgb = to_preview_rgb8(self.last_rgb, is_linear=self.last_is_linear)
        if self.overlay_chk.isChecked() and self.last_mask is not None:
            preview_rgb = overlay_motion_mask(preview_rgb, self.last_mask)
        h, w = preview_rgb.shape[:2]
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

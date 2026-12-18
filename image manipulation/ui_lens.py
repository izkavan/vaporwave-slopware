"""PyQt6 tab widget for Lens Lab (Phase 1A: Calibration Target, Profile Schema & EXIF)."""

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.lens import (
    SENSOR_PRESETS_MM,
    SHOOTING_GUIDE,
    TARGET_PRESETS,
    LensMetadata,
    LensProfile,
    analyze_lens_sample,
    generate_calibration_target,
    generate_required_samples,
    load_calibration_image,
    read_exif,
    render_diagnostic_overlay,
    save_calibration_target_png,
    save_calibration_target_svg,
)


class LensLabTab(QWidget):
    """Lens Characterization, Archiving & Emulation workspace tab."""

    def __init__(self, graphics_view_cls):
        super().__init__()
        self.profile: Optional[LensProfile] = None
        self.profiles_dir = Path(__file__).parent / "lens_profiles"

        root_layout = QHBoxLayout(self)

        # Left scrollable control panel
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)
        ctrl_container = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_container)

        # --- Section 1: Calibration Target Generator ---
        target_box = QGroupBox("1. CALIBRATION TARGET")
        target_layout = QVBoxLayout(target_box)

        self.target_preset_combo = QComboBox()
        self.target_preset_combo.addItems(list(TARGET_PRESETS.keys()))
        target_layout.addWidget(self.target_preset_combo)

        btn_row1 = QHBoxLayout()
        self.preview_target_btn = QPushButton("PREVIEW TARGET")
        self.preview_target_btn.clicked.connect(self.preview_target)
        btn_row1.addWidget(self.preview_target_btn)

        self.guide_btn = QPushButton("SHOOTING GUIDE")
        self.guide_btn.clicked.connect(self.show_shooting_guide)
        btn_row1.addWidget(self.guide_btn)
        target_layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self.export_png_btn = QPushButton("EXPORT PNG")
        self.export_png_btn.clicked.connect(self.export_target_png)
        btn_row2.addWidget(self.export_png_btn)

        self.export_svg_btn = QPushButton("EXPORT SVG")
        self.export_svg_btn.clicked.connect(self.export_target_svg)
        btn_row2.addWidget(self.export_svg_btn)
        target_layout.addLayout(btn_row2)

        ctrl_layout.addWidget(target_box)

        # --- Section 2: Lens Profile Metadata ---
        profile_box = QGroupBox("2. LENS PROFILE & MATRIX")
        form = QFormLayout(profile_box)

        self.name_edit = QLineEdit("Sony FE 50mm f/1.8")
        form.addRow("Lens Name:", self.name_edit)

        self.type_combo = QComboBox()
        self.type_combo.addItems(["prime", "zoom"])
        self.type_combo.currentTextChanged.connect(self._on_type_changed)
        form.addRow("Lens Type:", self.type_combo)

        self.sensor_combo = QComboBox()
        self.sensor_combo.addItems(list(SENSOR_PRESETS_MM.keys()))
        form.addRow("Sensor:", self.sensor_combo)

        self.min_mm_spin = QDoubleSpinBox()
        self.min_mm_spin.setRange(4.0, 2000.0)
        self.min_mm_spin.setValue(50.0)
        self.min_mm_spin.setSuffix(" mm")
        form.addRow("Min / Focal:", self.min_mm_spin)

        self.max_mm_spin = QDoubleSpinBox()
        self.max_mm_spin.setRange(4.0, 2000.0)
        self.max_mm_spin.setValue(50.0)
        self.max_mm_spin.setSuffix(" mm")
        self.max_mm_spin.setEnabled(False)
        form.addRow("Max Focal:", self.max_mm_spin)

        self.mid_mm_edit = QLineEdit("")
        self.mid_mm_edit.setPlaceholderText("e.g. 35, 50 (optional)")
        self.mid_mm_edit.setEnabled(False)
        form.addRow("Middle mm:", self.mid_mm_edit)

        self.min_f_spin = QDoubleSpinBox()
        self.min_f_spin.setRange(0.7, 32.0)
        self.min_f_spin.setSingleStep(0.1)
        self.min_f_spin.setValue(1.8)
        self.min_f_spin.setPrefix("f/")
        form.addRow("Wide Open:", self.min_f_spin)

        self.max_f_spin = QDoubleSpinBox()
        self.max_f_spin.setRange(1.0, 64.0)
        self.max_f_spin.setSingleStep(1.0)
        self.max_f_spin.setValue(16.0)
        self.max_f_spin.setPrefix("f/")
        form.addRow("Stopped Down:", self.max_f_spin)

        self.build_matrix_btn = QPushButton("BUILD CAPTURE MATRIX")
        self.build_matrix_btn.clicked.connect(self.build_matrix)
        form.addRow(self.build_matrix_btn)

        attach_row = QHBoxLayout()
        self.attach_chart_btn = QPushButton("ATTACH CHART")
        self.attach_chart_btn.clicked.connect(self.attach_chart_image)
        attach_row.addWidget(self.attach_chart_btn)

        self.attach_flat_btn = QPushButton("ATTACH FLAT-FIELD")
        self.attach_flat_btn.clicked.connect(self.attach_flat_field)
        attach_row.addWidget(self.attach_flat_btn)
        form.addRow(attach_row)

        analyze_row = QHBoxLayout()
        self.analyze_row_btn = QPushButton("ANALYZE ROW")
        self.analyze_row_btn.clicked.connect(self.analyze_selected_row)
        analyze_row.addWidget(self.analyze_row_btn)

        self.analyze_all_btn = QPushButton("ANALYZE ALL")
        self.analyze_all_btn.clicked.connect(self.analyze_all_rows)
        analyze_row.addWidget(self.analyze_all_btn)
        form.addRow(analyze_row)

        io_row = QHBoxLayout()
        self.save_profile_btn = QPushButton("SAVE .vplens.json")
        self.save_profile_btn.clicked.connect(self.save_profile)
        io_row.addWidget(self.save_profile_btn)

        self.load_profile_btn = QPushButton("LOAD PROFILE")
        self.load_profile_btn.clicked.connect(self.load_profile)
        io_row.addWidget(self.load_profile_btn)
        form.addRow(io_row)

        ctrl_layout.addWidget(profile_box)

        self.status_label = QLabel("Generate a calibration target or build a lens capture matrix.")
        self.status_label.setWordWrap(True)
        ctrl_layout.addWidget(self.status_label)
        ctrl_layout.addStretch(1)

        scroll.setWidget(ctrl_container)

        # Right panel: Capture Matrix table + Preview Canvas
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Focal (mm)", "Aperture", "Focus", "Chart Image", "Flat-Field", "Camera / EXIF", "Analysis"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        splitter.addWidget(self.table)

        self.preview_view = graphics_view_cls()
        self.preview_view.set_text("LENS LAB — CLICK 'PREVIEW TARGET'")
        splitter.addWidget(self.preview_view)
        splitter.setSizes([240, 500])

        root_layout.addWidget(scroll)
        root_layout.addWidget(splitter, stretch=1)

    def _on_type_changed(self, lens_type: str):
        is_zoom = lens_type == "zoom"
        self.max_mm_spin.setEnabled(is_zoom)
        self.mid_mm_edit.setEnabled(is_zoom)
        if not is_zoom:
            self.max_mm_spin.setValue(self.min_mm_spin.value())

    def _display_rgb(self, rgb: np.ndarray):
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.preview_view.set_image(QPixmap.fromImage(qimg.copy()))

    def preview_target(self):
        w, h = TARGET_PRESETS[self.target_preset_combo.currentText()]
        rgb, spec = generate_calibration_target(width=w, height=h)
        self._display_rgb(rgb)
        self.status_label.setText(
            f"Target generated: {w}x{h} | ChArUco {spec.charuco_cols}x{spec.charuco_rows} | 18 sRGB patches"
        )

    def export_target_png(self):
        w, h = TARGET_PRESETS[self.target_preset_combo.currentText()]
        default_name = f"vaporwave_lens_target_{w}x{h}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Export Calibration Target PNG", default_name, "PNG Image (*.png)")
        if not path:
            return
        saved, _ = save_calibration_target_png(path, width=w, height=h)
        self.status_label.setText(f"Exported calibration PNG -> {saved.name}")

    def export_target_svg(self):
        w, h = TARGET_PRESETS[self.target_preset_combo.currentText()]
        default_name = f"vaporwave_lens_target_{w}x{h}.svg"
        path, _ = QFileDialog.getSaveFileName(self, "Export Calibration Target SVG", default_name, "SVG Vector (*.svg)")
        if not path:
            return
        saved = save_calibration_target_svg(path, width=w, height=h)
        self.status_label.setText(f"Exported calibration SVG -> {saved.name}")

    def show_shooting_guide(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Lens Lab — Calibration Shooting Guide")
        dlg.resize(640, 480)
        lay = QVBoxLayout(dlg)
        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText(SHOOTING_GUIDE)
        lay.addWidget(txt)
        close_btn = QPushButton("CLOSE")
        close_btn.clicked.connect(dlg.accept)
        lay.addWidget(close_btn)
        dlg.exec()

    def build_matrix(self):
        lens_type = self.type_combo.currentText()
        min_mm = self.min_mm_spin.value()
        max_mm = self.max_mm_spin.value() if lens_type == "zoom" else min_mm
        if max_mm < min_mm:
            max_mm = min_mm
            self.max_mm_spin.setValue(max_mm)

        extra_mm: List[float] = []
        if lens_type == "zoom" and self.mid_mm_edit.text().strip():
            for tok in self.mid_mm_edit.text().split(","):
                tok = tok.strip()
                if tok:
                    try:
                        extra_mm.append(float(tok))
                    except ValueError:
                        pass

        sw, sh = SENSOR_PRESETS_MM[self.sensor_combo.currentText()]
        meta = LensMetadata(
            name=self.name_edit.text().strip() or "Untitled Lens",
            lens_type=lens_type,
            min_focal_mm=min_mm,
            max_focal_mm=max_mm,
            min_aperture_f=self.min_f_spin.value(),
            max_aperture_f=self.max_f_spin.value(),
            sensor_width_mm=sw,
            sensor_height_mm=sh,
        )
        samples = generate_required_samples(meta, extra_focal_lengths=extra_mm)
        self.profile = LensProfile(metadata=meta, samples=samples)
        self._refresh_table()
        self.status_label.setText(
            f"Built {lens_type} capture matrix ({len(samples)} sample slots). Select a row to attach shots."
        )

    def _refresh_table(self):
        if self.profile is None:
            self.table.setRowCount(0)
            return
        self.table.setRowCount(len(self.profile.samples))
        for row, s in enumerate(self.profile.samples):
            self.table.setItem(row, 0, QTableWidgetItem(f"{s.focal_length_mm:g} mm"))
            self.table.setItem(row, 1, QTableWidgetItem(f"f/{s.aperture_fstop:g}"))
            self.table.setItem(row, 2, QTableWidgetItem(s.focus_tier))
            self.table.setItem(row, 3, QTableWidgetItem(Path(s.chart_image_path).name if s.chart_image_path else "—"))
            self.table.setItem(
                row, 4, QTableWidgetItem(Path(s.flat_field_image_path).name if s.flat_field_image_path else "—")
            )
            self.table.setItem(row, 5, QTableWidgetItem(s.camera_body or "—"))
            if s.analyzed:
                summary = f"k1={s.distortion.k1:+.3f} | CA={s.chromatic_aberration.max_corner_shift_px:.1f}px | Vig={s.vignetting.corner_falloff_ev:+.1f}EV"
            else:
                summary = "Pending"
            self.table.setItem(row, 6, QTableWidgetItem(summary))

    def attach_chart_image(self):
        if self.profile is None:
            QMessageBox.information(self, "Build Matrix First", "Click 'BUILD CAPTURE MATRIX' first.")
            return
        row = self.table.currentRow()
        if row < 0:
            row = 0
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Calibration Chart Image",
            "",
            "Images & RAW (*.png *.jpg *.jpeg *.tif *.tiff *.ARW *.arw *.DNG *.dng);;All Files (*)",
        )
        if not path:
            return

        sample = self.profile.samples[row]
        sample.chart_image_path = path
        exif = read_exif(path)
        if exif.camera_body:
            sample.camera_body = exif.camera_body
        if exif.focal_length_mm:
            sample.focal_length_mm = exif.focal_length_mm
        if exif.aperture_fstop:
            sample.aperture_fstop = exif.aperture_fstop
        if exif.lens_model and exif.lens_model.strip("-") and self.name_edit.text().strip() in ("", "Sony FE 50mm f/1.8"):
            self.name_edit.setText(exif.lens_model)
            self.profile.metadata.name = exif.lens_model

        self._refresh_table()
        self.table.selectRow(row)

        exif_summary = []
        if exif.camera_body:
            exif_summary.append(exif.camera_body)
        if exif.focal_length_mm:
            exif_summary.append(f"{exif.focal_length_mm:g}mm")
        if exif.aperture_fstop:
            exif_summary.append(f"f/{exif.aperture_fstop:g}")
        self.status_label.setText(
            f"Attached {Path(path).name}" + (f" | EXIF: {', '.join(exif_summary)}" if exif_summary else "")
        )

        # Preview standard image formats directly
        img = cv2.imread(path)
        if img is not None:
            self._display_rgb(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def attach_flat_field(self):
        if self.profile is None:
            QMessageBox.information(self, "Build Matrix First", "Click 'BUILD CAPTURE MATRIX' first.")
            return
        row = self.table.currentRow()
        if row < 0:
            row = 0
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Flat-Field Image (for Vignetting)",
            "",
            "Images & RAW (*.png *.jpg *.jpeg *.tif *.tiff *.ARW *.arw *.DNG *.dng);;All Files (*)",
        )
        if not path:
            return
        self.profile.samples[row].flat_field_image_path = path
        self._refresh_table()
        self.table.selectRow(row)
        self.status_label.setText(f"Attached flat-field {Path(path).name} to row {row + 1}")

    def analyze_selected_row(self):
        if self.profile is None:
            QMessageBox.information(self, "No Profile", "Build or load a lens profile first.")
            return
        row = self.table.currentRow()
        if row < 0:
            row = 0
        sample = self.profile.samples[row]
        if not sample.chart_image_path:
            QMessageBox.warning(self, "No Chart Image", "Attach a calibration chart image to this row first.")
            return
        try:
            sample, diag = analyze_lens_sample(sample, self.profile.metadata)
            rgb = load_calibration_image(sample.chart_image_path)
            vis = render_diagnostic_overlay(rgb, sample, diag)
            self._display_rgb(vis)
            self._refresh_table()
            self.table.selectRow(row)
            self.status_label.setText(
                f"Analyzed row {row + 1}: {diag.corners_detected} corners | "
                f"k1={sample.distortion.k1:+.4f}, CA={sample.chromatic_aberration.max_corner_shift_px:.2f}px, "
                f"Vig={sample.vignetting.corner_falloff_ev:+.2f}EV"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Analysis Failed", str(exc))

    def analyze_all_rows(self):
        if self.profile is None:
            QMessageBox.information(self, "No Profile", "Build or load a lens profile first.")
            return
        analyzed_count = 0
        last_vis = None
        errors = []
        for idx, sample in enumerate(self.profile.samples):
            if not sample.chart_image_path:
                continue
            try:
                sample, diag = analyze_lens_sample(sample, self.profile.metadata)
                rgb = load_calibration_image(sample.chart_image_path)
                last_vis = render_diagnostic_overlay(rgb, sample, diag)
                analyzed_count += 1
            except Exception as exc:
                errors.append(f"Row {idx + 1}: {exc}")
        self._refresh_table()
        if last_vis is not None:
            self._display_rgb(last_vis)
        if errors:
            QMessageBox.warning(self, "Some Rows Failed", "\n".join(errors))
        self.status_label.setText(f"Analyzed {analyzed_count} sample(s).")

    def save_profile(self):
        if self.profile is None:
            QMessageBox.information(self, "No Profile", "Build a capture matrix before saving.")
            return
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.profile.metadata.name).strip("_")
        default_path = str(self.profiles_dir / f"{safe_name or 'lens'}.vplens.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Lens Profile", default_path, "Vaporwave Lens Profile (*.vplens.json);;JSON (*.json)"
        )
        if not path:
            return
        saved = self.profile.save(path)
        self.status_label.setText(f"Saved lens profile -> {saved.name}")

    def load_profile(self):
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Lens Profile", str(self.profiles_dir), "Vaporwave Lens Profile (*.vplens.json *.json)"
        )
        if not path:
            return
        try:
            self.profile = LensProfile.load(path)
            m = self.profile.metadata
            self.name_edit.setText(m.name)
            self.type_combo.setCurrentText(m.lens_type)
            self.min_mm_spin.setValue(m.min_focal_mm)
            self.max_mm_spin.setValue(m.max_focal_mm)
            self.min_f_spin.setValue(m.min_aperture_f)
            self.max_f_spin.setValue(m.max_aperture_f)
            self._refresh_table()
            self.status_label.setText(f"Loaded profile '{m.name}' ({len(self.profile.samples)} samples)")
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", str(exc))

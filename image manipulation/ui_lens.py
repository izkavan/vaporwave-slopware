"""PyQt6 tab widget for Lens Lab (Phase 1A: Calibration Target, Profile Schema & EXIF)."""

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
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
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.lens import (
    ISOLATE_MODES,
    SENSOR_PRESETS_MM,
    SHOOTING_GUIDE,
    TARGET_PRESETS,
    LensMetadata,
    LensProfile,
    analyze_lens_sample,
    apply_lens_profile,
    blend_lens_samples,
    export_blender_script,
    export_profile_csv,
    generate_calibration_target,
    generate_required_samples,
    interpolate_lens_sample,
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
        self.profile_b: Optional[LensProfile] = None
        self.profiles_dir = Path(__file__).parent / "lens_profiles"
        self.target_rgb: Optional[np.ndarray] = None
        self.last_output_rgb: Optional[np.ndarray] = None

        root_layout = QHBoxLayout(self)

        def _compact_combo(items):
            cb = QComboBox()
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(10)
            cb.addItems(items)
            return cb

        def _wrap_scroll(widget):
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            sc.setWidget(widget)
            return sc

        # Left panel: 3 clean sub-tabs (TARGET | PROFILE | EMULATE) + persistent status label
        left_panel = QWidget()
        left_panel.setMinimumWidth(330)
        left_vbox = QVBoxLayout(left_panel)
        left_vbox.setContentsMargins(0, 0, 0, 0)

        self.sub_tabs = QTabWidget()

        # --- Sub-tab 1: Calibration Target Generator ---
        target_tab = QWidget()
        target_layout = QVBoxLayout(target_tab)
        target_layout.addWidget(QLabel("TARGET PRESET"))

        self.target_preset_combo = _compact_combo(list(TARGET_PRESETS.keys()))
        target_layout.addWidget(self.target_preset_combo)

        btn_row1 = QHBoxLayout()
        self.preview_target_btn = QPushButton("PREVIEW")
        self.preview_target_btn.clicked.connect(self.preview_target)
        btn_row1.addWidget(self.preview_target_btn)

        self.guide_btn = QPushButton("GUIDE")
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
        target_layout.addStretch(1)

        self.sub_tabs.addTab(_wrap_scroll(target_tab), "TARGET")

        # --- Sub-tab 2: Lens Profile & Capture Matrix ---
        profile_tab = QWidget()
        form = QFormLayout(profile_tab)

        self.name_edit = QLineEdit("Sony FE 50mm f/1.8")
        form.addRow("Lens Name:", self.name_edit)

        self.type_combo = _compact_combo(["prime", "zoom"])
        self.type_combo.currentTextChanged.connect(self._on_type_changed)
        form.addRow("Lens Type:", self.type_combo)

        self.sensor_combo = _compact_combo(list(SENSOR_PRESETS_MM.keys()))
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
        self.attach_chart_btn = QPushButton("CHART IMG")
        self.attach_chart_btn.clicked.connect(self.attach_chart_image)
        attach_row.addWidget(self.attach_chart_btn)

        self.attach_flat_btn = QPushButton("FLAT-FIELD")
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
        self.save_profile_btn = QPushButton("SAVE PROFILE")
        self.save_profile_btn.clicked.connect(self.save_profile)
        io_row.addWidget(self.save_profile_btn)

        self.load_profile_btn = QPushButton("LOAD PROFILE")
        self.load_profile_btn.clicked.connect(self.load_profile)
        io_row.addWidget(self.load_profile_btn)
        form.addRow(io_row)

        self.sub_tabs.addTab(_wrap_scroll(profile_tab), "PROFILE")

        # --- Sub-tab 3: Emulate / Correct & Blender Export ---
        apply_tab = QWidget()
        aform = QFormLayout(apply_tab)

        self.load_target_img_btn = QPushButton("LOAD IMAGE TO PROCESS")
        self.load_target_img_btn.clicked.connect(self.load_target_image)
        aform.addRow(self.load_target_img_btn)

        self.apply_mode_combo = _compact_combo(["Emulate (Apply Lens)", "Correct (Remove Lens)"])
        aform.addRow("Mode:", self.apply_mode_combo)

        self.eval_mm_spin = QDoubleSpinBox()
        self.eval_mm_spin.setRange(4.0, 2000.0)
        self.eval_mm_spin.setValue(50.0)
        self.eval_mm_spin.setSuffix(" mm")
        aform.addRow("Focal:", self.eval_mm_spin)

        self.eval_f_spin = QDoubleSpinBox()
        self.eval_f_spin.setRange(0.7, 64.0)
        self.eval_f_spin.setSingleStep(0.1)
        self.eval_f_spin.setValue(1.8)
        self.eval_f_spin.setPrefix("f/")
        aform.addRow("Aperture:", self.eval_f_spin)

        self.focus_slider = QSlider(Qt.Orientation.Horizontal)
        self.focus_slider.setRange(0, 100)
        self.focus_slider.setValue(100)
        aform.addRow("Focus (N->F):", self.focus_slider)

        def _make_pct_slider(default_val: int, min_val: int = 0, max_val: int = 300):
            row_l = QHBoxLayout()
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(min_val, max_val)
            sl.setValue(default_val)
            lbl = QLabel(f"{default_val}%")
            lbl.setFixedWidth(48)
            sl.valueChanged.connect(lambda v, l=lbl: l.setText(f"{v}%"))
            row_l.addWidget(sl)
            row_l.addWidget(lbl)
            return sl, row_l

        self.isolate_combo = _compact_combo(list(ISOLATE_MODES))
        aform.addRow("Isolate/Solo:", self.isolate_combo)

        diff_row = QHBoxLayout()
        self.diff_chk = QCheckBox("Diff/Ghost")
        self.diff_gain_spin = QDoubleSpinBox()
        self.diff_gain_spin.setRange(1.0, 12.0)
        self.diff_gain_spin.setSingleStep(0.5)
        self.diff_gain_spin.setValue(4.0)
        self.diff_gain_spin.setSuffix("x")
        diff_row.addWidget(self.diff_chk)
        diff_row.addWidget(self.diff_gain_spin)
        aform.addRow("Optical Diff:", diff_row)

        self.dist_slider, dist_row = _make_pct_slider(100, -300, 300)
        aform.addRow("Distortion:", dist_row)

        self.ca_slider, ca_row = _make_pct_slider(100, -300, 300)
        aform.addRow("Chromatic Ab:", ca_row)

        self.vig_slider, vig_row = _make_pct_slider(100, -300, 300)
        aform.addRow("Vignetting:", vig_row)

        self.color_slider, col_row = _make_pct_slider(100, 0, 200)
        aform.addRow("Color Cast:", col_row)

        self.soft_slider, soft_row = _make_pct_slider(0, 0, 200)
        aform.addRow("Corner Soft:", soft_row)

        self.halation_slider, hal_row = _make_pct_slider(0, 0, 200)
        aform.addRow("Halation:", hal_row)

        self.swirl_slider, swirl_row = _make_pct_slider(0, -200, 200)
        aform.addRow("Petzval Swirl:", swirl_row)

        # Franken-Lens B morphing controls
        franken_row = QHBoxLayout()
        self.load_b_btn = QPushButton("LOAD LENS B")
        self.load_b_btn.clicked.connect(self.load_profile_b)
        franken_row.addWidget(self.load_b_btn)
        self.clear_b_btn = QPushButton("CLEAR B")
        self.clear_b_btn.clicked.connect(self.clear_profile_b)
        franken_row.addWidget(self.clear_b_btn)
        aform.addRow("Franken-Lens:", franken_row)

        self.morph_slider, morph_row = _make_pct_slider(0, 0, 100)
        aform.addRow("Morph A->B:", morph_row)

        run_row = QHBoxLayout()
        self.apply_btn = QPushButton("APPLY LENS")
        self.apply_btn.clicked.connect(self.run_apply_lens)
        run_row.addWidget(self.apply_btn)

        self.export_res_btn = QPushButton("EXPORT PNG")
        self.export_res_btn.clicked.connect(self.export_applied_image)
        run_row.addWidget(self.export_res_btn)
        aform.addRow(run_row)

        ext_row = QHBoxLayout()
        self.export_blender_btn = QPushButton("BLENDER .py")
        self.export_blender_btn.clicked.connect(self.export_to_blender)
        ext_row.addWidget(self.export_blender_btn)

        self.export_csv_btn = QPushButton("EXPORT CSV")
        self.export_csv_btn.clicked.connect(self.export_to_csv)
        ext_row.addWidget(self.export_csv_btn)
        aform.addRow(ext_row)

        self.sub_tabs.addTab(_wrap_scroll(apply_tab), "EMULATE")

        left_vbox.addWidget(self.sub_tabs, stretch=1)

        self.status_label = QLabel("Generate a calibration target or build a lens capture matrix.")
        self.status_label.setWordWrap(True)
        left_vbox.addWidget(self.status_label)

        # Right panel: Capture Matrix table + Preview Canvas
        right_splitter = QSplitter(Qt.Orientation.Vertical)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Focal (mm)", "Aperture", "Focus", "Chart Image", "Flat-Field", "Camera / EXIF", "Analysis"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        right_splitter.addWidget(self.table)

        self.preview_view = graphics_view_cls()
        self.preview_view.set_text("LENS LAB — CLICK 'PREVIEW' ON TARGET TAB")
        right_splitter.addWidget(self.preview_view)
        right_splitter.setSizes([240, 500])

        h_splitter = QSplitter(Qt.Orientation.Horizontal)
        h_splitter.addWidget(left_panel)
        h_splitter.addWidget(right_splitter)
        h_splitter.setStretchFactor(0, 0)
        h_splitter.setStretchFactor(1, 1)
        h_splitter.setSizes([380, 820])
        root_layout.addWidget(h_splitter)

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

    def load_target_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image to Apply/Correct Lens Profile",
            "",
            "Images & RAW (*.png *.jpg *.jpeg *.tif *.tiff *.ARW *.arw *.DNG *.dng);;All Files (*)",
        )
        if not path:
            return
        try:
            self.target_rgb = load_calibration_image(path)
            self._display_rgb(self.target_rgb)
            self.status_label.setText(f"Loaded target image: {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", str(exc))

    def load_profile_b(self):
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Secondary Lens B (Franken-Lens)", str(self.profiles_dir), "Vaporwave Lens Profile (*.vplens.json *.json)"
        )
        if not path:
            return
        try:
            self.profile_b = LensProfile.load(path)
            if self.morph_slider.value() == 0:
                self.morph_slider.setValue(50)
            self.status_label.setText(f"Loaded Lens B: '{self.profile_b.metadata.name}' (Morph={self.morph_slider.value()}%)")
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", str(exc))

    def clear_profile_b(self):
        self.profile_b = None
        self.morph_slider.setValue(0)
        self.status_label.setText("Cleared Lens B (using primary profile only).")

    def run_apply_lens(self):
        if self.profile is None:
            QMessageBox.information(self, "No Profile", "Build/load and analyze a lens profile first.")
            return
        if self.target_rgb is None:
            QMessageBox.information(self, "No Target Image", "Click 'LOAD IMAGE TO PROCESS' first.")
            return
        try:
            f_mm = self.eval_mm_spin.value()
            f_stop = self.eval_f_spin.value()
            f_blend = self.focus_slider.value() / 100.0
            sample = interpolate_lens_sample(
                self.profile,
                focal_mm=f_mm,
                aperture_fstop=f_stop,
                focus_blend=f_blend,
            )
            if self.profile_b is not None and self.morph_slider.value() > 0:
                sample_b = interpolate_lens_sample(
                    self.profile_b,
                    focal_mm=f_mm,
                    aperture_fstop=f_stop,
                    focus_blend=f_blend,
                )
                sample = blend_lens_samples(sample, sample_b, morph=self.morph_slider.value() / 100.0)

            mode = "emulate" if self.apply_mode_combo.currentText().startswith("Emulate") else "correct"
            out = apply_lens_profile(
                self.target_rgb,
                sample,
                self.profile.metadata,
                mode=mode,
                distortion_strength=self.dist_slider.value() / 100.0,
                ca_strength=self.ca_slider.value() / 100.0,
                vignette_strength=self.vig_slider.value() / 100.0,
                color_strength=self.color_slider.value() / 100.0,
                softness_strength=self.soft_slider.value() / 100.0,
                halation_strength=self.halation_slider.value() / 100.0,
                swirl_strength=self.swirl_slider.value() / 100.0,
                isolate=self.isolate_combo.currentText(),
                difference_view=self.diff_chk.isChecked(),
                difference_gain=self.diff_gain_spin.value(),
            )
            self.last_output_rgb = out
            self._display_rgb(out)
            iso_tag = f", solo={self.isolate_combo.currentText()}" if self.isolate_combo.currentText() != "all" else ""
            diff_tag = ", DIFF" if self.diff_chk.isChecked() else ""
            self.status_label.setText(
                f"Applied '{self.profile.metadata.name}' ({mode}{iso_tag}{diff_tag})"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Apply Failed", str(exc))

    def export_applied_image(self):
        if self.last_output_rgb is None:
            QMessageBox.information(self, "Nothing to Export", "Click 'APPLY LENS' first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Processed Image", "lens_emulated.png", "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        cv2.imwrite(path, cv2.cvtColor(self.last_output_rgb, cv2.COLOR_RGB2BGR))
        self.status_label.setText(f"Exported -> {Path(path).name}")

    def export_to_blender(self):
        if self.profile is None:
            QMessageBox.information(self, "No Profile", "Build or load a lens profile first.")
            return
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.profile.metadata.name).strip("_")
        default_name = f"blender_{safe_name or 'lens'}.py"
        path, _ = QFileDialog.getSaveFileName(self, "Export Blender Python Script", default_name, "Python Script (*.py)")
        if not path:
            return
        saved = export_blender_script(
            self.profile,
            path,
            focal_mm=self.eval_mm_spin.value(),
            aperture_fstop=self.eval_f_spin.value(),
            focus_blend=self.focus_slider.value() / 100.0,
            strength=self.dist_slider.value() / 100.0,
        )
        self.status_label.setText(f"Exported Blender script -> {saved.name}")

    def export_to_csv(self):
        if self.profile is None:
            QMessageBox.information(self, "No Profile", "Build or load a lens profile first.")
            return
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.profile.metadata.name).strip("_")
        path, _ = QFileDialog.getSaveFileName(self, "Export Lens CSV", f"{safe_name or 'lens'}.csv", "CSV (*.csv)")
        if not path:
            return
        saved = export_profile_csv(self.profile, path)
        self.status_label.setText(f"Exported CSV -> {saved.name}")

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

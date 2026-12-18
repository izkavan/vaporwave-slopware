"""2D Draggable Eurorack Patchbay UI for Vaporwave Image Processing Suite."""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.patchbay import (
    CRT_RESOLUTION_PRESETS,
    SIGNAL_COLORS,
    ModuleTypeSpec,
    PatchEdge,
    PatchGraph,
    PatchNode,
    PortSpec,
    build_module_registry,
    create_starter_patch,
)


# ---------------------------------------------------------------------------
# Visual Constants (Vaporwave Eurorack Palette)
# ---------------------------------------------------------------------------

COLOR_BG = QColor("#0d0417")
COLOR_GRID = QColor("#241442")
COLOR_RAIL = QColor("#351d5c")
COLOR_CHASSIS = QColor("#1a0b2e")
COLOR_HEADER = QColor("#2b1b4d")
COLOR_BORDER = QColor("#4a2b7d")
COLOR_CYAN = QColor("#00ffff")
COLOR_MAGENTA = QColor("#ff00ff")
COLOR_AMBER = QColor("#ffaa00")
COLOR_RED = QColor("#ff3366")
COLOR_TEXT = QColor("#e8dcff")
COLOR_MUTED = QColor("#8f78b8")

CATEGORY_COLORS = {
    "I/O": QColor("#00ffff"),
    "Utility": QColor("#ffaa00"),
    "Mode": QColor("#ff00ff"),
}

CRT_SCREEN_SIZES: Dict[str, Tuple[int, int]] = {
    "LO (120x90)": (140, 105),
    "MID (240x180)": (240, 180),
    "HI (480x360)": (384, 288),
}

CRT_SHORT_LABELS = [
    ("LO", "LO (120x90)"),
    ("MID", "MID (240x180)"),
    ("HI", "HI (480x360)"),
]


def bgr_to_qpixmap(img: np.ndarray) -> QPixmap:
    """Convert a BGR uint8 OpenCV image to a QPixmap safely."""
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def make_cable_path(p1: QPointF, p2: QPointF) -> QPainterPath:
    """Build a gravity-draped cubic Bezier synth patch cable between two points."""
    dx = p2.x() - p1.x()
    dy = p2.y() - p1.y()
    dist = math.hypot(dx, dy)
    sag = min(140.0, 26.0 + dist * 0.20)
    horiz = max(45.0, min(160.0, abs(dx) * 0.45))

    c1 = QPointF(p1.x() + horiz, p1.y() + sag)
    c2 = QPointF(p2.x() - horiz, p2.y() + sag)

    path = QPainterPath(p1)
    path.cubicTo(c1, c2, p2)
    return path


# ---------------------------------------------------------------------------
# 3.5mm Eurorack Jack Item
# ---------------------------------------------------------------------------

class JackItem(QGraphicsEllipseItem):
    """Interactive 3.5mm Eurorack jack socket on a module faceplate."""

    RADIUS = 7.0

    def __init__(self, parent_node: "ModuleNodeItem", port: PortSpec, pos: QPointF):
        r = self.RADIUS
        super().__init__(-r, -r, r * 2, r * 2, parent_node)
        self.parent_node = parent_node
        self.port = port
        self.setPos(pos)
        self.setAcceptHoverEvents(True)
        self.setZValue(15)
        self._hovered = False
        self._connected = False
        self.setToolTip(f"{port.label} ({port.direction.upper()} · {port.signal_type})")

    @property
    def signal_color(self) -> QColor:
        return QColor(SIGNAL_COLORS.get(self.port.signal_type, "#00ffff"))

    def set_connected(self, connected: bool) -> None:
        self._connected = connected
        self.update()

    def scene_center(self) -> QPointF:
        return self.mapToScene(QPointF(0.0, 0.0))

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.RADIUS
        col = self.signal_color

        # Outer hex/collar glow when hovered or connected
        if self._hovered or self._connected:
            glow = QColor(col)
            glow.setAlpha(95 if self._hovered else 55)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(glow))
            painter.drawEllipse(QPointF(0, 0), r + 3.5, r + 3.5)

        # Socket ring (dashed if required unpatched input)
        if self.port.direction == "in" and self.port.required and not self._connected:
            pen = QPen(col, 1.8, Qt.PenStyle.DashLine)
        else:
            pen = QPen(col, 2.2 if (self._hovered or self._connected) else 1.6)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor("#07020e")))
        painter.drawEllipse(QPointF(0, 0), r, r)

        # Inner 3.5mm jack hole / plug tip
        if self._connected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(col))
            painter.drawEllipse(QPointF(0, 0), r * 0.45, r * 0.45)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#1e1038")))
            painter.drawEllipse(QPointF(0, 0), r * 0.35, r * 0.35)


# ---------------------------------------------------------------------------
# Neon Draped Patch Cable Item
# ---------------------------------------------------------------------------

class CableItem(QGraphicsPathItem):
    """Gravity-draped glowing neon patch cable connecting two JackItems."""

    def __init__(self, edge: PatchEdge, src_jack: JackItem, dst_jack: JackItem):
        super().__init__()
        self.edge = edge
        self.src_jack = src_jack
        self.dst_jack = dst_jack
        self.base_opacity = 0.85
        self._hovered = False
        self._highlighted = False
        self.setZValue(8)
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setToolTip(f"{edge.src_port} -> {edge.dst_port} (Right-click to unplug)")
        self.update_path()

    def update_path(self) -> None:
        self.setPath(make_cable_path(self.src_jack.scene_center(), self.dst_jack.scene_center()))

    def set_base_opacity(self, alpha: float) -> None:
        self.base_opacity = max(0.1, min(1.0, alpha))
        self.update()

    def set_highlighted(self, highlighted: bool) -> None:
        self._highlighted = highlighted
        self.setZValue(12 if highlighted else 8)
        self.update()

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.setZValue(14)
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.setZValue(12 if self._highlighted else 8)
        self.update()
        super().hoverLeaveEvent(event)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = self.src_jack.signal_color
        active = self._hovered or self._highlighted or self.isSelected()
        alpha = 1.0 if active else self.base_opacity

        # Outer neon bloom
        glow = QColor(col)
        glow.setAlphaF(alpha * (0.45 if active else 0.25))
        glow_pen = QPen(glow, 8.0 if active else 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(glow_pen)
        painter.drawPath(self.path())

        # Crisp core wire
        core = QColor(col)
        core.setAlphaF(alpha)
        core_pen = QPen(core, 2.8 if active else 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(core_pen)
        painter.drawPath(self.path())

        # Inner white-hot highlight when hovered/selected
        if active:
            hi = QColor("#ffffff")
            hi.setAlphaF(0.65)
            painter.setPen(QPen(hi, 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(self.path())


# ---------------------------------------------------------------------------
# Eurorack Module Faceplate Item
# ---------------------------------------------------------------------------

class ModuleNodeItem(QGraphicsObject):
    """Draggable Vaporwave Eurorack module with jacks, LED status, and mini preview."""

    moved = pyqtSignal(str, float, float)
    delete_requested = pyqtSignal(str)
    selected_changed = pyqtSignal(str)
    action_triggered = pyqtSignal(str, str)  # (node_id, action_name)

    HEADER_H = 28.0
    PORT_ROW_H = 22.0
    PAD_Y = 10.0

    def __init__(self, node: PatchNode, spec: ModuleTypeSpec, snap_grid_fn: Callable[[], bool]):
        super().__init__()
        self.node = node
        self.spec = spec
        self._snap_grid_fn = snap_grid_fn
        self.input_jacks: Dict[str, JackItem] = {}
        self.output_jacks: Dict[str, JackItem] = {}
        self._status = "idle"
        self._error_text = ""
        self._preview_pixmap: Optional[QPixmap] = None
        self._hovered = False

        self.width = 186.0
        self.height = self._compute_height()

        self.setPos(node.x, node.y)
        self.setZValue(5)
        self.setAcceptHoverEvents(True)
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self._build_jacks()

    def _compute_height(self) -> float:
        port_rows = max(len(self.spec.inputs), len(self.spec.outputs), 1)
        base = self.HEADER_H + self.PAD_Y + port_rows * self.PORT_ROW_H + self.PAD_Y
        if self.node.type_id in ("builtin:source", "builtin:master_out"):
            base += 78.0
        return base

    def _build_jacks(self) -> None:
        for idx, port in enumerate(self.spec.inputs):
            y = self.HEADER_H + self.PAD_Y + idx * self.PORT_ROW_H + self.PORT_ROW_H * 0.5
            self.input_jacks[port.name] = JackItem(self, port, QPointF(0.0, y))
        for idx, port in enumerate(self.spec.outputs):
            y = self.HEADER_H + self.PAD_Y + idx * self.PORT_ROW_H + self.PORT_ROW_H * 0.5
            self.output_jacks[port.name] = JackItem(self, port, QPointF(self.width, y))

    def _reposition_jacks(self) -> None:
        for idx, port in enumerate(self.spec.inputs):
            y = self.HEADER_H + self.PAD_Y + idx * self.PORT_ROW_H + self.PORT_ROW_H * 0.5
            if port.name in self.input_jacks:
                self.input_jacks[port.name].setPos(0.0, y)
        for idx, port in enumerate(self.spec.outputs):
            y = self.HEADER_H + self.PAD_Y + idx * self.PORT_ROW_H + self.PORT_ROW_H * 0.5
            if port.name in self.output_jacks:
                self.output_jacks[port.name].setPos(self.width, y)

    def _close_btn_rect(self) -> QRectF:
        return QRectF(self.width - 22.0, 5.0, 17.0, 17.0)

    def _action_btn_rect(self) -> Optional[QRectF]:
        if self.node.type_id in ("builtin:source", "builtin:master_out"):
            return QRectF(10.0, self.height - 26.0, self.width - 20.0, 20.0)
        return None

    def set_status(self, status: str, error_text: str = "") -> None:
        self._status = status
        self._error_text = error_text
        self.setToolTip(error_text if error_text else f"{self.spec.name} ({self.spec.category})")
        self.update()

    def set_preview(self, img: Optional[np.ndarray]) -> None:
        self._preview_pixmap = bgr_to_qpixmap(img) if img is not None else None
        self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(-10.0, -4.0, self.width + 20.0, self.height + 8.0)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange and self._snap_grid_fn():
            pt: QPointF = value
            return QPointF(round(pt.x() / 20.0) * 20.0, round(pt.y() / 20.0) * 20.0)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            pt = self.pos()
            self.node.x = pt.x()
            self.node.y = pt.y()
            self.moved.emit(self.node.node_id, pt.x(), pt.y())
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged and value:
            self.selected_changed.emit(self.node.node_id)
        return super().itemChange(change, value)

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.pos()
            if self._close_btn_rect().contains(pos):
                self.delete_requested.emit(self.node.node_id)
                event.accept()
                return
            btn = self._action_btn_rect()
            if btn is not None and btn.contains(pos):
                action = "load_source" if self.node.type_id == "builtin:source" else "export_master"
                self.action_triggered.emit(self.node.node_id, action)
                event.accept()
                return
        super().mousePressEvent(event)

    def _paint_chassis(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.0, 0.0, self.width, self.height)

        # Drop shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(0, 0, 0, 120)))
        painter.drawRoundedRect(rect.translated(3, 4), 6, 6)

        # Chassis body
        border_col = COLOR_CYAN if self.isSelected() else (COLOR_MAGENTA if self._hovered else COLOR_BORDER)
        border_w = 2.2 if self.isSelected() else 1.5
        painter.setPen(QPen(border_col, border_w))
        painter.setBrush(QBrush(COLOR_CHASSIS))
        painter.drawRoundedRect(rect, 6, 6)

        # Header bar
        header_rect = QRectF(1.0, 1.0, self.width - 2.0, self.HEADER_H)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(COLOR_HEADER))
        painter.drawRoundedRect(header_rect, 5, 5)
        painter.drawRect(QRectF(1.0, self.HEADER_H - 6.0, self.width - 2.0, 6.0))

        # Category top accent stripe
        cat_col = CATEGORY_COLORS.get(self.spec.category, COLOR_MAGENTA)
        painter.setBrush(QBrush(cat_col))
        painter.drawRect(QRectF(6.0, 1.0, self.width - 12.0, 2.5))

        # Status LED
        led_map = {
            "ok": COLOR_CYAN,
            "missing": COLOR_AMBER,
            "error": COLOR_RED,
            "idle": QColor("#4a2b7d"),
        }
        led_col = led_map.get(self._status, QColor("#4a2b7d"))
        painter.setBrush(QBrush(led_col))
        painter.drawEllipse(QPointF(12.0, self.HEADER_H * 0.5 + 1.0), 4.0, 4.0)

        # Title
        title = self.node.label or self.spec.name
        painter.setPen(QPen(COLOR_TEXT))
        font = QFont("Courier New", 9, QFont.Weight.Bold)
        painter.setFont(font)
        painter.drawText(
            QRectF(22.0, 2.0, self.width - 46.0, self.HEADER_H - 2.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            title[:19],
        )

        # Close button
        cb = self._close_btn_rect()
        painter.setPen(QPen(COLOR_MUTED, 1.2))
        painter.drawText(cb, Qt.AlignmentFlag.AlignCenter, "×")

    def _paint_port_labels(self, painter: QPainter) -> None:
        font = QFont("Courier New", 8, QFont.Weight.Bold)
        painter.setFont(font)
        for idx, port in enumerate(self.spec.inputs):
            y = self.HEADER_H + self.PAD_Y + idx * self.PORT_ROW_H
            painter.setPen(QPen(QColor(SIGNAL_COLORS.get(port.signal_type, "#00ffff"))))
            painter.drawText(
                QRectF(12.0, y, self.width * 0.5 - 12.0, self.PORT_ROW_H),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                port.label,
            )
        for idx, port in enumerate(self.spec.outputs):
            y = self.HEADER_H + self.PAD_Y + idx * self.PORT_ROW_H
            painter.setPen(QPen(QColor(SIGNAL_COLORS.get(port.signal_type, "#00ffff"))))
            painter.drawText(
                QRectF(self.width * 0.5, y, self.width * 0.5 - 12.0, self.PORT_ROW_H),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                port.label,
            )

    def paint(self, painter: QPainter, option, widget=None) -> None:
        self._paint_chassis(painter)
        self._paint_port_labels(painter)

        # Extra body content for Source / Master Out
        if self.node.type_id == "builtin:source":
            thumb_rect = QRectF(12.0, self.HEADER_H + 36.0, self.width - 24.0, 46.0)
            painter.setPen(QPen(COLOR_BORDER, 1.0))
            painter.setBrush(QBrush(QColor("#07020e")))
            painter.drawRect(thumb_rect)
            if self._preview_pixmap is not None:
                scaled = self._preview_pixmap.scaled(
                    int(thumb_rect.width()),
                    int(thumb_rect.height()),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                px = thumb_rect.x() + (thumb_rect.width() - scaled.width()) / 2.0
                py = thumb_rect.y() + (thumb_rect.height() - scaled.height()) / 2.0
                painter.drawPixmap(QPointF(px, py), scaled)
            else:
                painter.setPen(QPen(COLOR_MAGENTA))
                painter.setFont(QFont("Courier New", 8))
                painter.drawText(thumb_rect, Qt.AlignmentFlag.AlignCenter, "NO IMAGE")

            btn = self._action_btn_rect()
            if btn is not None:
                painter.setPen(QPen(COLOR_CYAN, 1.2))
                painter.setBrush(QBrush(COLOR_HEADER))
                painter.drawRoundedRect(btn, 3, 3)
                painter.setPen(QPen(COLOR_CYAN))
                painter.setFont(QFont("Courier New", 8, QFont.Weight.Bold))
                painter.drawText(btn, Qt.AlignmentFlag.AlignCenter, "LOAD IMG")

        elif self.node.type_id == "builtin:master_out":
            status_rect = QRectF(12.0, self.HEADER_H + 36.0, self.width - 24.0, 46.0)
            painter.setPen(QPen(COLOR_CYAN, 1.0, Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(QColor("#07020e")))
            painter.drawRect(status_rect)
            painter.setPen(QPen(COLOR_CYAN if self._status == "ok" else COLOR_MUTED))
            painter.setFont(QFont("Courier New", 8, QFont.Weight.Bold))
            msg = "FULL-RES READY" if self._status == "ok" else "PATCH SIGNAL -> IN"
            painter.drawText(status_rect, Qt.AlignmentFlag.AlignCenter, msg)

            btn = self._action_btn_rect()
            if btn is not None:
                painter.setPen(QPen(COLOR_MAGENTA, 1.4))
                painter.setBrush(QBrush(COLOR_HEADER))
                painter.drawRoundedRect(btn, 3, 3)
                painter.setPen(QPen(COLOR_MAGENTA))
                painter.setFont(QFont("Courier New", 8, QFont.Weight.Bold))
                painter.drawText(btn, Qt.AlignmentFlag.AlignCenter, "EXPORT FULL-RES")


# ---------------------------------------------------------------------------
# Draggable CRT Monitor Module (with LO / MID / HI hardware switch!)
# ---------------------------------------------------------------------------

class CRTMonitorNodeItem(ModuleNodeItem):
    """Retro Vaporwave CRT Monitor module with clickable LO/MID/HI resolution switch."""

    resolution_changed = pyqtSignal(str, str)  # (node_id, resolution_key)

    BEZEL_PAD = 12.0
    SWITCH_H = 24.0

    def __init__(self, node: PatchNode, spec: ModuleTypeSpec, snap_grid_fn: Callable[[], bool]):
        self._screen_w, self._screen_h = self._get_screen_dims(node)
        super().__init__(node, spec, snap_grid_fn)
        self._apply_dimensions()

    @staticmethod
    def _get_screen_dims(node: PatchNode) -> Tuple[int, int]:
        res = str(node.params.get("resolution", "LO (120x90)"))
        return CRT_SCREEN_SIZES.get(res, (140, 105))

    def _compute_height(self) -> float:
        return self.HEADER_H + 36.0 + self._screen_h + 14.0 + self.SWITCH_H + 10.0

    def _apply_dimensions(self) -> None:
        self.prepareGeometryChange()
        self._screen_w, self._screen_h = self._get_screen_dims(self.node)
        self.width = max(186.0, self._screen_w + self.BEZEL_PAD * 2.0)
        self.height = self._compute_height()
        self._reposition_jacks()
        self.update()

    def sync_from_params(self) -> None:
        self._apply_dimensions()
        self.moved.emit(self.node.node_id, self.pos().x(), self.pos().y())

    def _screen_rect(self) -> QRectF:
        x = (self.width - self._screen_w) * 0.5
        y = self.HEADER_H + 38.0
        return QRectF(x, y, self._screen_w, self._screen_h)

    def _switch_rects(self) -> List[Tuple[str, str, QRectF]]:
        y = self.height - self.SWITCH_H - 8.0
        total_w = self.width - 20.0
        gap = 4.0
        bw = (total_w - gap * 2.0) / 3.0
        out = []
        for idx, (short_lbl, res_key) in enumerate(CRT_SHORT_LABELS):
            rx = 10.0 + idx * (bw + gap)
            out.append((short_lbl, res_key, QRectF(rx, y, bw, self.SWITCH_H)))
        return out

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.pos()
            for _, res_key, rect in self._switch_rects():
                if rect.contains(pos):
                    if self.node.params.get("resolution") != res_key:
                        self.node.params["resolution"] = res_key
                        self.sync_from_params()
                        self.resolution_changed.emit(self.node.node_id, res_key)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        self._paint_chassis(painter)
        self._paint_port_labels(painter)

        # Recessed CRT bezel & phosphor screen
        sr = self._screen_rect()
        bezel = sr.adjusted(-4, -4, 4, 4)
        painter.setPen(QPen(COLOR_CYAN, 1.4))
        painter.setBrush(QBrush(QColor("#05020a")))
        painter.drawRoundedRect(bezel, 8, 8)

        painter.save()
        clip = QPainterPath()
        clip.addRoundedRect(sr, 5, 5)
        painter.setClipPath(clip)

        if self._preview_pixmap is not None:
            scaled = self._preview_pixmap.scaled(
                int(sr.width()),
                int(sr.height()),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            px = sr.x() + (sr.width() - scaled.width()) * 0.5
            py = sr.y() + (sr.height() - scaled.height()) * 0.5
            painter.drawPixmap(QPointF(px, py), scaled)
        else:
            painter.setPen(QPen(COLOR_MAGENTA))
            painter.setFont(QFont("Courier New", 10, QFont.Weight.Bold))
            painter.drawText(sr, Qt.AlignmentFlag.AlignCenter, "NO SIGNAL")

        # Subtle CRT scanlines
        if self.node.params.get("scanlines", True):
            scan_pen = QPen(QColor(0, 0, 0, 55), 1.0)
            painter.setPen(scan_pen)
            y = int(sr.top())
            while y < int(sr.bottom()):
                painter.drawLine(int(sr.left()), y, int(sr.right()), y)
                y += 3
        painter.restore()

        # Hardware 3-way LO / MID / HI Resolution Switch
        current_res = str(self.node.params.get("resolution", "LO (120x90)"))
        font = QFont("Courier New", 8, QFont.Weight.Bold)
        painter.setFont(font)
        for short_lbl, res_key, rect in self._switch_rects():
            active = res_key == current_res
            painter.setPen(QPen(COLOR_CYAN if active else COLOR_BORDER, 1.4 if active else 1.0))
            painter.setBrush(QBrush(COLOR_MAGENTA if active else QColor("#0d0417")))
            painter.drawRoundedRect(rect, 3, 3)
            painter.setPen(QPen(QColor("#ffffff") if active else COLOR_MUTED))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, short_lbl)


# ---------------------------------------------------------------------------
# Interactive 2D Eurorack Canvas (QGraphicsView)
# ---------------------------------------------------------------------------

class PatchCanvasView(QGraphicsView):
    """Pan/zoom 2D Eurorack canvas supporting drag-to-patch cable creation."""

    cable_created = pyqtSignal(str, str, str, str)  # src_node, src_port, dst_node, dst_port
    cable_removed = pyqtSignal(object)              # PatchEdge
    input_unplugged = pyqtSignal(str, str)          # dst_node, dst_port
    canvas_clicked_empty = pyqtSignal()

    def __init__(self, scene: QGraphicsScene):
        super().__init__(scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setStyleSheet("border: 2px solid #00ffff; background-color: #0d0417;")

        self._panning = False
        self._pan_start = QPointF()
        self._drag_start_jack: Optional[JackItem] = None
        self._temp_cable: Optional[QGraphicsPathItem] = None

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        painter.fillRect(rect, COLOR_BG)

        # Subtle Eurorack dot grid (20px spacing)
        grid = 20
        left = int(math.floor(rect.left() / grid) * grid)
        top = int(math.floor(rect.top() / grid) * grid)
        painter.setPen(QPen(COLOR_GRID, 1.5))
        x = left
        while x < rect.right():
            y = top
            while y < rect.bottom():
                painter.drawPoint(x, y)
                y += grid
            x += grid

        # Horizontal rack rails every 240px
        rail_spacing = 240
        ry = int(math.floor(rect.top() / rail_spacing) * rail_spacing)
        painter.setPen(QPen(COLOR_RAIL, 1.0, Qt.PenStyle.DashLine))
        while ry < rect.bottom():
            painter.drawLine(int(rect.left()), ry, int(rect.right()), ry)
            ry += rail_spacing

    def wheelEvent(self, event) -> None:
        factor = 1.12 if event.angleDelta().y() > 0 else 1.0 / 1.12
        self.scale(factor, factor)

    def _find_jack_at(self, view_pos) -> Optional[JackItem]:
        scene_pos = self.mapToScene(view_pos)
        # Generous hit box around 3.5mm jacks
        hit_rect = QRectF(scene_pos.x() - 10, scene_pos.y() - 10, 20, 20)
        for item in self.scene().items(hit_rect):
            if isinstance(item, JackItem):
                return item
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.RightButton:
            jack = self._find_jack_at(event.pos())
            if jack is not None and jack.port.direction == "in":
                self.input_unplugged.emit(jack.parent_node.node.node_id, jack.port.name)
                event.accept()
                return
            item = self.itemAt(event.pos())
            if isinstance(item, CableItem):
                self.cable_removed.emit(item.edge)
                event.accept()
                return

        if event.button() == Qt.MouseButton.LeftButton:
            jack = self._find_jack_at(event.pos())
            if jack is not None:
                self._drag_start_jack = jack
                self._temp_cable = QGraphicsPathItem()
                pen = QPen(jack.signal_color, 2.5, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
                self._temp_cable.setPen(pen)
                self._temp_cable.setZValue(25)
                self.scene().addItem(self._temp_cable)
                self._update_temp_cable(self.mapToScene(event.pos()))
                event.accept()
                return

            item = self.itemAt(event.pos())
            if item is None:
                # Left-drag on empty canvas pans smoothly
                self._panning = True
                self._pan_start = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.scene().clearSelection()
                self.canvas_clicked_empty.emit()
                event.accept()
                return

        super().mousePressEvent(event)

    def _update_temp_cable(self, cursor_scene_pos: QPointF) -> None:
        if self._temp_cable is None or self._drag_start_jack is None:
            return
        start_pt = self._drag_start_jack.scene_center()
        if self._drag_start_jack.port.direction == "out":
            path = make_cable_path(start_pt, cursor_scene_pos)
        else:
            path = make_cable_path(cursor_scene_pos, start_pt)
        self._temp_cable.setPath(path)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            event.accept()
            return

        if self._drag_start_jack is not None:
            self._update_temp_cable(self.mapToScene(event.pos()))
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return

        if self._drag_start_jack is not None:
            end_jack = self._find_jack_at(event.pos())
            start_jack = self._drag_start_jack
            if self._temp_cable is not None:
                self.scene().removeItem(self._temp_cable)
                self._temp_cable = None
            self._drag_start_jack = None

            if (
                end_jack is not None
                and end_jack is not start_jack
                and end_jack.port.direction != start_jack.port.direction
            ):
                if start_jack.port.direction == "out":
                    src_j, dst_j = start_jack, end_jack
                else:
                    src_j, dst_j = end_jack, start_jack
                self.cable_created.emit(
                    src_j.parent_node.node.node_id,
                    src_j.port.name,
                    dst_j.parent_node.node.node_id,
                    dst_j.port.name,
                )
            event.accept()
            return

        super().mouseReleaseEvent(event)


# ---------------------------------------------------------------------------
# Full Patchbay Tab Widget
# ---------------------------------------------------------------------------

class PatchbayTab(QWidget):
    """Top-level PATCHBAY tab for vapor_ui.py."""

    def __init__(self, get_compositor_images: Optional[Callable[[], Dict[str, Optional[np.ndarray]]]] = None):
        super().__init__()
        self._get_compositor_images = get_compositor_images
        self.registry = build_module_registry()
        self.graph = PatchGraph(self.registry)

        self.node_items: Dict[str, ModuleNodeItem] = {}
        self.cable_items: List[CableItem] = []
        self._selected_node_id: Optional[str] = None
        self._scrubbing = False
        self._cable_opacity = 0.85

        # Debounce timer for super-snappy scrubbing
        self._eval_timer = QTimer(self)
        self._eval_timer.setSingleShot(True)
        self._eval_timer.timeout.connect(self._run_evaluation)

        self._init_ui()
        self.load_starter_patch("Mask-Driven Crossfade")

    def _init_ui(self) -> None:
        root_layout = QHBoxLayout(self)

        # ---- LEFT PANEL: MODULE RACK PALETTE ----
        left_panel = QWidget()
        left_panel.setMinimumWidth(210)
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("MODULE RACK"))

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Filter modules...")
        self.search_box.textChanged.connect(self._populate_palette)
        left_layout.addWidget(self.search_box)

        self.palette_list = QListWidget()
        self.palette_list.itemDoubleClicked.connect(self._on_palette_double_click)
        left_layout.addWidget(self.palette_list)

        add_btn = QPushButton("+ ADD MODULE")
        add_btn.clicked.connect(self._add_selected_palette_module)
        left_layout.addWidget(add_btn)

        # Starter Presets & Save/Load
        left_layout.addWidget(QLabel("PATCH PRESETS"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems([
            "Mask-Driven Crossfade",
            "Freq-Sep + Pixel Sort",
            "Analog Feedback Trail",
        ])
        left_layout.addWidget(self.preset_combo)

        load_preset_btn = QPushButton("LOAD STARTER")
        load_preset_btn.clicked.connect(lambda: self.load_starter_patch(self.preset_combo.currentText()))
        left_layout.addWidget(load_preset_btn)

        io_row = QHBoxLayout()
        save_patch_btn = QPushButton("SAVE")
        save_patch_btn.setToolTip("Save patchbay layout & cables to .vppatch.json")
        save_patch_btn.clicked.connect(self.save_patch_dialog)
        load_patch_btn = QPushButton("OPEN")
        load_patch_btn.setToolTip("Load a saved .vppatch.json patch")
        load_patch_btn.clicked.connect(self.load_patch_dialog)
        io_row.addWidget(save_patch_btn)
        io_row.addWidget(load_patch_btn)
        left_layout.addLayout(io_row)

        clear_btn = QPushButton("CLEAR RACK")
        clear_btn.clicked.connect(self.clear_rack)
        left_layout.addWidget(clear_btn)

        # ---- CENTER PANEL: 2D EURORACK CANVAS ----
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("CABLES:"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(15, 100)
        self.opacity_slider.setValue(85)
        self.opacity_slider.setMaximumWidth(110)
        self.opacity_slider.setToolTip("Adjust patch cable opacity")
        self.opacity_slider.valueChanged.connect(self._on_cable_opacity_changed)
        toolbar.addWidget(self.opacity_slider)

        self.snap_chk = QCheckBox("SNAP GRID")
        self.snap_chk.setChecked(True)
        toolbar.addWidget(self.snap_chk)

        self.auto_eval_chk = QCheckBox("LIVE")
        self.auto_eval_chk.setChecked(True)
        self.auto_eval_chk.setToolTip("Automatically update CRT previews when patching or scrubbing")
        toolbar.addWidget(self.auto_eval_chk)

        fit_btn = QPushButton("FIT")
        fit_btn.setMaximumWidth(64)
        fit_btn.clicked.connect(self.fit_canvas)
        toolbar.addWidget(fit_btn)

        eval_btn = QPushButton("EVAL")
        eval_btn.setMaximumWidth(72)
        eval_btn.clicked.connect(lambda: self._run_evaluation(force=True))
        toolbar.addWidget(eval_btn)

        toolbar.addStretch(1)
        self.status_lbl = QLabel("READY")
        self.status_lbl.setStyleSheet("border: none; color: #ff00ff; font-weight: bold;")
        toolbar.addWidget(self.status_lbl)
        center_layout.addLayout(toolbar)

        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(-2400, -1600, 4800, 3200)
        self.canvas = PatchCanvasView(self.scene)
        self.canvas.cable_created.connect(self._on_cable_created)
        self.canvas.cable_removed.connect(self._on_cable_removed)
        self.canvas.input_unplugged.connect(self._on_input_unplugged)
        self.canvas.canvas_clicked_empty.connect(self._on_canvas_empty)
        center_layout.addWidget(self.canvas, stretch=1)

        # Delete key removes selected cables or modules
        del_sc = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.canvas)
        del_sc.activated.connect(self._delete_selected_items)
        bs_sc = QShortcut(QKeySequence(Qt.Key.Key_Backspace), self.canvas)
        bs_sc.activated.connect(self._delete_selected_items)

        # ---- RIGHT PANEL: MODULE INSPECTOR ----
        right_panel = QWidget()
        right_panel.setMinimumWidth(250)
        right_layout = QVBoxLayout(right_panel)

        self.inspector_title = QLabel("INSPECTOR")
        self.inspector_title.setStyleSheet("font-weight: bold; color: #ff00ff; padding: 4px;")
        right_layout.addWidget(self.inspector_title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            "QScrollArea { background-color: #1a0b2e; border: 1px solid #4a2b7d; }"
            "QSpinBox { background-color: #0d0417; border: 1px solid #ff00ff; color: #00ffff; padding: 3px; }"
        )
        self.inspector_container = QWidget()
        self.inspector_container.setStyleSheet("background-color: #1a0b2e;")
        self.inspector_form = QVBoxLayout(self.inspector_container)
        self.inspector_form.addStretch(1)
        scroll.setWidget(self.inspector_container)
        right_layout.addWidget(scroll, stretch=1)

        self.export_master_btn = QPushButton("RENDER && EXPORT MASTER")
        self.export_master_btn.clicked.connect(self.export_master_dialog)
        right_layout.addWidget(self.export_master_btn)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([225, 720, 275])
        root_layout.addWidget(splitter)

        self._populate_palette()

    # ------------------------------------------------------------------
    # Palette Population
    # ------------------------------------------------------------------

    def _populate_palette(self, filter_text: str = "") -> None:
        self.palette_list.clear()
        q = filter_text.strip().lower()
        order = {"I/O": 0, "Utility": 1, "Mode": 2}
        specs = sorted(self.registry.values(), key=lambda s: (order.get(s.category, 9), s.name.lower()))

        current_cat = None
        for spec in specs:
            if q and q not in spec.name.lower() and q not in spec.category.lower():
                continue
            if spec.category != current_cat:
                current_cat = spec.category
                hdr = QListWidgetItem(f"── {current_cat.upper()} ──")
                hdr.setFlags(Qt.ItemFlag.NoItemFlags)
                hdr.setForeground(CATEGORY_COLORS.get(current_cat, COLOR_CYAN))
                self.palette_list.addItem(hdr)
            item = QListWidgetItem(spec.name)
            item.setData(Qt.ItemDataRole.UserRole, spec.type_id)
            self.palette_list.addItem(item)

    def _on_palette_double_click(self, item: QListWidgetItem) -> None:
        type_id = item.data(Qt.ItemDataRole.UserRole)
        if type_id:
            self._spawn_module_in_view(type_id)

    def _add_selected_palette_module(self) -> None:
        item = self.palette_list.currentItem()
        if item is None:
            return
        type_id = item.data(Qt.ItemDataRole.UserRole)
        if type_id:
            self._spawn_module_in_view(type_id)

    def _spawn_module_in_view(self, type_id: str) -> None:
        center = self.canvas.mapToScene(self.canvas.viewport().rect().center())
        offset = (len(self.graph.nodes) % 5) * 20.0
        node = self.graph.add_node(type_id, x=center.x() - 90 + offset, y=center.y() - 50 + offset)
        item = self._create_node_item(node)
        self.scene.clearSelection()
        item.setSelected(True)
        self._select_node(node.node_id)
        self.schedule_evaluation()

    # ------------------------------------------------------------------
    # Graph <-> Scene Synchronization
    # ------------------------------------------------------------------

    def _rebuild_scene_from_graph(self) -> None:
        self.scene.clear()
        self.node_items.clear()
        self.cable_items.clear()
        self._selected_node_id = None

        for node in self.graph.nodes.values():
            self._create_node_item(node)

        for edge in self.graph.edges:
            self._create_cable_item(edge)

        self._refresh_jack_states()
        self._build_inspector(None)
        self.fit_canvas()
        self.schedule_evaluation()

    def _create_node_item(self, node: PatchNode) -> ModuleNodeItem:
        spec = self.registry[node.type_id]
        snap_fn = lambda: self.snap_chk.isChecked()
        if node.type_id == "builtin:crt":
            item: ModuleNodeItem = CRTMonitorNodeItem(node, spec, snap_fn)
            item.resolution_changed.connect(self._on_crt_resolution_changed)
        else:
            item = ModuleNodeItem(node, spec, snap_fn)

        item.moved.connect(self._on_node_moved)
        item.delete_requested.connect(self._on_node_delete)
        item.selected_changed.connect(self._select_node)
        item.action_triggered.connect(self._on_node_action)
        self.scene.addItem(item)
        self.node_items[node.node_id] = item
        return item

    def _create_cable_item(self, edge: PatchEdge) -> Optional[CableItem]:
        src_item = self.node_items.get(edge.src_node)
        dst_item = self.node_items.get(edge.dst_node)
        if not src_item or not dst_item:
            return None
        src_jack = src_item.output_jacks.get(edge.src_port)
        dst_jack = dst_item.input_jacks.get(edge.dst_port)
        if not src_jack or not dst_jack:
            return None
        cable = CableItem(edge, src_jack, dst_jack)
        cable.set_base_opacity(self._cable_opacity)
        self.scene.addItem(cable)
        self.cable_items.append(cable)
        return cable

    def _refresh_jack_states(self) -> None:
        for item in self.node_items.values():
            for j in item.input_jacks.values():
                j.set_connected(False)
            for j in item.output_jacks.values():
                j.set_connected(False)
        for c in self.cable_items:
            c.src_jack.set_connected(True)
            c.dst_jack.set_connected(True)

    def _refresh_cable_highlights(self) -> None:
        sel_id = self._selected_node_id
        for c in self.cable_items:
            c.set_highlighted(sel_id is not None and (c.edge.src_node == sel_id or c.edge.dst_node == sel_id))

    # ------------------------------------------------------------------
    # Canvas Event Handlers
    # ------------------------------------------------------------------

    def _on_node_moved(self, node_id: str, x: float, y: float) -> None:
        for c in self.cable_items:
            if c.edge.src_node == node_id or c.edge.dst_node == node_id:
                c.update_path()

    def _on_cable_created(self, src_node: str, src_port: str, dst_node: str, dst_port: str) -> None:
        try:
            edge = self.graph.connect(src_node, src_port, dst_node, dst_port)
        except ValueError as exc:
            self.status_lbl.setText(str(exc)[:42])
            return

        # Remove any replaced cable item going into dst_node:dst_port
        for c in list(self.cable_items):
            if c.edge.dst_node == dst_node and c.edge.dst_port == dst_port:
                self.scene.removeItem(c)
                self.cable_items.remove(c)

        self._create_cable_item(edge)
        self._refresh_jack_states()
        self._refresh_cable_highlights()
        self.status_lbl.setText("PATCHED")
        self.schedule_evaluation()

    def _on_cable_removed(self, edge: PatchEdge) -> None:
        self.graph.disconnect(edge)
        for c in list(self.cable_items):
            if c.edge == edge:
                self.scene.removeItem(c)
                self.cable_items.remove(c)
        self._refresh_jack_states()
        self.status_lbl.setText("UNPLUGGED")
        self.schedule_evaluation()

    def _on_input_unplugged(self, dst_node: str, dst_port: str) -> None:
        self.graph.disconnect_input(dst_node, dst_port)
        for c in list(self.cable_items):
            if c.edge.dst_node == dst_node and c.edge.dst_port == dst_port:
                self.scene.removeItem(c)
                self.cable_items.remove(c)
        self._refresh_jack_states()
        self.status_lbl.setText("UNPLUGGED")
        self.schedule_evaluation()

    def _on_node_delete(self, node_id: str) -> None:
        self.graph.remove_node(node_id)
        item = self.node_items.pop(node_id, None)
        if item is not None:
            self.scene.removeItem(item)
        for c in list(self.cable_items):
            if c.edge.src_node == node_id or c.edge.dst_node == node_id:
                self.scene.removeItem(c)
                self.cable_items.remove(c)
        if self._selected_node_id == node_id:
            self._selected_node_id = None
            self._build_inspector(None)
        self._refresh_jack_states()
        self.schedule_evaluation()

    def _delete_selected_items(self) -> None:
        selected = list(self.scene.selectedItems())
        for it in selected:
            if isinstance(it, CableItem):
                self._on_cable_removed(it.edge)
            elif isinstance(it, ModuleNodeItem):
                self._on_node_delete(it.node.node_id)

    def _on_canvas_empty(self) -> None:
        self._selected_node_id = None
        self._refresh_cable_highlights()
        self._build_inspector(None)

    def _select_node(self, node_id: str) -> None:
        self._selected_node_id = node_id
        self._refresh_cable_highlights()
        self._build_inspector(node_id)

    def _on_crt_resolution_changed(self, node_id: str, res_key: str) -> None:
        self.graph.set_param(node_id, "resolution", res_key)
        if self._selected_node_id == node_id:
            self._build_inspector(node_id)
        self.schedule_evaluation()

    def _on_node_action(self, node_id: str, action: str) -> None:
        if action == "load_source":
            self._load_image_for_source(node_id)
        elif action == "export_master":
            self.export_master_dialog(master_node_id=node_id)

    def _on_cable_opacity_changed(self, val: int) -> None:
        self._cable_opacity = val / 100.0
        for c in self.cable_items:
            c.set_base_opacity(self._cable_opacity)

    def fit_canvas(self) -> None:
        if not self.node_items:
            return
        rect = self.scene.itemsBoundingRect().adjusted(-60, -60, 60, 60)
        self.canvas.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    # ------------------------------------------------------------------
    # Right-Hand Module Inspector
    # ------------------------------------------------------------------

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def _build_inspector(self, node_id: Optional[str]) -> None:
        self._clear_layout(self.inspector_form)

        if node_id is None or node_id not in self.graph.nodes:
            self.inspector_title.setText("INSPECTOR")
            hint = QLabel(
                "Click a module to tweak its knobs.\n\n"
                "• Drag jack-to-jack to patch cables\n"
                "• Right-click a cable or input jack to unplug\n"
                "• Drag CRT anywhere & flip LO/MID/HI\n"
                "• Scroll to zoom, drag empty space to pan"
            )
            hint.setWordWrap(True)
            hint.setStyleSheet("border: none; color: #8f78b8;")
            self.inspector_form.addWidget(hint)
            self.inspector_form.addStretch(1)
            return

        node = self.graph.nodes[node_id]
        spec = self.registry[node.type_id]
        if spec.plugin_module is not None and hasattr(spec.plugin_module, "refresh_parameters"):
            try:
                spec.plugin_module.refresh_parameters()
            except Exception:
                pass

        self.inspector_title.setText(f"{spec.name.upper()} [{spec.category}]")

        # Status / error banner
        err = self.graph.node_errors.get(node_id)
        if err:
            err_lbl = QLabel(f"! {err}")
            err_lbl.setWordWrap(True)
            err_lbl.setStyleSheet("border: 1px solid #ff3366; color: #ffaa00; padding: 4px;")
            self.inspector_form.addWidget(err_lbl)

        # Special quick-loaders for Image Source
        if node.type_id == "builtin:source":
            load_btn = QPushButton("LOAD IMAGE FILE...")
            load_btn.clicked.connect(lambda: self._load_image_for_source(node_id))
            self.inspector_form.addWidget(load_btn)

            if self._get_compositor_images is not None:
                pull_lbl = QLabel("Pull from Compositor:")
                pull_lbl.setStyleSheet("border: none;")
                self.inspector_form.addWidget(pull_lbl)
                row = QHBoxLayout()
                for ch in ("R", "G", "B"):
                    b = QPushButton(ch)
                    b.clicked.connect(lambda _=False, c=ch, nid=node_id: self._pull_from_compositor(nid, c))
                    row.addWidget(b)
                self.inspector_form.addLayout(row)

            path_val = str(node.params.get("path", ""))
            if path_val:
                p_lbl = QLabel(os.path.basename(path_val))
                p_lbl.setToolTip(path_val)
                p_lbl.setStyleSheet("border: none; color: #00ffff;")
                self.inspector_form.addWidget(p_lbl)

        # Dynamic parameter widgets
        for p in spec.parameters:
            pname, ptype = p[0], p[1]
            if ptype == "file":
                continue
            tooltip = p[3] if len(p) > 3 else ""
            cur_val = node.params.get(pname)

            if ptype == "combo":
                lbl = QLabel(pname)
                if tooltip:
                    lbl.setToolTip(tooltip)
                cb = QComboBox()
                cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                cb.setMinimumContentsLength(10)
                cb.addItems([str(x) for x in p[2]])
                if cur_val is not None:
                    cb.setCurrentText(str(cur_val))
                cb.currentTextChanged.connect(
                    lambda text, nid=node_id, pn=pname: self._on_param_changed(nid, pn, text)
                )
                self.inspector_form.addWidget(lbl)
                self.inspector_form.addWidget(cb)

            elif ptype == "spin":
                lo, hi, default_v = p[2]
                val = int(cur_val) if cur_val is not None else int(default_v)
                v_box = QVBoxLayout()
                h_box = QHBoxLayout()
                lbl = QLabel(pname)
                if tooltip:
                    lbl.setToolTip(tooltip)
                sp = QSpinBox()
                sp.setRange(int(lo), int(hi))
                sp.setValue(val)
                h_box.addWidget(lbl)
                h_box.addWidget(sp)
                v_box.addLayout(h_box)

                sl = QSlider(Qt.Orientation.Horizontal)
                sl.setRange(int(lo), int(hi))
                sl.setValue(val)
                sp.valueChanged.connect(sl.setValue)
                sl.valueChanged.connect(sp.setValue)
                sl.sliderPressed.connect(self._on_scrub_start)
                sl.sliderReleased.connect(self._on_scrub_end)
                sl.valueChanged.connect(
                    lambda v, nid=node_id, pn=pname: self._on_param_changed(nid, pn, int(v))
                )
                v_box.addWidget(sl)
                self.inspector_form.addLayout(v_box)

            elif ptype == "float_slider":
                lo, hi, default_v = p[2]
                val = float(cur_val) if cur_val is not None else float(default_v)
                v_box = QVBoxLayout()
                h_box = QHBoxLayout()
                lbl = QLabel(pname)
                if tooltip:
                    lbl.setToolTip(tooltip)
                sp = QDoubleSpinBox()
                sp.setRange(float(lo), float(hi))
                sp.setSingleStep(0.01)
                sp.setValue(val)
                h_box.addWidget(lbl)
                h_box.addWidget(sp)
                v_box.addLayout(h_box)

                sl = QSlider(Qt.Orientation.Horizontal)
                sl.setRange(int(round(lo * 100)), int(round(hi * 100)))
                sl.setValue(int(round(val * 100)))

                def _sl_to_sp(v, spin=sp, nid=node_id, pn=pname):
                    fv = v / 100.0
                    if abs(spin.value() - fv) > 0.001:
                        spin.setValue(fv)
                    self._on_param_changed(nid, pn, fv)

                def _sp_to_sl(fv, slider=sl):
                    iv = int(round(fv * 100))
                    if slider.value() != iv:
                        slider.setValue(iv)

                sl.sliderPressed.connect(self._on_scrub_start)
                sl.sliderReleased.connect(self._on_scrub_end)
                sl.valueChanged.connect(_sl_to_sp)
                sp.valueChanged.connect(_sp_to_sl)
                v_box.addWidget(sl)
                self.inspector_form.addLayout(v_box)

            elif ptype == "check":
                chk = QCheckBox(pname)
                chk.setChecked(bool(cur_val))
                if tooltip:
                    chk.setToolTip(tooltip)
                chk.stateChanged.connect(
                    lambda state, nid=node_id, pn=pname: self._on_param_changed(nid, pn, bool(state))
                )
                self.inspector_form.addWidget(chk)

        self.inspector_form.addStretch(1)

    def _on_param_changed(self, node_id: str, param_name: str, value: Any) -> None:
        self.graph.set_param(node_id, param_name, value)
        item = self.node_items.get(node_id)
        if isinstance(item, CRTMonitorNodeItem) and param_name in ("resolution", "scanlines"):
            item.sync_from_params()
        self.schedule_evaluation()

    def _on_scrub_start(self) -> None:
        self._scrubbing = True
        self.status_lbl.setText("SCRUBBING (80px)")

    def _on_scrub_end(self) -> None:
        self._scrubbing = False
        self.schedule_evaluation(delay_ms=10)

    # ------------------------------------------------------------------
    # Image Loading & Evaluation
    # ------------------------------------------------------------------

    def _load_image_for_source(self, node_id: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Source Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "Load Error", f"Could not read image:\n{path}")
            return
        self.graph.set_source_image(node_id, img, path=path)
        item = self.node_items.get(node_id)
        if item is not None:
            item.set_preview(img)
        if self._selected_node_id == node_id:
            self._build_inspector(node_id)
        self.schedule_evaluation(delay_ms=10)

    def _pull_from_compositor(self, node_id: str, channel: str) -> None:
        if self._get_compositor_images is None:
            return
        imgs = self._get_compositor_images()
        img = imgs.get(channel)
        if img is None:
            self.status_lbl.setText(f"COMPOSITOR {channel} EMPTY")
            return
        self.graph.set_source_image(node_id, img.copy(), path=f"Compositor:{channel}")
        item = self.node_items.get(node_id)
        if item is not None:
            item.set_preview(img)
        if self._selected_node_id == node_id:
            self._build_inspector(node_id)
        self.schedule_evaluation(delay_ms=10)

    def schedule_evaluation(self, delay_ms: int = 25) -> None:
        if not self.auto_eval_chk.isChecked():
            return
        self._eval_timer.start(delay_ms)

    def _run_evaluation(self, force: bool = False) -> None:
        if not force and not self.auto_eval_chk.isChecked():
            return

        # Auto-pull compositor images into empty starter sources if available
        if self._get_compositor_images is not None:
            comp_imgs = self._get_compositor_images()
            fallback = comp_imgs.get("R") or comp_imgs.get("G") or comp_imgs.get("B")
            if fallback is not None:
                for nid, n in self.graph.nodes.items():
                    if n.type_id == "builtin:source" and nid not in self.graph.source_images and not n.params.get("path"):
                        self.graph.set_source_image(nid, fallback.copy())
                        if nid in self.node_items:
                            self.node_items[nid].set_preview(fallback)

        # Evaluate every CRT Monitor at its own LO / MID / HI tier (or 80px while scrubbing)
        crt_count = 0
        for nid, n in self.graph.nodes.items():
            if n.type_id == "builtin:crt":
                crt_count += 1
                img = self.graph.evaluate_crt(nid, scrubbing=self._scrubbing)
                item = self.node_items.get(nid)
                if item is not None:
                    item.set_preview(img)

        # Also check Master Out reachability at low-res so its status LED stays accurate
        for nid, n in self.graph.nodes.items():
            if n.type_id == "builtin:master_out":
                self.graph.evaluate_node(nid, max_dim=120)

        # Refresh source thumbnails & all module LEDs
        for nid, item in self.node_items.items():
            status = self.graph.node_status.get(nid, "idle")
            err = self.graph.node_errors.get(nid, "")
            item.set_status(status, err)
            if item.node.type_id == "builtin:source" and nid in self.graph.source_images:
                item.set_preview(self.graph.source_images[nid])

        if self._scrubbing:
            self.status_lbl.setText("SCRUBBING (80px)")
        else:
            self.status_lbl.setText(f"LIVE · {crt_count} CRT")

    # ------------------------------------------------------------------
    # Presets, Save/Load, Full-Res Master Export
    # ------------------------------------------------------------------

    def load_starter_patch(self, preset_name: str) -> None:
        self.graph = create_starter_patch(preset_name, self.registry)
        self._rebuild_scene_from_graph()
        self.status_lbl.setText(f"LOADED: {preset_name}")

    def clear_rack(self) -> None:
        self.graph = PatchGraph(self.registry)
        self._rebuild_scene_from_graph()
        self.status_lbl.setText("RACK CLEARED")

    def save_patch_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Synth Patch", "my_patch.vppatch.json", "Vapor Patch (*.vppatch.json);;JSON (*.json)"
        )
        if not path:
            return
        try:
            self.graph.save_json(path)
            self.status_lbl.setText("PATCH SAVED")
        except Exception as exc:
            QMessageBox.warning(self, "Save Error", str(exc))

    def load_patch_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Synth Patch", "", "Vapor Patch (*.vppatch.json *.json)"
        )
        if not path:
            return
        try:
            self.graph = PatchGraph.load_json(path, self.registry)
            self._rebuild_scene_from_graph()
            self.status_lbl.setText(f"OPENED: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.warning(self, "Load Error", str(exc))

    def export_master_dialog(self, master_node_id: Optional[str] = None) -> None:
        self.status_lbl.setText("RENDERING FULL-RES...")
        result = self.graph.evaluate_master(master_node_id=master_node_id, max_dim=None)
        if result is None:
            QMessageBox.information(
                self,
                "Master Out Not Ready",
                "Patch a signal into a Master Out module (with valid source images) before exporting.",
            )
            self.status_lbl.setText("MASTER NOT READY")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Full-Res Patch Output", "patch_output.png", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            cv2.imwrite(path, result)
            h, w = result.shape[:2]
            self.status_lbl.setText(f"EXPORTED {w}x{h}")
        else:
            self.status_lbl.setText("EXPORT CANCELLED")

"""Standalone IMU → realistic 3D head visualizer.

This file is fully isolated. It does NOT import from, modify, or depend on
any other file in this project. Running it has no side effects on existing
EEG / board / streaming code.

Scene
-----
    - Skin-colored head (anthropometric ellipsoid + eyes / nose / mouth).
    - Translucent blue EEG cap hemisphere with wireframe seams.
    - Gold 10-20 style electrode nodes on the cap surface.
    - Bright red IMU module (box + LED) sitting at Cz on top of the cap.
    - Dark themed scene with floor grid and world axis reference.
    - Right-side status panel showing connection, IMU source, roll / pitch /
      yaw, live FPS, and a rolling mini-plot of orientation history.

Data path
---------
    - Connects to the NeuroPawn Knight Board via BrainFlow.
    - Detects IMU row indices with BoardShim.get_accel_channels /
      get_gyro_channels first, then falls back to the Knight-Board-IMU
      layout inside get_other_channels (ax..mz after two reserved slots).
    - Complementary filter fuses accel + gyro into roll / pitch / yaw.
    - If the board is missing or exposes no IMU channels, prints a clear
      diagnostic and exits cleanly. A --demo flag animates the scene with
      synthetic motion for visual testing without hardware.

Run
---
    python imu_head_visualizer.py
    python imu_head_visualizer.py --serial /dev/cu.usbmodemFX2348N1
    python imu_head_visualizer.py --fps 60 --alpha 0.98 --gyro-units auto
    python imu_head_visualizer.py --demo           # no hardware needed
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import pyqtgraph.opengl as gl


DEFAULT_SERIAL = "/dev/cu.usbmodemFX2348N1"


# ---------------------------------------------------------------------------
# Qt enum compatibility shim
# ---------------------------------------------------------------------------
# PyQt6 / PySide6 moved enum values onto scoped sub-enums (e.g.
# ``Qt.AlignmentFlag.AlignRight`` instead of ``Qt.AlignRight``). PyQt5 and
# PySide2 still expose the unscoped names. This helper resolves either layout
# so the UI code below stays binding-agnostic.

def _qt_enum(scope_name: str, attr_name: str):
    scope = getattr(QtCore.Qt, scope_name, None)
    if scope is not None and hasattr(scope, attr_name):
        return getattr(scope, attr_name)
    return getattr(QtCore.Qt, attr_name)


ALIGN_RIGHT = _qt_enum("AlignmentFlag", "AlignRight")
ALIGN_VCENTER = _qt_enum("AlignmentFlag", "AlignVCenter")
TIMER_PRECISE = _qt_enum("TimerType", "PreciseTimer")


def _qt_exec(app) -> int:
    """Run the Qt event loop across PyQt5/6 and PySide2/6 bindings.

    PyQt6 / PySide6 dropped ``QApplication.exec_()`` in favor of
    ``QApplication.exec()``. PyQt5 / PySide2 provide both. Prefer ``exec``
    when available, fall back to ``exec_`` otherwise.
    """
    runner = getattr(app, "exec", None) or getattr(app, "exec_", None)
    if runner is None:
        raise RuntimeError("QApplication has neither exec() nor exec_().")
    return int(runner())


# ---------------------------------------------------------------------------
# IMU channel discovery (preserved)
# ---------------------------------------------------------------------------

@dataclass
class ImuLayout:
    accel: list
    gyro: list
    source: str


def resolve_imu_layout(board_shim) -> Optional[ImuLayout]:
    """Probe BrainFlow for IMU channels. Returns None if unavailable."""
    from brainflow.board_shim import BoardShim

    board_id = board_shim.get_board_id()

    accel = gyro = None
    try:
        accel = list(BoardShim.get_accel_channels(board_id))
    except BaseException:
        accel = None
    try:
        gyro = list(BoardShim.get_gyro_channels(board_id))
    except BaseException:
        gyro = None

    if accel and gyro and len(accel) >= 3 and len(gyro) >= 3:
        return ImuLayout(
            accel=accel[:3],
            gyro=gyro[:3],
            source="BoardShim.get_accel_channels / get_gyro_channels",
        )

    try:
        other = list(BoardShim.get_other_channels(board_id))
    except BaseException:
        other = []

    if len(other) >= 11:
        return ImuLayout(
            accel=other[2:5],
            gyro=other[5:8],
            source="BoardShim.get_other_channels (Knight Board IMU layout)",
        )

    return None


# ---------------------------------------------------------------------------
# Complementary filter (preserved)
# ---------------------------------------------------------------------------

@dataclass
class ComplementaryFilter:
    alpha: float = 0.98
    gyro_units: str = "auto"
    smooth: float = 0.80
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    _rd: float = 0.0
    _pd: float = 0.0
    _yd: float = 0.0
    _units_resolved: str = field(default="", init=False)

    def _gyro_to_rad(self, g: np.ndarray) -> np.ndarray:
        u = self.gyro_units.strip().lower()
        if u.startswith("auto"):
            if not self._units_resolved:
                m = float(np.nanmax(np.abs(g))) if g.size else 0.0
                self._units_resolved = "deg" if m > 6.0 else "rad"
            u = self._units_resolved
        if u.startswith("deg"):
            return np.deg2rad(g)
        return g

    def update(self, acc: np.ndarray, gyr: np.ndarray, dt: float
               ) -> Tuple[float, float, float]:
        gx, gy, gz = map(float, self._gyro_to_rad(gyr))
        self.roll += gx * dt
        self.pitch += gy * dt
        self.yaw += gz * dt

        ax, ay, az = map(float, acc)
        n = math.sqrt(ax * ax + ay * ay + az * az)
        if n > 1e-6:
            ax, ay, az = ax / n, ay / n, az / n
            acc_roll = math.atan2(ay, az)
            acc_pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
            a = self.alpha
            self.roll = a * self.roll + (1.0 - a) * acc_roll
            self.pitch = a * self.pitch + (1.0 - a) * acc_pitch

        s = self.smooth
        self._rd = s * self._rd + (1.0 - s) * self.roll
        self._pd = s * self._pd + (1.0 - s) * self.pitch
        self._yd = s * self._yd + (1.0 - s) * self.yaw
        return self._rd, self._pd, self._yd


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

HEAD_A, HEAD_B, HEAD_C = 0.75, 0.90, 1.00           # head ellipsoid axes
CAP_A, CAP_B, CAP_C = 0.80, 0.96, 1.05              # cap ellipsoid axes


def _on_ellipsoid(dir_vec: Sequence[float],
                  a: float = CAP_A, b: float = CAP_B, c: float = CAP_C,
                  outward: float = 0.0) -> np.ndarray:
    """Project a direction vector onto an ellipsoid surface."""
    d = np.asarray(dir_vec, dtype=float)
    n = float(np.linalg.norm(d))
    if n <= 0:
        return d
    d = d / n
    t = 1.0 / math.sqrt((d[0] / a) ** 2 + (d[1] / b) ** 2 + (d[2] / c) ** 2)
    return d * (t + outward)


def _sphere_mesh_at(pos: Sequence[float], radius: float,
                    rows: int = 12, cols: int = 18) -> gl.MeshData:
    """Return a sphere MeshData whose vertices are pre-translated to `pos`."""
    md = gl.MeshData.sphere(rows=rows, cols=cols, radius=float(radius))
    v = md.vertexes().copy()
    v[:, 0] += float(pos[0])
    v[:, 1] += float(pos[1])
    v[:, 2] += float(pos[2])
    return gl.MeshData(vertexes=v, faces=md.faces())


def _box_mesh_absolute(corners: Sequence[Sequence[float]]) -> gl.MeshData:
    """Build a box MeshData from the 8 corner vertices (absolute coords).

    Ordering: 0-3 = bottom face CCW looking +z, 4-7 = top face CCW.
    """
    v = np.asarray(corners, dtype=float)
    f = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return gl.MeshData(vertexes=v, faces=f)


# Approximate 10-20 electrode directions (x: right, y: forward, z: up).
ELECTRODES = {
    "Fp1": (-0.25, 0.80, 0.45),
    "Fp2": (0.25, 0.80, 0.45),
    "F7":  (-0.70, 0.55, 0.30),
    "F3":  (-0.45, 0.55, 0.70),
    "Fz":  (0.0, 0.55, 0.95),
    "F4":  (0.45, 0.55, 0.70),
    "F8":  (0.70, 0.55, 0.30),
    "T7":  (-0.95, 0.0, 0.20),
    "C3":  (-0.55, 0.0, 0.85),
    "Cz":  (0.0, 0.0, 1.00),
    "C4":  (0.55, 0.0, 0.85),
    "T8":  (0.95, 0.0, 0.20),
    "CP3": (-0.60, -0.25, 0.80),
    "CP4": (0.60, -0.25, 0.80),
    "P3":  (-0.40, -0.55, 0.70),
    "Pz":  (0.0, -0.55, 0.95),
    "P4":  (0.40, -0.55, 0.70),
    "O1":  (-0.25, -0.82, 0.45),
    "O2":  (0.25, -0.82, 0.45),
}


# ---------------------------------------------------------------------------
# 3D scene
# ---------------------------------------------------------------------------

class HeadScene(gl.GLViewWidget):
    """3D scene: head + EEG cap + electrodes + IMU module + reference grid."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor(pg.mkColor(14, 16, 22))
        self.opts["distance"] = 3.6
        self.opts["elevation"] = 18
        self.opts["azimuth"] = -70

        self._movable = []                          # items that rotate with head

        self._build_floor()
        self._build_world_axes()
        self._build_head()
        self._build_face_features()
        self._build_cap()
        self._build_cap_seams()
        self._build_electrodes()
        self._build_imu()

    def _build_floor(self) -> None:
        grid = gl.GLGridItem()
        grid.setSize(5, 5)
        grid.setSpacing(0.25, 0.25)
        grid.setColor((90, 100, 120, 110))
        grid.translate(0, 0, -1.35)
        self.addItem(grid)

    def _build_world_axes(self) -> None:
        axis = gl.GLAxisItem()
        axis.setSize(0.45, 0.45, 0.45)
        axis.translate(-1.55, -1.55, -1.30)
        self.addItem(axis)

    def _build_head(self) -> None:
        md = gl.MeshData.sphere(rows=48, cols=96, radius=1.0)
        v = md.vertexes().copy()
        v[:, 0] *= HEAD_A
        v[:, 1] *= HEAD_B
        v[:, 2] *= HEAD_C
        self.head_item = gl.GLMeshItem(
            meshdata=gl.MeshData(vertexes=v, faces=md.faces()),
            smooth=True,
            color=(0.93, 0.78, 0.70, 1.0),
            shader="shaded",
            drawEdges=False,
        )
        self.addItem(self.head_item)
        self._movable.append(self.head_item)

    def _build_face_features(self) -> None:
        for sx in (-1.0, 1.0):
            eye_pos = _on_ellipsoid(
                (sx * 0.32, 0.85, 0.12),
                a=HEAD_A, b=HEAD_B, c=HEAD_C, outward=0.01,
            )
            eye_white = gl.GLMeshItem(
                meshdata=_sphere_mesh_at(eye_pos, 0.075, rows=12, cols=18),
                smooth=True,
                color=(0.97, 0.97, 0.97, 1.0),
                shader="shaded",
                drawEdges=False,
            )
            self.addItem(eye_white)
            self._movable.append(eye_white)

            pupil_dir = np.array([sx * 0.32, 0.95, 0.12], dtype=float)
            pupil_dir /= np.linalg.norm(pupil_dir)
            pupil_pos = eye_pos + 0.045 * pupil_dir
            pupil = gl.GLMeshItem(
                meshdata=_sphere_mesh_at(pupil_pos, 0.035, rows=10, cols=14),
                smooth=True,
                color=(0.08, 0.10, 0.14, 1.0),
                shader="shaded",
                drawEdges=False,
            )
            self.addItem(pupil)
            self._movable.append(pupil)

        nose_v = np.array(
            [
                [0.00, 1.10, 0.02],
                [-0.07, 0.92, -0.06],
                [0.07, 0.92, -0.06],
                [0.00, 0.92, 0.10],
            ],
            dtype=float,
        )
        nose_f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]], dtype=np.int32)
        nose = gl.GLMeshItem(
            meshdata=gl.MeshData(vertexes=nose_v, faces=nose_f),
            smooth=True,
            color=(0.82, 0.63, 0.58, 1.0),
            shader="shaded",
            drawEdges=False,
        )
        self.addItem(nose)
        self._movable.append(nose)

        mouth = gl.GLMeshItem(
            meshdata=_box_mesh_absolute(
                [
                    [-0.15, 0.84, -0.32], [0.15, 0.84, -0.32],
                    [0.15, 0.90, -0.30], [-0.15, 0.90, -0.30],
                    [-0.15, 0.84, -0.28], [0.15, 0.84, -0.28],
                    [0.15, 0.90, -0.26], [-0.15, 0.90, -0.26],
                ]
            ),
            smooth=False,
            color=(0.50, 0.17, 0.20, 1.0),
            shader="shaded",
            drawEdges=False,
        )
        self.addItem(mouth)
        self._movable.append(mouth)

    def _build_cap(self) -> None:
        md = gl.MeshData.sphere(rows=36, cols=72, radius=1.0)
        v = md.vertexes().copy()
        f = md.faces().copy()
        v[:, 0] *= CAP_A
        v[:, 1] *= CAP_B
        v[:, 2] *= CAP_C
        keep = np.all(v[f][:, :, 2] > -0.10, axis=1)
        f = f[keep]
        self.cap_item = gl.GLMeshItem(
            meshdata=gl.MeshData(vertexes=v, faces=f),
            smooth=True,
            color=(0.28, 0.50, 0.90, 0.28),
            shader="balloon",
            drawEdges=True,
            edgeColor=(0.60, 0.78, 1.00, 0.55),
        )
        self.cap_item.setGLOptions("translucent")
        self.addItem(self.cap_item)
        self._movable.append(self.cap_item)

    def _build_cap_seams(self) -> None:
        seams = []
        t = np.linspace(-math.pi / 2 + 0.1, math.pi / 2 - 0.1, 64)
        seams.append(np.stack(
            [np.zeros_like(t), np.sin(t) * CAP_B, np.cos(t) * CAP_C + 0.0], axis=1,
        ))
        seams.append(np.stack(
            [np.sin(t) * CAP_A, np.zeros_like(t), np.cos(t) * CAP_C + 0.0], axis=1,
        ))
        ang = np.linspace(0.0, 2.0 * math.pi, 96)
        ring_z = 0.35
        rx = math.sqrt(max(0.0, 1.0 - (ring_z / CAP_C) ** 2))
        seams.append(np.stack(
            [np.cos(ang) * CAP_A * rx, np.sin(ang) * CAP_B * rx,
             np.full_like(ang, ring_z)],
            axis=1,
        ))

        for pts in seams:
            pts = np.asarray(pts, dtype=float)
            r = np.sqrt((pts[:, 0] / CAP_A) ** 2
                        + (pts[:, 1] / CAP_B) ** 2
                        + (pts[:, 2] / CAP_C) ** 2)
            pts = pts / r[:, None] * np.array([CAP_A, CAP_B, CAP_C])
            pts *= 1.005
            line = gl.GLLinePlotItem(
                pos=pts, color=(0.75, 0.88, 1.00, 0.75),
                width=1.6, antialias=True, mode="line_strip",
            )
            self.addItem(line)
            self._movable.append(line)

    def _build_electrodes(self) -> None:
        for name, direction in ELECTRODES.items():
            pos = _on_ellipsoid(direction,
                                a=CAP_A, b=CAP_B, c=CAP_C, outward=0.02)
            color = (0.98, 0.80, 0.20, 1.0) if name != "Cz" else (0.20, 1.00, 0.55, 1.0)
            node = gl.GLMeshItem(
                meshdata=_sphere_mesh_at(pos, 0.055, rows=12, cols=18),
                smooth=True,
                color=color,
                shader="shaded",
                drawEdges=False,
            )
            self.addItem(node)
            self._movable.append(node)

    def _build_imu(self) -> None:
        z0 = CAP_C + 0.015
        z1 = z0 + 0.09
        hx, hy = 0.18, 0.12
        corners = [
            [-hx, -hy, z0], [hx, -hy, z0], [hx, hy, z0], [-hx, hy, z0],
            [-hx, -hy, z1], [hx, -hy, z1], [hx, hy, z1], [-hx, hy, z1],
        ]
        imu_box = gl.GLMeshItem(
            meshdata=_box_mesh_absolute(corners),
            smooth=False,
            color=(0.92, 0.25, 0.20, 1.0),
            shader="shaded",
            drawEdges=True,
            edgeColor=(1.0, 1.0, 1.0, 0.85),
        )
        self.addItem(imu_box)
        self._movable.append(imu_box)

        led = gl.GLMeshItem(
            meshdata=_sphere_mesh_at((-hx + 0.04, hy - 0.04, z1 + 0.005),
                                     0.022, rows=10, cols=14),
            smooth=True,
            color=(0.30, 1.0, 0.55, 1.0),
            shader="balloon",
            drawEdges=False,
        )
        self.addItem(led)
        self._movable.append(led)

        ant_pts = np.array(
            [[hx - 0.03, -hy + 0.03, z1], [hx - 0.03, -hy + 0.03, z1 + 0.11]],
            dtype=float,
        )
        antenna = gl.GLLinePlotItem(
            pos=ant_pts, color=(1.0, 1.0, 1.0, 0.9),
            width=2.2, antialias=True,
        )
        self.addItem(antenna)
        self._movable.append(antenna)

        head_triad_axes = [
            (np.array([1.1, 0.0, 0.0]), (1.0, 0.40, 0.40, 0.85)),
            (np.array([0.0, 1.1, 0.0]), (0.45, 1.0, 0.55, 0.85)),
            (np.array([0.0, 0.0, 1.25]), (0.50, 0.80, 1.0, 0.85)),
        ]
        for end, col in head_triad_axes:
            pts = np.stack([np.zeros(3), end], axis=0)
            line = gl.GLLinePlotItem(
                pos=pts, color=col, width=2.2, antialias=True,
            )
            self.addItem(line)
            self._movable.append(line)

    def apply_rotation(self, roll_deg: float, pitch_deg: float,
                       yaw_deg: float) -> None:
        """Rotate all head-attached items by the given Euler angles."""
        for item in self._movable:
            try:
                item.resetTransform()
                item.rotate(float(yaw_deg), 0, 0, 1)
                item.rotate(float(pitch_deg), 0, 1, 0)
                item.rotate(float(roll_deg), 1, 0, 0)
            except BaseException:
                pass


# ---------------------------------------------------------------------------
# Status panel (right side)
# ---------------------------------------------------------------------------

class StatusPanel(QtWidgets.QFrame):
    def __init__(self, source_text: str, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusPanel")
        self.setStyleSheet(
            """
            QFrame#StatusPanel {
                background-color: #151922;
                border: 1px solid #232a36;
                border-radius: 8px;
            }
            QLabel { color: #dfe6f1; background: transparent; }
            QLabel#title { font-weight: 600; font-size: 13pt; color: #ffffff; }
            QLabel#section { font-weight: 600; font-size: 10pt;
                             color: #7d8698; letter-spacing: 1px; }
            QLabel#value { font-family: 'Menlo', 'Consolas', monospace;
                           font-size: 13pt; color: #ffffff; }
            QLabel#dim { color: #8a92a1; font-size: 9pt; }
            """
        )
        self.setMinimumWidth(270)
        self.setMaximumWidth(340)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title = QtWidgets.QLabel("IMU Head Tracker")
        title.setObjectName("title")
        root.addWidget(title)

        self.conn_label = QtWidgets.QLabel("● connecting…")
        self.conn_label.setStyleSheet("color: #e3b14f;")
        root.addWidget(self.conn_label)

        src_section = QtWidgets.QLabel("SOURCE")
        src_section.setObjectName("section")
        root.addWidget(src_section)
        self.src_label = QtWidgets.QLabel(source_text)
        self.src_label.setObjectName("dim")
        self.src_label.setWordWrap(True)
        root.addWidget(self.src_label)

        root.addSpacing(4)
        ori_section = QtWidgets.QLabel("ORIENTATION")
        ori_section.setObjectName("section")
        root.addWidget(ori_section)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        def mk_row(row: int, text: str, color: str) -> QtWidgets.QLabel:
            tag = QtWidgets.QLabel(text)
            tag.setStyleSheet(f"color: {color}; font-weight: 600;")
            grid.addWidget(tag, row, 0)
            val = QtWidgets.QLabel("    0.0°")
            val.setObjectName("value")
            val.setAlignment(ALIGN_RIGHT | ALIGN_VCENTER)
            grid.addWidget(val, row, 1)
            return val

        self.roll_val = mk_row(0, "Roll", "#e85a5a")
        self.pitch_val = mk_row(1, "Pitch", "#6ce080")
        self.yaw_val = mk_row(2, "Yaw", "#5aa8ff")
        root.addLayout(grid)

        self.fps_label = QtWidgets.QLabel("FPS: --    dt: -- ms")
        self.fps_label.setObjectName("dim")
        root.addWidget(self.fps_label)

        root.addSpacing(4)
        hist_section = QtWidgets.QLabel("HISTORY")
        hist_section.setObjectName("section")
        root.addWidget(hist_section)

        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#0f131b")
        self.plot.showGrid(x=False, y=True, alpha=0.18)
        self.plot.setYRange(-180, 180)
        self.plot.hideAxis("bottom")
        self.plot.getAxis("left").setTextPen("#8a92a1")
        self.plot.setLabel("left", "deg", color="#8a92a1")
        self.plot.addLegend(offset=(-6, 6), labelTextSize="8pt")
        self._n = 240
        self._buf_r = np.zeros(self._n)
        self._buf_p = np.zeros(self._n)
        self._buf_y = np.zeros(self._n)
        self._wp = 0
        self._curve_r = self.plot.plot(self._buf_r,
                                       pen=pg.mkPen("#e85a5a", width=1.7),
                                       name="roll")
        self._curve_p = self.plot.plot(self._buf_p,
                                       pen=pg.mkPen("#6ce080", width=1.7),
                                       name="pitch")
        self._curve_y = self.plot.plot(self._buf_y,
                                       pen=pg.mkPen("#5aa8ff", width=1.7),
                                       name="yaw")
        root.addWidget(self.plot, stretch=1)

    def set_connected(self, text: str = "● streaming") -> None:
        self.conn_label.setText(text)
        self.conn_label.setStyleSheet("color: #6ce080;")

    def set_waiting(self, text: str = "● waiting for IMU samples…") -> None:
        self.conn_label.setText(text)
        self.conn_label.setStyleSheet("color: #e3b14f;")

    def set_offline(self, text: str) -> None:
        self.conn_label.setText(text)
        self.conn_label.setStyleSheet("color: #e85a5a;")

    def update_values(self, roll_deg: float, pitch_deg: float,
                      yaw_deg: float, fps: float, dt_ms: float) -> None:
        self.roll_val.setText(f"{roll_deg:+7.1f}°")
        self.pitch_val.setText(f"{pitch_deg:+7.1f}°")
        self.yaw_val.setText(f"{yaw_deg:+7.1f}°")
        self.fps_label.setText(f"FPS: {fps:4.1f}    dt: {dt_ms:5.1f} ms")

        i = self._wp % self._n
        self._buf_r[i] = roll_deg
        self._buf_p[i] = pitch_deg
        self._buf_y[i] = yaw_deg
        self._wp += 1
        off = self._wp % self._n
        rr = np.concatenate([self._buf_r[off:], self._buf_r[:off]])
        pp = np.concatenate([self._buf_p[off:], self._buf_p[:off]])
        yy = np.concatenate([self._buf_y[off:], self._buf_y[:off]])
        self._curve_r.setData(rr)
        self._curve_p.setData(pp)
        self._curve_y.setData(yy)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class HeadVisualizerWindow(QtWidgets.QMainWindow):
    def __init__(self, *, board_shim=None, layout: Optional[ImuLayout] = None,
                 filt: Optional[ComplementaryFilter] = None,
                 fps: int = 60, demo: bool = False,
                 invert_roll: bool = False,
                 invert_pitch: bool = False,
                 invert_yaw: bool = False):
        super().__init__()
        self.board_shim = board_shim
        self.layout_imu = layout
        self.filt = filt
        self.fps = max(10, int(fps))
        self.demo = bool(demo)
        # Axis-inversion is applied at the rendering boundary (see _apply).
        # The complementary filter state stays in the natural reference frame
        # so any external consumer (logs, downstream code, future networking)
        # still sees the raw orientation values.
        self.invert_roll = bool(invert_roll)
        self.invert_pitch = bool(invert_pitch)
        self.invert_yaw = bool(invert_yaw)
        self._last_t: Optional[float] = None
        self._last_read_ok_t: Optional[float] = None
        self._fps_ema: float = 0.0

        self.setWindowTitle("IMU Head Tracker — 3D Visualizer")
        self.resize(1180, 740)
        self.setStyleSheet("QMainWindow { background-color: #0b0e14; }")

        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        outer = QtWidgets.QHBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(10)

        self.scene = HeadScene(self)
        outer.addWidget(self.scene, stretch=1)

        src_text = layout.source if layout is not None else "demo (synthetic motion)"
        self.panel = StatusPanel(src_text, self)
        outer.addWidget(self.panel, stretch=0)

        self.panel.set_waiting()
        if self.demo:
            self.panel.set_connected("● demo mode")

        self._demo_t0 = time.perf_counter()

        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(TIMER_PRECISE)
        self.timer.timeout.connect(self._tick)
        self.timer.start(int(1000.0 / self.fps))

    def _read_imu(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.board_shim is None or self.layout_imu is None:
            return None
        data = self.board_shim.get_current_board_data(1)
        if data is None or getattr(data, "size", 0) == 0:
            return None
        latest = data[:, -1]
        try:
            acc = np.array([latest[i] for i in self.layout_imu.accel], dtype=float)
            gyr = np.array([latest[i] for i in self.layout_imu.gyro], dtype=float)
        except Exception:
            return None
        if np.any(~np.isfinite(acc)) or np.any(~np.isfinite(gyr)):
            return None
        return acc, gyr

    def _tick(self) -> None:
        now = time.perf_counter()

        if self.demo:
            t = now - self._demo_t0
            roll = 25.0 * math.sin(t * 0.8)
            pitch = 18.0 * math.sin(t * 0.55 + 1.1)
            yaw = 40.0 * math.sin(t * 0.30 + 0.3)
            if self._last_t is None:
                self._last_t = now
                return
            dt = now - self._last_t
            self._last_t = now
            self._apply(roll, pitch, yaw, dt)
            return

        imu = self._read_imu()
        if imu is None:
            if self._last_read_ok_t is None or (now - self._last_read_ok_t) > 1.0:
                self.panel.set_waiting()
            return
        acc, gyr = imu
        self._last_read_ok_t = now
        self.panel.set_connected()

        if self._last_t is None:
            self._last_t = now
            return
        dt = now - self._last_t
        self._last_t = now
        dt = max(0.002, min(0.05, dt))

        roll, pitch, yaw = self.filt.update(acc, gyr, dt)
        self._apply(math.degrees(roll), math.degrees(pitch), math.degrees(yaw), dt)

    def _apply(self, roll_deg: float, pitch_deg: float, yaw_deg: float,
               dt: float) -> None:
        # Apply per-axis sign inversion just before rendering. The values
        # shown in the status panel match the values applied to the 3D
        # head, so the displayed numbers always agree with what the user
        # sees moving on screen.
        if self.invert_roll:
            roll_deg = -roll_deg
        if self.invert_pitch:
            pitch_deg = -pitch_deg
        if self.invert_yaw:
            yaw_deg = -yaw_deg

        self.scene.apply_rotation(roll_deg, pitch_deg, yaw_deg)
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (
            0.9 * self._fps_ema + 0.1 * inst_fps
        )
        self.panel.update_values(roll_deg, pitch_deg, yaw_deg,
                                 self._fps_ema, dt * 1000.0)

    def closeEvent(self, event) -> None:
        try:
            self.timer.stop()
        except BaseException:
            pass
        if self.board_shim is not None:
            try:
                self.board_shim.stop_stream()
            except BaseException:
                pass
            try:
                self.board_shim.release_session()
            except BaseException:
                pass
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _connect_board(serial_port: str):
    """Return (board_shim, layout) or (None, error_string)."""
    try:
        from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    except ImportError:
        return None, ("BrainFlow is not installed. "
                      "Install it with:  pip install brainflow")

    params = BrainFlowInputParams()
    params.serial_port = serial_port

    try:
        board = BoardShim(BoardIds.NEUROPAWN_KNIGHT_BOARD_IMU.value, params)
    except BaseException as e:
        return None, f"Unable to construct BoardShim: {type(e).__name__}: {e}"

    try:
        board.prepare_session()
    except BaseException as e:
        return None, (f"prepare_session() failed on {serial_port}: "
                      f"{type(e).__name__}: {e}. "
                      "Is the board connected and the port correct?")

    try:
        board.start_stream(450_000)
    except BaseException as e:
        try:
            board.release_session()
        except BaseException:
            pass
        return None, f"start_stream() failed: {type(e).__name__}: {e}"

    layout = resolve_imu_layout(board)
    if layout is None:
        try:
            board.stop_stream()
            board.release_session()
        except BaseException:
            pass
        return None, ("This board does not expose IMU channels via BrainFlow. "
                      "Neither get_accel_channels()/get_gyro_channels() nor a "
                      "recognized get_other_channels() layout was found.")

    return board, layout


def main() -> int:
    ap = argparse.ArgumentParser(
        description="IMU → realistic 3D head visualizer (Knight Board)."
    )
    ap.add_argument("--serial", default=DEFAULT_SERIAL,
                    help="Serial port of the Knight Board.")
    ap.add_argument("--fps", type=int, default=60, help="Viewer update rate.")
    ap.add_argument("--alpha", type=float, default=0.98,
                    help="Complementary filter gyro weight (0..1).")
    ap.add_argument("--gyro-units", choices=["auto", "deg", "rad"], default="auto",
                    help="Units reported by the gyroscope.")
    ap.add_argument("--demo", action="store_true",
                    help="Animate synthetic motion (no hardware required).")
    ap.add_argument("--invert-yaw", action="store_true",
                    help="Flip the yaw direction at the rendering step "
                         "(use this when the on-screen head rotates the "
                         "opposite way to the physical helmet).")
    ap.add_argument("--invert-roll", action="store_true",
                    help="Flip the roll direction at the rendering step "
                         "(debug aid; off by default).")
    ap.add_argument("--invert-pitch", action="store_true",
                    help="Flip the pitch direction at the rendering step "
                         "(debug aid; off by default).")
    args = ap.parse_args()

    app = QtWidgets.QApplication(sys.argv)

    if args.demo:
        win = HeadVisualizerWindow(
            fps=args.fps,
            demo=True,
            invert_roll=args.invert_roll,
            invert_pitch=args.invert_pitch,
            invert_yaw=args.invert_yaw,
        )
        win.show()
        return _qt_exec(app)

    board, layout_or_err = _connect_board(args.serial)
    if board is None:
        print(f"[imu_head_visualizer] {layout_or_err}")
        print("[imu_head_visualizer] Exiting cleanly. (Use --demo to preview "
              "the visualization without hardware.)")
        return 0 if isinstance(layout_or_err, str) and "does not expose" in layout_or_err else 1

    layout = layout_or_err
    print(f"[imu_head_visualizer] Streaming from {args.serial}")
    print(f"[imu_head_visualizer] IMU channels resolved via: {layout.source}")
    print(f"[imu_head_visualizer]   accel row indices = {layout.accel}")
    print(f"[imu_head_visualizer]   gyro  row indices = {layout.gyro}")

    time.sleep(0.8)

    filt = ComplementaryFilter(alpha=args.alpha, gyro_units=args.gyro_units)
    win = HeadVisualizerWindow(
        board_shim=board,
        layout=layout,
        filt=filt,
        fps=args.fps,
        demo=False,
        invert_roll=args.invert_roll,
        invert_pitch=args.invert_pitch,
        invert_yaw=args.invert_yaw,
    )
    win.show()
    return _qt_exec(app)


if __name__ == "__main__":
    sys.exit(main())

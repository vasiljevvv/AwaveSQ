"""Qt Quick 3D vehicle viewport used by the DSP editor."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QVector3D
from PySide6.QtQuick import QQuickView
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class Vehicle3DView(QWidget):
    """Embeddable viewport loading a ready-made glTF vehicle asset."""

    speaker_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("vehicle3DView")
        self.setMinimumSize(420, 470)
        self._speaker_anchor_values: list[dict[str, object]] = []
        self._quick_view = QQuickView()
        self._quick_view.setObjectName("vehicle3DQuickWindow")
        self._quick_view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
        self._quick_container = QWidget.createWindowContainer(self._quick_view, self)
        self._quick_container.setObjectName("vehicle3DQuickContainer")
        self._quick_container.setMinimumSize(420, 470)
        self._error_label = QLabel(self)
        self._error_label.setObjectName("vehicle3DError")
        self._error_label.setWordWrap(True)
        self._error_label.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._quick_container)
        layout.addWidget(self._error_label)

        scene_path = Path(__file__).with_name("qml") / "VehicleScene.qml"
        self._quick_view.statusChanged.connect(self._handle_status)
        self._quick_view.setSource(QUrl.fromLocalFile(str(scene_path)))
        self._handle_status(self._quick_view.status())

    @property
    def quick_view(self) -> QQuickView:
        return self._quick_view

    @property
    def load_status(self) -> str:
        root = self._quick_view.rootObject()
        return str(root.property("vehicleLoadStatus")) if root is not None else "scene-error"

    @property
    def load_error(self) -> str:
        root = self._quick_view.rootObject()
        return str(root.property("vehicleLoadError")) if root is not None else "QML scene is unavailable"

    def set_vehicle_model(self, model_path: str | Path) -> None:
        """Load a local, ready-made GLB/GLTF asset."""
        path = Path(model_path).expanduser().resolve()
        if path.suffix.casefold() not in {".glb", ".gltf"}:
            raise ValueError("Vehicle model must be a .glb or .gltf file.")
        if not path.is_file():
            raise FileNotFoundError(path)
        root = self._require_root_object()
        root.setProperty("vehicleModelUrl", QUrl.fromLocalFile(str(path)).toString())

    def set_speaker_anchors(
        self,
        anchors: Iterable[tuple[str, tuple[float, float, float]]],
    ) -> None:
        self._speaker_anchor_values = [
            {"id": speaker_id, "position": QVector3D(x, y, z), "enabled": True}
            for speaker_id, (x, y, z) in anchors
        ]
        self._require_root_object().setProperty("speakerAnchors", self._speaker_anchor_values)

    def set_rows(self, rows: Iterable[Any]) -> None:
        """Reflect enabled speaker slots in the 3D marker layer."""
        enabled_slots = {
            f"{row.position.value}_{row.side.value}": bool(row.enabled.isChecked())
            for row in rows
        }
        if "trunk_center" in enabled_slots:
            enabled_slots["trunk_subwoofer"] = enabled_slots.pop("trunk_center")
        self._speaker_anchor_values = [
            {**anchor, "enabled": enabled_slots.get(str(anchor["id"]), False)}
            for anchor in self._speaker_anchor_values
        ]
        self._require_root_object().setProperty("speakerAnchors", self._speaker_anchor_values)

    def set_selected_speaker(self, speaker_id: str | None) -> None:
        self._require_root_object().setProperty("selectedSpeakerId", speaker_id or "")

    def zoom_by(self, factor: float) -> None:
        if factor <= 0:
            raise ValueError("Zoom factor must be positive.")
        root = self._require_root_object()
        root.setProperty("zoomFactor", min(1.8, max(0.65, root.property("zoomFactor") * factor)))

    def reset_view(self) -> None:
        root = self._require_root_object()
        root.setProperty("cameraYaw", 42.0)
        root.setProperty("cameraPitch", 23.0)
        root.setProperty("zoomFactor", 1.0)

    def _require_root_object(self):
        root = self._quick_view.rootObject()
        if root is None:
            details = "\n".join(error.toString() for error in self._quick_view.errors())
            raise RuntimeError(f"Qt Quick 3D scene is not ready. {details}")
        return root

    def _handle_status(self, status: QQuickView.Status) -> None:
        if status == QQuickView.Status.Error:
            details = "\n".join(error.toString() for error in self._quick_view.errors())
            self._error_label.setText(f"Не удалось загрузить 3D-сцену: {details}")
            self._error_label.show()
        elif status == QQuickView.Status.Ready:
            root = self._quick_view.rootObject()
            if root is not None and not getattr(self, "_signal_connected", False):
                root.speakerActivated.connect(self.speaker_selected)
                self._signal_connected = True
            self._error_label.hide()

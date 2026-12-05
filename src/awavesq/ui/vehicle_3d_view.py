"""Qt Quick 3D vehicle viewport used by the DSP editor."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QVector3D
from PySide6.QtQuickWidgets import QQuickWidget
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class Vehicle3DView(QWidget):
    """Embeddable Qt Quick 3D viewport loading a ready-made glTF vehicle asset.

    RuntimeLoader consumes the original GLB/GLTF file directly. No Blender
    conversion, procedural body generation, or geometry rewriting is required.
    Speaker anchors remain in the asset-local coordinate system.
    """

    speaker_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("vehicle3DView")
        self._quick_view = QQuickWidget(self)
        self._quick_view.setObjectName("vehicle3DQuickWidget")
        self._quick_view.setResizeMode(QQuickWidget.ResizeMode.SizeRootObjectToView)
        self._error_label = QLabel(self)
        self._error_label.setObjectName("vehicle3DError")
        self._error_label.setWordWrap(True)
        self._error_label.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._quick_view)
        layout.addWidget(self._error_label)

        scene_path = Path(__file__).with_name("qml") / "VehicleScene.qml"
        self._quick_view.statusChanged.connect(self._handle_status)
        self._quick_view.setSource(QUrl.fromLocalFile(str(scene_path)))
        self._handle_status(self._quick_view.status())

    @property
    def quick_view(self) -> QQuickWidget:
        """Expose the underlying view for focused UI diagnostics and tests."""
        return self._quick_view

    def set_vehicle_model(self, model_path: str | Path) -> None:
        """Load a local ready-made GLB/GLTF asset into the scene."""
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
        """Set stable speaker IDs and asset-local XYZ coordinates."""
        values = [
            {"id": speaker_id, "position": QVector3D(x, y, z)}
            for speaker_id, (x, y, z) in anchors
        ]
        root = self._require_root_object()
        root.setProperty("speakerAnchors", values)

    def set_selected_speaker(self, speaker_id: str | None) -> None:
        root = self._require_root_object()
        root.setProperty("selectedSpeakerId", speaker_id or "")

    def _require_root_object(self):
        root = self._quick_view.rootObject()
        if root is None:
            details = "\n".join(error.toString() for error in self._quick_view.errors())
            raise RuntimeError(f"Qt Quick 3D scene is not ready. {details}")
        return root

    def _handle_status(self, status: QQuickWidget.Status) -> None:
        if status == QQuickWidget.Status.Error:
            details = "\n".join(error.toString() for error in self._quick_view.errors())
            self._error_label.setText(f"Не удалось загрузить 3D-сцену: {details}")
            self._error_label.show()
        elif status == QQuickWidget.Status.Ready:
            root = self._quick_view.rootObject()
            if root is not None:
                root.speakerActivated.connect(self.speaker_selected)
            self._error_label.hide()

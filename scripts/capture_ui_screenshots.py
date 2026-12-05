"""Capture deterministic screenshots of the real AwaveSQ desktop UI.

The Qt smoke tests use the offscreen platform. Screenshot capture overrides that
with the native Windows platform so Qt Quick 3D can create a graphics context.
Both the production PySide6 workspace and the separate QML prototype are captured
from their actual Qt widgets; screenshots are not hand-drawn mockups.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QUrl  # noqa: E402
from PySide6.QtGui import QFont, QPainter  # noqa: E402
from PySide6.QtQuickWidgets import QQuickWidget  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from awavesq.domain.project import Project, ProjectTargetCurve  # noqa: E402
from awavesq.domain.system_configuration import (  # noqa: E402
    AcousticCrossover,
    CrossoverAlignment,
    CrossoverKind,
    SpeakerPosition,
    SpeakerSide,
    SpeakerType,
    SystemConfiguration,
    VehicleSpeaker,
)
from awavesq.infrastructure.project_storage import ProjectArchiveStorage  # noqa: E402
from awavesq.ui.main_window import AwaveSQMainWindow, SystemConfigurationDialog  # noqa: E402


def capture(window, destination: Path) -> None:
    """Render a real Qt widget and save it as a PNG."""
    QApplication.processEvents()
    pixmap = window.grab()
    if pixmap.isNull() or not pixmap.save(str(destination), "PNG"):
        raise RuntimeError(f"Could not capture UI screenshot: {destination}")
    if destination.stat().st_size < 10_000:
        raise RuntimeError(f"Screenshot unexpectedly small: {destination}")


def _sampled_color_count(image) -> int:
    if image.isNull() or image.width() < 32 or image.height() < 32:
        return 0
    return len({
        image.pixel(x, y)
        for y in range(0, image.height(), max(1, image.height() // 32))
        for x in range(0, image.width(), max(1, image.width() // 32))
    })


def wait_for_quick_render(view, *, minimum_colors: int = 16, timeout: float = 8.0):
    """Trigger QQuickWidget's documented offscreen render and wait for visible content."""
    quick_view = view.quick_view
    quick_window = quick_view.quickWindow()
    if quick_window is None:
        raise RuntimeError("The vehicle QQuickWidget has no offscreen QQuickWindow.")
    deadline = time.monotonic() + timeout
    image = None
    colors = 0
    attempts = 0
    while time.monotonic() < deadline:
        quick_view.update()
        QApplication.processEvents()
        # QQuickWidget owns an offscreen QQuickWindow. Its documented capture API
        # renders a frame synchronously; frameSwapped/isExposed are not valid
        # readiness gates for this offscreen window.
        image = quick_view.grabFramebuffer()
        attempts += 1
        colors = _sampled_color_count(image)
        if colors >= minimum_colors:
            break
        time.sleep(0.05)
    print(
        "Qt Quick offscreen-render diagnostics: "
        f"attempts={attempts}, colors={colors}, "
        f"quick_window_created={quick_window is not None}, "
        f"visible={quick_view.isVisible()}, "
        f"size={quick_view.width()}x{quick_view.height()}, "
        f"offscreen_window_exposed={quick_window.isExposed()}"
    )
    return image, colors


def assert_vehicle_view_is_rendered(view) -> None:
    """Reject screenshots where the Quick 3D viewport is only a blank background."""
    image, colors = wait_for_quick_render(view)
    if image is None or image.isNull() or image.width() < 32 or image.height() < 32:
        raise RuntimeError("The Qt Quick 3D viewport could not be captured.")
    if colors < 16:
        raise RuntimeError(
            "The Qt Quick 3D viewport appears blank after explicit offscreen renders: "
            f"only {colors} sampled colors, framebuffer={image.width()}x{image.height()}."
        )
    print(f"Qt Quick 3D viewport rendered ({colors} sampled colors).")

def capture_vehicle_dialog(window, destination: Path) -> None:
    """Capture the dialog and composite the explicit Qt Quick framebuffer."""
    framebuffer, colors = wait_for_quick_render(window.vehicle)
    if colors < 16:
        raise RuntimeError(f"Vehicle framebuffer is blank ({colors} sampled colors).")
    QApplication.processEvents()
    pixmap = window.grab()
    if pixmap.isNull() or framebuffer.isNull():
        raise RuntimeError("Could not capture the vehicle dialog or Quick 3D framebuffer.")
    painter = QPainter(pixmap)
    painter.drawImage(window.vehicle.quick_view.mapTo(window, window.vehicle.quick_view.rect().topLeft()), framebuffer)
    painter.end()
    if not pixmap.save(str(destination), "PNG") or destination.stat().st_size < 10_000:
        raise RuntimeError(f"Could not capture vehicle UI screenshot: {destination}")


def capture_qml_workspace(destination: Path) -> None:
    """Capture the next-generation QML shell independently of the legacy app."""
    qml_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "awavesq"
        / "ui"
        / "qml"
        / "WorkspaceShell.qml"
    )
    view = QQuickWidget()
    view.setObjectName("qmlWorkspaceScreenshot")
    view.setResizeMode(QQuickWidget.ResizeMode.SizeRootObjectToView)
    view.resize(1600, 1000)
    view.setSource(QUrl.fromLocalFile(str(qml_path)))
    if view.status() == QQuickWidget.Status.Error:
        details = "\\n".join(error.toString() for error in view.errors())
        raise RuntimeError(f"Could not load QML workspace shell: {details}")
    view.show()
    QApplication.processEvents()
    capture(view, destination)
    view.close()


def configured_demo_project() -> Project:
    """Build deterministic, clearly synthetic data for the DSP workspace capture."""
    target_id = str(uuid4())
    target = ProjectTargetCurve(
        target_curve_id=target_id,
        name="Demonstration target",
        frequencies_hz=(20.0, 40.0, 80.0, 200.0, 1000.0, 10000.0, 20000.0),
        levels_db=(5.0, 4.0, 2.0, 1.0, 0.0, -2.0, -3.0),
    )
    speakers = (
        VehicleSpeaker(
            speaker_id=str(uuid4()),
            name="Front left midbass",
            position=SpeakerPosition.FRONT_DOOR,
            side=SpeakerSide.LEFT,
            speaker_type=SpeakerType.MIDBASS,
            dsp_channel_ids=(3,),
            acoustic_hpf=AcousticCrossover(
                CrossoverKind.HIGH_PASS, 70.0, CrossoverAlignment.LINKWITZ_RILEY, 24
            ),
            acoustic_lpf=AcousticCrossover(
                CrossoverKind.LOW_PASS, 400.0, CrossoverAlignment.LINKWITZ_RILEY, 24
            ),
        ),
        VehicleSpeaker(
            speaker_id=str(uuid4()),
            name="Front right midbass",
            position=SpeakerPosition.FRONT_DOOR,
            side=SpeakerSide.RIGHT,
            speaker_type=SpeakerType.MIDBASS,
            dsp_channel_ids=(4,),
            acoustic_hpf=AcousticCrossover(
                CrossoverKind.HIGH_PASS, 70.0, CrossoverAlignment.LINKWITZ_RILEY, 24
            ),
            acoustic_lpf=AcousticCrossover(
                CrossoverKind.LOW_PASS, 400.0, CrossoverAlignment.LINKWITZ_RILEY, 24
            ),
        ),
        VehicleSpeaker(
            speaker_id=str(uuid4()),
            name="Subwoofer",
            position=SpeakerPosition.TRUNK,
            side=SpeakerSide.CENTER,
            speaker_type=SpeakerType.SUBWOOFER,
            dsp_channel_ids=(7, 8),
            acoustic_lpf=AcousticCrossover(
                CrossoverKind.LOW_PASS, 70.0, CrossoverAlignment.LINKWITZ_RILEY, 24
            ),
        ),
    )
    return Project(
        name="DSP workspace preview (synthetic)",
        target_curves=(target,),
        system_configuration=SystemConfiguration(
            dsp_channel_count=8,
            speakers=speakers,
            target_curve_id=target_id,
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/awavesq-ui"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    application = QApplication.instance() or QApplication(["AwaveSQ screenshot capture"])
    application.setApplicationName("AwaveSQ")
    from awavesq.ui.theme import resolve_ui_font_family

    selected_family = resolve_ui_font_family()
    application.setFont(QFont(selected_family, 10))
    print(f"Screenshot font: {selected_family} (Cyrillic coverage verified)")
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window.resize(1600, 1000)
    window.show()
    QApplication.processEvents()

    captures = (
        ("01-overview.png", 0, "empty"),
        ("02-measurements-mmm-preflight.png", 1, "mmm"),
        ("03-measurements-sweep-preflight.png", 1, "sweep"),
        ("04-analysis.png", 2, "empty"),
    )
    try:
        for filename, page_index, mode in captures:
            window.navigation.setCurrentRow(page_index)
            if mode in {"mmm", "sweep"}:
                window.measurement_mode_combo.setCurrentIndex(
                    window.measurement_mode_combo.findData(mode)
                )
            QApplication.processEvents()
            capture(window, args.output_dir / filename)

        window._set_project(configured_demo_project(), {}, None)
        window.navigation.setCurrentRow(5)
        QApplication.processEvents()
        capture(window, args.output_dir / "05-dsp-configuration.png")

        vehicle_dialog = SystemConfigurationDialog()
        vehicle_dialog.resize(1500, 960)
        vehicle_dialog.show()
        QApplication.processEvents()
        packaged_vehicle = (
            Path(__file__).resolve().parents[1]
            / "src" / "awavesq" / "assets" / "vehicle" / "awavesq_suv.glb"
        )
        if packaged_vehicle.is_file():
            deadline = time.monotonic() + 25.0
            while vehicle_dialog.vehicle.load_status == "loading" and time.monotonic() < deadline:
                QApplication.processEvents()
                time.sleep(0.05)
            if vehicle_dialog.vehicle.load_status != "success":
                raise RuntimeError(
                    "The prepared SUV GLB did not load in Qt Quick 3D: "
                    f"{vehicle_dialog.vehicle.load_error}"
                )
            print("Qt Quick 3D RuntimeLoader accepted the prepared SUV GLB.")
        assert_vehicle_view_is_rendered(vehicle_dialog.vehicle)
        capture_vehicle_dialog(vehicle_dialog, args.output_dir / "06-vehicle-speaker-map.png")
        vehicle_dialog.close()

        capture_qml_workspace(args.output_dir / "07-qml-workspace-prototype.png")
    finally:
        window.close()
        QApplication.processEvents()

    expected = 7
    produced = sorted(args.output_dir.glob("*.png"))
    if len(produced) != expected:
        raise RuntimeError(f"Expected {expected} screenshots, found {len(produced)}.")
    for screenshot in produced:
        print(f"Captured {screenshot} ({screenshot.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

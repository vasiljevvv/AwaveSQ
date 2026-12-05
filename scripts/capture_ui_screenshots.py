"""Capture deterministic screenshots of the real AwaveSQ PySide6 desktop UI.

This script runs on the Windows CI runner with the offscreen Qt platform. It
instantiates the production main window and captures the actual widgets; it
does not draw mockups or replace application screens with hand-built images.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFont  # noqa: E402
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
from awavesq.ui.reference_alignment_app import ReferenceAlignmentWindow  # noqa: E402


def capture(window: AwaveSQMainWindow, destination: Path) -> None:
    """Render the currently selected production page and save the full window."""
    QApplication.processEvents()
    pixmap = window.grab()
    if pixmap.isNull() or not pixmap.save(str(destination), "PNG"):
        raise RuntimeError(f"Could not capture UI screenshot: {destination}")
    if destination.stat().st_size < 10_000:
        raise RuntimeError(f"Screenshot unexpectedly small: {destination}")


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
        capture(vehicle_dialog, args.output_dir / "06-vehicle-speaker-map.png")
        vehicle_dialog.close()

        class EmptyAudioBackend:
            def list_microphones(self):
                return ()

            def list_outputs(self):
                return ()

        alignment_window = ReferenceAlignmentWindow(EmptyAudioBackend(), EmptyAudioBackend())
        alignment_window.resize(1600, 1000)
        alignment_window.show()
        deadline = time.monotonic() + 5.0
        while alignment_window._busy and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()
        if alignment_window._busy:
            raise RuntimeError("Awave Align device discovery did not finish during screenshot capture.")
        capture(alignment_window, args.output_dir / "07-awave-align.png")
        alignment_window.close()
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

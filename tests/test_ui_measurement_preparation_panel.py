from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from awavesq.application.use_cases.measurement_preparation import MeasurementMode
from awavesq.ui.measurement_preparation_panel import MeasurementPreparationPanel


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_mmm_panel_requires_and_describes_spatial_microphone_motion(application):
    panel = MeasurementPreparationPanel()
    assert panel.mode is MeasurementMode.MMM
    assert "пространственное измерение" in panel.heading.text()
    instruction = panel.instruction.text().casefold()
    assert "перемещайте" in instruction
    assert "рукой" in instruction
    assert "вокруг головы" in instruction
    assert "неподвижная точка" in instruction
    assert "обязательно" in instruction

    panel.physical_confirmation.setChecked(True)
    assert panel.preparation.checks.mmm_movement_procedure_confirmed
    assert "Физическая подготовка: подтверждена" in panel.readiness.text()
    assert "общих замечаний:" in panel.readiness.text().casefold()
    assert "общие проверки ещё не пройдены" in panel.readiness.toolTip().casefold()
    assert "измерение запускается отдельно" in panel.readiness.toolTip().casefold()
    assert "запуск измерения доступен отдельно" in panel.readiness.text().casefold()
    panel.close()


def test_sweep_panel_requires_fixed_microphone_and_warns_on_motion(application):
    panel = MeasurementPreparationPanel()
    panel.set_mode(MeasurementMode.SWEEP)

    assert panel.mode is MeasurementMode.SWEEP
    assert "фиксированной точке" in panel.heading.text()
    assert "штативе" in panel.instruction.text().casefold()
    assert "не перемещайте" in panel.instruction.text().casefold()
    assert "повторите" in panel.instruction.text().casefold()

    panel.physical_confirmation.setChecked(True)
    assert panel.preparation.checks.sweep_microphone_fixed_confirmed
    assert not panel.preparation.checks.mmm_movement_procedure_confirmed
    panel.close()


def test_switching_modes_resets_physical_confirmation(application):
    panel = MeasurementPreparationPanel()
    panel.physical_confirmation.setChecked(True)
    assert panel.preparation.checks.mmm_movement_procedure_confirmed

    panel.set_mode(MeasurementMode.SWEEP)
    assert not panel.physical_confirmation.isChecked()
    assert not panel.preparation.checks.mmm_movement_procedure_confirmed
    assert not panel.preparation.checks.sweep_microphone_fixed_confirmed

    panel.set_mode(MeasurementMode.MMM)
    assert not panel.physical_confirmation.isChecked()
    panel.close()


def test_environment_updates_do_not_fabricate_routing_or_noise_preflight(application):
    panel = MeasurementPreparationPanel()
    panel.set_environment(
        usb_microphone_selected=True,
        calibration_verified=True,
    )
    checks = panel.preparation.checks
    assert checks.usb_microphone_selected
    assert checks.calibration_verified
    assert not checks.output_routing_verified
    assert not checks.ambient_noise_preflight_passed
    assert not panel.preparation.checks.is_ready
    panel.close()



def test_acoustic_preflight_must_pass_before_operator_can_confirm_routing(application):
    panel = MeasurementPreparationPanel()
    assert not panel.routing_confirmation.isEnabled()
    assert not panel.preparation.checks.ambient_noise_preflight_passed
    assert not panel.preparation.checks.output_routing_verified

    panel.set_acoustic_preflight(True, "SNR test passed on L/R.")
    assert panel.routing_confirmation.isEnabled()
    assert panel.preparation.checks.ambient_noise_preflight_passed
    assert not panel.preparation.checks.output_routing_verified

    panel.routing_confirmation.setChecked(True)
    assert panel.preparation.checks.output_routing_verified
    panel.close()


def test_invalidating_acoustic_preflight_clears_noise_and_route_confirmations(application):
    panel = MeasurementPreparationPanel()
    panel.set_acoustic_preflight(True, "SNR test passed.")
    panel.routing_confirmation.setChecked(True)
    assert panel.preparation.checks.is_ready is False

    panel.invalidate_acoustic_preflight()
    assert not panel.routing_confirmation.isEnabled()
    assert not panel.routing_confirmation.isChecked()
    assert not panel.preparation.checks.ambient_noise_preflight_passed
    assert not panel.preparation.checks.output_routing_verified
    panel.close()



def test_environment_refresh_cannot_fabricate_acoustic_or_routing_success(application):
    panel = MeasurementPreparationPanel()
    with pytest.raises(ValueError, match="acoustic probe"):
        panel.set_environment(
            usb_microphone_selected=True,
            calibration_verified=True,
            output_routing_verified=True,
        )
    with pytest.raises(ValueError, match="acoustic preflight"):
        panel.set_environment(
            usb_microphone_selected=True,
            calibration_verified=True,
            ambient_noise_preflight_passed=True,
        )
    panel.close()



def test_format_compatibility_must_be_verified_and_is_invalidated(application):
    panel = MeasurementPreparationPanel()
    assert not panel.preparation.checks.format_compatibility_verified

    panel.set_format_compatibility(True)
    assert panel.preparation.checks.format_compatibility_verified

    panel.invalidate_format_compatibility()
    assert not panel.preparation.checks.format_compatibility_verified
    panel.close()

from __future__ import annotations

import pytest

from awavesq.application.use_cases.measurement_preparation import (
    MeasurementMode,
    MeasurementPreparation,
    PreparationChecks,
)


def complete_common(preparation: MeasurementPreparation) -> MeasurementPreparation:
    for field in (
        "usb_microphone_selected",
        "calibration_verified",
        "format_compatibility_verified",
        "output_routing_verified",
        "ambient_noise_preflight_passed",
    ):
        preparation = preparation.confirm(field)
    return preparation


def test_mmm_requires_spatial_microphone_movement_confirmation() -> None:
    preparation = complete_common(MeasurementPreparation.start(MeasurementMode.MMM))
    assert not preparation.checks.is_ready
    assert "перемещение микрофона" in " ".join(preparation.checks.missing_requirements)
    preparation = preparation.confirm("mmm_movement_procedure_confirmed")
    assert preparation.checks.is_ready
    preparation.require_ready()


def test_sweep_requires_fixed_microphone_confirmation() -> None:
    preparation = complete_common(MeasurementPreparation.start(MeasurementMode.SWEEP))
    assert not preparation.checks.is_ready
    assert "жёстко закреплён" in " ".join(preparation.checks.missing_requirements)
    preparation = preparation.confirm("sweep_microphone_fixed_confirmed")
    assert preparation.checks.is_ready
    preparation.require_ready()


def test_switching_modes_discards_previous_readiness() -> None:
    mmm = complete_common(MeasurementPreparation.start(MeasurementMode.MMM))
    mmm = mmm.confirm("mmm_movement_procedure_confirmed")
    assert mmm.checks.is_ready

    sweep = mmm.switch_mode(MeasurementMode.SWEEP)
    assert not sweep.checks.is_ready
    assert sweep.checks.mode is MeasurementMode.SWEEP
    assert not sweep.checks.usb_microphone_selected
    assert not sweep.checks.mmm_movement_procedure_confirmed
    assert not sweep.checks.sweep_microphone_fixed_confirmed


def test_mode_specific_confirmations_cannot_be_reused() -> None:
    with pytest.raises(ValueError, match="not valid for Sweep"):
        PreparationChecks(
            mode=MeasurementMode.SWEEP,
            mmm_movement_procedure_confirmed=True,
        )
    with pytest.raises(ValueError, match="not valid for MMM"):
        PreparationChecks(
            mode=MeasurementMode.MMM,
            sweep_microphone_fixed_confirmed=True,
        )


def test_incomplete_preparation_blocks_start() -> None:
    with pytest.raises(RuntimeError, match="preparation incomplete"):
        MeasurementPreparation.start(MeasurementMode.SWEEP).require_ready()


def test_only_mode_applicable_boolean_checks_can_be_changed() -> None:
    preparation = MeasurementPreparation.start(MeasurementMode.MMM)
    with pytest.raises(ValueError, match="Unknown or inapplicable"):
        preparation.confirm("sweep_microphone_fixed_confirmed")
    with pytest.raises(TypeError, match="must be bool"):
        preparation.confirm("usb_microphone_selected", 1)  # type: ignore[arg-type]



def test_incomplete_format_compatibility_blocks_preparation() -> None:
    preparation = MeasurementPreparation.start(MeasurementMode.MMM)
    for field in (
        "usb_microphone_selected",
        "calibration_verified",
        "output_routing_verified",
        "ambient_noise_preflight_passed",
        "mmm_movement_procedure_confirmed",
    ):
        preparation = preparation.confirm(field)
    assert not preparation.checks.is_ready
    assert "частота дискретизации" in " ".join(preparation.checks.missing_requirements)
    preparation = preparation.confirm("format_compatibility_verified")
    assert preparation.checks.is_ready

"""Mode-specific preparation gates for spatial MMM and fixed-position Sweep.

This module contains workflow policy only; it does not attempt to detect physical
microphone motion. The operator must explicitly confirm the physical setup.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum


class MeasurementMode(StrEnum):
    MMM = "mmm"
    SWEEP = "sweep"


@dataclass(frozen=True, slots=True)
class PreparationChecks:
    """Explicit operator confirmations for one selected measurement mode."""

    mode: MeasurementMode
    usb_microphone_selected: bool = False
    calibration_verified: bool = False
    format_compatibility_verified: bool = False
    output_routing_verified: bool = False
    ambient_noise_preflight_passed: bool = False
    mmm_movement_procedure_confirmed: bool = False
    sweep_microphone_fixed_confirmed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.mode, MeasurementMode):
            raise TypeError("mode must be a MeasurementMode.")
        for name in (
            "usb_microphone_selected",
            "calibration_verified",
            "format_compatibility_verified",
            "output_routing_verified",
            "ambient_noise_preflight_passed",
            "mmm_movement_procedure_confirmed",
            "sweep_microphone_fixed_confirmed",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool.")
        if self.mode is MeasurementMode.MMM and self.sweep_microphone_fixed_confirmed:
            raise ValueError("Sweep microphone fixation confirmation is not valid for MMM.")
        if self.mode is MeasurementMode.SWEEP and self.mmm_movement_procedure_confirmed:
            raise ValueError("MMM microphone movement confirmation is not valid for Sweep.")

    @property
    def missing_requirements(self) -> tuple[str, ...]:
        missing: list[str] = []
        common = (
            ("usb_microphone_selected", "Выбран USB-микрофон"),
            ("calibration_verified", "Проверена калибровка и ориентация микрофона"),
            ("format_compatibility_verified", "Проверены частота дискретизации и канальная конфигурация режима"),
            ("output_routing_verified", "Проверена маршрутизация выходного сигнала"),
            ("ambient_noise_preflight_passed", "Пройдена проверка фонового шума"),
        )
        for field, label in common:
            if not getattr(self, field):
                missing.append(label)
        if self.mode is MeasurementMode.MMM:
            if not self.mmm_movement_procedure_confirmed:
                missing.append("Подтверждено перемещение микрофона в зоне головы слушателя")
        elif not self.sweep_microphone_fixed_confirmed:
            missing.append(
                "Микрофон жёстко закреплён в точке прослушивания и не будет перемещаться"
            )
        return tuple(missing)

    @property
    def is_ready(self) -> bool:
        return not self.missing_requirements

    def with_check(self, field: str, checked: bool) -> PreparationChecks:
        """Return a new checklist with one supported confirmation changed."""
        common = {
            "usb_microphone_selected",
            "calibration_verified",
            "format_compatibility_verified",
            "output_routing_verified",
            "ambient_noise_preflight_passed",
        }
        mode_specific = (
            {"mmm_movement_procedure_confirmed"}
            if self.mode is MeasurementMode.MMM
            else {"sweep_microphone_fixed_confirmed"}
        )
        if field not in common | mode_specific:
            raise ValueError(f"Unknown or inapplicable preparation check for {self.mode.value}: {field}")
        if not isinstance(checked, bool):
            raise TypeError("checked must be bool.")
        return replace(self, **{field: checked})


@dataclass(frozen=True, slots=True)
class MeasurementPreparation:
    """A mode selection owns a fresh checklist; readiness never crosses modes."""

    checks: PreparationChecks

    @classmethod
    def start(cls, mode: MeasurementMode) -> MeasurementPreparation:
        return cls(PreparationChecks(mode=mode))

    def switch_mode(self, mode: MeasurementMode) -> MeasurementPreparation:
        if not isinstance(mode, MeasurementMode):
            raise TypeError("mode must be a MeasurementMode.")
        if mode is self.checks.mode:
            return self
        return MeasurementPreparation.start(mode)

    def confirm(self, field: str, checked: bool = True) -> MeasurementPreparation:
        return MeasurementPreparation(self.checks.with_check(field, checked))

    def require_ready(self) -> None:
        if not self.checks.is_ready:
            details = "; ".join(self.checks.missing_requirements)
            raise RuntimeError(
                f"{self.checks.mode.value.upper()} preparation incomplete: {details}"
            )

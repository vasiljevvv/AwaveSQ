"""Application workflow for phase-aligning and summing an adjacent driver pair."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

from awavesq.core.sweep import (
    PhaseAlignment,
    SweepAnalysis,
    SweepSumResponse,
    calculate_phase_alignment,
    coherent_sum_crossover_pair,
    phase_at_frequency,
)
from awavesq.domain.dsp import AWAVE_A10D_CAPABILITIES


@dataclass(frozen=True, slots=True)
class CrossoverPairAnalysis:
    """Phase-alignment recommendation and predicted complex acoustic sum."""

    reference_channel_id: str
    measured_channel_id: str
    crossover_frequency_hz: float
    alignment: PhaseAlignment
    summed_response: SweepSumResponse


class AnalyzeCrossoverPair:
    """Estimate a phase-cycle-consistent relative delay and evaluate pair summation.

    The reference and measured analyses must share the same acoustic timing
    reference. The arrival-time difference is used to select the physically
    nearest 2*pi phase-cycle solution. The returned signed delay is applied
    to the reference when positive, or to the measured channel when negative.
    """

    def execute(
        self,
        analyses: dict[str, SweepAnalysis],
        *,
        reference_channel_id: str,
        measured_channel_id: str,
        crossover_frequency_hz: float,
        octave_width: float = 1.0,
        points: int = 512,
        gains_db: dict[str, float] | None = None,
        polarity_inverted: dict[str, bool] | None = None,
        phase_rotation_deg: dict[str, float] | None = None,
        current_delays_ms: dict[str, float] | None = None,
    ) -> CrossoverPairAnalysis:
        if not isinstance(analyses, dict):
            raise TypeError("analyses must be a mapping of channel IDs to SweepAnalysis.")
        if not isinstance(reference_channel_id, str) or not reference_channel_id.strip():
            raise ValueError("reference_channel_id must be a non-empty string.")
        if not isinstance(measured_channel_id, str) or not measured_channel_id.strip():
            raise ValueError("measured_channel_id must be a non-empty string.")
        if reference_channel_id == measured_channel_id:
            raise ValueError("Reference and measured channel IDs must be different.")
        try:
            reference = analyses[reference_channel_id]
            measured = analyses[measured_channel_id]
        except KeyError as exc:
            raise ValueError(f"Missing Sweep analysis for channel: {exc.args[0]}") from exc
        if not isinstance(reference, SweepAnalysis) or not isinstance(measured, SweepAnalysis):
            raise TypeError("Both channels must contain SweepAnalysis values.")
        for channel_id, analysis in (
            (reference_channel_id, reference),
            (measured_channel_id, measured),
        ):
            if analysis.timing_reference_id is None or analysis.timing_session_id is None:
                raise ValueError(
                    f"Фазовое согласование запрещено: у измерения {channel_id} "
                    "отсутствует ID временной опоры или сессии. "
                    "Повторите Sweep с общей временной опорой."
                )
        if (reference.timing_reference_id, reference.timing_session_id) != (
            measured.timing_reference_id, measured.timing_session_id
        ):
            raise ValueError(
                "Фазовое согласование запрещено: измерения имеют разные временные "
                "опоры или относятся к разным сессиям."
            )

        reference_phase = phase_at_frequency(reference, crossover_frequency_hz)
        measured_phase = phase_at_frequency(measured, crossover_frequency_hz)

        # Alignment must use the same phase controls that the coherent-sum
        # preview will apply. Otherwise a requested polarity flip or constant
        # phase rotation is omitted from the delay recommendation.
        for label, mapping in (
            ("polarity_inverted", polarity_inverted),
            ("phase_rotation_deg", phase_rotation_deg),
        ):
            if mapping is not None and not isinstance(mapping, dict):
                raise TypeError(f"{label} must be a mapping keyed by channel ID.")
        polarity_inverted = polarity_inverted or {}
        phase_rotation_deg = phase_rotation_deg or {}
        for channel_id in (reference_channel_id, measured_channel_id):
            inverted = polarity_inverted.get(channel_id, False)
            if not isinstance(inverted, bool):
                raise TypeError("Polarity inversion values must be booleans.")
            rotation = phase_rotation_deg.get(channel_id, 0.0)
            if isinstance(rotation, bool) or not isinstance(rotation, Real):
                raise TypeError("Phase rotation values must be real numeric values.")
            if not math.isfinite(float(rotation)):
                raise ValueError("Phase rotation values must be finite.")
            if not 0.0 <= rotation <= 360.0 or not math.isclose(
                float(rotation) / 6.0, round(float(rotation) / 6.0),
                rel_tol=0.0, abs_tol=1e-8,
            ):
                raise ValueError("Phase rotation must be 0..360 degrees in 6-degree steps.")
        reference_phase += math.pi if polarity_inverted.get(reference_channel_id, False) else 0.0
        measured_phase += math.pi if polarity_inverted.get(measured_channel_id, False) else 0.0
        reference_phase += math.radians(phase_rotation_deg.get(reference_channel_id, 0.0))
        measured_phase += math.radians(phase_rotation_deg.get(measured_channel_id, 0.0))

        expected_delay_ms = (
            measured.arrival_delay_ms - reference.arrival_delay_ms
        )
        alignment = calculate_phase_alignment(
            reference_phase,
            measured_phase,
            crossover_frequency_hz,
            arrival_difference_ms=expected_delay_ms,
        )
        maximum_relative_delay_ms = AWAVE_A10D_CAPABILITIES.delay_max_ms
        if abs(alignment.delay_to_add_to_reference_ms) > maximum_relative_delay_ms:
            raise ValueError(
                "Фазовое согласование невозможно в пределах Awave A10D: "
                f"требуемая относительная задержка "
                f"{abs(alignment.delay_to_add_to_reference_ms):.3f} ms превышает "
                f"доступный диапазон 0…{maximum_relative_delay_ms:g} ms."
            )

        if current_delays_ms is not None and not isinstance(current_delays_ms, dict):
            raise TypeError("current_delays_ms must be a mapping keyed by channel ID.")
        current_delays_ms = current_delays_ms or {}
        if any(
            not isinstance(channel_id, str) or not channel_id.strip()
            for channel_id in current_delays_ms
        ):
            raise TypeError("Current delay channel IDs must be non-empty strings.")
        unknown_delay_channels = set(current_delays_ms) - {
            reference_channel_id, measured_channel_id
        }
        if unknown_delay_channels:
            raise ValueError(
                "current_delays_ms contains channels outside the selected crossover pair: "
                + ", ".join(sorted(unknown_delay_channels))
            )
        current: dict[str, float] = {}
        for channel_id in (reference_channel_id, measured_channel_id):
            value = current_delays_ms.get(channel_id, 0.0)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                raise TypeError("Current delay values must be finite real numbers.")
            if not 0.0 <= float(value) <= maximum_relative_delay_ms:
                raise ValueError(
                    f"Current delay for {channel_id} must be in the A10D range "
                    f"0…{maximum_relative_delay_ms:g} ms."
                )
            current[channel_id] = float(value)

        # The measured Sweep phase already includes current DSP delays. Use
        # those values only to validate the final hardware setting; the
        # coherent-sum preview applies only the incremental recommendation.
        preview_delays = {reference_channel_id: 0.0, measured_channel_id: 0.0}
        resulting_delays = dict(current)
        if alignment.delay_to_add_to_reference_ms >= 0.0:
            preview_delays[reference_channel_id] = alignment.delay_to_add_to_reference_ms
            resulting_delays[reference_channel_id] += alignment.delay_to_add_to_reference_ms
        else:
            preview_delays[measured_channel_id] = -alignment.delay_to_add_to_reference_ms
            resulting_delays[measured_channel_id] += -alignment.delay_to_add_to_reference_ms
        for channel_id, total_delay in resulting_delays.items():
            if total_delay > maximum_relative_delay_ms:
                raise ValueError(
                    "Фазовое согласование превышает абсолютный диапазон задержки Awave A10D: "
                    f"канал {channel_id} потребует {total_delay:.3f} ms, "
                    f"максимум {maximum_relative_delay_ms:g} ms."
                )

        summed = coherent_sum_crossover_pair(
            {
                reference_channel_id: reference,
                measured_channel_id: measured,
            },
            reference_channel_id,
            measured_channel_id,
            crossover_frequency_hz,
            octave_width=octave_width,
            points=points,
            gains_db=gains_db,
            delays_ms=preview_delays,
            polarity_inverted=polarity_inverted,
            phase_rotation_deg=phase_rotation_deg,
        )
        return CrossoverPairAnalysis(
            reference_channel_id=reference_channel_id,
            measured_channel_id=measured_channel_id,
            crossover_frequency_hz=float(crossover_frequency_hz),
            alignment=alignment,
            summed_response=summed,
        )

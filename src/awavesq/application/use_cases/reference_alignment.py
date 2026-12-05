"""Broadband reference-based delay and phase optimization for Awave A10D."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from awavesq.core.sweep import SweepAnalysis
from awavesq.domain.dsp import AWAVE_A10D_CAPABILITIES


@dataclass(frozen=True, slots=True)
class SpeakerAlignmentRecommendation:
    """Final absolute A10D settings for one speaker, relative to the reference."""

    speaker_id: str
    relative_arrival_ms: float
    delay_ms: float
    phase_rotation_deg: float
    phase_difference_deg: float
    residual_phase_rms_deg: float
    valid_bin_count: int


@dataclass(frozen=True, slots=True)
class ReferenceAlignmentResult:
    """Immutable set of final settings sharing one acoustic reference/session."""

    reference_speaker_id: str
    timing_reference_id: str
    timing_session_id: str
    alignment_bands_hz: tuple[tuple[str, float, float], ...]
    recommendations: tuple[SpeakerAlignmentRecommendation, ...]


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def _longest_contiguous_segment(indices: np.ndarray) -> np.ndarray:
    if indices.size == 0:
        return indices
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return max(groups, key=lambda group: group.size)


class AnalyzeReferenceAlignment:
    """Calculate absolute delay and 6-degree phase settings for all measured drivers.

    All Sweep captures must share the same right-channel acoustic timing marker
    and measurement session. Current DSP delays and phase rotations are supplied
    so they can be removed from the measured transfer functions before deriving
    final absolute settings. The right reference's current phase rotation is
    retained; a common delay offset is selected so every final delay is in the
    A10D's non-negative 0..15 ms range.
    """

    def execute(
        self,
        analyses: dict[str, SweepAnalysis],
        *,
        reference_speaker_id: str,
        alignment_bands_hz: dict[str, tuple[float, float]],
        current_delays_ms: dict[str, float] | None = None,
        current_phase_rotation_deg: dict[str, float] | None = None,
        minimum_valid_bins: int = 16,
    ) -> ReferenceAlignmentResult:
        if not isinstance(analyses, dict) or len(analyses) < 2:
            raise ValueError("At least the reference and one measured speaker are required.")
        if reference_speaker_id not in analyses:
            raise ValueError("The reference speaker has no valid Sweep measurement.")
        if not isinstance(alignment_bands_hz, dict):
            raise TypeError("alignment_bands_hz must map speaker IDs to (low, high) tuples.")
        speaker_ids = set(analyses)
        if set(alignment_bands_hz) != speaker_ids - {reference_speaker_id}:
            raise ValueError("Every non-reference speaker must have exactly one alignment band.")
        if isinstance(minimum_valid_bins, bool) or not isinstance(minimum_valid_bins, int) or minimum_valid_bins < 8:
            raise ValueError("minimum_valid_bins must be an integer of at least 8.")

        reference = analyses[reference_speaker_id]
        if not isinstance(reference, SweepAnalysis):
            raise TypeError("Every analysis must be a SweepAnalysis.")
        if reference.timing_reference_id is None or reference.timing_session_id is None:
            raise ValueError("Reference measurement is missing its acoustic timing identity.")
        identity = (reference.timing_reference_id, reference.timing_session_id)
        for speaker_id, analysis in analyses.items():
            if not isinstance(speaker_id, str) or not speaker_id.strip():
                raise ValueError("Speaker IDs must be non-empty strings.")
            if not isinstance(analysis, SweepAnalysis):
                raise TypeError("Every analysis must be a SweepAnalysis.")
            if (analysis.timing_reference_id, analysis.timing_session_id) != identity:
                raise ValueError(
                    "All measurements must use the same acoustic timing reference and session."
                )

        current_delays_ms = current_delays_ms or {}
        current_phase_rotation_deg = current_phase_rotation_deg or {}
        if not set(current_delays_ms).issubset(speaker_ids):
            raise ValueError("Current delay settings contain an unknown speaker ID.")
        if not set(current_phase_rotation_deg).issubset(speaker_ids):
            raise ValueError("Current phase settings contain an unknown speaker ID.")

        max_delay = float(AWAVE_A10D_CAPABILITIES.delay_max_ms)
        current_delays: dict[str, float] = {}
        current_phases: dict[str, float] = {}
        for speaker_id in speaker_ids:
            delay = _finite(current_delays_ms.get(speaker_id, 0.0), "Current delay")
            phase = _finite(current_phase_rotation_deg.get(speaker_id, 0.0), "Current phase rotation")
            if not 0.0 <= delay <= max_delay:
                raise ValueError(f"Current delay for {speaker_id} is outside 0..{max_delay:g} ms.")
            if not 0.0 <= phase <= 360.0 or not math.isclose(phase / 6.0, round(phase / 6.0), abs_tol=1e-8):
                raise ValueError("Current phase rotation must be 0..360 degrees in 6-degree steps.")
            current_delays[speaker_id] = delay
            current_phases[speaker_id] = phase

        reference_frequency = np.asarray(reference.frequencies_hz, dtype=np.float64)
        reference_phase = np.asarray(reference.phase_rad, dtype=np.float64)
        reference_magnitude = np.asarray(reference.magnitude_db, dtype=np.float64)
        reference_mask = (
            np.asarray(reference.phase_valid_mask, dtype=bool)
            if reference.phase_valid_mask is not None
            else np.isfinite(reference_phase)
        )
        reference_mask &= np.isfinite(reference_frequency) & (reference_frequency > 0.0)
        reference_mask &= np.isfinite(reference_phase) & np.isfinite(reference_magnitude)

        fitted: dict[str, tuple[float, float, float, float, int]] = {}
        bands: list[tuple[str, float, float]] = []
        for speaker_id, analysis in analyses.items():
            if speaker_id == reference_speaker_id:
                continue
            band = alignment_bands_hz[speaker_id]
            if not isinstance(band, tuple) or len(band) != 2:
                raise TypeError(f"Alignment band for {speaker_id} must be a (low, high) tuple.")
            low = _finite(band[0], "Alignment band lower frequency")
            high = _finite(band[1], "Alignment band upper frequency")
            if not 0.0 < low < high:
                raise ValueError(f"Alignment band for {speaker_id} is invalid.")
            frequencies = np.asarray(analysis.frequencies_hz, dtype=np.float64)
            phases = np.asarray(analysis.phase_rad, dtype=np.float64)
            magnitudes = np.asarray(analysis.magnitude_db, dtype=np.float64)
            mask = (
                np.asarray(analysis.phase_valid_mask, dtype=bool)
                if analysis.phase_valid_mask is not None
                else np.isfinite(phases)
            )
            mask &= np.isfinite(frequencies) & (frequencies > 0.0)
            mask &= np.isfinite(phases) & np.isfinite(magnitudes)
            mask &= (frequencies >= low) & (frequencies <= high)
            if reference_mask.shape != mask.shape or not np.array_equal(frequencies, reference_frequency):
                raise ValueError(
                    "All speakers must be measured with the same Sweep frequency grid and settings."
                )
            mask &= reference_mask
            indices = _longest_contiguous_segment(np.flatnonzero(mask))
            if indices.size < minimum_valid_bins:
                raise ValueError(
                    f"Insufficient contiguous valid phase data for {speaker_id}: "
                    f"{indices.size} bins; need {minimum_valid_bins}."
                )

            phase_delta = np.unwrap(phases[indices] - reference_phase[indices])
            ref_amplitude = np.power(10.0, reference_magnitude[indices] / 20.0)
            target_amplitude = np.power(10.0, magnitudes[indices] / 20.0)
            weights = np.sqrt(ref_amplitude * target_amplitude)
            finite_weights = np.isfinite(weights) & (weights > 0.0)
            if np.count_nonzero(finite_weights) < minimum_valid_bins:
                raise ValueError(f"Insufficient excited phase bins for {speaker_id}.")
            f = frequencies[indices][finite_weights]
            y = phase_delta[finite_weights]
            w = weights[finite_weights]
            f_center = float(np.average(f, weights=w))
            design = np.column_stack((f - f_center, np.ones(f.size)))
            weighted_design = design * np.sqrt(w[:, None])
            weighted_phase = y * np.sqrt(w)
            coefficients, *_ = np.linalg.lstsq(weighted_design, weighted_phase, rcond=None)
            slope = float(coefficients[0])
            center_phase = float(coefficients[1])
            intercept = center_phase - slope * f_center

            # phase(target)-phase(reference) = -2*pi*f*relative_arrival + offset.
            # Remove the already configured DSP delay difference to recover
            # the physical relative arrival time.
            measured_relative_ms = -slope / (2.0 * math.pi) * 1000.0
            physical_relative_ms = measured_relative_ms - (
                current_delays[speaker_id] - current_delays[reference_speaker_id]
            )
            phase_offset_deg = math.degrees(intercept)
            phase_correction = -phase_offset_deg
            raw_final_phase = (current_phases[speaker_id] + phase_correction) % 360.0
            final_phase = (round(raw_final_phase / 6.0) * 6.0) % 360.0

            residual = y - (slope * f + intercept)
            quantization_error = math.radians(
                ((final_phase - current_phases[speaker_id] + phase_offset_deg + 180.0) % 360.0)
                - 180.0
            )
            residual_rms = math.degrees(
                math.sqrt(float(np.average((residual + quantization_error) ** 2, weights=w)))
            )
            wrapped_phase_difference = ((phase_offset_deg + 180.0) % 360.0) - 180.0
            fitted[speaker_id] = (
                physical_relative_ms,
                final_phase,
                wrapped_phase_difference,
                residual_rms,
                int(f.size),
            )
            bands.append((speaker_id, low, high))

        # Set the common acoustic arrival to the latest physical arrival.
        # This produces non-negative absolute delays without advancing a DSP channel.
        common_delay = max(0.0, *(item[0] for item in fitted.values()))
        recommendations = [
            SpeakerAlignmentRecommendation(
                speaker_id=reference_speaker_id,
                relative_arrival_ms=0.0,
                delay_ms=common_delay,
                phase_rotation_deg=current_phases[reference_speaker_id],
                phase_difference_deg=0.0,
                residual_phase_rms_deg=0.0,
                valid_bin_count=0,
            )
        ]
        for speaker_id, (relative_arrival, phase, phase_difference, residual_rms, count) in fitted.items():
            final_delay = common_delay - relative_arrival
            if final_delay < -1e-8 or final_delay > max_delay + 1e-8:
                raise ValueError(
                    f"Required delay for {speaker_id} is {final_delay:.3f} ms; "
                    f"Awave A10D supports 0..{max_delay:g} ms."
                )
            recommendations.append(
                SpeakerAlignmentRecommendation(
                    speaker_id=speaker_id,
                    relative_arrival_ms=relative_arrival,
                    delay_ms=min(max_delay, max(0.0, final_delay)),
                    phase_rotation_deg=phase,
                    phase_difference_deg=phase_difference,
                    residual_phase_rms_deg=residual_rms,
                    valid_bin_count=count,
                )
            )
        return ReferenceAlignmentResult(
            reference_speaker_id=reference_speaker_id,
            timing_reference_id=identity[0],
            timing_session_id=identity[1],
            alignment_bands_hz=tuple(sorted(bands)),
            recommendations=tuple(recommendations),
        )

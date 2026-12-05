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
    """Final absolute A10D settings for one speaker, relative to the timing reference."""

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
    phase_reference_by_speaker: tuple[tuple[str, str], ...]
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


def _quantize_phase(value_deg: float) -> float:
    return (round((value_deg % 360.0) / 6.0) * 6.0) % 360.0


def _wrap_degrees(value_deg: float) -> float:
    return (value_deg + 180.0) % 360.0 - 180.0


class AnalyzeReferenceAlignment:
    """Calculate absolute delay and 6-degree phase settings for a connected speaker set.

    The right-channel timing-reference speaker is the root of the alignment
    graph. A speaker may use another already measured, acoustically adjacent
    speaker as its phase reference (for example, a midbass for a subwoofer).
    Every Sweep still uses the same right-channel timing marker and session.

    Current DSP delay and phase settings are removed from the measured transfer
    functions before solving final absolute settings. The common arrival target
    is selected so all final delays remain in the A10D's 0..15 ms range.
    """

    def execute(
        self,
        analyses: dict[str, SweepAnalysis],
        *,
        reference_speaker_id: str,
        alignment_bands_hz: dict[str, tuple[float, float]],
        phase_reference_by_speaker: dict[str, str] | None = None,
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
        target_ids = speaker_ids - {reference_speaker_id}
        if set(alignment_bands_hz) != target_ids:
            raise ValueError("Every non-reference speaker must have exactly one alignment band.")
        parents = phase_reference_by_speaker or {
            speaker_id: reference_speaker_id for speaker_id in target_ids
        }
        if not isinstance(parents, dict) or set(parents) != target_ids:
            raise ValueError("Every non-reference speaker must have exactly one phase-reference speaker.")
        for speaker_id, parent_id in parents.items():
            if parent_id not in speaker_ids or parent_id == speaker_id:
                raise ValueError(f"Invalid phase-reference speaker for {speaker_id}.")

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

        def arrays(analysis: SweepAnalysis) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
            return frequencies, phases, magnitudes, mask

        prepared = {speaker_id: arrays(analysis) for speaker_id, analysis in analyses.items()}
        root_frequencies = prepared[reference_speaker_id][0]
        for frequencies, _, _, _ in prepared.values():
            if frequencies.shape != root_frequencies.shape or not np.array_equal(frequencies, root_frequencies):
                raise ValueError("All speakers must be measured with the same Sweep frequency grid and settings.")

        # Resolve the reference graph from the timing-reference root. Cycles and
        # disconnected components are rejected rather than assigned guessed delays.
        resolved: set[str] = {reference_speaker_id}
        resolving: set[str] = set()
        relative_arrivals: dict[str, float] = {reference_speaker_id: 0.0}
        final_phases: dict[str, float] = {reference_speaker_id: current_phases[reference_speaker_id]}
        fitted: dict[str, tuple[float, float, float, int]] = {}
        bands: list[tuple[str, float, float]] = []

        def resolve(speaker_id: str) -> None:
            if speaker_id in resolved:
                return
            if speaker_id in resolving:
                raise ValueError("Phase-reference assignments contain a cycle.")
            resolving.add(speaker_id)
            parent_id = parents[speaker_id]
            resolve(parent_id)

            band = alignment_bands_hz[speaker_id]
            if not isinstance(band, tuple) or len(band) != 2:
                raise TypeError(f"Alignment band for {speaker_id} must be a (low, high) tuple.")
            low = _finite(band[0], "Alignment band lower frequency")
            high = _finite(band[1], "Alignment band upper frequency")
            if not 0.0 < low < high:
                raise ValueError(f"Alignment band for {speaker_id} is invalid.")

            frequencies, target_phase, target_magnitude, target_mask = prepared[speaker_id]
            _, parent_phase, parent_magnitude, parent_mask = prepared[parent_id]
            mask = target_mask & parent_mask & (frequencies >= low) & (frequencies <= high)
            indices = _longest_contiguous_segment(np.flatnonzero(mask))
            if indices.size < minimum_valid_bins:
                raise ValueError(
                    f"Insufficient contiguous valid phase overlap for {speaker_id} vs {parent_id}: "
                    f"{indices.size} bins; need {minimum_valid_bins}."
                )

            phase_delta = np.unwrap(target_phase[indices] - parent_phase[indices])
            parent_amplitude = np.power(10.0, parent_magnitude[indices] / 20.0)
            target_amplitude = np.power(10.0, target_magnitude[indices] / 20.0)
            weights = np.sqrt(parent_amplitude * target_amplitude)
            finite_weights = np.isfinite(weights) & (weights > 0.0)
            if np.count_nonzero(finite_weights) < minimum_valid_bins:
                raise ValueError(f"Insufficient excited phase bins for {speaker_id} vs {parent_id}.")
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

            measured_relative_ms = -slope / (2.0 * math.pi) * 1000.0
            physical_edge_ms = measured_relative_ms - (
                current_delays[speaker_id] - current_delays[parent_id]
            )
            physical_arrival = relative_arrivals[parent_id] + physical_edge_ms
            phase_offset_deg = math.degrees(intercept)
            phase_delta_from_current = (
                final_phases[parent_id]
                + current_phases[speaker_id]
                - current_phases[parent_id]
                - phase_offset_deg
            )
            final_phase = _quantize_phase(phase_delta_from_current)
            phase_error_deg = _wrap_degrees(
                final_phase
                - final_phases[parent_id]
                - current_phases[speaker_id]
                + current_phases[parent_id]
                + phase_offset_deg
            )
            residual = y - (slope * f + intercept)
            residual_rms = math.sqrt(
                float(np.average(residual * residual, weights=w))
                + math.radians(phase_error_deg) ** 2
            )
            residual_rms_deg = math.degrees(residual_rms)
            wrapped_difference = _wrap_degrees(phase_offset_deg)
            relative_arrivals[speaker_id] = physical_arrival
            final_phases[speaker_id] = final_phase
            fitted[speaker_id] = (
                physical_arrival,
                final_phase,
                wrapped_difference,
                residual_rms_deg,
                int(f.size),
            )
            bands.append((speaker_id, low, high))
            resolving.remove(speaker_id)
            resolved.add(speaker_id)

        for speaker_id in target_ids:
            resolve(speaker_id)
        if resolved != speaker_ids:
            raise ValueError("Every speaker must be connected to the right-CDT reference.")

        common_arrival = max(relative_arrivals.values())
        common_delay = common_arrival
        recommendations: list[SpeakerAlignmentRecommendation] = []
        for speaker_id in (reference_speaker_id, *sorted(target_ids)):
            final_delay = common_arrival - relative_arrivals[speaker_id]
            if final_delay < -1e-8 or final_delay > max_delay + 1e-8:
                raise ValueError(
                    f"Required delay for {speaker_id} is {final_delay:.3f} ms; "
                    f"Awave A10D supports 0..{max_delay:g} ms."
                )
            if speaker_id == reference_speaker_id:
                recommendations.append(
                    SpeakerAlignmentRecommendation(
                        speaker_id=speaker_id,
                        relative_arrival_ms=0.0,
                        delay_ms=min(max_delay, max(0.0, final_delay)),
                        phase_rotation_deg=final_phases[speaker_id],
                        phase_difference_deg=0.0,
                        residual_phase_rms_deg=0.0,
                        valid_bin_count=0,
                    )
                )
                continue
            physical_arrival, phase, phase_difference, residual_rms, count = fitted[speaker_id]
            recommendations.append(
                SpeakerAlignmentRecommendation(
                    speaker_id=speaker_id,
                    relative_arrival_ms=physical_arrival,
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
            phase_reference_by_speaker=tuple(sorted(parents.items())),
            recommendations=tuple(recommendations),
        )

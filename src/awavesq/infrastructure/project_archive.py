"""Safe, versioned .awavesq project archive persistence."""
from __future__ import annotations

from dataclasses import asdict
from io import BytesIO
import json
import math
import os
from pathlib import Path, PurePosixPath
import struct
import tempfile
from typing import Any
import zipfile
import zlib

import numpy as np

from awavesq.domain.autoeq import AutoEqSettings
from awavesq.domain.dsp import (
    DspAllPassBand,
    DspChannelConfig,
    DspCrossoverFilter,
    DspEqBand,
    DspProfile,
    DspShelfBand,
)
from awavesq.domain.measurement import MmmSettings, MeasurementSettings, SweepSettings
from awavesq.domain.project import (
    Project,
    ProjectAutoEqResult,
    ProjectMeasurement,
    ProjectTargetCurve,
)
from awavesq.domain.system_configuration import (
    AcousticCrossover,
    CrossoverAlignment,
    CrossoverKind,
    SpeakerPosition,
    SpeakerSide,
    SpeakerType,
    SystemConfiguration,
    VehicleSpeaker,
)

_FORMAT = "awavesq-project"
_VERSION = 1
_MAX_ARCHIVE_BYTES = 2 * 1024**3
_MAX_MANIFEST_BYTES = 16 * 1024**2
_MAX_ARCHIVE_ENTRIES = 100_001
_MAX_ARRAY_VALUES = 100_000_000


def _load_measurement_array(
    raw: bytes | Any,
    record: ProjectMeasurement,
    *,
    payload_size: int | None = None,
) -> np.ndarray:
    """Validate an NPY header before allocating, accepting bytes or a seekable stream."""
    buffer = BytesIO(raw) if isinstance(raw, bytes) else raw
    if payload_size is None:
        if isinstance(raw, bytes):
            payload_size = len(raw)
        else:
            raise ValueError("A streamed NPY payload must provide its uncompressed size.")
    version = np.lib.format.read_magic(buffer)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(buffer)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(buffer)
    else:
        raise ValueError(f"Unsupported NPY format version: {version}")

    if dtype != np.dtype(np.float64) or len(shape) not in (1, 2):
        raise ValueError("Stored measurement array has an invalid dtype or shape.")
    channels = 1 if len(shape) == 1 else shape[1]
    if shape[0] != record.sample_count or channels != record.channel_count:
        raise ValueError("Stored measurement array does not match its metadata.")
    value_count = math.prod(shape)
    if value_count > _MAX_ARRAY_VALUES:
        raise ValueError("Stored measurement array exceeds the maximum value count.")
    expected_payload_bytes = value_count * dtype.itemsize
    if payload_size - buffer.tell() != expected_payload_bytes:
        raise ValueError("Stored measurement array payload length does not match its header.")

    # Rewind the seekable ZIP member and let NumPy read directly from it. This
    # avoids archive.read(), which materializes a second full copy of the array.
    buffer.seek(0)
    array = np.load(buffer, allow_pickle=False, max_header_size=10_000)
    if not np.all(np.isfinite(array)):
        raise ValueError("Stored measurement array contains non-finite values.")
    array.setflags(write=False)
    return array


def _dsp_to_dict(profile: DspProfile) -> dict[str, Any]:
    return asdict(profile)


def _dsp_from_dict(data: dict[str, Any]) -> DspProfile:
    if not isinstance(data, dict):
        raise ValueError("DSP profile must be an object.")
    channels = data.get("channels")
    if not isinstance(channels, list):
        raise ValueError("DSP profile channels must be an array.")
    parsed_channels = []
    for channel_index, channel in enumerate(channels):
        if not isinstance(channel, dict):
            raise ValueError(f"DSP channel {channel_index} must be an object.")
        bands = channel.get("eq_bands", [])
        shelves = channel.get("shelf_bands", [])
        all_pass = channel.get("all_pass_bands", [])
        if not isinstance(bands, list):
            raise ValueError(f"DSP channel {channel_index} EQ bands must be an array.")
        if not isinstance(shelves, list):
            raise ValueError(f"DSP channel {channel_index} shelf bands must be an array.")
        if not isinstance(all_pass, list):
            raise ValueError(f"DSP channel {channel_index} All-Pass bands must be an array.")
        parsed_channels.append(
            DspChannelConfig(
                channel_id=channel["channel_id"],
                preamp_db=channel.get("preamp_db", 0.0),
                delay_ms=channel.get("delay_ms", 0.0),
                polarity_inverted=channel.get("polarity_inverted", False),
                eq_bands=tuple(DspEqBand(**band) for band in bands),
                shelf_bands=tuple(DspShelfBand(**band) for band in shelves),
                all_pass_bands=tuple(DspAllPassBand(**band) for band in all_pass),
                high_pass=(DspCrossoverFilter(**channel["high_pass"]) if channel.get("high_pass") is not None else None),
                low_pass=(DspCrossoverFilter(**channel["low_pass"]) if channel.get("low_pass") is not None else None),
                phase_rotation_deg=channel.get("phase_rotation_deg", 0.0),
            )
        )
    return DspProfile(
        name=data["name"],
        sample_rate_hz=data["sample_rate_hz"],
        channels=tuple(parsed_channels),
        schema_version=data.get("schema_version", 1),
    )

def _system_configuration_to_dict(configuration: SystemConfiguration) -> dict[str, Any]:
    def crossover(value: AcousticCrossover | None) -> dict[str, Any] | None:
        if value is None:
            return None
        return {
            "kind": value.kind.value,
            "frequency_hz": value.frequency_hz,
            "alignment": value.alignment.value,
            "slope_db_oct": value.slope_db_oct,
        }

    return {
        "dsp_channel_count": configuration.dsp_channel_count,
        "target_curve_id": configuration.target_curve_id,
        "speakers": [
            {
                "speaker_id": speaker.speaker_id,
                "name": speaker.name,
                "position": speaker.position.value,
                "side": speaker.side.value,
                "speaker_type": speaker.speaker_type.value,
                "dsp_channel_ids": list(speaker.dsp_channel_ids),
                "acoustic_hpf": crossover(speaker.acoustic_hpf),
                "acoustic_lpf": crossover(speaker.acoustic_lpf),
                "enabled": speaker.enabled,
            }
            for speaker in configuration.speakers
        ],
    }


def _system_configuration_from_dict(data: dict[str, Any]) -> SystemConfiguration:
    if not isinstance(data, dict):
        raise ValueError("System configuration must be an object.")
    speakers = data.get("speakers")
    if not isinstance(speakers, list):
        raise ValueError("System configuration speakers must be an array.")

    def crossover(value: Any, field_name: str) -> AcousticCrossover | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(f"{field_name} must be an object or null.")
        return AcousticCrossover(
            kind=CrossoverKind(value["kind"]),
            frequency_hz=value["frequency_hz"],
            alignment=CrossoverAlignment(value["alignment"]),
            slope_db_oct=value["slope_db_oct"],
        )

    parsed = []
    for index, speaker in enumerate(speakers):
        if not isinstance(speaker, dict):
            raise ValueError(f"System speaker {index} must be an object.")
        channels = speaker.get("dsp_channel_ids")
        if not isinstance(channels, list):
            raise ValueError(f"System speaker {index} DSP channels must be an array.")
        parsed.append(VehicleSpeaker(
            speaker_id=speaker["speaker_id"],
            name=speaker["name"],
            position=SpeakerPosition(speaker["position"]),
            side=SpeakerSide(speaker["side"]),
            speaker_type=SpeakerType(speaker["speaker_type"]),
            dsp_channel_ids=tuple(channels),
            acoustic_hpf=crossover(speaker.get("acoustic_hpf"), "acoustic_hpf"),
            acoustic_lpf=crossover(speaker.get("acoustic_lpf"), "acoustic_lpf"),
            enabled=speaker.get("enabled", True),
        ))
    return SystemConfiguration(
        dsp_channel_count=data["dsp_channel_count"],
        speakers=tuple(parsed),
        target_curve_id=data["target_curve_id"],
    )


def _project_to_manifest(project: Project) -> dict[str, Any]:
    return {
        "format": _FORMAT,
        "format_version": _VERSION,
        "project": {
            "name": project.name,
            "project_id": project.project_id,
            "created_at": project.created_at,
            "modified_at": project.modified_at,
            "notes": project.notes,
            "schema_version": project.schema_version,
            "mmm_settings": asdict(project.mmm_settings),
            "sweep_settings": asdict(project.sweep_settings),
            "autoeq_settings": asdict(project.autoeq_settings),
            "measurements": [asdict(item) for item in project.measurements],
            "dsp_profiles": [_dsp_to_dict(item) for item in project.dsp_profiles],
            "target_curves": [asdict(item) for item in project.target_curves],
            "system_configuration": (
                _system_configuration_to_dict(project.system_configuration)
                if project.system_configuration is not None else None
            ),
            "autoeq_results": [
                {
                    **asdict(item),
                    "filters": [asdict(band) for band in item.filters],
                }
                for item in project.autoeq_results
            ],
        },
    }


def _project_from_manifest(manifest: dict[str, Any]) -> Project:
    if manifest.get("format") != _FORMAT:
        raise ValueError("File is not an AwaveSQ project archive.")
    version = manifest.get("format_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != _VERSION:
        raise ValueError(f"Unsupported AwaveSQ archive version: {version}")
    data = manifest.get("project")
    if not isinstance(data, dict):
        raise ValueError("Project manifest payload must be an object.")
    mmm_data = data.get("mmm_settings", {})
    if not isinstance(mmm_data, dict):
        raise ValueError("mmm_settings must be an object.")
    acquisition = mmm_data.get("acquisition", {})
    if not isinstance(acquisition, dict):
        raise ValueError("MMM acquisition settings must be an object.")
    mmm_values = dict(mmm_data)
    mmm_values["acquisition"] = MeasurementSettings(**acquisition)
    measurements = data.get("measurements", [])
    profiles = data.get("dsp_profiles", [])
    target_curves = data.get("target_curves", [])
    autoeq_results = data.get("autoeq_results", [])
    if (
        not isinstance(measurements, list)
        or not isinstance(profiles, list)
        or not isinstance(target_curves, list)
        or not isinstance(autoeq_results, list)
    ):
        raise ValueError("Measurements, DSP profiles, target curves and AutoEQ results must be arrays.")
    return Project(
        name=data["name"],
        project_id=data["project_id"],
        created_at=data["created_at"],
        modified_at=data["modified_at"],
        notes=data.get("notes", ""),
        schema_version=data.get("schema_version", 1),
        mmm_settings=MmmSettings(**mmm_values),
        sweep_settings=SweepSettings(**data.get("sweep_settings", {})),
        autoeq_settings=AutoEqSettings(**data.get("autoeq_settings", {})),
        measurements=tuple(ProjectMeasurement(**item) for item in measurements),
        dsp_profiles=tuple(_dsp_from_dict(item) for item in profiles),
        target_curves=tuple(
            ProjectTargetCurve(
                target_curve_id=item["target_curve_id"],
                name=item["name"],
                frequencies_hz=tuple(item["frequencies_hz"]),
                levels_db=tuple(item["levels_db"]),
            )
            for item in target_curves
        ),
        system_configuration=(
            _system_configuration_from_dict(data["system_configuration"])
            if data.get("system_configuration") is not None else None
        ),
        autoeq_results=tuple(
            ProjectAutoEqResult(
                result_id=item["result_id"],
                name=item["name"],
                source_measurement_id=item["source_measurement_id"],
                target_curve_id=item["target_curve_id"],
                response_measurement_id=item["response_measurement_id"],
                sample_rate_hz=item["sample_rate_hz"],
                settings=AutoEqSettings(**item["settings"]),
                filters=tuple(DspEqBand(**band) for band in item["filters"]),
                initial_rms_error_db=item["initial_rms_error_db"],
                final_rms_error_db=item["final_rms_error_db"],
                peak_boost_db=item["peak_boost_db"],
                recommended_preamp_db=item["recommended_preamp_db"],
                converged=item["converged"],
                optimizer_evaluations=item["optimizer_evaluations"],
                valid_mask=tuple(item.get("valid_mask", ())),
            )
            for item in autoeq_results
        ),
    )


def save_project(
    project: Project,
    measurement_arrays: dict[str, np.ndarray],
    path: str | Path,
) -> Path:
    """Atomically save metadata and numeric measurement arrays without pickle."""
    expected_ids = {item.measurement_id for item in project.measurements}
    if set(measurement_arrays) != expected_ids:
        raise ValueError("Measurement arrays must match project measurement IDs exactly.")
    if len(project.measurements) + 1 > _MAX_ARCHIVE_ENTRIES:
        raise ValueError("Project contains too many archive entries.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            manifest = json.dumps(
                _project_to_manifest(project), ensure_ascii=False, indent=2, allow_nan=False
            ).encode("utf-8")
            if len(manifest) > _MAX_MANIFEST_BYTES:
                raise ValueError("Project manifest exceeds the maximum size.")
            total_uncompressed = len(manifest)
            archive.writestr("manifest.json", manifest)
            for record in project.measurements:
                array = np.asarray(measurement_arrays[record.measurement_id])
                if array.dtype.kind not in "fiu" or array.ndim not in (1, 2):
                    raise ValueError("Measurement arrays must be real numeric 1D or 2D arrays.")
                if array.size > _MAX_ARRAY_VALUES or not np.all(np.isfinite(array)):
                    raise ValueError("Measurement array is too large or contains non-finite values.")
                channels = 1 if array.ndim == 1 else array.shape[1]
                if array.shape[0] != record.sample_count or channels != record.channel_count:
                    raise ValueError("Measurement array shape does not match its project metadata.")
                # Stream the NPY payload directly into the ZIP member. Building a
                # BytesIO first would temporarily duplicate large measurement data.
                with archive.open(
                    f"arrays/{record.measurement_id}.npy", "w"
                ) as array_stream:
                    np.lib.format.write_array(
                        array_stream,
                        np.asarray(array, dtype=np.float64),
                        allow_pickle=False,
                    )
                total_uncompressed += archive.filelist[-1].file_size
                if total_uncompressed > _MAX_ARCHIVE_BYTES:
                    raise ValueError("Project archive exceeds the maximum uncompressed size.")
        # Flush the completed archive to the filesystem before the atomic rename.
        # This narrows the crash window between a successful save and durable data.
        with temporary.open("rb+") as completed_file:
            completed_file.flush()
            os.fsync(completed_file.fileno())
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def load_project(path: str | Path) -> tuple[Project, dict[str, np.ndarray]]:
    """Load a project archive with path, size, dtype and shape validation."""
    source = Path(path)
    try:
        with zipfile.ZipFile(source, "r") as archive:
            infos = archive.infolist()
            if sum(info.file_size for info in infos) > _MAX_ARCHIVE_BYTES:
                raise ValueError("Project archive exceeds the maximum uncompressed size.")
            if len(infos) > _MAX_ARCHIVE_ENTRIES:
                raise ValueError("Project archive contains too many entries.")
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ValueError("Project archive contains duplicate entries.")
            for name in names:
                parsed = PurePosixPath(name)
                if parsed.is_absolute() or ".." in parsed.parts or "\\" in name:
                    raise ValueError("Project archive contains an unsafe path.")
            if "manifest.json" not in names:
                raise ValueError("Project archive is missing manifest.json.")
            manifest_info = archive.getinfo("manifest.json")
            if manifest_info.file_size > _MAX_MANIFEST_BYTES:
                raise ValueError("Project manifest exceeds the maximum size.")
            manifest = json.loads(archive.read("manifest.json"))
            if not isinstance(manifest, dict):
                raise ValueError("Project manifest root must be an object.")
            project = _project_from_manifest(manifest)
            expected = {"manifest.json"} | {
                f"arrays/{item.measurement_id}.npy" for item in project.measurements
            }
            if set(names) != expected:
                raise ValueError("Project archive entries do not match its manifest.")
            arrays: dict[str, np.ndarray] = {}
            for record in project.measurements:
                array_name = f"arrays/{record.measurement_id}.npy"
                array_info = archive.getinfo(array_name)
                if array_info.file_size > _MAX_ARRAY_VALUES * np.dtype(np.float64).itemsize + 10_000:
                    raise ValueError("Stored measurement array exceeds the maximum payload size.")
                with archive.open(array_name, "r") as array_stream:
                    arrays[record.measurement_id] = _load_measurement_array(
                        array_stream, record, payload_size=array_info.file_size
                    )
            return project, arrays
    except (
        OSError, RuntimeError, zipfile.BadZipFile, json.JSONDecodeError,
        KeyError, TypeError, AttributeError, OverflowError, EOFError,
        NotImplementedError, struct.error, zlib.error,
    ) as error:
        raise ValueError(f"Cannot load AwaveSQ project: {error}") from error

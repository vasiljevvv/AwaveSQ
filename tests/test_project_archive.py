import json
from dataclasses import replace
from io import BytesIO
import struct
import uuid
import zipfile

import numpy as np
import pytest

from awavesq.domain.dsp import (
    DspAllPassBand,
    DspChannelConfig,
    DspCrossoverFilter,
    DspEqBand,
    DspProfile,
    DspShelfBand,
)
from awavesq.domain.project import Project, ProjectMeasurement, ProjectTargetCurve
from awavesq.domain.system_configuration import (
    AcousticCrossover, CrossoverAlignment, CrossoverKind, SpeakerPosition,
    SpeakerSide, SpeakerType, SystemConfiguration, VehicleSpeaker,
)
from awavesq.infrastructure.project_archive import (
    _load_measurement_array,
    load_project,
    save_project,
)


def _project() -> tuple[Project, dict[str, np.ndarray]]:
    first_id = str(uuid.uuid4())
    second_id = str(uuid.uuid4())
    project = Project(
        name="UNI-S SQ",
        notes="Baseline measurements",
        measurements=(
            ProjectMeasurement(first_id, "Left wideband", "mmm", 48_000, 256, 1),
            ProjectMeasurement(
                second_id, "Stereo sweep", "sweep", 48_000, 512, 2,
                timing_reference_id="right_cdt", timing_session_id="session-001",
            ),
        ),
        dsp_profiles=(
            DspProfile(
                "Front stage",
                48_000,
                (
                    DspChannelConfig(
                        "left",
                        eq_bands=(DspEqBand(1_000.0, -2.0, 1.2),),
                        shelf_bands=(DspShelfBand("high_shelf", 8_000.0, 1.5, 0.8),),
                        all_pass_bands=(DspAllPassBand(700.0, 0.9),),
                        phase_rotation_deg=126.0,
                        high_pass=DspCrossoverFilter("high_pass", 400.0, "linkwitz_riley", 24),
                        low_pass=DspCrossoverFilter("low_pass", 18_000.0, "butterworth", 12),
                    ),
                ),
            ),
        ),
        target_curves=(
            ProjectTargetCurve(
                str(uuid.uuid4()),
                "Velvet Presence",
                (20.0, 70.0, 400.0, 1_000.0, 10_000.0, 20_000.0),
                (17.0, 6.0, 1.0, 0.0, 2.0, 3.0),
            ),
        ),
    )
    arrays = {
        first_id: np.linspace(-1.0, 1.0, 256, dtype=np.float32),
        second_id: np.zeros((512, 2), dtype=np.float64),
    }
    return project, arrays


def test_project_archive_round_trip(tmp_path) -> None:
    expected, arrays = _project()
    path = save_project(expected, arrays, tmp_path / "session.awavesq")
    actual, restored = load_project(path)
    assert actual == expected
    for key in arrays:
        np.testing.assert_array_equal(restored[key], arrays[key])


def test_measurement_array_loader_accepts_seekable_stream() -> None:
    measurement = ProjectMeasurement(
        str(uuid.uuid4()), "streamed", "recording", 48_000, 6, 2
    )
    expected = np.asfortranarray(np.arange(12, dtype=np.float64).reshape(6, 2))
    buffer = BytesIO()
    np.save(buffer, expected, allow_pickle=False)
    payload = buffer.getvalue()

    restored = _load_measurement_array(
        BytesIO(payload), measurement, payload_size=len(payload)
    )

    np.testing.assert_array_equal(restored, expected)
    assert not restored.flags.writeable


def test_project_archive_rejects_truncated_array_member(tmp_path) -> None:
    project, arrays = _project()
    source_path = save_project(project, arrays, tmp_path / "source.awavesq")
    damaged_path = tmp_path / "truncated-array.awavesq"

    with zipfile.ZipFile(source_path, "r") as source, zipfile.ZipFile(
        damaged_path, "w"
    ) as damaged:
        for name in source.namelist():
            payload = source.read(name)
            if name.startswith("arrays/"):
                payload = payload[:-8]
            damaged.writestr(name, payload)

    with pytest.raises(ValueError, match="payload length"):
        load_project(damaged_path)


def test_project_archive_rejects_truncated_zip_container(tmp_path) -> None:
    project, arrays = _project()
    valid_path = save_project(project, arrays, tmp_path / "valid.awavesq")
    damaged_path = tmp_path / "truncated-container.awavesq"
    payload = valid_path.read_bytes()
    damaged_path.write_bytes(payload[: len(payload) // 2])

    with pytest.raises(ValueError, match="Cannot load AwaveSQ project"):
        load_project(damaged_path)


def test_project_archive_rejects_missing_or_extra_arrays(tmp_path) -> None:
    project, arrays = _project()
    with pytest.raises(ValueError, match="match project"):
        save_project(project, {next(iter(arrays)): arrays[next(iter(arrays))]}, tmp_path / "bad.awavesq")
    extra = dict(arrays)
    extra[str(uuid.uuid4())] = np.zeros(2)
    with pytest.raises(ValueError, match="match project"):
        save_project(project, extra, tmp_path / "bad2.awavesq")


@pytest.mark.parametrize(
    "array",
    [
        np.array([1.0, np.nan]),
        np.array([1 + 2j, 2 + 3j]),
        np.array([object(), object()]),
        np.zeros((2, 2, 2)),
    ],
)
def test_project_archive_rejects_invalid_measurement_arrays(tmp_path, array) -> None:
    project = Project(
        "invalid",
        measurements=(ProjectMeasurement(str(uuid.uuid4()), "bad", "recording", 48_000, 2, 1),),
    )
    with pytest.raises(ValueError, match="Measurement array"):
        save_project(project, {project.measurements[0].measurement_id: array}, tmp_path / "bad.awavesq")


def test_project_measurement_rejects_invalid_metadata() -> None:
    with pytest.raises(ValueError, match="UUID"):
        ProjectMeasurement("not-a-uuid", "test", "mmm", 48_000, 1, 1)
    with pytest.raises(ValueError, match="kind"):
        ProjectMeasurement(str(uuid.uuid4()), "test", "unknown", 48_000, 1, 1)


def test_project_rejects_naive_timestamps() -> None:
    with pytest.raises(ValueError, match="timezone"):
        Project("test", created_at="2026-01-01T00:00:00", modified_at="2026-01-01T00:00:00")


def test_project_archive_rejects_unsupported_version(tmp_path) -> None:
    project, arrays = _project()
    path = save_project(project, arrays, tmp_path / "version.awavesq")
    rewritten = tmp_path / "bad-version.awavesq"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(rewritten, "w") as target:
        manifest = json.loads(source.read("manifest.json"))
        manifest["format_version"] = 99
        target.writestr("manifest.json", json.dumps(manifest))
        for name in source.namelist():
            if name != "manifest.json":
                target.writestr(name, source.read(name))
    with pytest.raises(ValueError, match="Unsupported AwaveSQ archive"):
        load_project(rewritten)


def test_project_archive_rejects_unsafe_paths(tmp_path) -> None:
    path = tmp_path / "unsafe.awavesq"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr("../escape.npy", b"no")
    with pytest.raises(ValueError, match="unsafe path"):
        load_project(path)


def test_project_archive_rejects_oversized_npy_header_before_allocation() -> None:
    measurement = ProjectMeasurement(
        str(uuid.uuid4()), "oversized", "recording", 48_000, 100_000_001, 1
    )
    buffer = BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer,
        {
            "descr": np.dtype(np.float64).str,
            "fortran_order": False,
            "shape": (100_000_001,),
        },
    )
    with pytest.raises(ValueError, match="maximum value count"):
        _load_measurement_array(buffer.getvalue(), measurement)


def test_project_archive_rejects_npy_payload_length_mismatch() -> None:
    measurement = ProjectMeasurement(
        str(uuid.uuid4()), "truncated", "recording", 48_000, 4, 1
    )
    buffer = BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer,
        {
            "descr": np.dtype(np.float64).str,
            "fortran_order": False,
            "shape": (4,),
        },
    )
    buffer.write(np.zeros(2, dtype=np.float64).tobytes())
    with pytest.raises(ValueError, match="payload length"):
        _load_measurement_array(buffer.getvalue(), measurement)


def test_project_rejects_modified_timestamp_before_creation() -> None:
    with pytest.raises(ValueError, match="earlier than created_at"):
        Project(
            "invalid chronology",
            created_at="2026-01-02T00:00:00+00:00",
            modified_at="2026-01-01T23:59:59+00:00",
        )


def test_project_target_curve_rejects_non_monotonic_frequency() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        ProjectTargetCurve(
            str(uuid.uuid4()), "invalid", (20.0, 100.0, 80.0), (1.0, 0.0, -1.0)
        )


def test_project_target_curve_rejects_mismatched_points() -> None:
    with pytest.raises(ValueError, match="paired points"):
        ProjectTargetCurve(
            str(uuid.uuid4()), "invalid", (20.0, 100.0), (1.0,)
        )


def test_project_archive_rejects_oversized_manifest_before_json_parse(tmp_path) -> None:
    path = tmp_path / "oversized-manifest.awavesq"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", b" " * (16 * 1024**2 + 1))
    with pytest.raises(ValueError, match="manifest exceeds"):
        load_project(path)


def test_project_target_curve_rejects_unrepresentably_large_integer() -> None:
    with pytest.raises(ValueError, match="Target frequencies"):
        ProjectTargetCurve(
            str(uuid.uuid4()), "invalid", (20.0, 10**1000), (1.0, 0.0)
        )


def test_project_archive_failed_save_preserves_existing_file(tmp_path) -> None:
    measurement_id = str(uuid.uuid4())
    project = Project(
        "atomic save",
        measurements=(
            ProjectMeasurement(measurement_id, "invalid", "recording", 48_000, 4, 1),
        ),
    )
    destination = tmp_path / "existing.awavesq"
    destination.write_bytes(b"previous valid content")

    with pytest.raises(ValueError, match="shape"):
        save_project(project, {measurement_id: np.zeros(3)}, destination)

    assert destination.read_bytes() == b"previous valid content"
    assert list(tmp_path.glob("existing.awavesq.*.tmp")) == []


def test_project_archive_fsync_failure_preserves_existing_file(tmp_path, monkeypatch) -> None:
    measurement_id = str(uuid.uuid4())
    project = Project(
        "fsync failure",
        measurements=(
            ProjectMeasurement(measurement_id, "trace", "recording", 48_000, 4, 1),
        ),
    )
    destination = tmp_path / "existing.awavesq"
    destination.write_bytes(b"previous archive")

    def fail_fsync(_file_descriptor: int) -> None:
        raise OSError("simulated storage flush failure")

    monkeypatch.setattr("awavesq.infrastructure.project_archive.os.fsync", fail_fsync)
    with pytest.raises(OSError, match="storage flush"):
        save_project(project, {measurement_id: np.zeros(4)}, destination)

    assert destination.read_bytes() == b"previous archive"
    assert list(tmp_path.glob("existing.awavesq.*.tmp")) == []


def test_project_archive_rejects_corrupted_deflate_stream(tmp_path) -> None:
    project, arrays = _project()
    path = save_project(project, arrays, tmp_path / "valid-compressed.awavesq")
    with zipfile.ZipFile(path, "r") as archive:
        info = archive.getinfo(f"arrays/{project.measurements[0].measurement_id}.npy")
        header = path.read_bytes()
        filename_length, extra_length = struct.unpack_from("<HH", header, info.header_offset + 26)
        data_offset = info.header_offset + 30 + filename_length + extra_length
        corrupted = bytearray(header)
        corrupted[data_offset + max(1, info.compress_size // 2)] ^= 0xFF
    damaged_path = tmp_path / "corrupted-deflate.awavesq"
    damaged_path.write_bytes(corrupted)

    with pytest.raises(ValueError, match="Cannot load AwaveSQ project"):
        load_project(damaged_path)


def test_project_archive_rejects_duplicate_zip_entries(tmp_path) -> None:
    path = tmp_path / "duplicate.awavesq"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr("manifest.json", "{}")
    with pytest.raises(ValueError, match="duplicate entries"):
        load_project(path)



def test_project_measurement_requires_complete_sweep_timing_identity() -> None:
    measurement_id = str(uuid.uuid4())
    with pytest.raises(ValueError, match="must be supplied together"):
        ProjectMeasurement(
            measurement_id, "Sweep", "sweep", 48_000, 512, 1,
            timing_reference_id="right_cdt",
        )
    with pytest.raises(ValueError, match="only valid for Sweep"):
        ProjectMeasurement(
            str(uuid.uuid4()), "MMM", "mmm", 48_000, 512, 1,
            timing_reference_id="right_cdt", timing_session_id="session-001",
        )



def test_sweep_derived_records_can_retain_timing_reference_provenance() -> None:
    source_id = str(uuid.uuid4())
    response_id = str(uuid.uuid4())
    impulse_id = str(uuid.uuid4())
    source = ProjectMeasurement(
        source_id, "Sweep source", "sweep", 48_000, 32, 1,
        timing_reference_id="right-cdt",
        timing_session_id="session-001",
    )
    response = ProjectMeasurement(
        response_id, "Sweep response", "response", 48_000, 3, 6,
        timing_reference_id="right-cdt",
        timing_session_id="session-001",
        source_measurement_id=source_id,
        data_role="sweep_analysis",
        analysis_metadata_json='{"format":"awavesq.sweep-analysis.v1"}',
    )
    impulse = ProjectMeasurement(
        impulse_id, "Sweep impulse", "impulse", 48_000, 32, 1,
        timing_reference_id="right-cdt",
        timing_session_id="session-001",
        source_measurement_id=source_id,
        data_role="sweep_impulse",
        analysis_metadata_json='{"format":"awavesq.sweep-impulse.v1"}',
    )

    project = Project(
        "Sweep timing provenance",
        measurements=(source, response, impulse),
    )

    assert project.measurements[1].timing_reference_id == "right-cdt"
    assert project.measurements[1].timing_session_id == "session-001"
    assert project.measurements[2].timing_reference_id == "right-cdt"
    assert project.measurements[2].timing_session_id == "session-001"


@pytest.mark.parametrize(
    ("derived_reference_id", "derived_session_id"),
    [
        ("left-cdt", "session-001"),
        ("right-cdt", "session-002"),
        (None, None),
    ],
)
def test_project_rejects_sweep_derived_record_with_mismatched_timing_identity(
    derived_reference_id, derived_session_id
) -> None:
    source_id = str(uuid.uuid4())
    source = ProjectMeasurement(
        source_id, "Sweep source", "sweep", 48_000, 32, 1,
        timing_reference_id="right-cdt",
        timing_session_id="session-001",
    )
    response = ProjectMeasurement(
        str(uuid.uuid4()), "Sweep response", "response", 48_000, 3, 6,
        timing_reference_id=derived_reference_id,
        timing_session_id=derived_session_id,
        source_measurement_id=source_id,
        data_role="sweep_analysis",
        analysis_metadata_json='{"format":"awavesq.sweep-analysis.v1"}',
    )

    with pytest.raises(ValueError, match="must match its source capture"):
        Project("Mismatched Sweep provenance", measurements=(source, response))


def test_analysis_arrays_and_source_link_round_trip(tmp_path) -> None:
    source_id = str(uuid.uuid4())
    analysis_id = str(uuid.uuid4())
    project = Project(
        "analysis persistence",
        measurements=(
            ProjectMeasurement(source_id, "Sweep source", "sweep", 48_000, 32, 1),
            ProjectMeasurement(
                analysis_id, "Sweep response", "response", 48_000, 3, 6,
                source_measurement_id=source_id,
                data_role="sweep_analysis",
                analysis_metadata_json='{"format":"awavesq.sweep-analysis.v1","clock_drift_ppm":2.5}',
            ),
        ),
    )
    arrays = {
        source_id: np.zeros(32, dtype=np.float64),
        analysis_id: np.array([
            [20.0, -3.0, 0.1, 0.2, 1.0, 1.0],
            [100.0, -1.0, 0.2, 0.1, 1.0, 1.0],
            [1000.0, 0.0, 0.3, 0.0, 1.0, 0.0],
        ]),
    }
    path = save_project(project, arrays, tmp_path / "analysis.awavesq")
    restored_project, restored_arrays = load_project(path)
    assert restored_project == project
    np.testing.assert_array_equal(restored_arrays[analysis_id], arrays[analysis_id])
    assert restored_project.measurements[1].source_measurement_id == source_id
    assert restored_project.measurements[1].data_role == "sweep_analysis"


def test_project_rejects_analysis_record_with_missing_source() -> None:
    with pytest.raises(ValueError, match="missing or incompatible source"):
        Project(
            "orphan analysis",
            measurements=(
                ProjectMeasurement(
                    str(uuid.uuid4()), "Orphan", "response", 48_000, 2, 3,
                    source_measurement_id=str(uuid.uuid4()),
                    data_role="mmm_analysis",
                    analysis_metadata_json='{"format":"awavesq.mmm-analysis.v1"}',
                ),
            ),
        )



def test_project_archive_round_trips_vehicle_system_configuration(tmp_path):
    project, arrays = _project()
    target_id = project.target_curves[0].target_curve_id
    system = SystemConfiguration(
        dsp_channel_count=8,
        speakers=(
            VehicleSpeaker(
                speaker_id=str(uuid.uuid4()),
                name="Left fullrange",
                position=SpeakerPosition.FRONT_PILLAR,
                side=SpeakerSide.LEFT,
                speaker_type=SpeakerType.FULLRANGE,
                dsp_channel_ids=(1,),
                acoustic_hpf=AcousticCrossover(
                    CrossoverKind.HIGH_PASS, 400.0, CrossoverAlignment.LINKWITZ_RILEY, 24
                ),
            ),
            VehicleSpeaker(
                speaker_id=str(uuid.uuid4()),
                name="Subwoofer",
                position=SpeakerPosition.TRUNK,
                side=SpeakerSide.CENTER,
                speaker_type=SpeakerType.SUBWOOFER,
                dsp_channel_ids=(7, 8),
                acoustic_hpf=AcousticCrossover(
                    CrossoverKind.HIGH_PASS, 20.0, CrossoverAlignment.LINKWITZ_RILEY, 24
                ),
                acoustic_lpf=None,
            ),
        ),
        target_curve_id=target_id,
    )
    expected = replace(project, system_configuration=system)
    path = save_project(expected, arrays, tmp_path / "configured.awavesq")
    actual, _ = load_project(path)
    assert actual == expected
    assert actual.system_configuration is not None
    assert actual.system_configuration.free_dsp_channels == (2, 3, 4, 5, 6)


def test_project_without_system_configuration_remains_loadable(tmp_path):
    expected, arrays = _project()
    path = save_project(expected, arrays, tmp_path / "legacy-compatible.awavesq")
    actual, _ = load_project(path)
    assert actual.system_configuration is None


def test_project_rejects_system_configuration_with_missing_target_curve():
    from dataclasses import replace

    project, _ = _project()
    system = SystemConfiguration(2, (), str(uuid.uuid4()))
    with pytest.raises(ValueError, match="missing target curve"):
        replace(project, system_configuration=system)

from __future__ import annotations

import json

import pytest

from awavesq.application.ports.audio import UsbMicrophoneDescriptor
from awavesq.infrastructure.microphone_calibration_store import MicrophoneCalibrationStore


def microphone(serial: str | None = "EM01-REAL-SERIAL") -> UsbMicrophoneDescriptor:
    return UsbMicrophoneDescriptor(
        device_id="em01",
        name="Eversolo EM-01",
        sample_rates_hz=(48_000,),
        input_channels=1,
        usb_transport_id=r"USB\VID_1234&PID_5678\PNP-INSTANCE",
        manufacturer="Eversolo",
        product="EM-01",
        vendor_id=0x1234,
        product_id=0x5678,
        serial_number=serial,
        default_sample_rate_hz=48_000,
    )


def calibration_file(path, offset: float = 0.0):
    path.write_text(
        f"20 {offset}\n100 0\n1000 1\n10000 0\n20000 {offset}\n",
        encoding="utf-8",
    )
    return path


def test_calibration_assignments_are_bound_to_serial_and_orientation(tmp_path) -> None:
    store = MicrophoneCalibrationStore(tmp_path / "calibrations.json")
    zero = calibration_file(tmp_path / "em01_0deg.txt", 0.25)
    ninety = calibration_file(tmp_path / "em01_90deg.txt", -0.5)

    assignment0 = store.register(microphone(), "0deg", zero)
    assignment90 = store.register(microphone(), "90deg", ninety)

    assert assignment0.serial_number == "EM01-REAL-SERIAL"
    assert assignment0.orientation == "0deg"
    assert assignment0.sha256 != assignment90.sha256
    assert len(store.assignments_for(microphone())) == 2

    resolved0 = store.resolve(microphone(), "0deg")
    resolved90 = store.resolve(microphone(), "90deg")
    assert resolved0 is not None and resolved90 is not None
    assert resolved0.assignment.file_path.endswith("em01_0deg.txt")
    assert resolved90.assignment.file_path.endswith("em01_90deg.txt")
    assert resolved0.curve.correction_db[0] == pytest.approx(0.25)
    assert resolved90.curve.correction_db[0] == pytest.approx(-0.5)


def test_calibration_is_not_auto_assigned_to_another_microphone_serial(tmp_path) -> None:
    store = MicrophoneCalibrationStore(tmp_path / "calibrations.json")
    path = calibration_file(tmp_path / "em01.txt")
    store.register(microphone(), "0deg", path)

    other = microphone("DIFFERENT-SERIAL")
    assert store.resolve(other, "0deg") is None


def test_calibration_binding_requires_a_verified_usb_serial(tmp_path) -> None:
    store = MicrophoneCalibrationStore(tmp_path / "calibrations.json")
    path = calibration_file(tmp_path / "em01.txt")
    with pytest.raises(ValueError, match="verified serial"):
        store.register(microphone(None), "0deg", path)


def test_calibration_hash_change_invalidates_automatic_resolution(tmp_path) -> None:
    store = MicrophoneCalibrationStore(tmp_path / "calibrations.json")
    path = calibration_file(tmp_path / "em01.txt")
    store.register(microphone(), "0deg", path)
    path.write_text("20 1\n100 0\n1000 1\n10000 0\n20000 0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="has changed"):
        store.resolve(microphone(), "0deg")


def test_calibration_registry_rejects_corrupt_index(tmp_path) -> None:
    index = tmp_path / "calibrations.json"
    index.write_text(json.dumps({"version": 999, "assignments": []}), encoding="utf-8")
    store = MicrophoneCalibrationStore(index)
    with pytest.raises(ValueError, match="unsupported format"):
        store.assignments_for(microphone())


def test_calibration_registration_replaces_only_same_orientation(tmp_path) -> None:
    store = MicrophoneCalibrationStore(tmp_path / "calibrations.json")
    first = calibration_file(tmp_path / "first.txt", 0.1)
    second = calibration_file(tmp_path / "second.txt", 0.2)
    ninety = calibration_file(tmp_path / "ninety.txt", 0.3)
    store.register(microphone(), "0deg", first)
    store.register(microphone(), "90deg", ninety)
    store.register(microphone(), "0deg", second)

    assignments = store.assignments_for(microphone())
    assert len(assignments) == 2
    assert store.resolve(microphone(), "0deg").assignment.file_path.endswith("second.txt")
    assert store.resolve(microphone(), "90deg").assignment.file_path.endswith("ninety.txt")



def test_unknown_usb_microphone_can_have_its_own_serial_bound_calibration(tmp_path) -> None:
    store = MicrophoneCalibrationStore(tmp_path / "calibrations.json")
    generic = UsbMicrophoneDescriptor(
        device_id="generic-usb",
        name="USB Measurement Microphone",
        sample_rates_hz=(48_000,),
        input_channels=1,
        usb_transport_id=r"USB\VID_4321&PID_8765\DEVICE-INSTANCE",
        manufacturer="Example Audio",
        product="Measurement Mic",
        vendor_id=0x4321,
        product_id=0x8765,
        serial_number="MIC-SERIAL-1",
    )
    path = calibration_file(tmp_path / "generic.txt")
    store.register(generic, "0deg", path)
    assert store.resolve(generic, "0deg") is not None

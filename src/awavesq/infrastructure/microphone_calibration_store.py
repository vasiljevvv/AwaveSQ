"""Serial-bound microphone calibration assignments with hash verification."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from awavesq.application.microphone_profiles import detect_usb_microphone_profile
from awavesq.application.ports.audio import UsbMicrophoneDescriptor
from awavesq.core.calibration import CalibrationCurve
from awavesq.infrastructure.calibration_files import load_calibration

CalibrationOrientation = Literal["0deg", "90deg"]


@dataclass(frozen=True, slots=True)
class MicrophoneCalibrationAssignment:
    profile_id: str
    manufacturer: str
    product: str
    serial_number: str
    vendor_id: int | None
    product_id: int | None
    orientation: CalibrationOrientation
    file_path: str
    sha256: str
    minimum_frequency_hz: float
    maximum_frequency_hz: float


@dataclass(frozen=True, slots=True)
class ResolvedMicrophoneCalibration:
    assignment: MicrophoneCalibrationAssignment
    curve: CalibrationCurve


class MicrophoneCalibrationStore:
    """Persist 0°/90° calibration files against one exact USB microphone serial.

    A calibration file is never auto-applied by model name alone. The USB
    device must expose a real serial number, and the file hash is rechecked
    every time it is resolved.
    """

    VERSION = 1

    def __init__(self, index_path: str | Path) -> None:
        self.index_path = Path(index_path)

    @staticmethod
    def _identity(microphone: UsbMicrophoneDescriptor) -> tuple[str, str, int | None, int | None]:
        profile = detect_usb_microphone_profile(microphone)
        if profile is not None:
            profile_id = profile.profile_id
        elif microphone.vendor_id is not None and microphone.product_id is not None:
            profile_id = f"usb:{microphone.vendor_id:04x}:{microphone.product_id:04x}"
        else:
            raise ValueError(
                "Unknown microphone needs explicit USB VID/PID identity before calibration can be bound."
            )
        serial = (microphone.serial_number or "").strip()
        if not serial:
            raise ValueError(
                "The USB device has no verified serial number; automatic calibration binding is unsafe."
            )
        return profile_id, serial, microphone.vendor_id, microphone.product_id

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _read(self) -> list[dict[str, object]]:
        if not self.index_path.exists():
            return []
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Calibration index cannot be read: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("version") != self.VERSION:
            raise ValueError("Calibration index has an unsupported format version.")
        assignments = payload.get("assignments")
        if not isinstance(assignments, list) or any(not isinstance(item, dict) for item in assignments):
            raise ValueError("Calibration index assignments are malformed.")
        return assignments

    def assignments_for(
        self, microphone: UsbMicrophoneDescriptor
    ) -> tuple[MicrophoneCalibrationAssignment, ...]:
        profile_id, serial, vendor_id, product_id = self._identity(microphone)
        matches: list[MicrophoneCalibrationAssignment] = []
        for item in self._read():
            if (
                item.get("profile_id") != profile_id
                or item.get("serial_number") != serial
                or item.get("vendor_id") != vendor_id
                or item.get("product_id") != product_id
            ):
                continue
            try:
                matches.append(MicrophoneCalibrationAssignment(**item))  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError("Calibration index contains an invalid assignment.") from exc
        return tuple(matches)

    def register(
        self,
        microphone: UsbMicrophoneDescriptor,
        orientation: CalibrationOrientation,
        file_path: str | Path,
    ) -> MicrophoneCalibrationAssignment:
        if orientation not in ("0deg", "90deg"):
            raise ValueError("Calibration orientation must be 0deg or 90deg.")
        profile_id, serial, vendor_id, product_id = self._identity(microphone)
        path = Path(file_path).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("Calibration path must point to a regular file.")
        curve = load_calibration(path)
        assignment = MicrophoneCalibrationAssignment(
            profile_id=profile_id,
            manufacturer=microphone.manufacturer or "",
            product=microphone.product or "",
            serial_number=serial,
            vendor_id=vendor_id,
            product_id=product_id,
            orientation=orientation,
            file_path=str(path),
            sha256=self._sha256(path),
            minimum_frequency_hz=float(curve.frequencies_hz[0]),
            maximum_frequency_hz=float(curve.frequencies_hz[-1]),
        )
        records = [
            item for item in self._read()
            if not (
                item.get("profile_id") == profile_id
                and item.get("serial_number") == serial
                and item.get("vendor_id") == vendor_id
                and item.get("product_id") == product_id
                and item.get("orientation") == orientation
            )
        ]
        records.append({
            "profile_id": assignment.profile_id,
            "manufacturer": assignment.manufacturer,
            "product": assignment.product,
            "serial_number": assignment.serial_number,
            "vendor_id": assignment.vendor_id,
            "product_id": assignment.product_id,
            "orientation": assignment.orientation,
            "file_path": assignment.file_path,
            "sha256": assignment.sha256,
            "minimum_frequency_hz": assignment.minimum_frequency_hz,
            "maximum_frequency_hz": assignment.maximum_frequency_hz,
        })
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"version": self.VERSION, "assignments": records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self.index_path)
        return assignment

    def resolve(
        self,
        microphone: UsbMicrophoneDescriptor,
        orientation: CalibrationOrientation,
    ) -> ResolvedMicrophoneCalibration | None:
        matches = [
            item for item in self.assignments_for(microphone)
            if item.orientation == orientation
        ]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("Multiple calibration assignments match this microphone and orientation.")
        assignment = matches[0]
        path = Path(assignment.file_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Assigned calibration file is missing: {assignment.file_path}"
            )
        actual_hash = self._sha256(path)
        if actual_hash != assignment.sha256:
            raise ValueError(
                "Calibration file has changed since assignment; re-register it before measurement."
            )
        return ResolvedMicrophoneCalibration(assignment, load_calibration(path))

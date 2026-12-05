"""Calibration-file parsing adapter; numerical interpolation lives in core."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from awavesq.core.calibration import CalibrationCurve


def load_calibration(path: str | Path) -> CalibrationCurve:
    """Load a two-column frequency/correction TXT, CSV, or FRD file.

    Headers and comments are ignored. Semicolon-, tab-, and whitespace-
    delimited files may use decimal commas. Comma-delimited CSV must use
    decimal points because comma decimals and comma column separators are
    inherently ambiguous.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    rows: list[tuple[float, float]] = []
    for line_number, line in enumerate(
        file_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "*", "//")):
            continue

        if ";" in stripped:
            delimiter = "semicolon"
            parts = stripped.split(";")
        elif "\t" in stripped:
            delimiter = "tab"
            parts = stripped.split("\t")
        elif "," in stripped and len(stripped.split()) == 1:
            delimiter = "comma"
            parts = stripped.split(",")
            if len(parts) != 2:
                raise ValueError(
                    f"Ambiguous comma-delimited calibration row at line {line_number}; "
                    "use decimal points in CSV or semicolon separators for decimal commas."
                )
        else:
            delimiter = "whitespace"
            parts = stripped.split()

        if len(parts) < 2:
            continue

        def parse_number(value: str, row_delimiter: str) -> float:
            candidate = value.strip()
            if row_delimiter != "comma":
                candidate = candidate.replace(",", ".")
            return float(candidate)

        try:
            frequency_hz = parse_number(parts[0], delimiter)
        except ValueError:
            # Text headers are allowed, but a row beginning with a numeric
            # frequency must not silently shift columns when its correction
            # field is malformed or missing.
            try:
                float(parts[0].strip().replace(",", "."))
            except ValueError:
                continue
            raise ValueError(
                f"Invalid correction value at line {line_number}."
            ) from None

        if len(parts) < 2 or not parts[1].strip():
            raise ValueError(f"Missing correction value at line {line_number}.")
        try:
            correction_db = parse_number(parts[1], delimiter)
        except ValueError:
            raise ValueError(f"Invalid correction value at line {line_number}.") from None

        if not np.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError(f"Frequency must be finite and positive at line {line_number}.")
        if not np.isfinite(correction_db):
            raise ValueError(f"Correction must be finite at line {line_number}.")
        rows.append((frequency_hz, correction_db))

    if len(rows) < 3:
        raise ValueError("Calibration file contains fewer than three valid frequency/dB points.")

    data = np.asarray(rows, dtype=np.float64)
    data = data[np.argsort(data[:, 0], kind="stable")]
    # Preserve the last occurrence of a duplicated frequency.
    reversed_data = data[::-1]
    _, reverse_indices = np.unique(reversed_data[:, 0], return_index=True)
    selected = reversed_data[np.sort(reverse_indices)][::-1]
    selected = selected[np.argsort(selected[:, 0], kind="stable")]
    return CalibrationCurve(
        frequencies_hz=selected[:, 0],
        correction_db=selected[:, 1],
        source=str(file_path),
    )

"""Calibration-file parsing adapter; numerical interpolation lives in core."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from awavesq.core.calibration import CalibrationCurve


def load_calibration(path: str | Path) -> CalibrationCurve:
    """Load a REW-style two-column TXT/CSV/FRD file.

    Headers/comments are ignored. The first two numeric columns are frequency
    in Hz and correction in dB. Decimal commas are accepted for semicolon- or
    whitespace-delimited files.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    rows: list[tuple[float, float]] = []
    for line in file_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "*", "//")):
            continue
        if ";" in stripped:
            parts = stripped.split(";")
        elif "\t" in stripped:
            parts = stripped.split("\t")
        else:
            parts = stripped.split()
            if len(parts) == 1 and "," in stripped:
                parts = stripped.split(",")
        values: list[float] = []
        for part in parts:
            candidate = part.strip().strip(",")
            try:
                values.append(float(candidate.replace(",", ".")))
            except ValueError:
                continue
        if len(values) >= 2 and np.isfinite(values[0]) and values[0] > 0:
            if np.isfinite(values[1]):
                rows.append((values[0], values[1]))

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

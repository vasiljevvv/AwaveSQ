"""Strict parser for user-supplied TXT target curves.

Accepted data rows contain exactly two numeric columns: frequency in Hz and
level in dB. Columns may be separated by whitespace, tab, comma, semicolon or
colon. Blank lines and lines beginning with # or // are ignored. A single
recognizable header row is allowed. Input order is significant and must be
strictly increasing; the parser never silently sorts or repairs user data.
"""
from __future__ import annotations

import math
import re


_SPLIT = re.compile(r"[\\s,;:]+")
_HEADER_WORDS = ("freq", "frequency", "hz", "level", "db")


def parse_target_curve_txt(content: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Parse UTF-8 TXT content into validated (frequency, level) tuples."""
    if not isinstance(content, str):
        raise TypeError("Содержимое TXT должно быть текстом.")
    frequencies: list[float] = []
    levels: list[float] = []
    header_seen = False

    for line_number, raw_line in enumerate(content.lstrip("\\ufeff").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        line = re.split(r"\\s+#|\\s+//", line, maxsplit=1)[0].strip()
        if not line:
            continue
        fields = [item for item in _SPLIT.split(line) if item]
        if len(fields) != 2:
            raise ValueError(
                f"Строка {line_number}: ожидались два столбца — частота (Гц) и уровень (дБ)."
            )
        try:
            frequency, level = (float(item) for item in fields)
        except ValueError:
            lowered = " ".join(fields).lower()
            if not frequencies and not header_seen and any(word in lowered for word in _HEADER_WORDS):
                header_seen = True
                continue
            raise ValueError(f"Строка {line_number}: обнаружено нечисловое значение.") from None
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError(f"Строка {line_number}: частота должна быть конечным положительным числом.")
        if not math.isfinite(level) or abs(level) > 100:
            raise ValueError(f"Строка {line_number}: уровень должен быть в диапазоне от −100 до +100 дБ.")
        if frequencies and frequency <= frequencies[-1]:
            raise ValueError(
                f"Строка {line_number}: частоты должны строго возрастать; "
                "дубликаты и несортированные строки не допускаются."
            )
        frequencies.append(frequency)
        levels.append(level)

    if len(frequencies) < 2:
        raise ValueError("TXT-файл должен содержать не менее двух корректных точек.")
    return tuple(frequencies), tuple(levels)

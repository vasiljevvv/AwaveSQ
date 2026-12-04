from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from awavesq.ui.components.xy_plot import XYTrace  # noqa: E402


def test_xy_trace_preserves_values_and_validity_mask() -> None:
    trace = XYTrace(
        label="Impulse response",
        x_values=(0.0, 0.1, 0.2),
        y_values=(0.0, 1.0, 0.0),
        valid_mask=(True, True, False),
    )
    assert trace.x_values == (0.0, 0.1, 0.2)
    assert trace.y_values == (0.0, 1.0, 0.0)
    assert trace.valid_mask == (True, True, False)


@pytest.mark.parametrize(
    ("x_values", "y_values", "valid_mask"),
    [
        ((0.0, 0.1), (0.0,), (True, True)),
        ((0.0, 0.0), (0.0, 1.0), (True, True)),
        ((0.0, float("nan")), (0.0, 1.0), (True, True)),
        ((0.0, 0.1), (0.0, float("inf")), (True, True)),
    ],
)
def test_xy_trace_rejects_malformed_data(x_values, y_values, valid_mask) -> None:
    with pytest.raises(ValueError):
        XYTrace("invalid", x_values, y_values, valid_mask)

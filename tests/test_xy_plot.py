from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from awavesq.ui.components.xy_plot import XYPlot, XYTrace  # noqa: E402


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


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


def test_xy_plot_accepts_valid_autoscaled_axes(application) -> None:
    plot = XYPlot(
        x_label="Time, ms",
        y_label="Amplitude",
        x_range=(0.0, 10.0),
        y_range=(-1.0, 1.0),
    )
    plot.set_ranges(
        (2.0, 8.0),
        (-0.25, 0.75),
        x_ticks=((2.0, "2"), (5.0, "5"), (8.0, "8")),
        y_ticks=((-0.25, "-0.25"), (0.25, "0.25"), (0.75, "0.75")),
    )
    assert plot.x_range == (2.0, 8.0)
    assert plot.y_range == (-0.25, 0.75)


def test_xy_plot_rejects_nonpositive_log_axis_range(application) -> None:
    plot = XYPlot(
        x_label="Frequency, Hz",
        y_label="Phase, degrees",
        x_range=(20.0, 20_000.0),
        y_range=(-180.0, 180.0),
        x_scale="log",
    )
    with pytest.raises(ValueError):
        plot.set_ranges((-1.0, 100.0), (-90.0, 90.0))


def test_xy_plot_reset_restores_last_autoscale_range(application) -> None:
    plot = XYPlot(
        x_label="Time, ms",
        y_label="Amplitude",
        x_range=(0.0, 10.0),
        y_range=(-1.0, 1.0),
    )
    plot.set_ranges((2.0, 8.0), (-0.5, 0.5))
    plot.set_ranges((3.0, 7.0), (-0.25, 0.25), remember=False)
    plot.reset_view()
    assert plot.x_range == (2.0, 8.0)
    assert plot.y_range == (-0.5, 0.5)


def test_xy_plot_regenerates_ticks_for_zoomed_ranges(application) -> None:
    plot = XYPlot(
        x_label="Frequency, Hz",
        y_label="Phase, degrees",
        x_range=(20.0, 20_000.0),
        y_range=(-180.0, 180.0),
        x_scale="log",
    )
    plot.set_ranges((300.0, 900.0), (-30.0, 30.0), remember=False)
    assert plot.x_ticks
    assert all(300.0 <= value <= 900.0 for value, _ in plot.x_ticks)
    assert plot.y_ticks
    assert all(-30.0 <= value <= 30.0 for value, _ in plot.y_ticks)



def test_xy_plot_legend_click_toggles_trace_visibility(application) -> None:
    plot = XYPlot(
        x_label="Frequency, Hz",
        y_label="Phase, degrees",
        x_range=(20.0, 20_000.0),
        y_range=(-360.0, 360.0),
        x_scale="log",
    )
    plot.resize(800, 360)
    plot.set_traces((
        XYTrace("Sweep L", (100.0, 1_000.0), (10.0, 20.0), (True, True)),
        XYTrace("Sweep R", (100.0, 1_000.0), (-10.0, -20.0), (True, True)),
    ))
    plot.show()
    application.processEvents()

    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=QPoint(100, 8))
    assert tuple(trace.label for trace in plot.visible_traces) == ("Sweep R",)

    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=QPoint(100, 8))
    assert tuple(trace.label for trace in plot.visible_traces) == ("Sweep L", "Sweep R")
    plot.close()

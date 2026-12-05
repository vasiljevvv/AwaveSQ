from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from awavesq.ui.components.frequency_response_plot import (
    FrequencyResponsePlot,
    FrequencyTrace,
)


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_frequency_response_plot_renders_empty_state(application) -> None:
    plot = FrequencyResponsePlot()
    plot.resize(900, 420)
    plot.show()
    application.processEvents()

    pixmap = QPixmap(plot.size())
    plot.render(pixmap)

    assert plot.traces == ()
    assert plot.frequency_range_hz == (20.0, 20_000.0)
    assert plot.level_range_db == (-30.0, 30.0)
    plot.close()


def test_frequency_response_plot_accepts_trace_and_preserves_invalid_gaps(application) -> None:
    plot = FrequencyResponsePlot()
    trace = FrequencyTrace(
        label="Left MMM",
        frequency_hz=(20.0, 40.0, 80.0, 160.0, 320.0),
        level_db=(1.0, 2.0, float("nan"), 4.0, 5.0),
        valid_mask=(True, True, False, True, True),
    )

    plot.set_traces((trace,))

    assert plot.traces == (trace,)
    plot.resize(800, 360)
    plot.show()
    application.processEvents()
    pixmap = QPixmap(plot.size())
    plot.render(pixmap)
    plot.close()


def test_frequency_trace_copies_mutable_input_sequences() -> None:
    frequencies = [20.0, 40.0]
    levels = [0.0, 1.0]
    validity = [True, True]
    trace = FrequencyTrace(
        label="Copied",
        frequency_hz=frequencies,
        level_db=levels,
        valid_mask=validity,
    )

    frequencies[0] = 100.0
    levels[0] = 99.0
    validity[0] = False

    assert trace.frequency_hz == (20.0, 40.0)
    assert trace.level_db == (0.0, 1.0)
    assert trace.valid_mask == (True, True)


def test_frequency_trace_rejects_non_monotonic_frequency_axis() -> None:
    with pytest.raises(ValueError, match="increasing"):
        FrequencyTrace(
            label="Invalid",
            frequency_hz=(20.0, 80.0, 40.0),
            level_db=(0.0, 1.0, 2.0),
            valid_mask=(True, True, True),
        )


def test_frequency_response_plot_rejects_invalid_axis_ranges(application) -> None:
    plot = FrequencyResponsePlot()

    with pytest.raises(ValueError, match="Frequency range"):
        plot.set_frequency_range(100.0, 100.0)
    with pytest.raises(ValueError, match="Level range"):
        plot.set_level_range(10.0, -10.0)

    plot.close()

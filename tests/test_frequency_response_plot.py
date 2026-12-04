from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from awavesq.ui.components.frequency_response_plot import FrequencyResponsePlot, FrequencyTrace  # noqa: E402


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_frequency_plot_autoscales_only_valid_visible_samples(application) -> None:
    plot = FrequencyResponsePlot()
    plot.set_traces((
        FrequencyTrace(
            label="Test",
            frequency_hz=(20.0, 100.0, 1_000.0, 10_000.0, 20_000.0),
            level_db=(-40.0, -6.0, 0.0, 6.0, 40.0),
            valid_mask=(True, True, True, False, True),
        ),
    ))
    plot.set_frequency_range(50.0, 2_000.0)
    assert plot.autoscale_level(padding_db=2.0)
    minimum, maximum = plot.level_range_db
    assert minimum < -6.0
    assert maximum > 0.0
    assert maximum < 10.0


def test_frequency_plot_autoscale_reports_no_visible_valid_data(application) -> None:
    plot = FrequencyResponsePlot()
    plot.set_traces((
        FrequencyTrace(
            label="Outside range",
            frequency_hz=(30_000.0, 35_000.0),
            level_db=(0.0, 3.0),
            valid_mask=(True, True),
        ),
    ))
    assert not plot.autoscale_level()
    assert plot.level_range_db == (-30.0, 30.0)


def test_frequency_plot_reset_restores_full_range(application) -> None:
    plot = FrequencyResponsePlot()
    plot.set_frequency_range(100.0, 2_000.0)
    plot.set_level_range(-10.0, 10.0)
    plot.reset_view()
    assert plot.frequency_range_hz == (20.0, 20_000.0)
    assert plot.level_range_db == (-30.0, 30.0)


def test_frequency_plot_grid_adapts_to_zoomed_axes(application) -> None:
    plot = FrequencyResponsePlot()
    plot.set_frequency_range(300.0, 900.0)
    plot.set_level_range(-2.0, 2.0)
    assert plot._frequency_ticks()
    assert all(300.0 <= value <= 900.0 for value, _ in plot._frequency_ticks())
    assert plot._level_ticks()
    assert all(-2.0 <= value <= 2.0 for value in plot._level_ticks())

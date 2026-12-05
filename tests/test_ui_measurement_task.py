from __future__ import annotations

from threading import Event, get_ident
import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication
from PySide6.QtTest import QSignalSpy

from awavesq.ui.measurement_task import MeasurementTask


@pytest.fixture
def app():
    instance = QCoreApplication.instance() or QCoreApplication([])
    return instance


def _wait_for(spy: QSignalSpy, app: QCoreApplication) -> None:
    deadline = time.monotonic() + 5.0
    while spy.count() == 0 and time.monotonic() < deadline:
        app.processEvents()
        spy.wait(50)
    app.processEvents()
    assert spy.count() == 1


def test_measurement_task_runs_off_gui_thread_and_returns_result(app):
    gui_thread = get_ident()
    worker_threads: list[int] = []

    def operation(cancel: Event) -> str:
        worker_threads.append(get_ident())
        return "captured"

    task = MeasurementTask(operation)
    result_spy = QSignalSpy(task.completed)
    finished_spy = QSignalSpy(task.finished)
    task.start()
    _wait_for(finished_spy, app)

    assert result_spy.count() == 1
    assert result_spy.at(0)[0] == "captured"
    assert worker_threads[0] != gui_thread
    assert task.wait(1000)


def test_measurement_task_always_runs_cleanup_after_operation_error(app):
    cleanup_threads: list[int] = []

    def operation(cancel: Event) -> None:
        raise RuntimeError("device failure")

    task = MeasurementTask(operation, cleanup=lambda: cleanup_threads.append(get_ident()))
    failed_spy = QSignalSpy(task.failed)
    finished_spy = QSignalSpy(task.finished)
    task.start()
    _wait_for(finished_spy, app)
    assert task.wait(1000)

    assert failed_spy.count() == 1
    assert "device failure" in failed_spy.at(0)[0]
    assert len(cleanup_threads) == 1
    assert cleanup_threads[0] != get_ident()


def test_measurement_task_cooperative_cancellation_is_reported(app):
    observed: list[bool] = []

    def operation(cancel: Event) -> str:
        while not cancel.wait(0.005):
            pass
        observed.append(cancel.is_set())
        return "stopped"

    task = MeasurementTask(operation)
    cancelled_spy = QSignalSpy(task.cancelled)
    finished_spy = QSignalSpy(task.finished)
    task.start()
    task.cancel()
    _wait_for(finished_spy, app)
    assert task.wait(1000)

    assert observed == [True]
    assert cancelled_spy.count() == 1


def test_measurement_task_rejects_restart(app):
    task = MeasurementTask(lambda cancel: None)
    finished_spy = QSignalSpy(task.finished)
    task.start()
    _wait_for(finished_spy, app)
    assert task.wait(1000)
    with pytest.raises(RuntimeError, match="only be started once"):
        task.start()


def test_measurement_task_reports_explicit_cancellation_without_failure(app):
    from concurrent.futures import CancelledError

    task = MeasurementTask(lambda cancel: (_ for _ in ()).throw(CancelledError("cancelled")))
    cancelled_spy = QSignalSpy(task.cancelled)
    failed_spy = QSignalSpy(task.failed)
    finished_spy = QSignalSpy(task.finished)
    task.start()
    _wait_for(finished_spy, app)
    assert task.wait(1000)
    assert cancelled_spy.count() == 1
    assert failed_spy.count() == 0

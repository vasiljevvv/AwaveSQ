"""Qt worker boundary for long-running measurement operations.

The worker never touches widgets. A task callable receives a cooperative
cancellation event and must check it between bounded I/O operations. Resource
cleanup is supplied separately and is guaranteed to run in the worker thread.
"""
from __future__ import annotations

from collections.abc import Callable
from threading import Event
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal


MeasurementCallable = Callable[[Event], Any]
CleanupCallable = Callable[[], None]


class MeasurementTask(QObject):
    """Run one measurement callable off the GUI thread with deterministic cleanup."""

    started = Signal()
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    finished = Signal()

    def __init__(
        self,
        operation: MeasurementCallable,
        *,
        cleanup: CleanupCallable | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        if not callable(operation):
            raise TypeError("operation must be callable.")
        if cleanup is not None and not callable(cleanup):
            raise TypeError("cleanup must be callable.")
        self._operation = operation
        self._cleanup = cleanup
        self._cancel_event = Event()
        self._started_once = False
        self._thread = QThread(self)
        self.moveToThread(self._thread)
        self._thread.started.connect(self._run)
        self.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)

    @property
    def is_running(self) -> bool:
        return self._thread.isRunning()

    @property
    def cancellation_requested(self) -> bool:
        return self._cancel_event.is_set()

    def start(self) -> None:
        if self._started_once:
            raise RuntimeError("Measurement task instances can only be started once.")
        self._started_once = True
        self._thread.start()

    def cancel(self) -> None:
        """Request cooperative cancellation; the operation must observe the event."""
        self._cancel_event.set()

    def wait(self, milliseconds: int = -1) -> bool:
        """Wait for the worker thread; intended for shutdown and tests, not GUI slots."""
        return self._thread.wait(milliseconds)

    def _run(self) -> None:
        self.started.emit()
        try:
            result = self._operation(self._cancel_event)
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.completed.emit(result)
        except Exception as exc:  # noqa: BLE001 - marshal worker failures to the UI
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if self._cleanup is not None:
                try:
                    self._cleanup()
                except Exception as exc:  # noqa: BLE001 - cleanup errors are observable
                    self.failed.emit(f"Cleanup {type(exc).__name__}: {exc}")
            self.finished.emit()

"""Qt worker boundary for long-running measurement operations.

The controller stays on the GUI thread; only the private worker executes the
operation and resource cleanup. Callables receive a cooperative cancellation
event and must check it between bounded I/O operations.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from threading import Event
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot


MeasurementCallable = Callable[[Event], Any]
CleanupCallable = Callable[[], None]


class _MeasurementWorker(QObject):
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    finished = Signal()

    def __init__(
        self,
        operation: MeasurementCallable,
        cleanup: CleanupCallable | None,
        cancel_event: Event,
    ) -> None:
        super().__init__()
        self._operation = operation
        self._cleanup = cleanup
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            result = self._operation(self._cancel_event)
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.completed.emit(result)
        except CancelledError:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001 - marshal worker failures to the UI
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if self._cleanup is not None:
                try:
                    self._cleanup()
                except Exception as exc:  # noqa: BLE001 - cleanup errors are observable
                    self.failed.emit(f"Cleanup {type(exc).__name__}: {exc}")
            self.finished.emit()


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
        self._cancel_event = Event()
        self._started_once = False
        self._thread = QThread(self)
        self._worker = _MeasurementWorker(operation, cleanup, self._cancel_event)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self.started)
        self._thread.started.connect(self._worker.run)
        self._worker.completed.connect(self.completed)
        self._worker.failed.connect(self.failed)
        self._worker.cancelled.connect(self.cancelled)
        self._worker.finished.connect(self.finished)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)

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

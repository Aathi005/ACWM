"""Regression tests for the ``run.py`` CLI.

``python run.py both`` used to start Uvicorn in a ``threading.Thread``. Uvicorn's
``--reload`` supervisor installs signal handlers, and a handler can only be
installed from the main thread of the main interpreter, so the reloader crashed
on Windows with::

    ValueError: signal only works in main thread of the main interpreter

These tests pin the replacement behaviour: the backend is launched with
``subprocess.Popen`` (never a thread) and is always terminated, including when
the frontend exits abnormally or the user presses Ctrl+C.

Strict Python 3.9.6: no PEP 604 unions, no lowercase builtin generics.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from typing import Any, List, Optional
from unittest import mock

import pytest

import run


class _FakeProc:
    """Minimal stand-in for ``subprocess.Popen``."""

    def __init__(self, wait_exc: Optional[BaseException] = None) -> None:
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls: List[Optional[float]] = []
        self._wait_exc = wait_exc

    def terminate(self) -> None:
        self.terminate_calls += 1

    def wait(self, timeout: Optional[float] = None) -> int:
        self.wait_calls.append(timeout)
        if self._wait_exc is not None:
            exc = self._wait_exc
            self._wait_exc = None
            raise exc
        return 0

    def kill(self) -> None:
        self.kill_calls += 1


def _patch(proc: Any):
    """Return the patchers for Popen, sleep and start_frontend."""
    return (
        mock.patch("run.subprocess.Popen", return_value=proc),
        mock.patch("run.time.sleep"),
        mock.patch("run.start_frontend"),
    )


def test_start_both_launches_uvicorn_as_child_process() -> None:
    proc = _FakeProc()
    popen, sleep, frontend = _patch(proc)
    with popen as popen_mock, sleep as sleep_mock, frontend as frontend_mock:
        run.start_both("127.0.0.1", 8123, 8599)

    popen_mock.assert_called_once()
    command = popen_mock.call_args[0][0]
    assert command[:3] == [sys.executable, "-m", "uvicorn"]
    assert "app.backend.main:app" in command
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8123"
    assert "--reload" in command
    assert command[command.index("--log-level") + 1] == "info"

    sleep_mock.assert_called_once_with(2)
    frontend_mock.assert_called_once_with(8599)


def test_start_both_does_not_use_threading() -> None:
    source = inspect.getsource(run.start_both)
    # The docstring explains *why* threads are avoided, so look for actual use.
    assert not hasattr(run, "threading")
    assert "threading.Thread(" not in source
    assert "subprocess.Popen" in source


def test_start_both_cleans_up_backend_on_normal_exit() -> None:
    proc = _FakeProc()
    popen, sleep, frontend = _patch(proc)
    with popen as popen_mock, sleep as sleep_mock, frontend as frontend_mock:
        run.start_both("0.0.0.0", 8000, 8501)

    assert popen_mock.return_value is proc
    assert proc.terminate_calls == 1
    assert proc.wait_calls == [5]
    assert proc.kill_calls == 0


def test_start_both_cleans_up_backend_when_frontend_raises() -> None:
    proc = _FakeProc()
    popen, sleep, frontend = _patch(proc)
    with popen as popen_mock, sleep as sleep_mock, frontend as frontend_mock:
        frontend_mock.side_effect = RuntimeError("frontend exploded")
        with pytest.raises(RuntimeError, match="frontend exploded"):
            run.start_both("0.0.0.0", 8000, 8501)

    assert proc.terminate_calls == 1
    assert proc.wait_calls == [5]


def test_start_both_cleans_up_backend_on_keyboard_interrupt() -> None:
    proc = _FakeProc()
    popen, sleep, frontend = _patch(proc)
    with popen as popen_mock, sleep as sleep_mock, frontend as frontend_mock:
        frontend_mock.side_effect = KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            run.start_both("0.0.0.0", 8000, 8501)

    assert proc.terminate_calls == 1
    assert proc.wait_calls == [5]


def test_start_both_kills_backend_when_terminate_times_out() -> None:
    proc = _FakeProc(
        wait_exc=subprocess.TimeoutExpired(cmd="uvicorn", timeout=5)
    )
    popen, sleep, frontend = _patch(proc)
    with popen as popen_mock, sleep as sleep_mock, frontend as frontend_mock:
        run.start_both("0.0.0.0", 8000, 8501)

    assert proc.terminate_calls == 1
    assert proc.wait_calls == [5, None]
    assert proc.kill_calls == 1


def test_start_frontend_still_uses_streamlit_module() -> None:
    with mock.patch("run.os.path.exists", return_value=True), mock.patch(
        "run.subprocess.run"
    ) as run_mock:
        run.start_frontend(8599)

    command = run_mock.call_args[0][0]
    assert command[:3] == [sys.executable, "-m", "streamlit"]
    assert command[command.index("--server.port") + 1] == "8599"
    assert run_mock.call_args[1]["check"] is True

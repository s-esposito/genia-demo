# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The method run in the app's own process: the runner for ZeroGPU.

On a ZeroGPU Space the GPU exists only inside a function decorated with ``spaces.GPU``,
in the app's process; a worker process of its own (``ui/worker.py``) would never get one.
So here the models load into the app's process as it starts (``method.warmup``: on
ZeroGPU they are placed on the GPU at import, as it asks), and each run is one call of the
decorated ``_gpu_run``, for the GPU time ``method.gpu_seconds`` asks for. Anything else, a
recorded example's replay included, never requests a GPU.

``InProcess`` has ``Worker``'s interface (``warm``, ``start``, ``stop``, ``concurrency``,
``new_run``, ``new_stage``), so the app follows either the same way. Outside ZeroGPU (no ``spaces``
package) the decorator does nothing and the run simply happens in the app's process. A run
here cannot be killed: its ``stop`` creates the run's stop file, which the method watches
(``method.run_in_process``) and ends the run at its next step.

On ZeroGPU several runs can go at once (``concurrency``): each GPU call gets a GPU of its
own and runs in a process of its own, forked from the app's, with its own stop file.
"""
from __future__ import annotations

import contextlib
import contextvars
import gc
import os
import queue
import sys
import tempfile
import threading
import traceback
import uuid

import method


def _on_zerogpu() -> bool:
    """Whether Hugging Face's ``spaces`` package is here (a ``spaces/`` folder on the path,
    a checkout's Space files, imports as an empty namespace package without ``GPU``)."""
    try:
        import spaces
    except ImportError:
        return False
    return hasattr(spaces, "GPU")


#: Live runs at once on ZeroGPU (``GENIA_DEMO_RUNS``); elsewhere one, in this process.
ZEROGPU_RUNS = int(os.environ.get("GENIA_DEMO_RUNS", "2"))


def gpu(duration):
    """``spaces.GPU(duration=duration)`` on ZeroGPU: the decorated function gets a GPU for
    ``duration`` seconds (a number, or a callable of its arguments). Elsewhere, nothing."""
    if not _on_zerogpu():
        return lambda fn: fn
    import spaces
    return spaces.GPU(duration=duration)


class _Pipe:
    """A text stream whose writes go to a queue (the run's captured output)."""

    def __init__(self, q: queue.Queue) -> None:
        self.q = q

    def write(self, text: str) -> int:
        if text:
            self.q.put(text)
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def _streamed(call):
    """``call()`` on a thread, yielding what it prints as it prints it, then
    ``{"returncode": ...}`` (its return value, or 1 with the traceback if it raised)."""
    out: queue.Queue = queue.Queue()
    result = {}

    def target():
        try:
            with contextlib.redirect_stdout(_Pipe(out)), contextlib.redirect_stderr(_Pipe(out)):
                result["returncode"] = call()
        except BaseException:   # noqa: BLE001 — the traceback is the run's report
            out.put(traceback.format_exc())
            result["returncode"] = 1
        finally:
            _release()
            out.put(None)

    threading.Thread(target=target, daemon=True).start()
    while (chunk := out.get()) is not None:
        yield chunk
    yield {"returncode": result.get("returncode", 1)}


@gpu(lambda overrides, stop_file: method.gpu_seconds(overrides))
def _gpu_run(overrides, stop_file):
    """One run of the method (``_streamed``). A generator, so the output streams out of the
    GPU call."""
    yield from _streamed(lambda: method.run_in_process(overrides, stop_file))


@gpu(lambda cmd, stop_file: method.stage_seconds(cmd))
def _gpu_stage(cmd, stop_file):
    """A scene's staging command, ``python <script> <args>`` (ActionMesh's fit), run as that
    script in this process (``_streamed``): on ZeroGPU a process of its own gets no GPU. The
    method's ``stage_in_process`` runs it when it has one (it can watch ``stop_file``)."""
    stage = getattr(method, "stage_in_process", None)
    yield from _streamed(lambda: stage(cmd, stop_file) if stage else _run_script(cmd))


def _run_script(cmd) -> int:
    """``cmd``'s script run as ``__main__`` with its arguments; its exit status."""
    import runpy

    argv, sys.argv = sys.argv, list(cmd[1:])
    try:
        runpy.run_path(cmd[1], run_name="__main__")
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = argv
    return 0


def _release() -> None:
    """Hand back what the run held, keeping the loaded models."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class InProcess:
    """``Worker``'s interface over runs in this process (see the module docstring)."""

    def __init__(self, warm: list[str] = ()) -> None:
        self.warm = list(warm)
        self.concurrency = ZEROGPU_RUNS if _on_zerogpu() else 1
        self._loaded = False

    def start(self) -> None:
        """Load what the method keeps loaded (once; blocking: on ZeroGPU at start-up)."""
        if not self._loaded:
            self._loaded = True
            if hasattr(method, "warmup"):
                method.warmup(self.warm)

    def new_run(self) -> "_Run":
        return _Run()

    def new_stage(self, cmd) -> "_Stage":
        return _Stage(cmd)

    def stop(self) -> None:
        """Nothing to free between a stage and its run: one process holds both."""


def _scheduled(gpu_call, *args):
    """``gpu_call(*args)``, which ZeroGPU schedules at once: as the visitor whose request this
    thread's context carries (``app.stream``), at their priority and quota. Their token comes
    with the request and expires; when it has by then (a long wait for a run slot first), the
    call is scheduled again as the app's own, anonymously, rather than failing."""
    try:
        return gpu_call(*args)
    except Exception as exc:  # noqa: BLE001 — ZeroGPU's error classes exist only on ZeroGPU
        if "Expired ZeroGPU proxy token" not in str(exc):
            raise
        print("ZeroGPU: the visitor's token expired before the GPU call; asking as the app",
              flush=True)
        return contextvars.Context().run(gpu_call, *args)


class _Run:
    """One run: ``run`` yields its output and sets ``returncode``; ``stop`` ends it."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        # Its appearing is the stop (``method.run_in_process`` watches it).
        self._stop_file = os.path.join(tempfile.gettempdir(), f"genia_stop_{uuid.uuid4().hex}")

    def stop(self) -> None:
        open(self._stop_file, "w").close()

    def run(self, overrides):
        try:
            for chunk in _scheduled(_gpu_run, list(overrides), self._stop_file):
                if isinstance(chunk, dict):
                    self.returncode = chunk["returncode"]
                else:
                    yield chunk
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.remove(self._stop_file)


class _Stage:
    """A staging command's run (``_gpu_stage``), as ``ui.worker.Command`` runs one outside
    ZeroGPU: its output starts with the command line. ``stop`` ends it at its next step when
    the method runs it (``method.stage_in_process``); otherwise it cannot be stopped."""

    def __init__(self, cmd) -> None:
        self.cmd = list(cmd)
        self.returncode: int | None = None
        self._stop_file = os.path.join(tempfile.gettempdir(), f"genia_stop_{uuid.uuid4().hex}")

    def stop(self) -> bool:
        if not hasattr(method, "stage_in_process"):
            return False
        open(self._stop_file, "w").close()
        return True

    def run(self):
        import shlex

        yield "$ " + shlex.join(self.cmd) + "\n"
        try:
            for chunk in _scheduled(_gpu_stage, self.cmd, self._stop_file):
                if isinstance(chunk, dict):
                    self.returncode = chunk["returncode"]
                else:
                    yield chunk
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.remove(self._stop_file)

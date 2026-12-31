"""Helpers for asyncio tasks."""

from __future__ import annotations

import asyncio
import logging
import weakref

_LOGGER = logging.getLogger(__name__)

# Tasks that request_cancel or cancel_and_wait have cancelled.
_cancelled_here: weakref.WeakSet[asyncio.Task[object]] = weakref.WeakSet()


def request_cancel(task: asyncio.Task[object] | None) -> None:
    """Cancel a task without waiting, once per task.

    Use it where the cancel must happen before the first await, then call
    ``cancel_and_wait`` to wait: that call does not cancel the task again.
    This does not read the task's error; ``cancel_and_wait`` does. Do not call
    ``task.cancel()`` on a task that is later passed to ``cancel_and_wait``:
    that cancel is not tracked, so the task is cancelled a second time.
    """
    if task is None or task.done() or task in _cancelled_here:
        return
    _cancelled_here.add(task)
    task.cancel()


async def cancel_and_wait(task: asyncio.Task[object] | None) -> None:
    """Cancel a task and wait until it ends.

    The cancellation and the errors of the task are not raised. An error of
    the task is logged at debug level, also when the task had already ended.
    If the calling task gets a new cancel request while it waits, that
    cancellation is raised, and a later error of the task is still logged.
    This also works in cleanup code of a task that is already being
    cancelled. A task is cancelled only on the first call of this function or
    ``request_cancel`` for it, so a second call waits for the task's cleanup
    and does not cut it short. A cancel from other code (for example
    ``asyncio.timeout``) does not count as that first call. If the task
    ignores the cancel, this waits until the task ends.
    """
    if task is None:
        return
    if not task.done():
        # A second cancel would stop the task's cleanup at its next await.
        request_cancel(task)
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            # The task may still fail after the caller stops waiting.
            task.add_done_callback(_log_error)
            raise
    _log_error(task)


def _log_error(task: asyncio.Task[object]) -> None:
    """Read the error of an ended task and log it at debug level."""
    if task.cancelled():
        return
    # Reading the error stops asyncio from logging it as never retrieved.
    if (error := task.exception()) is not None:
        _LOGGER.debug("Task %s ended with an error", task.get_name(), exc_info=error)

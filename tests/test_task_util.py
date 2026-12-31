"""Tests for task_util.cancel_and_wait and task_util.request_cancel."""

import asyncio
import logging

from custom_components.oppo_udp.task_util import cancel_and_wait, request_cancel
import pytest


async def _sleep_forever() -> None:
    await asyncio.sleep(3600)


async def _fail() -> None:
    msg = "boom"
    raise RuntimeError(msg)


async def test_none_and_done_task(caplog: pytest.LogCaptureFixture) -> None:
    await cancel_and_wait(None)
    task = asyncio.create_task(asyncio.sleep(0))
    await task
    with caplog.at_level(logging.DEBUG, logger=cancel_and_wait.__module__):
        await cancel_and_wait(task)
    assert not task.cancelled()
    assert not caplog.records


async def test_cancels_running_task() -> None:
    task = asyncio.create_task(_sleep_forever())
    await asyncio.sleep(0)
    await cancel_and_wait(task)
    assert task.cancelled()


async def test_task_error_is_not_raised_and_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = asyncio.Event()

    async def fail_on_cancel() -> None:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            msg = "boom"
            raise RuntimeError(msg) from None

    task = asyncio.create_task(fail_on_cancel())
    await started.wait()
    with caplog.at_level(logging.DEBUG, logger=cancel_and_wait.__module__):
        await cancel_and_wait(task)
    assert isinstance(task.exception(), RuntimeError)
    assert [r.exc_info[1] for r in caplog.records if r.exc_info] == [task.exception()]


async def test_task_that_ignores_cancel_is_awaited() -> None:
    in_except = asyncio.Event()
    release = asyncio.Event()
    done = False

    async def ignore_cancel() -> None:
        nonlocal done
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            in_except.set()
            await release.wait()
        done = True

    task = asyncio.create_task(ignore_cancel())
    await asyncio.sleep(0)
    waiter = asyncio.create_task(cancel_and_wait(task))
    await in_except.wait()
    assert not waiter.done()
    release.set()
    await waiter
    assert done
    assert not task.cancelled()


@pytest.mark.parametrize("fails", [True, False])
async def test_caller_cancel_is_raised_and_later_end_is_logged(caplog: pytest.LogCaptureFixture, fails: bool) -> None:
    inner_started = asyncio.Event()
    inner_in_finally = asyncio.Event()
    release = asyncio.Event()

    async def slow_to_stop() -> None:
        inner_started.set()
        try:
            await asyncio.sleep(3600)
        finally:
            inner_in_finally.set()
            await release.wait()
            if fails:
                msg = "boom"
                raise RuntimeError(msg)

    inner = asyncio.create_task(slow_to_stop())
    await inner_started.wait()
    caller = asyncio.create_task(cancel_and_wait(inner))
    await inner_in_finally.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert not inner.done()
    with caplog.at_level(logging.DEBUG, logger=cancel_and_wait.__module__):
        release.set()
        await asyncio.wait((inner,))
        await asyncio.sleep(0)
    if fails:
        assert isinstance(inner.exception(), RuntimeError)
        assert [r.exc_info[1] for r in caplog.records if r.exc_info] == [inner.exception()]
    else:
        assert inner.cancelled()
        assert not caplog.records


async def test_second_call_does_not_cut_cleanup_short() -> None:
    in_finally = asyncio.Event()
    release = asyncio.Event()
    cleanup_done = False

    async def slow_cleanup() -> None:
        nonlocal cleanup_done
        try:
            await asyncio.sleep(3600)
        finally:
            in_finally.set()
            await release.wait()
            cleanup_done = True

    task = asyncio.create_task(slow_cleanup())
    await asyncio.sleep(0)
    first = asyncio.create_task(cancel_and_wait(task))
    await in_finally.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = asyncio.create_task(cancel_and_wait(task))
    await asyncio.sleep(0)
    assert not second.done()
    release.set()
    await second
    assert cleanup_done
    assert task.cancelled()


async def test_request_cancel_then_wait_cancels_once() -> None:
    in_finally = asyncio.Event()
    release = asyncio.Event()
    cleanup_done = False

    async def slow_cleanup() -> None:
        nonlocal cleanup_done
        try:
            await asyncio.sleep(3600)
        finally:
            in_finally.set()
            await release.wait()
            cleanup_done = True

    task = asyncio.create_task(slow_cleanup())
    await asyncio.sleep(0)
    request_cancel(task)
    request_cancel(task)
    assert task.cancelling() == 1
    await in_finally.wait()
    waiter = asyncio.create_task(cancel_and_wait(task))
    await asyncio.sleep(0)
    assert not waiter.done()
    release.set()
    await waiter
    assert cleanup_done
    assert task.cancelled()


async def test_request_cancel_none_and_done_task() -> None:
    request_cancel(None)
    task = asyncio.create_task(asyncio.sleep(0))
    await task
    request_cancel(task)
    assert not task.cancelled()


async def test_cancel_from_other_code_does_not_stop_the_cancel() -> None:
    swallowed = 0

    async def swallow_one_cancel() -> None:
        # Acts like asyncio.timeout: it takes back one cancel and goes on.
        nonlocal swallowed
        while True:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                task = asyncio.current_task()
                assert task is not None
                if task.uncancel() > 0 or swallowed:
                    raise
                swallowed += 1

    task = asyncio.create_task(swallow_one_cancel())
    await asyncio.sleep(0)
    task.cancel()
    await cancel_and_wait(task)
    assert task.cancelled()
    assert swallowed == 0


async def test_cleanup_in_cancelled_task_runs_to_the_end() -> None:
    cleanup_done = False
    children: list[asyncio.Task[None]] = []

    async def owner() -> None:
        nonlocal cleanup_done
        child = asyncio.create_task(_sleep_forever())
        children.append(child)
        try:
            await asyncio.sleep(3600)
        finally:
            await cancel_and_wait(child)
            cleanup_done = True

    task = asyncio.create_task(owner())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleanup_done
    assert [child.cancelled() for child in children] == [True]


async def test_already_cancelled_task_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    task = asyncio.create_task(_sleep_forever())
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.wait((task,))
    with caplog.at_level(logging.DEBUG, logger=cancel_and_wait.__module__):
        await cancel_and_wait(task)
    assert task.cancelled()
    assert not caplog.records


async def test_done_failed_task_error_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    task = asyncio.create_task(_fail(), name="failing")
    await asyncio.sleep(0)
    assert task.done()
    with caplog.at_level(logging.DEBUG, logger=cancel_and_wait.__module__):
        await cancel_and_wait(task)
    assert isinstance(task.exception(), RuntimeError)
    assert [r.exc_info[1] for r in caplog.records if r.exc_info] == [task.exception()]
    assert "failing" in caplog.text


async def test_cancelled_running_task_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    task = asyncio.create_task(_sleep_forever())
    await asyncio.sleep(0)
    with caplog.at_level(logging.DEBUG, logger=cancel_and_wait.__module__):
        await cancel_and_wait(task)
    assert not caplog.records

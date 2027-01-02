"""Tests for the streaming reader lifecycle, with the OPPO client and a fake stream."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import logging
from typing import cast, override

from custom_components.oppo_udp import oppo_client, streaming_client
from custom_components.oppo_udp.oppo_client import OppoClient
from custom_components.oppo_udp.task_util import cancel_and_wait
import pytest

from .test_oppo_client import BlockingWriter, FakeWriter, connected_client


async def spin(rounds: int = 10) -> None:
    """Let other tasks run."""
    for _ in range(rounds):
        await asyncio.sleep(0)


async def wait_forever() -> None:
    """Wait until cancelled."""
    await asyncio.Event().wait()


class Recorder:
    """Records events and disconnect calls."""

    def __init__(self) -> None:
        """Start empty."""
        self.events: list[tuple[str, str]] = []
        self.disconnects = 0

    def on_event(self, event: tuple[str, str]) -> None:
        """Record an event."""
        self.events.append(event)

    def on_disconnect(self) -> None:
        """Record a disconnect."""
        self.disconnects += 1


async def start(reader: asyncio.StreamReader) -> tuple[OppoClient, FakeWriter, Recorder]:
    """Return a streaming client on the reader."""
    client, writer = connected_client(reader)
    recorder = Recorder()
    await client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect)
    assert client.streaming
    return client, writer, recorder


async def test_unexpected_eof_calls_disconnect_callback() -> None:
    """The end of the stream tears down the connection and calls the disconnect callback."""
    reader = asyncio.StreamReader()
    client, writer, recorder = await start(reader)
    reader.feed_data(b"@UPW 1\r")
    await spin()
    assert recorder.events == [("power", "on")]
    reader.feed_eof()
    await spin()
    assert recorder.disconnects == 1
    assert writer.closed
    assert not client.connected
    assert not client.streaming
    assert client._dispatcher_task is None
    assert client._event_queue is None


async def test_limit_overrun_calls_disconnect_callback(caplog: pytest.LogCaptureFixture) -> None:
    """A frame longer than the buffer limit drops the connection, and the reader ends without an error."""
    caplog.set_level(logging.WARNING, logger=oppo_client.__name__)
    reader = asyncio.StreamReader(limit=16)
    client, writer, recorder = await start(reader)
    task = client._streaming_task
    assert task is not None
    reader.feed_data(b"x" * 64)
    await spin()
    assert recorder.disconnects == 1
    assert writer.closed
    assert not client.connected
    assert client._streaming_task is None
    assert task.done()
    assert not task.cancelled()
    assert task.exception() is None
    assert "longer than the buffer limit" in caplog.text


async def test_stop_streaming_does_not_call_disconnect_callback() -> None:
    """A requested stop ends the tasks without the disconnect callback."""
    reader = asyncio.StreamReader()
    client, writer, recorder = await start(reader)
    await client.stop_streaming()
    assert recorder.disconnects == 0
    assert not client.streaming
    assert client._streaming_task is None
    assert client._dispatcher_task is None
    # stop_streaming keeps the connection open.
    assert not writer.closed
    assert client.connected


async def test_disconnect_closes_connection() -> None:
    """disconnect() stops the reader and closes the transport."""
    reader = asyncio.StreamReader()
    client, writer, recorder = await start(reader)
    await client.disconnect()
    assert recorder.disconnects == 0
    assert writer.closed
    assert not client.connected


async def test_streaming_command_gets_its_reply() -> None:
    """While streaming, the reader routes the reply to the waiting command and skips other frames."""
    reader = asyncio.StreamReader()
    client, _writer, recorder = await start(reader)
    task = asyncio.create_task(client._send_command("QPW"))
    await spin()
    reader.feed_data(b"@UPL PLAY\r@QVL OK 10\r@QPW OK ON\r")
    assert await task == "@OK ON"
    await spin()
    assert recorder.events == [("playback", "play")]
    await client.stop_streaming()


@pytest.mark.parametrize("data", [b"", b"@QPW OK ON\r@UPW 1\r"])
async def test_old_reader_keeps_state_of_new_reader(data: bytes) -> None:
    """A reader that is no longer the current reader does not change the state of the current one.

    ``data`` is what the old stream gets; empty means the end of the stream.
    """
    old_reader = asyncio.StreamReader()
    client, _old_writer, recorder = await start(old_reader)
    # Let the old reader wait on its stream.
    await spin()
    old_task = client._streaming_task
    old_dispatcher = client._dispatcher_task
    assert old_task is not None
    assert old_dispatcher is not None
    # State of a newer reader.
    new_task = asyncio.create_task(wait_forever())
    new_dispatcher = asyncio.create_task(wait_forever())
    new_queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
    new_writer = FakeWriter()
    pending: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
    client._streaming_task = new_task
    client._dispatcher_task = new_dispatcher
    client._event_queue = new_queue
    client._writer = cast("asyncio.StreamWriter", new_writer)
    client._reader = asyncio.StreamReader()
    client._pending_response = pending
    client._pending_code = "QPW"

    if data:
        old_reader.feed_data(data)
    else:
        old_reader.feed_eof()
    await spin()
    assert old_task.done()
    assert client._streaming_task is new_task
    assert client._dispatcher_task is new_dispatcher
    assert client._event_queue is new_queue
    assert new_queue.empty()
    assert client._writer is new_writer
    assert not new_writer.closed
    assert client.connected
    assert client._reader_active
    assert not pending.done()
    assert client._pending_code == "QPW"
    assert recorder.disconnects == 0
    for task in (new_task, new_dispatcher, old_dispatcher):
        task.cancel()
    await asyncio.wait((new_task, new_dispatcher, old_dispatcher))


async def test_start_after_cancelled_stop_waits_for_old_reader() -> None:
    """A start after a stop whose caller was cancelled waits for the old reader and then works."""
    reader = asyncio.StreamReader()
    client, writer, recorder = await start(reader)
    # Let the old reader wait on its stream.
    await spin()
    old_task = client._streaming_task
    assert old_task is not None
    stop = asyncio.create_task(client.stop_streaming())
    await asyncio.sleep(0)
    # The stop has sent the cancel request and waits for the reader.
    assert not old_task.done()
    stop.cancel()
    await client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect)
    assert old_task.done()
    await spin()
    assert stop.done()
    assert client.streaming
    assert client._streaming_task is not old_task
    assert client._dispatcher_task is not None
    assert not client._dispatcher_task.done()
    assert recorder.disconnects == 0
    assert not writer.closed
    reader.feed_data(b"@UPW 1\r")
    await spin()
    assert recorder.events == [("power", "on")]
    await client.stop_streaming()


async def start_with_writer(reader: asyncio.StreamReader, writer: FakeWriter) -> tuple[OppoClient, Recorder]:
    """Return a streaming client on the reader and the writer."""
    client = OppoClient("192.0.2.1")
    client._reader = reader
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    recorder = Recorder()
    await client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect)
    assert client.streaming
    return client, recorder


async def slow_cleanup(release: asyncio.Event, cancels: list[int]) -> None:
    """Wait until cancelled, then wait for the release; record each cancel."""
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        cancels.append(1)
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancels.append(2)
        raise


@pytest.mark.parametrize("stop", [True, False], ids=["stop_streaming", "eof"])
async def test_dispatcher_is_cancelled_once(stop: bool) -> None:
    """The dispatcher gets one cancel request, so its cleanup is not cut short."""
    reader = asyncio.StreamReader()
    client, _writer, recorder = await start(reader)
    await spin()
    await cancel_and_wait(client._dispatcher_task)
    release = asyncio.Event()
    cancels: list[int] = []
    dispatcher = asyncio.create_task(slow_cleanup(release, cancels))
    client._dispatcher_task = dispatcher
    await spin()
    if stop:
        ending = asyncio.create_task(client.stop_streaming())
    else:
        reader_task = client._streaming_task
        assert reader_task is not None
        ending = reader_task
        reader.feed_eof()
    await spin()
    assert cancels == [1]
    assert dispatcher.cancelling() == 1
    assert not ending.done()
    release.set()
    async with asyncio.timeout(5):
        await ending
    assert cancels == [1]
    assert dispatcher.cancelled()
    assert recorder.disconnects == (0 if stop else 1)


class SlowCloseWriter(FakeWriter):
    """Stream writer whose wait_closed waits until it is released."""

    def __init__(self) -> None:
        """Start open with wait_closed blocked."""
        super().__init__()
        self.release = asyncio.Event()

    @override
    async def wait_closed(self) -> None:
        """Wait for the release."""
        await self.release.wait()


async def test_start_waits_for_reader_cleanup_after_eof() -> None:
    """A start while the old reader cleans up after the end of the stream waits, then starts one new reader."""
    reader = asyncio.StreamReader()
    old_writer = SlowCloseWriter()
    client, recorder = await start_with_writer(reader, old_writer)
    old_task = client._streaming_task
    assert old_task is not None
    reader.feed_eof()
    await spin()
    # The old reader waits in its cleanup for the transport to close.
    assert old_writer.closed
    assert not old_task.done()
    assert not client._reader_active
    assert not client._stop_streaming_requested
    # A reconnect gives a new connection.
    new_reader = asyncio.StreamReader()
    new_writer = FakeWriter()
    client._reader = new_reader
    client._writer = cast("asyncio.StreamWriter", new_writer)
    client._connected = True
    starting = asyncio.create_task(client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect))
    await spin()
    assert not starting.done()
    old_writer.release.set()
    async with asyncio.timeout(5):
        await starting
    assert old_task.done()
    assert client.streaming
    assert client._streaming_task is not old_task
    assert recorder.disconnects == 1
    assert not new_writer.closed
    assert client.connected
    new_reader.feed_data(b"@UPW 1\r")
    await spin()
    assert recorder.events == [("power", "on")]
    await client.stop_streaming()


async def test_cancelled_disconnect_closes_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancel of the caller while disconnect() stops the reader still closes the transport."""
    reader = asyncio.StreamReader()
    client, writer, _recorder = await start(reader)
    real_stop = client.stop_streaming
    stopped = asyncio.Event()

    async def slow_stop() -> None:
        await real_stop()
        stopped.set()
        await wait_forever()

    monkeypatch.setattr(client, "stop_streaming", slow_stop)
    task = asyncio.create_task(client.disconnect())
    async with asyncio.timeout(5):
        await stopped.wait()
    assert not writer.closed
    task.cancel()
    async with asyncio.timeout(5):
        with pytest.raises(asyncio.CancelledError):
            await task
    assert writer.closed
    assert not client.connected


@pytest.mark.parametrize("block_write", [False, True], ids=["reply_wait", "write"])
async def test_streaming_command_cancel_keeps_connection(block_write: bool) -> None:
    """A cancel of a streaming command keeps the connection and clears the pending reply."""
    reader = asyncio.StreamReader()
    writer = BlockingWriter() if block_write else FakeWriter()
    client, _recorder = await start_with_writer(reader, writer)
    task = asyncio.create_task(client._send_command("QPW"))
    await spin()
    assert bytes(writer.data) == b"#QPW\r"
    assert client._pending_code == "QPW"
    assert not task.done()
    task.cancel()
    async with asyncio.timeout(5):
        with pytest.raises(asyncio.CancelledError):
            await task
    assert client._pending_response is None
    assert client._pending_code is None
    assert client.connected
    assert not writer.closed
    assert client.streaming
    await client.stop_streaming()


async def test_start_proceeds_when_wait_closed_never_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transport that never finishes closing does not block the reader cleanup or a new start."""
    monkeypatch.setattr(streaming_client, "WAIT_CLOSED_TIMEOUT", 0.01)
    reader = asyncio.StreamReader()
    # Never released.
    old_writer = SlowCloseWriter()
    client, recorder = await start_with_writer(reader, old_writer)
    old_task = client._streaming_task
    assert old_task is not None
    reader.feed_eof()
    await spin()
    new_reader = asyncio.StreamReader()
    client._reader = new_reader
    client._writer = cast("asyncio.StreamWriter", FakeWriter())
    client._connected = True
    async with asyncio.timeout(5):
        await client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect)
    assert old_task.done()
    assert client.streaming
    assert client._streaming_task is not old_task
    assert recorder.disconnects == 1
    await client.stop_streaming()


class EofOnCloseWriter(FakeWriter):
    """Stream writer whose close ends the reader's stream, like a real socket."""

    def __init__(self, reader: asyncio.StreamReader) -> None:
        """Start open on the reader."""
        super().__init__()
        self.reader = reader

    @override
    def close(self) -> None:
        """Record the close and end the stream."""
        super().close()
        self.reader.feed_eof()


class FailingDrainWriter(EofOnCloseWriter):
    """Stream writer whose drain fails."""

    @override
    async def drain(self) -> None:
        """Fail."""
        raise ConnectionResetError


async def test_eof_ends_waiting_streaming_command() -> None:
    """The end of the stream ends a waiting streaming command at once with None."""
    reader = asyncio.StreamReader()
    client, _writer, recorder = await start(reader)
    task = asyncio.create_task(client._send_command("QPW"))
    await spin()
    assert client._pending_code == "QPW"
    reader.feed_eof()
    await spin()
    # Done well before DEFAULT_TIMEOUT.
    assert task.done()
    assert task.result() is None
    assert client._pending_response is None
    assert client._pending_code is None
    assert recorder.disconnects == 1
    assert not client.connected


async def test_write_error_while_streaming_leaves_cleanup_to_reader() -> None:
    """A write error while streaming only closes the writer; the reader then cleans up once."""
    reader = asyncio.StreamReader()
    writer = FailingDrainWriter(reader)
    client, recorder = await start_with_writer(reader, writer)
    await spin()
    assert await client._send_command("QPW") is None
    # The command closed only the transport; the state still belongs to the reader.
    assert writer.closed
    assert client._writer is writer
    assert recorder.disconnects == 0
    await spin()
    assert recorder.disconnects == 1
    assert client._writer is None
    assert not client.connected
    assert not client.streaming
    assert client._streaming_task is None
    assert client._pending_code is None


async def test_streaming_command_timeout_keeps_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A streaming command with no reply times out with None; the connection stays and the pending reply is cleared."""
    monkeypatch.setattr(oppo_client, "DEFAULT_TIMEOUT", 0.01)
    reader = asyncio.StreamReader()
    client, writer, recorder = await start(reader)
    assert await client._send_command("QPW") is None
    assert client._pending_response is None
    assert client._pending_code is None
    assert client.connected
    assert not writer.closed
    assert client.streaming
    assert recorder.disconnects == 0
    await client.stop_streaming()


async def test_command_during_stop_gets_none_at_once() -> None:
    """A command that starts after stop_streaming sent its cancel, before the reader cleanup, ends at once with None."""
    reader = asyncio.StreamReader()
    client, _writer, _recorder = await start(reader)
    # Let the reader wait on its stream.
    await spin()
    stop = asyncio.create_task(client.stop_streaming())
    command = asyncio.create_task(client._send_command("QPW"))
    await asyncio.sleep(0)
    # The stop has sent the cancel; the command waits as a streaming command.
    assert client._stop_streaming_requested
    assert client._pending_code == "QPW"
    await spin()
    # Done well before DEFAULT_TIMEOUT.
    assert command.done()
    assert command.result() is None
    assert client._pending_response is None
    assert client._pending_code is None
    await stop


async def test_stop_after_waiting_start_wins() -> None:
    """A stop called while an earlier start waits for the old reader keeps streaming stopped."""
    reader = asyncio.StreamReader()
    old_writer = SlowCloseWriter()
    client, recorder = await start_with_writer(reader, old_writer)
    old_task = client._streaming_task
    assert old_task is not None
    reader.feed_eof()
    await spin()
    # The old reader waits in its cleanup; a reconnect gives a new connection.
    assert not old_task.done()
    client._reader = asyncio.StreamReader()
    client._writer = cast("asyncio.StreamWriter", FakeWriter())
    client._connected = True
    starting = asyncio.create_task(client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect))
    await spin()
    assert not starting.done()
    await client.stop_streaming()
    await starting
    assert old_task.done()
    assert not client.streaming
    assert client._streaming_task is None
    assert client._dispatcher_task is None
    assert client._streaming_callbacks == []


async def test_start_on_running_reader_replaces_callbacks() -> None:
    """A start while the reader runs keeps the one reader and sends events and the disconnect to the new callbacks."""
    reader = asyncio.StreamReader()
    client, _writer, first = await start(reader)
    await spin()
    task = client._streaming_task
    dispatcher = client._dispatcher_task
    second = Recorder()
    await client.start_streaming(second.on_event, on_disconnect=second.on_disconnect)
    assert client._streaming_task is task
    assert client._dispatcher_task is dispatcher
    reader.feed_data(b"@UPW 1\r")
    await spin()
    assert first.events == []
    assert second.events == [("power", "on")]
    reader.feed_eof()
    await spin()
    assert first.disconnects == 0
    assert second.disconnects == 1


async def test_stop_while_start_waits_for_lock_wins() -> None:
    """A stop called while a start waits for the lock held by a command keeps streaming stopped."""
    reader = asyncio.StreamReader()
    writer = BlockingWriter()
    client = OppoClient("192.0.2.1")
    client._reader = reader
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    reader.feed_data(b"@QPW OK ON\r")
    recorder = Recorder()
    command = asyncio.create_task(client._send_command("QPW"))
    await spin()
    # The command holds the lock while its write waits.
    assert client._lock.locked()
    starting = asyncio.create_task(client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect))
    await spin()
    assert not starting.done()
    await client.stop_streaming()
    writer.release.set()
    assert await command == "@OK ON"
    await starting
    assert not client.streaming
    assert client._streaming_task is None
    assert client._dispatcher_task is None
    assert client.connected


class WriteEventWriter(FakeWriter):
    """Stream writer that sets an event on each write."""

    def __init__(self) -> None:
        """Start open with the event clear."""
        super().__init__()
        self.wrote = asyncio.Event()

    @override
    def write(self, data: bytes) -> None:
        """Record the data and set the event."""
        super().write(data)
        self.wrote.set()


async def test_streaming_overtime_query_is_resent_once() -> None:
    """While streaming, a query that gets "@ER OVERTIME" is sent once more with a new pending reply."""
    reader = asyncio.StreamReader()
    writer = WriteEventWriter()
    client, recorder = await start_with_writer(reader, writer)
    command = asyncio.create_task(client._send_command("QPW"))
    await spin()
    first = client._pending_response
    assert first is not None
    assert client._pending_code == "QPW"
    writer.wrote.clear()
    reader.feed_data(b"@QPW ER OVERTIME\r")
    await spin()
    # Between the two sends no reply is pending, so no frame is taken as the reply.
    assert first.result() == "@ER OVERTIME"
    assert client._pending_response is None
    assert client._pending_code is None
    assert not writer.wrote.is_set()
    await writer.wrote.wait()
    second = client._pending_response
    assert second is not None
    assert second is not first
    assert client._pending_code == "QPW"
    reader.feed_data(b"@QPW OK ON\r")
    assert await command == "@OK ON"
    assert bytes(writer.data) == b"#QPW\r#QPW\r"
    assert client._pending_response is None
    assert recorder.events == []
    await client.stop_streaming()


async def test_streaming_overtime_toggle_is_not_resent() -> None:
    """While streaming, a toggle that gets "@ER OVERTIME" is not sent again."""
    reader = asyncio.StreamReader()
    client, writer, _recorder = await start(reader)
    command = asyncio.create_task(client._send_command("EJT"))
    await spin()
    reader.feed_data(b"@EJT ER OVERTIME\r")
    assert await command == "@ER OVERTIME"
    assert bytes(writer.data) == b"#EJT\r"
    assert client._pending_response is None
    assert client._pending_code is None
    await client.stop_streaming()


async def test_command_waiting_on_reader_that_never_ran_ends_at_stop() -> None:
    """A command that waits on a reader cancelled before its first step ends with None when the stop returns."""
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    recorder = Recorder()
    # Scheduled before the reader task, so it runs first and sees streaming as True.
    command = asyncio.create_task(client._send_command("QPW"))
    # The lock is free, so the start does not wait and the reader has not run yet.
    await client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect)
    reader_task = client._streaming_task
    assert reader_task is not None
    await client.stop_streaming()
    # The reader never ran: its cleanup did not end the command, the stop did.
    assert reader_task.cancelled()
    assert bytes(writer.data) == b"#QPW\r"
    await spin()
    # Done well before DEFAULT_TIMEOUT.
    assert command.done()
    assert command.result() is None
    assert client._pending_response is None
    assert client._pending_code is None
    assert not client._reader_active
    assert not client.streaming
    assert client.connected
    assert recorder.disconnects == 0


async def test_cancelled_stop_still_ends_command_on_reader_that_never_ran() -> None:
    """A stop whose caller is cancelled still ends a command that waits on a reader that never ran."""
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    recorder = Recorder()
    # Scheduled before the reader task, so it runs first and sees streaming as True.
    command = asyncio.create_task(client._send_command("QPW"))
    await client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect)
    reader_task = client._streaming_task
    assert reader_task is not None
    # The eager start runs the stop up to its first wait, before the reader's first step.
    stop = asyncio.Task(client.stop_streaming(), eager_start=True)
    assert not stop.done()
    stop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stop
    await spin()
    assert reader_task.cancelled()
    assert bytes(writer.data) == b"#QPW\r"
    # Done well before DEFAULT_TIMEOUT.
    assert command.done()
    assert command.result() is None
    assert client._streaming_task is None
    assert not client._reader_active
    assert client._pending_response is None
    assert recorder.disconnects == 0


# --- Event queue ---


async def test_full_event_queue_drops_oldest_events() -> None:
    """Events that come while the queue is full push out the oldest ones, so the newest are delivered in order."""
    reader = asyncio.StreamReader()
    client, _writer, recorder = await start(reader)
    size = streaming_client.DEFAULT_STREAM_EVENT_QUEUE_SIZE
    events = [("time_code", str(number)) for number in range(size + 3)]
    # No await between the calls, so the dispatcher takes no event meanwhile.
    for event in events:
        client._enqueue_streaming_event(event)
    queue = client._event_queue
    assert queue is not None
    assert queue.qsize() == size
    await spin()
    assert recorder.events == events[3:]
    await client.stop_streaming()


async def test_event_without_queue_is_dropped() -> None:
    """An event for a client that does not stream is dropped without an error."""
    client, _writer = connected_client(asyncio.StreamReader())
    client._enqueue_streaming_event(("power", "on"))
    assert client._event_queue is None


# --- Closed client ---


def closed_client(monkeypatch: pytest.MonkeyPatch) -> tuple[OppoClient, list[FakeWriter]]:
    """Return a client that is not connected, and the list of the writers of the connections it opens."""
    client = OppoClient("192.0.2.1")
    writers: list[FakeWriter] = []

    async def do_connect() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        writer = FakeWriter()
        writers.append(writer)
        return asyncio.StreamReader(), cast("asyncio.StreamWriter", writer)

    monkeypatch.setattr(client, "_do_connect", do_connect)
    return client, writers


async def test_connect_after_disconnect_fails_without_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """After disconnect() a connect fails at once and opens no connection."""
    client, writers = closed_client(monkeypatch)
    await client.disconnect()
    assert await client.connect() is streaming_client.ConnectResult.FAILED
    assert writers == []
    assert not client.connected


async def test_command_after_disconnect_opens_no_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """After disconnect() a command returns None and opens no connection."""
    client, writers = closed_client(monkeypatch)
    await client.disconnect()
    assert await client._send_command("QPW") is None
    assert writers == []


async def test_reopen_allows_connect_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """After reopen() a connect opens a connection, and the next connect finds it open."""
    client, writers = closed_client(monkeypatch)
    await client.disconnect()
    client.reopen()
    assert await client.connect() is streaming_client.ConnectResult.OPENED
    assert await client.connect() is streaming_client.ConnectResult.ALREADY_OPEN
    assert len(writers) == 1
    assert client.connected


async def test_disconnect_during_open_closes_new_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A disconnect() while a connection opens makes that connect fail and closes the new connection."""
    client = OppoClient("192.0.2.1")
    writer = FakeWriter()
    opened = asyncio.Event()

    async def do_connect() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        await opened.wait()
        return asyncio.StreamReader(), cast("asyncio.StreamWriter", writer)

    monkeypatch.setattr(client, "_do_connect", do_connect)
    connecting = asyncio.create_task(client.connect())
    await spin()
    assert not connecting.done()
    await client.disconnect()
    opened.set()
    assert await connecting is streaming_client.ConnectResult.FAILED
    assert writer.closed
    assert not client.connected
    assert client._writer is None


async def test_start_streaming_on_closed_client_starts_no_reader() -> None:
    """A closed client starts no reader, also when its connection is still open."""
    client, _writer = connected_client(asyncio.StreamReader())
    recorder = Recorder()
    client._closed = True
    await client.start_streaming(recorder.on_event, on_disconnect=recorder.on_disconnect)
    assert not client.streaming
    assert client._streaming_task is None
    assert client._dispatcher_task is None

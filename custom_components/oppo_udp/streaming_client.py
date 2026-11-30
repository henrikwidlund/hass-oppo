"""Shared TCP client scaffolding for a persistent connection with a background streaming reader.

Both ``OppoClient`` and ``MagnetarClient`` hold a persistent TCP control
socket and run a background reader task that turns incoming bytes into typed
events, decoupled from callback dispatch via a queue and a separate
dispatcher task -- the same architecture, just parsing a different wire
format. This module owns that shared scaffolding (connect and disconnect, a
lock that serializes connects and commands, connection teardown, task
lifecycle, the queue/dispatcher pair); each subclass implements
``_open_connection``, supplies its own framing for outbound commands and
implements ``_streaming_loop`` for its own inbound format, calling
``_finalize_streaming_loop`` from its ``finally`` block.
"""

from __future__ import annotations

import asyncio
import contextlib
from enum import Enum
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

_LOGGER = logging.getLogger(__name__)

DEFAULT_STREAM_EVENT_QUEUE_SIZE = 128


class ConnectResult(Enum):
    """Result of ``StreamingTcpClient.connect``."""

    OPENED = "opened"
    ALREADY_OPEN = "already_open"
    FAILED = "failed"

    def __bool__(self) -> bool:
        """Raise, so a result is not used as a success flag by mistake."""
        msg = "Compare ConnectResult with 'is'"
        raise TypeError(msg)


class StreamingTcpClient[EventT]:
    """Persistent TCP client with a locked connect and a background streaming reader."""

    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._connected = False
        self._streaming_task: asyncio.Task[None] | None = None
        # False as soon as the reader starts to shut down, before its task ends.
        self._reader_active = False
        self._dispatcher_task: asyncio.Task[None] | None = None
        self._streaming_callbacks: list[Callable[[EventT], None]] = []
        self._disconnect_callback: Callable[[], None] | None = None
        self._stop_streaming_requested = False
        self._event_queue: asyncio.Queue[EventT] | None = None
        # Serializes connects, commands and the reader start.
        self._lock = asyncio.Lock()
        # Set by disconnect() and cleared by reopen(); blocks new connections.
        self._closed = False

    @property
    def host(self) -> str:
        """Return the host address."""
        return self._host

    @property
    def connected(self) -> bool:
        """Return True if connected."""
        return self._connected and self._writer is not None

    @property
    def streaming(self) -> bool:
        """Return True while the background reader runs and is not shutting down."""
        return self._reader_active and self._streaming_task is not None and not self._streaming_task.done()

    async def _teardown_connection(self) -> None:
        """Close the transport and clear stream references."""
        self._connected = False
        writer = self._writer
        self._writer = None
        self._reader = None
        if writer is None:
            return
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            _LOGGER.debug("Error closing writer during teardown", exc_info=True)

    async def connect(self) -> ConnectResult:
        """Open the connection unless it is already open."""
        async with self._lock:
            return await self._connect_locked()

    async def disconnect(self) -> None:
        """Stop streaming and close the connection. The client does not connect again until ``reopen()``."""
        self._closed = True
        await self.stop_streaming()
        await self._teardown_connection()

    def reopen(self) -> None:
        """Allow new connections after ``disconnect()``."""
        self._closed = False

    async def _connect_locked(self) -> ConnectResult:
        """Open the connection unless it is already open. The caller holds ``_lock``."""
        if self._closed:
            return ConnectResult.FAILED
        if self.connected:
            return ConnectResult.ALREADY_OPEN
        if not await self._open_connection():
            return ConnectResult.FAILED
        if self._closed:
            # disconnect() ran while the connection was being opened.
            await self._teardown_connection()
            return ConnectResult.FAILED
        return ConnectResult.OPENED

    async def _open_connection(self) -> bool:
        """Open a new connection and return True on success. Implemented by subclasses.

        Sets ``_reader``, ``_writer`` and ``_connected``; tears down on failure.
        """
        raise NotImplementedError

    async def _drop_connection(self) -> None:
        """Drop a connection after a failed command.

        While the reader runs, only the transport is closed: the reader then
        sees the end of the stream and runs ``_finalize_streaming_loop``,
        which clears the state and calls the disconnect callback. This keeps
        the old reader from clearing a newer connection later.
        """
        writer = self._writer
        if self.streaming and writer is not None:
            writer.close()
            return
        await self._teardown_connection()

    @staticmethod
    async def _cancel_task(task: asyncio.Task[None] | None) -> None:
        """Cancel a task and wait for completion."""
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _clear_event_queue(self) -> None:
        """Drop any queued events and release the queue."""
        queue = self._event_queue
        if queue is None:
            return
        while True:
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._event_queue = None

    async def start_streaming(
        self,
        callback: Callable[[EventT], None],
        on_disconnect: Callable[[], None] | None = None,
    ) -> None:
        """Start the background reader and dispatcher tasks.

        Reader (``_streaming_loop``, implemented by the subclass) parses
        incoming data and enqueues events; dispatcher calls callbacks. This
        keeps socket reads decoupled from callback speed.

        Takes ``_lock``, so no command reads the socket while the reader
        starts. Does nothing when the connection is not open or the client
        is closed.

        Args:
            callback: Called with each streaming event.
            on_disconnect: Optional callback called when the connection is lost.
        """
        async with self._lock:
            if self.connected and not self._closed:
                self._start_streaming_locked(callback, on_disconnect)

    def _start_streaming_locked(
        self,
        callback: Callable[[EventT], None],
        on_disconnect: Callable[[], None] | None,
    ) -> None:
        self._disconnect_callback = on_disconnect
        self._stop_streaming_requested = False
        # Keep only the active subscriber callback to avoid duplicated events
        # after reconnect cycles.
        self._streaming_callbacks = [callback]

        if self._event_queue is None:
            self._event_queue = asyncio.Queue(maxsize=DEFAULT_STREAM_EVENT_QUEUE_SIZE)

        if self._dispatcher_task is None or self._dispatcher_task.done():
            self._dispatcher_task = asyncio.create_task(self._dispatch_streaming_events())

        if self._streaming_task and not self._streaming_task.done():
            return
        self._reader_active = True
        self._streaming_task = asyncio.create_task(self._streaming_loop())

    async def stop_streaming(self) -> None:
        """Stop streaming updates."""
        self._stop_streaming_requested = True

        await self._cancel_task(self._streaming_task)
        self._streaming_task = None

        await self._cancel_task(self._dispatcher_task)
        self._dispatcher_task = None

        self._clear_event_queue()
        self._streaming_callbacks.clear()

    def _enqueue_streaming_event(self, event: EventT) -> None:
        """Enqueue event without blocking the socket reader."""
        queue = self._event_queue
        if queue is None:
            return

        if not queue.full():
            queue.put_nowait(event)
            return

        # Keep freshest telemetry under load.
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(event)

    async def _dispatch_streaming_events(self) -> None:
        """Drain queued events and invoke callbacks."""
        queue = self._event_queue
        if queue is None:
            return
        try:
            while True:
                event = await queue.get()
                for cb in self._streaming_callbacks:
                    try:
                        cb(event)
                    except Exception:
                        _LOGGER.exception("Error in streaming callback")
        except asyncio.CancelledError:
            _LOGGER.debug("Streaming event dispatcher task cancelled")
            raise

    async def _streaming_loop(self) -> None:
        """Background loop reading streaming events from the player.

        Must be implemented by subclasses, which should call
        ``_finalize_streaming_loop`` from their own ``finally`` block (after
        draining any subclass-specific pending state, e.g. a command/response
        future).
        """
        raise NotImplementedError

    async def _finalize_streaming_loop(self) -> None:
        """Tear down connection/dispatcher state after the reader loop exits."""
        self._reader_active = False
        # On unexpected disconnect, explicitly close transport and clear
        # stream objects to avoid stale writer/reader references.
        if not self._stop_streaming_requested:
            writer = self._writer
            self._writer = None
            self._reader = None
            self._connected = False
            if writer is not None:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    _LOGGER.debug("Error closing writer after streaming disconnect", exc_info=True)

            # Unexpected reader loop exit should tear down dispatcher + queue
            # because stop_streaming() is not called on this path.
            await self._cancel_task(self._dispatcher_task)
            self._dispatcher_task = None
            self._clear_event_queue()

        # Mark reader task as not running.
        self._streaming_task = None

        # Notify the caller that the connection was lost.
        if not self._stop_streaming_requested and self._disconnect_callback is not None:
            try:
                self._disconnect_callback()
            except Exception:
                _LOGGER.exception("Error in disconnect callback")

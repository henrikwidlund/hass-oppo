"""Tests for the OPPO telnet client: reply matching, reads, timeouts and logging."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, cast, override

from custom_components.oppo_udp import oppo_client
from custom_components.oppo_udp.oppo_client import OppoClient, enable_tcp_keepalive, match_reply, set_socket_options
from hypothesis import given, strategies as st
import pytest

if TYPE_CHECKING:
    import socket

# Command codes: a first letter that is not "U" (status updates), then any two characters.
CODES = st.tuples(
    st.sampled_from("ABCDEFGHIJKLMNOPQRSTVWXYZ"),
    st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=2, max_size=2),
).map("".join)
STATUS_CODES = st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=2, max_size=2).map(lambda s: "U" + s)
PARAMS = st.text(alphabet=st.characters(min_codepoint=0x20, max_codepoint=0x7E, exclude_characters="@\r"), max_size=20)


class FakeWriter:
    """Stream writer that records the bytes and the close."""

    def __init__(self) -> None:
        """Start open with no data."""
        self.data = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        """Record the data."""
        self.data += data

    async def drain(self) -> None:
        """Do nothing."""

    def close(self) -> None:
        """Record the close."""
        self.closed = True

    async def wait_closed(self) -> None:
        """Do nothing."""

    def get_extra_info(self, name: str) -> object:
        """Return no socket."""
        del name


def connected_client(reader: asyncio.StreamReader) -> tuple[OppoClient, FakeWriter]:
    """Return a client that is connected to the reader and a fake writer."""
    client = OppoClient("192.0.2.1")
    writer = FakeWriter()
    client._reader = reader
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    return client, writer


# --- match_reply ---


@given(frame=st.text(max_size=40), expected=CODES)
def test_match_reply_never_raises(frame: str, expected: str) -> None:
    """Any text gives a reply string, False or None."""
    result = match_reply(frame, expected)
    assert result is None or result is False or (isinstance(result, str) and result.startswith(("@OK", "@ER")))


@given(actual=CODES, expected=CODES, result=st.sampled_from(["OK", "ER"]), params=PARAMS)
def test_match_reply_wrong_code_never_matches(actual: str, expected: str, result: str, params: str) -> None:
    """A reply with another command code is never taken as the reply."""
    frame = f"@{actual} {result} {params}".strip()
    reply = match_reply(frame, expected)
    if actual == expected or (expected == "PAU" and actual == "PLA" and frame == "@PLA OK PLAY"):
        assert reply == "@" + frame[5:]
    else:
        assert reply is False


@given(status=STATUS_CODES, expected=CODES, params=PARAMS)
def test_match_reply_status_update_never_matches(status: str, expected: str, params: str) -> None:
    """Status updates are not replies, also when they look like one."""
    assert match_reply(f"@{status} {params}".strip(), expected) is None
    assert match_reply(f"@{status} OK {params}".strip(), expected) is None


@pytest.mark.parametrize(
    ("frame", "expected", "reply"),
    [
        ("@QPW OK ON", "QPW", "@OK ON"),
        ("@QPW ER INVALID", "QPW", "@ER INVALID"),
        ("@qpw OK ON", "QPW", "@OK ON"),
        ("@OK ON", "QPW", "@OK ON"),
        ("@ER", "QPW", "@ER"),
        ("OK CLOSE", "EJT", "@OK CLOSE"),
        ("@PLA OK PLAY", "PAU", "@OK PLAY"),
        ("@PLA OK PAUSE", "PAU", False),
        ("@QPL OK PLAY", "QPW", False),
        ("@UPW 1", "QPW", None),
        ("@UPL PLAY", "QPL", None),
        ("@upw OK 1", "QPW", None),
        ("", "QPW", None),
        ("@OKAY", "QPW", None),
    ],
)
def test_match_reply_cases(frame: str, expected: str, reply: str | bool | None) -> None:
    """Known frames match as the protocol says."""
    assert match_reply(frame, expected) == reply


# --- Non-streaming read ---


async def test_read_skips_unsolicited_frames(caplog: pytest.LogCaptureFixture) -> None:
    """Status updates and replies to other commands before the reply are skipped and logged at debug."""
    caplog.set_level(logging.DEBUG, logger=oppo_client.__name__)
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    reader.feed_data(b"@UPW 1\r@QPL OK PLAY\r\r@QPW OK ON\r@QVL OK 20\r")
    assert await client._send_command("QPW") == "@OK ON"
    assert bytes(writer.data) == b"#QPW\r"
    # The next frame stays in the buffer for the next command.
    assert await client._send_command("QVL") == "@OK 20"
    assert client.connected
    skipped = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Skipping frame")]
    assert skipped == [
        "Skipping frame while waiting for QPW: @UPW 1",
        "Skipping frame while waiting for QPW: @QPL OK PLAY",
    ]
    assert all(r.levelno == logging.DEBUG for r in caplog.records)


async def test_read_timeout_drops_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reply that does not come drops the connection, so a late reply is not read later."""
    monkeypatch.setattr(oppo_client, "DEFAULT_TIMEOUT", 0.01)
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    assert await client._send_command("QPW") is None
    assert writer.closed
    assert not client.connected


async def test_read_cancel_drops_connection() -> None:
    """A cancel while waiting for the reply drops the connection and is raised."""
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    task = asyncio.create_task(client._send_command("QPW"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    # The command is written and waits in readuntil, so the cancel hits the read.
    assert bytes(writer.data) == b"#QPW\r"
    # StreamReader keeps the future it waits on in "_waiter".
    assert vars(reader)["_waiter"] is not None
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert writer.closed
    assert client._writer is None
    assert not client.connected


@pytest.mark.parametrize(("command", "reply"), [("QPW", "OK ON"), ("SVL 50", "OK 50"), ("PON", "OK ON")])
async def test_overtime_reply_is_retried_once(monkeypatch: pytest.MonkeyPatch, command: str, reply: str) -> None:
    """For a query or a command with a fixed result, "@ER OVERTIME" sends it once more after the command interval."""
    real_sleep = asyncio.sleep
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(oppo_client.asyncio, "sleep", sleep)
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    code = command[:3]
    reader.feed_data(f"@{code} ER OVERTIME\r@{code} {reply}\r".encode())
    assert await client._send_command(command) == f"@{reply}"
    assert bytes(writer.data) == f"#{command}\r#{command}\r".encode()
    # The reply came at once, so the wait before the second send keeps the command interval.
    assert len(delays) == 1
    assert oppo_client._OVERTIME_RETRY_DELAY < delays[0] <= oppo_client.COMMAND_INTERVAL


async def test_overtime_retry_after_slow_reply_waits_the_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the OVERTIME reply comes late, the wait before the second send is the minimum retry delay."""
    real_sleep = asyncio.sleep
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(oppo_client.asyncio, "sleep", sleep)
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    command = asyncio.create_task(client._send_command("QPW"))
    # The reply comes after more than the command interval minus the minimum delay.
    await real_sleep(oppo_client.COMMAND_INTERVAL - oppo_client._OVERTIME_RETRY_DELAY + 0.01)
    reader.feed_data(b"@QPW ER OVERTIME\r@QPW OK ON\r")
    assert await command == "@OK ON"
    assert bytes(writer.data) == b"#QPW\r#QPW\r"
    assert delays == [oppo_client._OVERTIME_RETRY_DELAY]


@pytest.mark.parametrize("code", ["EJT", "POW", "MUT", "PAU", "STP", "DIM", "PUR", "ZOM", "OSD", "AUD", "SUB"])
async def test_overtime_reply_to_toggle_is_not_retried(code: str) -> None:
    """A toggle is sent once: the player may still act on it, and a second send could undo it."""
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    reader.feed_data(f"@{code} ER OVERTIME\r".encode())
    assert await client._send_command(code) == "@ER OVERTIME"
    assert bytes(writer.data) == f"#{code}\r".encode()


async def test_overtime_reply_twice_is_returned() -> None:
    """A second "@ER OVERTIME" reply is returned, with no third send."""
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    reader.feed_data(b"@QPW ER OVERTIME\r@QPW ER OVERTIME\r")
    assert await client._send_command("QPW") == "@ER OVERTIME"
    assert bytes(writer.data) == b"#QPW\r#QPW\r"


class BlockingWriter(FakeWriter):
    """Stream writer whose drain waits until it is released."""

    def __init__(self) -> None:
        """Start open with drain blocked."""
        super().__init__()
        self.release = asyncio.Event()

    @override
    async def drain(self) -> None:
        """Wait for the release."""
        await self.release.wait()


async def test_write_cancel_drops_connection() -> None:
    """A cancel while the command is written drops the connection and is raised."""
    client = OppoClient("192.0.2.1")
    writer = BlockingWriter()
    client._reader = asyncio.StreamReader()
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    task = asyncio.create_task(client._send_command("QPW"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert bytes(writer.data) == b"#QPW\r"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert writer.closed
    assert client._writer is None
    assert not client.connected


async def test_read_limit_overrun_drops_connection(caplog: pytest.LogCaptureFixture) -> None:
    """A frame longer than the buffer limit drops the connection with a warning that names the host."""
    caplog.set_level(logging.WARNING, logger=oppo_client.__name__)
    reader = asyncio.StreamReader(limit=16)
    client, writer = connected_client(reader)
    reader.feed_data(b"x" * 64)
    assert await client._read_response("QPW") is None
    assert writer.closed
    assert not client.connected
    assert [r.getMessage() for r in caplog.records] == [
        "Frame from 192.0.2.1 is longer than the buffer limit, dropping the connection"
    ]


class ResetOnDrainWriter(FakeWriter):
    """Stream writer whose drain fails."""

    @override
    async def drain(self) -> None:
        """Fail."""
        raise ConnectionResetError(104, "Connection reset by peer")


async def test_write_error_logs_debug_without_traceback(caplog: pytest.LogCaptureFixture) -> None:
    """A failed write logs at debug with the error type and text, no traceback and no warning."""
    caplog.set_level(logging.DEBUG, logger=oppo_client.__name__)
    client = OppoClient("192.0.2.1")
    writer = ResetOnDrainWriter()
    client._reader = asyncio.StreamReader()
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    assert await client._send_command("QPW") is None
    assert writer.closed
    assert not client.connected
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    error = "ConnectionResetError: [Errno 104] Connection reset by peer"
    message = f"Error sending command QPW to Oppo player at 192.0.2.1: {error}"
    records = [r for r in caplog.records if r.getMessage() == message]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    assert records[0].exc_info is None


async def test_read_eof_drops_connection() -> None:
    """The end of the stream drops the connection."""
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    reader.feed_eof()
    assert await client._read_response("QPW") is None
    assert writer.closed


# --- Streaming reply matching ---


async def test_streaming_reply_ignores_other_command(caplog: pytest.LogCaptureFixture) -> None:
    """While streaming, a reply to another command does not complete the waiting command and logs at debug."""
    caplog.set_level(logging.DEBUG, logger=oppo_client.__name__)
    client = OppoClient("192.0.2.1")
    future: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
    client._pending_response = future
    client._pending_code = "QVL"
    assert client._try_complete_pending_response("@QPL OK PLAY")
    assert not future.done()
    assert not client._try_complete_pending_response("@UVL 30")
    assert not future.done()
    assert client._try_complete_pending_response("@QVL OK 30")
    assert future.result() == "@OK 30"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(
        r.levelno == logging.DEBUG and r.getMessage() == "Skipping frame while waiting for QVL: @QPL OK PLAY"
        for r in caplog.records
    )


# --- Connect logging ---


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (ConnectionRefusedError(111, "Connection refused"), "ConnectionRefusedError: [Errno 111] Connection refused"),
        (ConnectionRefusedError(), "ConnectionRefusedError: no details"),
        (TimeoutError(), "TimeoutError: no details"),
    ],
)
async def test_connect_failure_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: OSError, text: str
) -> None:
    """The first failed connect of an outage is a warning, the retries are debug."""
    client = OppoClient("192.0.2.1")
    fail = True

    async def do_connect() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if fail:
            raise error
        return asyncio.StreamReader(), cast("asyncio.StreamWriter", FakeWriter())

    monkeypatch.setattr(client, "_do_connect", do_connect)
    caplog.set_level(logging.DEBUG, logger=oppo_client.__name__)

    def warnings() -> int:
        return sum(r.levelno == logging.WARNING for r in caplog.records)

    assert not await client._open_connection()
    assert not await client._open_connection()
    assert warnings() == 1
    # The warning names the error type and its text, or "no details" for an error with no text.
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        f"Failed to connect to Oppo player at 192.0.2.1:{client._port}: {text}"
    ]
    fail = False
    assert await client._open_connection()
    await client._teardown_connection()
    fail = True
    assert not await client._open_connection()
    assert warnings() == 2


# --- Helpers ---


class FailingSocket:
    """Socket whose setsockopt always fails."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls = 0

    def setsockopt(self, *args: object) -> None:
        """Count the call and fail."""
        del args
        self.calls += 1
        raise OSError


def test_keepalive_ignores_setsockopt_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keepalive setup does not fail the connection, also in the tuning step."""
    # Option numbers as on Linux, so the tuning step runs on every OS.
    for name, value in (("TCP_KEEPIDLE", 4), ("TCP_KEEPINTVL", 5), ("TCP_KEEPCNT", 6)):
        monkeypatch.setattr(oppo_client.socket, name, value, raising=False)
    sock = FailingSocket()
    enable_tcp_keepalive(cast("socket.socket", sock))
    # SO_KEEPALIVE, then the first tuning call.
    assert sock.calls >= 2


class FailingSocketWriter(FakeWriter):
    """Stream writer whose socket fails every setsockopt call."""

    def __init__(self) -> None:
        """Start open with a failing socket."""
        super().__init__()
        self.sock = FailingSocket()

    @override
    def get_extra_info(self, name: str) -> object:
        """Return the failing socket."""
        return self.sock if name == "socket" else None


def test_socket_options_ignore_setsockopt_errors() -> None:
    """TCP_NODELAY and keepalive setup do not fail the connection."""
    sock = FailingSocket()
    set_socket_options(cast("socket.socket", sock))
    # TCP_NODELAY and SO_KEEPALIVE at least.
    assert sock.calls >= 2


async def test_connect_works_when_setsockopt_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A socket that rejects the options still gives an open connection."""
    client = OppoClient("192.0.2.1")
    writer = FailingSocketWriter()

    async def do_connect() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        return asyncio.StreamReader(), cast("asyncio.StreamWriter", writer)

    monkeypatch.setattr(client, "_do_connect", do_connect)
    assert await client._open_connection()
    assert client.connected
    assert writer.sock.calls >= 2
    assert not writer.closed


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("00:00:00", 0),
        ("01:02:03", 3723),
        ("1:2:3", 3723),
        ("1:2", None),
        ("\u0660\u0661:02:03", None),
        ("+1:02:03", None),
        ("001:02:03", None),
        ("99:59:59", 359999),
        ("100:00:00", None),
        ("00:60:00", None),
        ("00:00:60", None),
        ("aa:bb:cc", None),
        (None, None),
        ("", None),
    ],
)
def test_parse_time(text: str | None, seconds: int | None) -> None:
    """Times parse as HH:MM:SS."""
    assert OppoClient._parse_time(text) == seconds


@pytest.mark.parametrize(
    ("reply", "result"),
    [
        ("@OK 100", (100, False)),
        ("@OK 0", (0, False)),
        ("@OK MUTE", (None, True)),
        ("@OK \u0664\u0662", (None, False)),
        ("@OK 101", (None, False)),
        ("@OK 1000", (None, False)),
        ("@OK -1", (None, False)),
        (None, (None, False)),
    ],
)
async def test_query_volume(
    monkeypatch: pytest.MonkeyPatch, reply: str | None, result: tuple[int | None, bool]
) -> None:
    """The volume is up to 3 ASCII digits; other text gives no volume."""
    client = OppoClient("192.0.2.1")

    async def send_command(command: str) -> str | None:
        assert command == "QVL"
        return reply

    monkeypatch.setattr(client, "_send_command", send_command)
    assert await client.query_volume() == result


@given(st.text(max_size=20))
def test_parse_time_never_raises(text: str) -> None:
    """Any text gives seconds or None."""
    result = OppoClient._parse_time(text)
    assert result is None or isinstance(result, int)


@pytest.mark.parametrize(
    ("frame", "event"),
    [
        ("@UPL PLAY", ("playback", "play")),
        ("@UPL FFW1", ("playback", "fast_forward")),
        ("@UPL XXXX", ("playback", "unknown")),
        ("@UDT BDMV", ("disc_type", "bd-mv")),
        ("@UDT XXXX", ("disc_type", "unknown")),
        ("@UVL 095", ("volume", "95")),
        ("@UVL MUT", ("volume", "mute")),
        ("@UVL 100", ("volume", "100")),
        ("@UVL 101", ("unknown", "UVL 101")),
        ("@UVL \u0664\u0662", ("unknown", "UVL \u0664\u0662")),
        ("@UVL 1000", ("unknown", "UVL 1000")),
    ],
)
def test_parse_streaming_frame(frame: str, event: tuple[str, str]) -> None:
    """Playback and disc type updates map to their values."""
    assert OppoClient("192.0.2.1")._parse_streaming_frame(frame) == event

"""Tests for the OPPO telnet client: reply matching, reads, timeouts and logging."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, NamedTuple, cast, override

from custom_components.oppo_udp import oppo_client
from custom_components.oppo_udp.oppo_client import (
    OppoClient,
    RepeatMode,
    enable_tcp_keepalive,
    match_reply,
    set_socket_options,
)
from hypothesis import given, settings, strategies as st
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
        ("@OK \u0664\u0662", (None, None)),
        ("@OK 101", (None, None)),
        ("@OK 1000", (None, None)),
        ("@OK -1", (None, None)),
        ("@OK", (None, None)),
        ("@ER INVALID", (None, None)),
        (None, (None, None)),
    ],
)
async def test_query_volume(
    monkeypatch: pytest.MonkeyPatch, reply: str | None, result: tuple[int | None, bool | None]
) -> None:
    """The volume is up to 3 ASCII digits; other text, an error reply or no reply gives no volume and no mute state."""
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
        ("@UPW 1", ("power", "on")),
        ("@UPW 0", ("power", "off")),
        ("@UPW 2", ("unknown", "UPW 2")),
        ("@UPW ON", ("unknown", "UPW ON")),
        ("@U3D 3D", ("three_d", "3d")),
        ("@U3D 2D", ("three_d", "2d")),
        ("@U3D 3d", ("unknown", "U3D 3d")),
        ("@U3D XX", ("unknown", "U3D XX")),
        ("@UAR 16WW", ("aspect_ratio", "16WW")),
    ],
)
def test_parse_streaming_frame(frame: str, event: tuple[str, str]) -> None:
    """Status updates map to their values; a value that is not valid for its code gives an unknown event."""
    assert OppoClient("192.0.2.1")._parse_streaming_frame(frame) == event


def reply_with(monkeypatch: pytest.MonkeyPatch, reply: str | None) -> tuple[OppoClient, list[str]]:
    """Return a client that answers each command with ``reply``, and the list of sent commands."""
    client = OppoClient("192.0.2.1")
    sent: list[str] = []

    async def send_command(command: str) -> str | None:
        sent.append(command)
        return reply

    monkeypatch.setattr(client, "_send_command", send_command)
    return client, sent


@pytest.mark.parametrize(
    ("reply", "result"),
    [
        ("@OK 3D", "3d"),
        ("@OK 2D", "2d"),
        ("@OK 3d", "3d"),
        ("@OK OFF", None),
        ("@OK", None),
        ("@ER INVALID", None),
        (None, None),
    ],
)
async def test_query_three_d_status(monkeypatch: pytest.MonkeyPatch, reply: str | None, result: str | None) -> None:
    """Only a 3D or 2D reply, in any case, gives a 3D status."""
    client, sent = reply_with(monkeypatch, reply)
    assert await client.query_three_d_status() == result
    assert sent == ["Q3D"]


@pytest.mark.parametrize(
    ("reply", "accepted"),
    [
        ("@OK", True),
        ("@OK PLAY", True),
        ("@ER INVALID", False),
        ("@ER @OK", False),
        (None, False),
    ],
)
async def test_send_ok(monkeypatch: pytest.MonkeyPatch, reply: str | None, accepted: bool) -> None:
    """A command is accepted only when its reply starts with the OK mark."""
    client, sent = reply_with(monkeypatch, reply)
    assert await client._send_ok("STP") is accepted
    assert await client.stop() is accepted
    assert sent == ["STP", "STP"]


@pytest.mark.parametrize(
    ("reply", "raw"),
    [("@OK 1 HDMI-IN", "1 HDMI-IN"), ("@OK 9 OTHER", "9 OTHER"), ("@ER INVALID", None), (None, None)],
)
async def test_query_input_source(monkeypatch: pytest.MonkeyPatch, reply: str | None, raw: str | None) -> None:
    """The input source query gives the raw reply text, or None for an error reply or no reply."""
    client, sent = reply_with(monkeypatch, reply)
    assert await client.query_input_source() == raw
    assert sent == ["QIS"]


# --- Status update frames ---

# Status update code and event name of each update whose value is passed on as it is.
PLAIN_VALUE_EVENTS = [
    ("UTC", "time_code"),
    ("UAT", "audio_type"),
    ("UST", "subtitle_type"),
    ("UIS", "input_source"),
    ("UVO", "video_resolution"),
    ("UAR", "aspect_ratio"),
]
EVENT_NAMES = {
    "unknown",
    "power",
    "playback",
    "volume",
    "disc_type",
    "three_d",
    *(name for _, name in PLAIN_VALUE_EVENTS),
}


@pytest.mark.parametrize(("code", "name"), PLAIN_VALUE_EVENTS)
def test_parse_streaming_frame_plain_value_event(code: str, name: str) -> None:
    """A plain value update gives its event name and the whole value, spaces included."""
    value = "001 002 E 00:01:02"
    assert OppoClient("192.0.2.1")._parse_streaming_frame(f"@{code} {value}") == (name, value)


def test_plain_value_event_table_is_tested() -> None:
    """The test table names every plain value update of the client."""
    assert dict(PLAIN_VALUE_EVENTS) == oppo_client._PLAIN_VALUE_EVENTS


@pytest.mark.parametrize("frame", ["", "@", "@UPW", "@UPW ", "@UPW1", "@UPW1 2", "@UP 1 2", "UPW 1 ", "#UPW 1"])
def test_parse_streaming_frame_short_or_malformed_frame(frame: str) -> None:
    """A frame without "@", a 3-letter code, a space and a value is no event."""
    assert OppoClient("192.0.2.1")._parse_streaming_frame(frame) is None


@pytest.mark.parametrize(
    ("frame", "event"),
    [("@XYZ 12", ("unknown", "XYZ 12")), ("@UXX 1", ("unknown", "UXX 1")), ("@QPW OK ON", ("unknown", "QPW OK ON"))],
)
def test_parse_streaming_frame_unknown_code(frame: str, event: tuple[str, str]) -> None:
    """A frame with an unknown code, also a late command reply, gives an unknown event with code and value."""
    assert OppoClient("192.0.2.1")._parse_streaming_frame(frame) == event


FRAME_BYTES = st.one_of(
    st.binary(max_size=40),
    st.tuples(
        st.sampled_from(
            [b"@UPW ", b"@UPL ", b"@UVL ", b"@UDT ", b"@U3D ", b"@UTC ", b"@QPW OK ", b"@QPW ER ", b"@OK ", b"OK "]
        ),
        st.binary(max_size=16),
    ).map(b"".join),
)


FRAME_TEXT = st.one_of(
    st.text(max_size=20),
    st.tuples(
        st.sampled_from(["@UPW ", "@U3D ", "@UPL ", "@UVL ", "@UDT ", "@UTC ", "@QPW "]),
        st.one_of(st.text(max_size=8), st.sampled_from(["0", "1", "2", "ON", "OFF", "3D", "2D", "3d", "2d", " 1"])),
    ).map("".join),
)


# The only frames that give a power or a 3D event, and that event.
EXACT_VALUE_FRAMES = {
    "@UPW 1": ("power", "on"),
    "@UPW 0": ("power", "off"),
    "@U3D 3D": ("three_d", "3d"),
    "@U3D 2D": ("three_d", "2d"),
}


@given(FRAME_TEXT)
def test_parse_streaming_frame_never_raises(frame: str) -> None:
    """Any text gives None or an event; only the four exact power and 3D frames give a power or a 3D event."""
    event = OppoClient("192.0.2.1")._parse_streaming_frame(frame)
    if (expected := EXACT_VALUE_FRAMES.get(frame)) is not None:
        assert event == expected
        return
    if event is None:
        return
    name, value = event
    assert name in EVENT_NAMES
    assert name not in ("power", "three_d")
    assert isinstance(value, str)


async def handle_frame(data: bytes, pending_code: str | None) -> tuple[list[tuple[str, str]], bool, str | None]:
    """Give one frame to the frame handler of a client.

    With ``pending_code``, a command with that code waits for its reply. Returns the queued events,
    whether the waiting command got a reply, and that reply.
    """
    client = OppoClient("192.0.2.1")
    events: list[tuple[str, str]] = []

    def collect(event: tuple[str, str]) -> None:
        events.append(event)

    client._enqueue_streaming_event = collect
    future: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
    if pending_code is not None:
        client._pending_response = future
        client._pending_code = pending_code
    client._handle_streaming_frame(data)
    return events, future.done(), future.result() if future.done() else None


@given(data=FRAME_BYTES, pending_code=st.none() | CODES)
# Each example runs an event loop, which can take more than the default 200 ms.
@settings(deadline=None)
def test_handle_streaming_frame_never_raises(data: bytes, pending_code: str | None) -> None:
    """Any bytes give at most one event with a known name, or the reply of the waiting command, never both."""
    events, answered, reply = asyncio.run(handle_frame(data, pending_code))
    assert len(events) <= 1
    assert all(name in EVENT_NAMES for name, _ in events)
    if answered:
        assert pending_code is not None
        assert reply is not None
        assert reply.startswith(("@OK", "@ER"))
        assert events == []
    if not data.strip():
        assert events == []
        assert not answered


# --- Command framing ---


@pytest.mark.parametrize(("remote", "wire"), [(True, b"REMOTE SVL 50"), (False, b"#SVL 50\r")])
def test_frame_command(remote: bool, wire: bytes) -> None:
    """Pre-20X framing is "REMOTE " and the command with no CR; UDP-20X framing is "#", the command and a CR."""
    assert OppoClient("192.0.2.1", use_remote_framing=remote)._frame_command("SVL 50") == wire


async def test_remote_framing_command_is_written_and_answered() -> None:
    """A client with pre-20X framing writes the REMOTE form and reads the reply as usual."""
    reader = asyncio.StreamReader()
    writer = FakeWriter()
    client = OppoClient("192.0.2.1", use_remote_framing=True)
    client._reader = reader
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    reader.feed_data(b"@QPW OK ON\r")
    assert await client._send_command("QPW") == "@OK ON"
    assert bytes(writer.data) == b"REMOTE QPW"


# --- Replies and status updates split across reads ---


async def spin(rounds: int) -> None:
    """Let other tasks run."""
    for _ in range(rounds):
        await asyncio.sleep(0)


class Exchange(NamedTuple):
    """One command with the bytes the player sends while it waits."""

    code: str
    # The reply that the command must return.
    reply: str
    stream: bytes
    # The events of the status updates in ``stream``, in order.
    events: list[tuple[str, str]]


_QUERY_CODES = st.sampled_from(["QPW", "QPL", "QVL", "QDT", "QIS", "QHD"])
_REPLY_VALUES = st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-", min_size=1, max_size=8)
_STATUS_UPDATES = st.sampled_from(
    [
        ("@UPW 1", ("power", "on")),
        ("@UPL PLAY", ("playback", "play")),
        ("@UVL 042", ("volume", "42")),
        ("@UDT CDDA", ("disc_type", "cdda")),
        ("@UTC 001 002 E 00:01:02", ("time_code", "001 002 E 00:01:02")),
    ]
)


@st.composite
def exchanges(draw: st.DrawFn) -> list[Exchange]:
    """Return commands, each with status updates, a reply to another command and then its own reply."""
    plan: list[Exchange] = []
    for _ in range(draw(st.integers(min_value=1, max_value=4))):
        code = draw(_QUERY_CODES)
        value = draw(_REPLY_VALUES)
        before = draw(st.lists(_STATUS_UPDATES, max_size=2))
        after = draw(st.lists(_STATUS_UPDATES, max_size=2))
        frames = [frame for frame, _ in before]
        other = draw(_QUERY_CODES)
        if other != code:
            # A late reply to another command; the waiting command must not take it.
            frames.append(f"@{other} OK {draw(_REPLY_VALUES)}")
        frames.append(f"@{code} OK {value}")
        frames.extend(frame for frame, _ in after)
        stream = "".join(f"{frame}\r" for frame in frames).encode()
        plan.append(Exchange(code, f"@OK {value}", stream, [event for _, event in (*before, *after)]))
    return plan


async def run_exchanges(plan: list[Exchange], cuts: list[list[int]]) -> None:
    """Send each command on a streaming client and feed its stream split at the cut points."""
    reader = asyncio.StreamReader()
    client, writer = connected_client(reader)
    events: list[tuple[str, str]] = []
    await client.start_streaming(events.append)
    for exchange, points in zip(plan, cuts, strict=True):
        command = asyncio.create_task(client._send_command(exchange.code))
        await spin(2)
        # The command is written and waits for the reader.
        assert client._pending_code == exchange.code
        last = 0
        for cut in [*sorted(points), len(exchange.stream)]:
            reader.feed_data(exchange.stream[last:cut])
            last = cut
            await spin(4)
        assert command.done()
        assert command.result() == exchange.reply
    await spin(4)
    assert events == [event for exchange in plan for event in exchange.events]
    assert bytes(writer.data) == "".join(f"#{exchange.code}\r" for exchange in plan).encode()
    await client.stop_streaming()


@given(data=st.data(), plan=exchanges())
# Each example runs two event loops, which can take more than the default 200 ms.
@settings(deadline=None)
def test_split_points_do_not_change_replies_and_events(data: st.DataObject, plan: list[Exchange]) -> None:
    """Each command gets its own reply and each status update gives its event, wherever the stream is split."""
    cuts = [
        data.draw(st.lists(st.integers(min_value=0, max_value=len(exchange.stream)), max_size=6)) for exchange in plan
    ]
    with pytest.MonkeyPatch.context() as patch:
        # No wait between two commands.
        patch.setattr(oppo_client, "COMMAND_INTERVAL", 0.0)
        asyncio.run(run_exchanges(plan, cuts))
        asyncio.run(run_exchanges(plan, [list(range(len(exchange.stream))) for exchange in plan]))


# --- Connect retry ---


class Connector:
    """Replaces ``asyncio.open_connection`` and ``asyncio.sleep`` as the client module sees them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, errors: list[OSError | None]) -> None:
        """Fail each attempt that has an error in ``errors``; None lets the attempt work."""
        self.errors = errors
        self.attempts: list[tuple[str, int]] = []
        self.delays: list[float] = []
        self.reader = asyncio.StreamReader()
        self.writer = FakeWriter()
        self.streams = (self.reader, cast("asyncio.StreamWriter", self.writer))
        monkeypatch.setattr(oppo_client.asyncio, "open_connection", self.open_connection)
        monkeypatch.setattr(oppo_client.asyncio, "sleep", self.sleep)

    async def open_connection(self, host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Record the attempt, then fail or return the fake streams."""
        error = self.errors[len(self.attempts)]
        self.attempts.append((host, port))
        if error is not None:
            raise error
        return self.streams

    async def sleep(self, delay: float) -> None:
        """Record the delay and do not wait."""
        self.delays.append(delay)


async def test_do_connect_first_attempt_works_without_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connect that works at once makes one attempt and does not wait."""
    connector = Connector(monkeypatch, [None])
    client = OppoClient("192.0.2.1", 1234)
    assert await client._do_connect() == connector.streams
    assert connector.attempts == [("192.0.2.1", 1234)]
    assert connector.delays == []


@pytest.mark.parametrize("error", [ConnectionRefusedError(111, "Connection refused"), TimeoutError()])
async def test_do_connect_retries_once_after_error(monkeypatch: pytest.MonkeyPatch, error: OSError) -> None:
    """A first attempt that fails, also with a timeout, is tried once more after 500 ms."""
    connector = Connector(monkeypatch, [error, None])
    client = OppoClient("192.0.2.1", 1234)
    assert await client._do_connect() == connector.streams
    assert connector.attempts == [("192.0.2.1", 1234), ("192.0.2.1", 1234)]
    assert connector.delays == [0.5]


async def test_do_connect_raises_error_of_second_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """When both attempts fail, the error of the second one is raised and no third attempt is made."""
    second = OSError(113, "No route to host")
    connector = Connector(monkeypatch, [ConnectionRefusedError(111, "Connection refused"), second])
    client = OppoClient("192.0.2.1")
    with pytest.raises(OSError, match="No route to host") as raised:
        await client._do_connect()
    assert raised.value is second
    assert len(connector.attempts) == 2
    assert connector.delays == [0.5]


async def test_open_connection_fails_after_two_failed_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two failed attempts give a failed open with no connection state."""
    connector = Connector(monkeypatch, [ConnectionRefusedError(), ConnectionRefusedError()])
    client = OppoClient("192.0.2.1")
    assert not await client._open_connection()
    assert len(connector.attempts) == 2
    assert not client.connected
    assert client._reader is None
    assert client._writer is None


async def test_open_connection_works_on_second_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second attempt that works gives an open connection."""
    connector = Connector(monkeypatch, [ConnectionRefusedError(), None])
    client = OppoClient("192.0.2.1")
    assert await client._open_connection()
    assert client.connected
    assert client._reader is connector.reader
    assert not connector.writer.closed


# --- Reply parsing ---


@pytest.mark.parametrize(
    ("response", "value"),
    [
        ("@OK", ""),
        ("@OK ", ""),
        ("@OK ON", "ON"),
        ("@OK 1 HDMI-IN", "1 HDMI-IN"),
        ("@ER INVALID", None),
        ("@ER OK", None),
        ("OK ON", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_ok_response(response: str | None, value: str | None) -> None:
    """An OK reply gives the text after the OK mark; an error reply, other text or no reply gives None."""
    assert OppoClient._parse_ok_response(response) == value


@pytest.mark.parametrize(
    ("reply", "mode"),
    [
        ("@OK 00 Off", RepeatMode.OFF),
        ("@OK 01 Repeat One", RepeatMode.CHAPTER),
        ("@OK 02 Repeat Chapter", RepeatMode.CHAPTER),
        ("@OK 03 Repeat All", RepeatMode.ALL),
        ("@OK 04 Repeat Title", RepeatMode.TITLE),
        ("@OK 05 Shuffle", RepeatMode.SHUFFLE),
        ("@OK 06 Random", RepeatMode.RANDOM),
        ("@OK 07 Other", RepeatMode.UNKNOWN),
        ("@OK", RepeatMode.UNKNOWN),
        ("@ER INVALID", RepeatMode.UNKNOWN),
        (None, RepeatMode.UNKNOWN),
    ],
)
async def test_query_repeat_mode(monkeypatch: pytest.MonkeyPatch, reply: str | None, mode: RepeatMode) -> None:
    """Each QRP reply maps to its repeat mode; other text, an error reply or no reply gives UNKNOWN."""
    client, sent = reply_with(monkeypatch, reply)
    assert await client.query_repeat_mode() == mode
    assert sent == ["QRP"]


@pytest.mark.parametrize(
    ("mode", "arg"),
    [
        (RepeatMode.OFF, "OFF"),
        (RepeatMode.CHAPTER, "CH"),
        (RepeatMode.TITLE, "TT"),
        (RepeatMode.ALL, "ALL"),
        (RepeatMode.SHUFFLE, "SHF"),
        (RepeatMode.RANDOM, "RND"),
    ],
)
async def test_set_repeat_mode_sends_argument_and_maps_reply(
    monkeypatch: pytest.MonkeyPatch, mode: RepeatMode, arg: str
) -> None:
    """Each repeat mode is sent as its SRP argument, and the reply with that argument gives the mode back."""
    client, sent = reply_with(monkeypatch, f"@OK {arg}")
    assert await client.set_repeat_mode(mode) == mode
    assert sent == [f"SRP {arg}"]


@pytest.mark.parametrize("reply", ["@OK XX", "@OK", "@ER INVALID", None])
async def test_set_repeat_mode_other_reply_gives_unknown(monkeypatch: pytest.MonkeyPatch, reply: str | None) -> None:
    """An SRP reply with other text, an error reply or no reply gives UNKNOWN."""
    client, sent = reply_with(monkeypatch, reply)
    assert await client.set_repeat_mode(RepeatMode.ALL) == RepeatMode.UNKNOWN
    assert sent == ["SRP ALL"]


async def test_set_repeat_mode_unknown_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The UNKNOWN mode has no SRP argument, so no command is sent."""
    client, sent = reply_with(monkeypatch, "@OK OFF")
    assert await client.set_repeat_mode(RepeatMode.UNKNOWN) == RepeatMode.UNKNOWN
    assert sent == []

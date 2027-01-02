"""Tests for the Magnetar push message framing and parsing."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import html
import logging
from typing import cast

from custom_components.oppo_udp import magnetar_client
from custom_components.oppo_udp.magnetar_client import (
    MagnetarClient,
    MagnetarPlayState,
    MagnetarPowerOff,
    MagnetarPushEvent,
    MagnetarVolumeUpdate,
    _build_magic_packet,
    _extract_message,
    _parse_play_state,
    _parse_push_message,
    _text,
    parse_mac,
)
from hypothesis import given, strategies as st
import pytest

from .test_oppo_client import FailingSocketWriter, FakeWriter
from .test_streaming_client import FailingDrainWriter, spin

TITLES = st.text(
    # Characters that are valid in XML 1.0 text and need no escaping.
    alphabet=st.characters(codec="utf-8", exclude_categories=("Cs", "Cc", "Cn"), exclude_characters="<>&"),
    max_size=12,
)
# Text between messages, as the player sends "ack" replies there. It can hold
# stray end tags and cut start tags, but no full start tag.
GARBAGE = st.text(
    alphabet=st.one_of(st.characters(codec="utf-8", exclude_categories=("Cs",)), st.sampled_from("<>/message")),
    max_size=16,
).filter(lambda text: "<message>" not in text)
# Text mixed with tags and XML pieces, so the framing and the parser see real structure.
TAGGED_TEXT = st.lists(
    st.one_of(
        GARBAGE,
        st.sampled_from(
            [
                "<message>",
                "</message>",
                "<operation>",
                "</operation>",
                "<cmd>UpdateVolume</cmd>",
                "<cmd>UpdatePlayState</cmd>",
                "<cmd>SyntheticPowerOff</cmd>",
                "<data>",
                "</data>",
                "<volume>42</volume>",
                "<mute>true</mute>",
                '<media type="audio">',
                "</media>",
                "&amp;",
                "&",
            ]
        ),
    ),
    max_size=24,
).map("".join)


def volume_xml(volume: int) -> str:
    """Return an UpdateVolume push message."""
    return (
        "<message><from>player</from><to>app</to><operation><cmd>UpdateVolume</cmd>"
        f"<data><volume>{volume}</volume><mute>false</mute></data></operation></message>"
    )


def play_xml(title: str) -> str:
    """Return an UpdatePlayState push message for an audio file."""
    return (
        "<message><from>player</from><to>app</to><operation><cmd>UpdatePlayState</cmd><data>"
        "<state>play</state><curr_idx>1</curr_idx><total_count>2</total_count>"
        "<curr_time>00:00:01</curr_time><total_time>00:03:00</total_time><repeat_mode>off</repeat_mode>"
        f'<media type="audio"><title>{title}</title></media></data></operation></message>'
    )


def new_client() -> tuple[MagnetarClient, list[MagnetarPushEvent]]:
    """Return a client that collects its events in a list."""
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    events: list[MagnetarPushEvent] = []

    def collect(event: MagnetarPushEvent) -> None:
        events.append(event)

    client._enqueue_streaming_event = collect
    return client, events


def feed(data: bytes, cuts: list[int]) -> list[MagnetarPushEvent]:
    """Feed data split at the cut points and return the events."""
    client, events = new_client()
    buffer = ""
    last = 0
    for cut in [*sorted(cuts), len(data)]:
        buffer = client._process_chunk(buffer, data[last:cut])
        last = cut
    return events


@st.composite
def streams(draw: st.DrawFn) -> tuple[bytes, list[MagnetarPushEvent]]:
    """Return a byte stream of messages with garbage between them, and the events it holds."""
    parts: list[str] = []
    expected: list[MagnetarPushEvent] = []
    for _ in range(draw(st.integers(min_value=0, max_value=4))):
        parts.append(draw(GARBAGE))
        if draw(st.booleans()):
            volume = draw(st.integers(min_value=0, max_value=100))
            parts.append(volume_xml(volume))
            expected.append(MagnetarVolumeUpdate(muted=False, volume=volume))
        else:
            title = draw(TITLES)
            parts.append(play_xml(title))
            expected.append(
                MagnetarPlayState(
                    media_type="audio",
                    state="play",
                    curr_idx="1",
                    total_count="2",
                    curr_time="00:00:01",
                    total_time="00:03:00",
                    repeat_mode="off",
                    title=html.unescape(title) or None,
                )
            )
    parts.append(draw(GARBAGE))
    return "".join(parts).encode(), expected


@given(data=st.data(), stream=streams())
def test_split_points_do_not_change_messages(
    data: st.DataObject, stream: tuple[bytes, list[MagnetarPushEvent]]
) -> None:
    """The same byte stream gives the same messages wherever it is split."""
    raw, expected = stream
    cuts = data.draw(st.lists(st.integers(min_value=0, max_value=len(raw)), max_size=12))
    assert feed(raw, cuts) == expected
    assert feed(raw, list(range(len(raw)))) == expected


def test_message_split_before_full_chunk_is_kept() -> None:
    """A buffered message start is kept when the next chunk also holds a full message."""
    first, second = volume_xml(10), volume_xml(20)
    raw = (first + second).encode()
    events = feed(raw, [10])
    assert events == [MagnetarVolumeUpdate(muted=False, volume=10), MagnetarVolumeUpdate(muted=False, volume=20)]


def test_multibyte_character_split_across_reads() -> None:
    """A UTF-8 character split across two reads decodes in one piece."""
    raw = play_xml("Bjørk ✓").encode()
    cut = raw.index("✓".encode()) + 1
    events = feed(raw, [cut])
    assert len(events) == 1
    assert isinstance(events[0], MagnetarPlayState)
    assert events[0].title == "Bjørk ✓"


async def test_decoder_is_reset_for_a_new_read_loop() -> None:
    """A cut UTF-8 character from an old connection is not kept for the next one."""
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    events: list[MagnetarPushEvent] = []

    async def start_loop() -> asyncio.StreamReader:
        reader = asyncio.StreamReader()
        client._reader = reader
        client._writer = cast("asyncio.StreamWriter", FakeWriter())
        client._connected = True
        await client.start_streaming(events.append)
        await spin()
        return reader

    reader = await start_loop()
    reader.feed_data(b"\xc3")
    await spin()
    assert client._decoder.getstate()[0] == b"\xc3"
    reader.feed_eof()
    await spin()
    assert not client.streaming

    reader = await start_loop()
    assert client._decoder.getstate() == (b"", 0)
    reader.feed_data(play_xml("ø").encode())
    await spin()
    assert [event.title for event in events if isinstance(event, MagnetarPlayState)] == ["ø"]
    await client.stop_streaming()


@pytest.mark.parametrize("data", [b"", volume_xml(3).encode()])
async def test_old_reader_keeps_state_of_new_reader(data: bytes) -> None:
    """A reader that is no longer the current reader does not change the connection state or send events.

    ``data`` is what the old stream gets; empty means the end of the stream.
    """
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    events: list[MagnetarPushEvent] = []
    disconnects: list[int] = []
    old_reader = asyncio.StreamReader()
    client._reader = old_reader
    client._writer = cast("asyncio.StreamWriter", FakeWriter())
    client._connected = True
    await client.start_streaming(events.append, on_disconnect=lambda: disconnects.append(1))
    await spin()
    old_task = client._streaming_task
    old_dispatcher = client._dispatcher_task
    assert old_task is not None
    assert old_dispatcher is not None
    # State of a newer reader that has not read anything yet.
    new_task = asyncio.create_task(asyncio.sleep(3600))
    new_dispatcher = asyncio.create_task(asyncio.sleep(3600))
    new_queue: asyncio.Queue[MagnetarPushEvent] = asyncio.Queue()
    new_writer = FakeWriter()
    client._streaming_task = new_task
    client._dispatcher_task = new_dispatcher
    client._event_queue = new_queue
    client._writer = cast("asyncio.StreamWriter", new_writer)
    client._reader = asyncio.StreamReader()
    if data:
        old_reader.feed_data(data)
    else:
        old_reader.feed_eof()
    await spin()
    assert old_task.done()
    assert client.connected
    assert client._streaming_task is new_task
    assert client._dispatcher_task is new_dispatcher
    assert client._event_queue is new_queue
    assert new_queue.empty()
    assert client._writer is new_writer
    assert not new_writer.closed
    assert client._reader_active
    assert events == []
    assert disconnects == []
    for task in (new_task, new_dispatcher, old_dispatcher):
        task.cancel()
    await asyncio.wait((new_task, new_dispatcher, old_dispatcher))
    client._streaming_task = None
    client._dispatcher_task = None
    await client.stop_streaming()


def test_cut_message_is_dropped_next_one_works() -> None:
    """A message without its end tag does not hide the next message."""
    raw = ("<message><operation><cmd>UpdateVolume" + volume_xml(5)).encode()
    assert feed(raw, []) == [MagnetarVolumeUpdate(muted=False, volume=5)]


def test_oversize_garbage_is_dropped(caplog: pytest.LogCaptureFixture) -> None:
    """A buffer over the limit is dropped and the next message still works."""
    client, events = new_client()
    caplog.set_level(logging.WARNING, logger=magnetar_client.__name__)
    buffer = client._process_chunk("", b"<message>" + b"x" * (magnetar_client._MAX_PUSH_BUFFER_SIZE + 1))
    assert buffer == ""
    assert "characters" in caplog.text
    buffer = client._process_chunk(buffer, b"x</message>" + volume_xml(7).encode())
    assert events == [MagnetarVolumeUpdate(muted=False, volume=7)]


def test_complete_message_over_limit_in_one_chunk_is_kept() -> None:
    """A complete message is parsed before the size limit is checked."""
    client, events = new_client()
    raw = (" " * magnetar_client._MAX_PUSH_BUFFER_SIZE + volume_xml(9)).encode()
    assert client._process_chunk("", raw) == ""
    assert events == [MagnetarVolumeUpdate(muted=False, volume=9)]


@given(TAGGED_TEXT)
def test_extract_message_never_raises(text: str) -> None:
    """Any buffer gives a message or None, and the rest of the buffer after it."""
    message, rest = _extract_message(text)
    assert message is None or (message.startswith("<message>") and message.endswith("</message>"))
    # The message is taken from the buffer, and the rest is the end of the buffer after it.
    assert text.endswith(rest if message is None else message + rest)


@given(TAGGED_TEXT)
def test_parse_push_message_never_raises(text: str) -> None:
    """Any text gives an event or None."""
    event = _parse_push_message(text)
    assert event is None or isinstance(event, MagnetarPlayState | MagnetarVolumeUpdate | MagnetarPowerOff)


@given(
    volume=st.one_of(
        st.text(max_size=8),
        st.integers(min_value=0, max_value=999).map(str),
        # Long digit runs go past the digit limit of int().
        st.integers(min_value=0, max_value=6000).map(lambda n: "7" * n),
    ),
    mute=st.text(max_size=8),
)
def test_parse_volume_never_raises(volume: str, mute: str) -> None:
    """Any volume and mute text gives an update with a volume in 0..100 or None."""
    xml = (
        "<message><operation><cmd>UpdateVolume</cmd><data>"
        f"<volume>{html.escape(volume)}</volume><mute>{html.escape(mute)}</mute>"
        "</data></operation></message>"
    )
    event = _parse_push_message(xml)
    assert event is None or isinstance(event, MagnetarVolumeUpdate)
    assert event is None or event.volume is None or 0 <= event.volume <= 100


@pytest.mark.parametrize(
    ("text", "volume"),
    [
        ("42", 42),
        (" 42 ", 42),
        ("0", 0),
        ("100", 100),
        ("101", None),
        ("999", None),
        ("1000", None),
        ("1" * 5000, None),
        ("4.2", None),
        ("\u0664\u0662", None),
        ("-1", None),
        ("", None),
        ("abc", None),
    ],
)
def test_parse_volume(text: str, volume: int | None) -> None:
    """The volume is a whole number in 0..100 after whitespace is stripped."""
    xml = (
        "<message><operation><cmd>UpdateVolume</cmd><data>"
        f"<volume>{text}</volume><mute>true</mute></data></operation></message>"
    )
    assert _parse_push_message(xml) == MagnetarVolumeUpdate(muted=True, volume=volume)


@pytest.mark.parametrize(
    ("mute_xml", "muted"),
    [
        ("<mute>true</mute>", True),
        ("<mute> True </mute>", True),
        ("<mute>false</mute>", False),
        ("<mute>FALSE</mute>", False),
        ("<mute>1</mute>", None),
        ("<mute>on</mute>", None),
        ("<mute></mute>", None),
        ("", None),
    ],
)
def test_parse_mute(mute_xml: str, muted: bool | None) -> None:
    """Only "true" and "false", in any case, give a mute state; a missing or other value gives None."""
    xml = f"<message><operation><cmd>UpdateVolume</cmd><data><volume>42</volume>{mute_xml}</data></operation></message>"
    assert _parse_push_message(xml) == MagnetarVolumeUpdate(muted=muted, volume=42)


def test_parse_failure_log_has_no_content(caplog: pytest.LogCaptureFixture) -> None:
    """A message that does not parse is logged without its text."""
    caplog.set_level(logging.DEBUG, logger=magnetar_client.__name__)
    assert _parse_push_message("<message><operation><cmd>UpdatePlayState</cmd><title>Secret") is None
    assert "Secret" not in caplog.text
    assert "UpdatePlayState" in caplog.text


@pytest.mark.parametrize(
    ("mac", "result"),
    [
        ("00:11:22:33:44:55", bytes.fromhex("001122334455")),
        ("AA-BB-CC-DD-EE-FF", bytes.fromhex("aabbccddeeff")),
        (" 00:11:22:33:44:55\n", bytes.fromhex("001122334455")),
        ("00:11:22:33:44", None),
        ("00:11:22:33:44:5G", None),
        ("", None),
    ],
)
def test_parse_mac(mac: str, result: bytes | None) -> None:
    """MAC addresses parse with ':' or '-' separators."""
    assert parse_mac(mac) == result


@given(st.text(max_size=24))
def test_parse_mac_never_raises(text: str) -> None:
    """Any text gives 6 bytes or None."""
    result = parse_mac(text)
    assert result is None or len(result) == 6


async def test_connect_works_when_setsockopt_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A socket that rejects the options still gives an open connection."""
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    writer = FailingSocketWriter()

    async def open_connection(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        del host, port
        return asyncio.StreamReader(), cast("asyncio.StreamWriter", writer)

    monkeypatch.setattr(magnetar_client.asyncio, "open_connection", open_connection)
    assert await client._open_connection()
    assert client.connected
    assert writer.sock.calls >= 2
    assert not writer.closed


async def start_magnetar(reader: asyncio.StreamReader, writer: FakeWriter) -> tuple[MagnetarClient, list[int]]:
    """Return a streaming client on the reader and the writer, and a list that gets one item per disconnect."""
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    client._reader = reader
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    disconnects: list[int] = []
    events: list[MagnetarPushEvent] = []
    await client.start_streaming(events.append, on_disconnect=lambda: disconnects.append(1))
    await spin()
    assert client.streaming
    return client, disconnects


async def test_eof_calls_disconnect_callback() -> None:
    """The end of the stream tears down the connection and calls the disconnect callback once."""
    reader = asyncio.StreamReader()
    writer = FakeWriter()
    client, disconnects = await start_magnetar(reader, writer)
    reader.feed_eof()
    await spin()
    assert disconnects == [1]
    assert writer.closed
    assert not client.connected
    assert not client.streaming


async def test_write_error_while_streaming_leaves_cleanup_to_reader() -> None:
    """A write error while streaming only closes the writer; the reader then cleans up once."""
    reader = asyncio.StreamReader()
    writer = FailingDrainWriter(reader)
    client, disconnects = await start_magnetar(reader, writer)
    assert not await client._send_command("PLA")
    assert writer.closed
    assert client._writer is writer
    assert disconnects == []
    await spin()
    assert disconnects == [1]
    assert client._writer is None
    assert not client.connected
    assert not client.streaming


async def test_write_error_without_reader_tears_down() -> None:
    """A write error with no reader closes the connection at once."""
    reader = asyncio.StreamReader()
    writer = FailingDrainWriter(reader)
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    client._reader = reader
    client._writer = cast("asyncio.StreamWriter", writer)
    client._connected = True
    assert not await client._send_command("PLA")
    assert writer.closed
    assert client._writer is None
    assert not client.connected


# --- Wake-on-LAN ---


def test_magic_packet_bytes() -> None:
    """The magic packet is 6 bytes 0xFF and then the MAC address 16 times."""
    mac = bytes.fromhex("001122334455")
    packet = _build_magic_packet(mac)
    assert packet == bytes.fromhex("ffffffffffff" + "001122334455" * 16)
    assert len(packet) == 102


class FakeTransport:
    """Datagram transport that records the sent packets and the close."""

    def __init__(self) -> None:
        """Start open with no packets and a send that works."""
        self.sent: list[bytes] = []
        self.closed = False
        self.error: OSError | None = None

    def sendto(self, data: bytes) -> None:
        """Record the packet, or fail when an error is set."""
        if self.error is not None:
            raise self.error
        self.sent.append(data)

    def close(self) -> None:
        """Record the close."""
        self.closed = True


class WolEndpoint:
    """Replaces ``create_datagram_endpoint`` of the running loop."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Start with no calls and an endpoint that opens."""
        self.transport = FakeTransport()
        self.calls: list[dict[str, object]] = []
        self.error: OSError | None = None
        monkeypatch.setattr(asyncio.get_running_loop(), "create_datagram_endpoint", self.create)

    async def create(self, protocol_factory: object, **kwargs: object) -> tuple[FakeTransport, None]:
        """Record the arguments, then fail or return the fake transport."""
        del protocol_factory
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.transport, None


async def test_wake_on_lan_broadcasts_magic_packet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wake-on-LAN sends one magic packet for the MAC address as a broadcast to port 9 and closes the socket."""
    endpoint = WolEndpoint(monkeypatch)
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    assert await client.send_wake_on_lan()
    assert endpoint.calls == [{"remote_addr": ("255.255.255.255", 9), "allow_broadcast": True}]
    assert endpoint.transport.sent == [bytes.fromhex("ffffffffffff" + "001122334455" * 16)]
    assert endpoint.transport.closed


async def test_wake_on_lan_with_bad_mac_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A MAC address that does not parse gives False and a warning, and opens no socket."""
    caplog.set_level(logging.WARNING, logger=magnetar_client.__name__)
    endpoint = WolEndpoint(monkeypatch)
    client = MagnetarClient("192.0.2.1", "00:11:22")
    assert not await client.send_wake_on_lan()
    assert endpoint.calls == []
    assert [record.getMessage() for record in caplog.records] == [
        "Cannot send Wake-on-LAN: malformed MAC address '00:11:22'"
    ]


async def test_wake_on_lan_socket_error_gives_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """An error while the socket opens gives False."""
    endpoint = WolEndpoint(monkeypatch)
    endpoint.error = OSError(101, "Network is unreachable")
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    assert not await client.send_wake_on_lan()
    assert endpoint.transport.sent == []


async def test_wake_on_lan_send_error_closes_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    """An error while the packet is sent gives False and still closes the socket."""
    endpoint = WolEndpoint(monkeypatch)
    endpoint.transport.error = OSError(101, "Network is unreachable")
    client = MagnetarClient("192.0.2.1", "00:11:22:33:44:55")
    assert not await client.send_wake_on_lan()
    assert endpoint.transport.closed


# --- Push message fields ---


@pytest.mark.parametrize("body", ["<cmd>SyntheticPowerOff</cmd>", "<cmd>SyntheticPowerOff</cmd><data></data>"])
def test_synthetic_power_off_message(body: str) -> None:
    """The SyntheticPowerOff command gives a power-off event, with or without a data element."""
    xml = f"<message><from>proxy</from><operation>{body}</operation></message>"
    assert _parse_push_message(xml) == MagnetarPowerOff()
    assert feed(xml.encode(), [12]) == [MagnetarPowerOff()]


@pytest.mark.parametrize(
    ("wire", "text"),
    [
        ("plain", "plain"),
        # The player escapes twice.
        ("Tom &amp;amp; Jerry", "Tom & Jerry"),
        ("a &amp;lt; b &amp;gt; c", "a < b > c"),
        ("&amp;quot;Live&amp;quot;", '"Live"'),
        # Text that is escaped once gives the same result.
        ("Tom &amp; Jerry", "Tom & Jerry"),
        ("a &lt; b", "a < b"),
        # Decoded text that looks like an entity is changed too.
        ("&amp;not", "\u00ac"),
    ],
)
def test_text_unescapes_player_text(wire: str, text: str) -> None:
    """Element text is unescaped once more after the XML parser, as the player escapes it twice."""
    data = magnetar_client.DefusedET.fromstring(f"<data><title>{wire}</title></data>")
    assert _text(data, "title") == text


@pytest.mark.parametrize("xml", ["<data><title></title></data>", "<data><title/></data>", "<data></data>"])
def test_text_empty_or_missing_element_gives_none(xml: str) -> None:
    """An empty or missing element gives None."""
    assert _text(magnetar_client.DefusedET.fromstring(xml), "title") is None


# Fields of a play state that are children of the ``<data>`` element.
DATA_FIELDS = ["state", "curr_idx", "total_count", "curr_time", "total_time", "repeat_mode"]
# Fields of a play state that are children of the ``<media>`` element.
MEDIA_FIELDS = [
    "track_title",
    "channel",
    "frequency",
    "disc_artist",
    "disc_title",
    "file_name",
    "hdr",
    "four_k",
    "color_space",
    "deep_color",
    "frame_rate",
    "artist",
    "title",
]


def test_parse_play_state_maps_every_field() -> None:
    """Each data and media element goes to the field with the same name, and the media type to ``media_type``."""
    data_xml = "".join(f"<{name}>data {name}</{name}>" for name in DATA_FIELDS)
    media_xml = "".join(f"<{name}>media {name}</{name}>" for name in MEDIA_FIELDS)
    data = magnetar_client.DefusedET.fromstring(f'<data>{data_xml}<media type="sacd">{media_xml}</media></data>')
    assert _parse_play_state(data) == MagnetarPlayState(
        media_type="sacd",
        **{name: f"data {name}" for name in DATA_FIELDS},
        **{name: f"media {name}" for name in MEDIA_FIELDS},
    )


def test_parse_play_state_reads_media_fields_only_in_media() -> None:
    """A media field outside the media element, and a data field inside it, are not read."""
    data = magnetar_client.DefusedET.fromstring(
        '<data><title>Outside</title><media type="audio"><state>playing</state></media></data>'
    )
    state = _parse_play_state(data)
    assert state is not None
    assert state.title is None
    assert state.state == ""


def test_parse_play_state_without_fields_gives_empty_values() -> None:
    """A play state with only a media type has empty text in the data fields and None in the media fields."""
    data = magnetar_client.DefusedET.fromstring('<data><media type="cd"/></data>')
    assert _parse_play_state(data) == MagnetarPlayState(
        media_type="cd", state="", curr_idx="", total_count="", curr_time="", total_time="", repeat_mode=""
    )


@pytest.mark.parametrize(
    "xml", ["<data><state>playing</state></data>", "<data><media/></data>", '<data><media type=""/></data>']
)
def test_parse_play_state_without_media_type_gives_none(xml: str) -> None:
    """A play state without a media element or without a media type is dropped."""
    assert _parse_play_state(magnetar_client.DefusedET.fromstring(xml)) is None

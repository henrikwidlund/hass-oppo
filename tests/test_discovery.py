"""Tests for the OREMOTE discovery reply parser and the discovery socket."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from custom_components.oppo_udp import discovery
from custom_components.oppo_udp.const import (
    CONF_MODEL,
    DOMAIN,
    MODEL_BDP9X,
    MODEL_BDP10X,
    MODEL_BDP83,
    MODEL_MAGNETAR,
    MODEL_UDP203,
    MODEL_UDP205,
)
from custom_components.oppo_udp.discovery import (
    _MAX_NAME_LENGTH,
    _OREMOTE_MARKER,
    _async_scan_for_magnetar,
    _create_discovery_socket,
    _DiscoveryProtocol,
    _guess_model_from_oremote_text,
    _MagnetarSearchProtocol,
    _parse_oremote_reply,
    async_start_oppo_discovery,
    start_magnetar_discovery,
)
from hypothesis import assume, example, given, strategies as st
import pytest

from homeassistant.config_entries import SOURCE_INTEGRATION_DISCOVERY
from homeassistant.const import CONF_HOST, CONF_NAME, CONF_PORT, EVENT_HOMEASSISTANT_STOP

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from datetime import timedelta
    import ipaddress

    from homeassistant.core import HomeAssistant

SENDER = "192.0.2.9"


@given(message=st.text(max_size=80), sender=st.text(max_size=20))
def test_parse_never_raises(message: str, sender: str) -> None:
    """Any text gives a result or None."""
    _parse_oremote_reply(message, sender)


UNICAST = st.one_of(
    [
        st.ip_addresses(network=network)
        for network in ("1.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "172.16.0.0/12", "192.168.0.0/16", "203.0.113.0/24")
    ]
)


@given(
    address=UNICAST,
    port=st.integers(min_value=1, max_value=65535),
    space=st.sampled_from(["", " "]),
    separator=st.sampled_from(["_", " "]),
    end=st.sampled_from(["", "\x00", " \r\n"]),
)
def test_parse_gives_sender_host_and_port(
    address: ipaddress.IPv4Address, port: int, space: str, separator: str, end: str
) -> None:
    """A valid reply gives the sender host and its port, also in the UDP-203 variants."""
    message = f"UDP-203_OPPO UDP-203{separator}REPORT ADDRESS TO OREMOTE:{space}{address}:{port}{end}"
    result = _parse_oremote_reply(message, SENDER)
    assert result is not None
    assert result[CONF_HOST] == SENDER
    assert result[CONF_PORT] == port
    assert result[CONF_NAME] == "OPPO UDP-203"
    assert result[CONF_MODEL] == MODEL_UDP203


def printable_name(result: dict[str, str | int]) -> str:
    """Return the name of a result after a check that it is a short printable text."""
    name = result[CONF_NAME]
    assert isinstance(name, str)
    assert 0 < len(name) <= _MAX_NAME_LENGTH
    assert name.isprintable()
    return name


@given(prefix=st.text(max_size=200), tail=st.text(max_size=80))
@example(prefix="X_" + "n" * 100 + "_", tail="192.168.1.5:23")
@example(prefix="X_\x1b[31mred\r\n\t_", tail=" 192.168.1.5: 23 ")
@example(prefix="X_\x7f\x1f_", tail=":23")
@example(prefix="X_Player_", tail="192.168.1.5:23\x00:99")
def test_parse_text_after_marker(prefix: str, tail: str) -> None:
    """Any text around the marker gives None or the sender host, a valid port and a short printable name."""
    result = _parse_oremote_reply(f"{prefix}{_OREMOTE_MARKER}{tail}", SENDER)
    if result is None:
        return
    assert result[CONF_HOST] == SENDER
    port = result[CONF_PORT]
    assert isinstance(port, int)
    assert 1 <= port <= 65535
    printable_name(result)
    assert set(result) <= {CONF_HOST, CONF_PORT, CONF_NAME, CONF_MODEL}


@given(
    prefix=st.text(max_size=200),
    address=st.text(alphabet=st.characters(exclude_characters=":\x00"), max_size=40),
    port=st.integers(min_value=1, max_value=65535),
)
@example(prefix="X_" + "n" * 100 + "_", address="192.168.1.5", port=23)
@example(prefix="X_ \x1b[31m red \r\n\t_", address="", port=1)
@example(prefix="\x01\x02", address="player.example", port=65535)
@example(prefix="a:b_c:d ", address=" 192.168.1.5 ", port=48360)
def test_parse_valid_tail_gives_result(prefix: str, address: str, port: int) -> None:
    """A reply with a port after the first colon always parses, whatever the text before the marker is.

    The result has the sender host, the port of the reply and a printable
    name of 1 to 64 characters with no whitespace at its ends.
    """
    # The message ends at a NUL, and the first marker is the one that counts.
    assume("\x00" not in prefix)
    assume(_OREMOTE_MARKER not in prefix)
    result = _parse_oremote_reply(f"{prefix}{_OREMOTE_MARKER}{address}:{port}", SENDER)
    assert result is not None
    assert result[CONF_HOST] == SENDER
    assert result[CONF_PORT] == port
    name = printable_name(result)
    assert name == name.strip()


@given(data=st.binary(max_size=200), marker=st.booleans(), tail=st.binary(max_size=40))
@example(data=b"\xff\x00X_P", marker=True, tail=b"1.2.3.4:23\x00\xff")
# A datagram that parses, so the checks of a result run.
@example(data=b"\xffX_P\xfe_", marker=True, tail=b"1.2.3.4:23\x00\xff")
def test_protocol_parse_never_raises(data: bytes, marker: bool, tail: bytes) -> None:
    """Any datagram, with or without the marker, gives None or a valid result."""
    if marker:
        data = data + _OREMOTE_MARKER.encode("ascii") + tail
    result = _DiscoveryProtocol._parse(data, SENDER)
    if result is None:
        return
    assert result[CONF_HOST] == SENDER
    port = result[CONF_PORT]
    assert isinstance(port, int)
    assert 1 <= port <= 65535
    printable_name(result)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("n" * 64, "n" * 64),
        ("n" * 65, "n" * 64),
        ("a" * 63 + " b", "a" * 63),
        ("Liv\x1bing\r\n room\x7f", "Living room"),
        ("\x01\x02", SENDER),
        # A space that a removed character leaves at the start is removed too.
        ("\x01 Player", "Player"),
        # Without a name, the type before it is the name.
        ("", "X"),
        ("  ", "X"),
    ],
)
def test_parse_cleans_name(name: str, expected: str) -> None:
    """The name loses its control characters and ends after 64 characters; an empty name is the host."""
    result = _parse_oremote_reply(f"X_{name}_REPORT ADDRESS TO OREMOTE:192.168.1.5:23", SENDER)
    assert result is not None
    assert result[CONF_NAME] == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:23\x00garbage",
            {CONF_HOST: SENDER, CONF_PORT: 23, CONF_NAME: "Player"},
        ),
        (
            "X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:23\x00:99\x00",
            {CONF_HOST: SENDER, CONF_PORT: 23, CONF_NAME: "Player"},
        ),
        # The model token is after the NUL, so it is not read.
        (
            "X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:23\x00UDP-203",
            {CONF_HOST: SENDER, CONF_PORT: 23, CONF_NAME: "Player"},
        ),
        ("X_Player_\x00REPORT ADDRESS TO OREMOTE:192.168.1.5:23", None),
        ("X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:\x0023", None),
    ],
)
def test_parse_ends_at_first_nul(message: str, expected: dict[str, str | int] | None) -> None:
    """The message ends at the first NUL, so text after it is not parsed."""
    assert _parse_oremote_reply(message, SENDER) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "BDP-103_OPPO BDP-103_REPORT ADDRESS TO OREMOTE:192.168.1.5:48360\x00",
            {CONF_HOST: SENDER, CONF_PORT: 48360, CONF_NAME: "OPPO BDP-103", CONF_MODEL: MODEL_BDP10X},
        ),
        (
            "X_Player_REPORT ADDRESS TO OREMOTE:evil.example/x:23",
            {CONF_HOST: SENDER, CONF_PORT: 23, CONF_NAME: "Player"},
        ),
        (
            "X_REPORT ADDRESS TO OREMOTE::23",
            {CONF_HOST: SENDER, CONF_PORT: 23, CONF_NAME: "X"},
        ),
        ("X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:0", None),
        ("X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:65536", None),
        ("X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:", None),
        ("X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:2a", None),
        # Non-ASCII digits (Arabic-Indic "23") are not a port.
        ("X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:\u0662\u0663", None),
        ("X_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:" + "0" * 10 + "23", None),
        ("NOTIFY OREMOTE LOGIN", None),
    ],
)
def test_parse_cases(message: str, expected: dict[str, str | int] | None) -> None:
    """Known replies parse with the sender address as the host; a bad port gives None."""
    assert _parse_oremote_reply(message, SENDER) == expected


@pytest.mark.parametrize(
    "host",
    [
        "0.0.0.0",  # noqa: S104 - test data, not a bind address
        "1.0.0.1",
        "127.0.0.1",
        "239.255.255.250",
        "255.255.255.255",
        "192.168.1.5",
        "player.example",
    ],
)
def test_parse_never_uses_host_in_text(host: str) -> None:
    """The host in the reply text is not used: the host is the sender address."""
    result = _parse_oremote_reply(f"X_Player_REPORT ADDRESS TO OREMOTE:{host}:23", SENDER)
    assert result is not None
    assert result[CONF_HOST] == SENDER


@pytest.mark.parametrize(
    ("token", "model"),
    [
        ("UDP-203", MODEL_UDP203),
        ("UDP-205", MODEL_UDP205),
        ("BDP-83", MODEL_BDP83),
        ("BDP-93", MODEL_BDP9X),
        ("BDP-95", MODEL_BDP9X),
        ("BDP-103", MODEL_BDP10X),
        ("BDP-105", MODEL_BDP10X),
        ("bdp-105", MODEL_BDP10X),
        ("BDP-107", None),
        ("", None),
    ],
)
def test_model_guess_knows_each_token(token: str, model: str | None) -> None:
    """Each model token in a reply gives its model, in any case; other text gives no model."""
    assert _guess_model_from_oremote_text(f"{token}_OPPO {token}_REPORT ADDRESS TO OREMOTE:192.168.1.5:23") == model
    result = _parse_oremote_reply(f"{token}_Player_REPORT ADDRESS TO OREMOTE:192.168.1.5:23", SENDER)
    assert result is not None
    assert result.get(CONF_MODEL) == model


def test_model_tokens_are_all_tested() -> None:
    """The token list of the module has the tokens of the test above."""
    assert [token for token, _ in discovery._MODEL_TOKENS] == [
        "UDP-203",
        "UDP-205",
        "BDP-83",
        "BDP-93",
        "BDP-95",
        "BDP-103",
        "BDP-105",
    ]


@pytest.fixture
def flows(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str | int]]:
    """Record the data of each discovery flow in place of starting it."""
    created: list[dict[str, str | int]] = []

    def create_flow(hass: object, domain: str, *, context: dict[str, str], data: dict[str, str | int]) -> None:
        del hass
        assert domain == DOMAIN
        assert context == {"source": SOURCE_INTEGRATION_DISCOVERY}
        created.append(data)

    monkeypatch.setattr(discovery.discovery_flow, "async_create_flow", create_flow)
    return created


def test_datagram_uses_source_address_as_sender(flows: list[dict[str, str | int]]) -> None:
    """A reply starts a flow with the source address of the datagram, not the host in its text.

    A datagram without the marker and a socket error start no flow.
    """
    protocol = _DiscoveryProtocol(cast("HomeAssistant", object()))
    protocol.datagram_received(b"X_Player_REPORT ADDRESS TO OREMOTE:192.0.2.1:23", ("192.0.2.77", 7624))
    protocol.datagram_received(b"NOTIFY OREMOTE LOGIN", ("192.0.2.78", 7624))
    protocol.error_received(OSError("socket"))
    assert flows == [{CONF_HOST: "192.0.2.77", CONF_PORT: 23, CONF_NAME: "Player"}]


class FakeSocket:
    """Socket whose bind fails."""

    def __init__(self, *args: object) -> None:
        """Start open."""
        del args
        self.closed = False

    def setsockopt(self, *args: object) -> None:
        """Accept any option."""
        del args

    def bind(self, address: object) -> None:
        """Fail as when the port is taken."""
        del address
        raise OSError(98, "port in use")

    def close(self) -> None:
        """Record the close."""
        self.closed = True


def test_discovery_socket_closed_when_bind_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed bind closes the socket and raises."""
    created: list[FakeSocket] = []

    def make_socket(*args: object) -> FakeSocket:
        sock = FakeSocket(*args)
        created.append(sock)
        return sock

    monkeypatch.setattr(discovery.socket, "socket", make_socket)
    with pytest.raises(OSError, match="port in use"):
        _create_discovery_socket()
    assert len(created) == 1
    assert created[0].closed


class FakeHass:
    """Home Assistant stand-in whose executor job gives a fake socket."""

    def __init__(self, *, job_done: bool = True) -> None:
        """Hold the socket and the future of the job; the job is done unless ``job_done`` is False."""
        self.sock = FakeSocket()
        self.job: asyncio.Future[FakeSocket] = asyncio.get_running_loop().create_future()
        if job_done:
            self.job.set_result(self.sock)
        # The listener of each event type.
        self.listeners: dict[object, Callable[[object], None]] = {}
        self.bus = self
        self.tasks: list[asyncio.Task[None]] = []

    def async_add_executor_job(self, target: object) -> asyncio.Future[FakeSocket]:
        """Return the future of the job, as Home Assistant does, in place of running the target."""
        del target
        return self.job

    def async_listen_once(self, event_type: object, listener: Callable[[object], None]) -> None:
        """Record the listener; the fake is its own event bus."""
        self.listeners[event_type] = listener

    def async_create_background_task(
        self, target: Coroutine[Any, Any, None], name: str, *, eager_start: bool = False
    ) -> asyncio.Task[None]:
        """Start and record a task."""
        task = asyncio.Task(target, name=name, eager_start=eager_start)
        self.tasks.append(task)
        return task


@pytest.mark.parametrize("error", [OSError("no listener"), asyncio.CancelledError()], ids=["oserror", "cancel"])
async def test_discovery_socket_closed_when_listener_fails(
    monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    """A failed or cancelled listener start closes the socket; a cancel is raised."""
    hass = FakeHass()

    async def create_datagram_endpoint(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise error

    monkeypatch.setattr(asyncio.get_running_loop(), "create_datagram_endpoint", create_datagram_endpoint)
    if isinstance(error, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await async_start_oppo_discovery(cast("HomeAssistant", hass))
    else:
        await async_start_oppo_discovery(cast("HomeAssistant", hass))
    assert hass.sock.closed


async def test_cancel_while_socket_job_runs_closes_socket_later() -> None:
    """A cancel while the socket job runs closes the socket when the job ends."""
    hass = FakeHass(job_done=False)
    start = asyncio.create_task(async_start_oppo_discovery(cast("HomeAssistant", hass)))
    await asyncio.sleep(0)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    # The cancel does not reach the job, so it still gives its socket.
    assert not hass.job.cancelled()
    assert not hass.sock.closed
    hass.job.set_result(hass.sock)
    await asyncio.sleep(0)
    assert hass.sock.closed


# --- Probes with a fake transport ---


class FakeTransport:
    """Datagram transport that records each send and the close."""

    def __init__(self) -> None:
        """Start open with nothing sent."""
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.closed = False
        # Called after each send, for a test that answers a probe.
        self.on_send: Callable[[], None] | None = None

    def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
        """Record the datagram."""
        self.sent.append((data, addr))
        if self.on_send is not None:
            self.on_send()

    def close(self) -> None:
        """Record the close."""
        self.closed = True


def fake_endpoint(monkeypatch: pytest.MonkeyPatch, transport: FakeTransport) -> list[dict[str, Any]]:
    """Make the running loop give ``transport`` as the datagram endpoint.

    Returns a list that gets the keyword arguments of each call, and the
    protocol that the call made under ``protocol``.
    """
    calls: list[dict[str, Any]] = []

    async def create_datagram_endpoint(
        factory: Callable[[], asyncio.DatagramProtocol], **kwargs: object
    ) -> tuple[FakeTransport, asyncio.DatagramProtocol]:
        protocol = factory()
        calls.append({**kwargs, "protocol": protocol})
        return transport, protocol

    monkeypatch.setattr(asyncio.get_running_loop(), "create_datagram_endpoint", create_datagram_endpoint)
    return calls


@dataclass
class Interval:
    """The arguments of one ``async_track_time_interval`` call."""

    action: Callable[[datetime], Coroutine[Any, Any, None] | None]
    interval: timedelta
    name: str
    cancel_on_shutdown: bool


@pytest.fixture
def intervals(monkeypatch: pytest.MonkeyPatch) -> list[Interval]:
    """Record each time interval in place of starting a timer."""
    tracked: list[Interval] = []

    def track(
        hass: object,
        action: Callable[[datetime], Coroutine[Any, Any, None] | None],
        interval: timedelta,
        *,
        name: str,
        cancel_on_shutdown: bool,
    ) -> None:
        del hass
        tracked.append(Interval(action, interval, name, cancel_on_shutdown))

    monkeypatch.setattr(discovery, "async_track_time_interval", track)
    return tracked


async def test_discovery_start_probes_and_stops(monkeypatch: pytest.MonkeyPatch, intervals: list[Interval]) -> None:
    """A good start sends one probe, sends one more at each interval, and closes the transport at the stop event."""
    hass = FakeHass()
    transport = FakeTransport()
    calls = fake_endpoint(monkeypatch, transport)
    await async_start_oppo_discovery(cast("HomeAssistant", hass))
    probe = (b"NOTIFY OREMOTE LOGIN", ("255.255.255.255", 7624))
    assert transport.sent == [probe]
    assert len(calls) == 1
    assert calls[0]["sock"] is hass.sock
    assert isinstance(calls[0]["protocol"], _DiscoveryProtocol)
    assert len(intervals) == 1
    assert intervals[0].interval == discovery._OREMOTE_PROBE_INTERVAL
    assert intervals[0].cancel_on_shutdown
    assert intervals[0].action(datetime.now(UTC)) is None
    assert transport.sent == [probe, probe]
    assert not transport.closed
    assert not hass.sock.closed
    assert list(hass.listeners) == [EVENT_HOMEASSISTANT_STOP]
    hass.listeners[EVENT_HOMEASSISTANT_STOP](object())
    assert transport.closed


def test_magnetar_protocol_collects_hosts() -> None:
    """Each host whose reply has the Magnetar token, in any case, is kept once."""
    protocol = _MagnetarSearchProtocol()
    protocol.datagram_received(b"HTTP/1.1 200 OK\r\nSERVER: Magnetar UDP800\r\n", ("192.0.2.20", 1900))
    protocol.datagram_received(b"server: MAGNETAR", ("192.0.2.20", 50000))
    protocol.datagram_received(b"x-magnetar", ("192.0.2.22", 1900))
    protocol.datagram_received(b"SERVER: OPPO UDP-203", ("192.0.2.21", 1900))
    protocol.datagram_received(b"", ("192.0.2.23", 1900))
    protocol.error_received(OSError("socket"))
    assert protocol.found_hosts == {"192.0.2.20", "192.0.2.22"}


M_SEARCH_SENDS = [
    (discovery._M_SEARCH_MESSAGE, ("239.255.255.250", 1900)),
    (discovery._M_SEARCH_MESSAGE, ("255.255.255.255", 1900)),
]


async def test_magnetar_scan_reports_hosts(monkeypatch: pytest.MonkeyPatch, flows: list[dict[str, str | int]]) -> None:
    """A scan sends the search burst, closes its transport and starts one flow for each Magnetar host."""
    monkeypatch.setattr(discovery, "_SEARCH_BURST_INTERVAL", 0.0)
    monkeypatch.setattr(discovery, "_SEARCH_LISTEN_WINDOW", 0.0)
    transport = FakeTransport()
    calls = fake_endpoint(monkeypatch, transport)

    def answer() -> None:
        protocol: _MagnetarSearchProtocol = calls[0]["protocol"]
        protocol.datagram_received(b"SERVER: Magnetar", ("192.0.2.20", 1900))
        protocol.datagram_received(b"SERVER: Other", ("192.0.2.21", 1900))

    transport.on_send = answer
    await _async_scan_for_magnetar(cast("HomeAssistant", object()))
    assert transport.sent == M_SEARCH_SENDS * discovery._SEARCH_BURST_COUNT
    assert transport.closed
    assert calls[0]["allow_broadcast"] is True
    assert calls[0]["local_addr"][1] == 0
    assert flows == [{CONF_HOST: "192.0.2.20", CONF_MODEL: MODEL_MAGNETAR}]


async def test_magnetar_scan_without_socket_reports_nothing(
    monkeypatch: pytest.MonkeyPatch, flows: list[dict[str, str | int]]
) -> None:
    """A socket that cannot be opened ends the scan without an error."""

    async def create_datagram_endpoint(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError

    monkeypatch.setattr(asyncio.get_running_loop(), "create_datagram_endpoint", create_datagram_endpoint)
    await _async_scan_for_magnetar(cast("HomeAssistant", object()))
    assert flows == []


async def test_magnetar_scan_cancel_closes_transport(
    monkeypatch: pytest.MonkeyPatch, flows: list[dict[str, str | int]]
) -> None:
    """A cancel during the search burst closes the transport and starts no flow."""
    transport = FakeTransport()
    calls = fake_endpoint(monkeypatch, transport)
    scan = asyncio.create_task(_async_scan_for_magnetar(cast("HomeAssistant", object())))
    await asyncio.sleep(0)
    protocol: _MagnetarSearchProtocol = calls[0]["protocol"]
    protocol.datagram_received(b"SERVER: Magnetar", ("192.0.2.20", 1900))
    assert transport.sent == M_SEARCH_SENDS
    scan.cancel()
    with pytest.raises(asyncio.CancelledError):
        await scan
    assert transport.closed
    assert flows == []


async def test_magnetar_discovery_scans_at_start_and_on_interval(
    monkeypatch: pytest.MonkeyPatch, intervals: list[Interval]
) -> None:
    """The start runs one scan as a background task, and each interval runs one more."""
    scans: list[object] = []

    async def scan(hass: object) -> None:
        scans.append(hass)

    monkeypatch.setattr(discovery, "_async_scan_for_magnetar", scan)
    hass = FakeHass()
    start_magnetar_discovery(cast("HomeAssistant", hass))
    # The task starts eagerly, so the scan has run.
    assert scans == [hass]
    assert [task.get_name() for task in hass.tasks] == ["Magnetar discovery scan"]
    await asyncio.gather(*hass.tasks)
    assert len(intervals) == 1
    assert intervals[0].interval == discovery._RESCAN_INTERVAL
    assert intervals[0].cancel_on_shutdown
    rescan = intervals[0].action(datetime.now(UTC))
    assert rescan is not None
    await rescan
    assert scans == [hass, hass]

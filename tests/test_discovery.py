"""Tests for the OREMOTE discovery reply parser and the discovery socket."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast

from custom_components.oppo_udp import discovery
from custom_components.oppo_udp.const import CONF_MODEL, MODEL_BDP10X, MODEL_UDP203
from custom_components.oppo_udp.discovery import (
    _create_discovery_socket,
    _DiscoveryProtocol,
    _parse_oremote_reply,
    async_start_oppo_discovery,
)
from hypothesis import given, strategies as st
import pytest

from homeassistant.const import CONF_HOST, CONF_NAME, CONF_PORT

if TYPE_CHECKING:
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
def test_parse_round_trips_host_and_port(
    address: ipaddress.IPv4Address, port: int, space: str, separator: str, end: str
) -> None:
    """A valid reply gives its host and port, also in the UDP-203 variants."""
    message = f"UDP-203_OPPO UDP-203{separator}REPORT ADDRESS TO OREMOTE:{space}{address}:{port}{end}"
    result = _parse_oremote_reply(message, SENDER)
    assert result is not None
    assert result[CONF_HOST] == str(address)
    assert result[CONF_PORT] == port
    assert result[CONF_NAME] == "OPPO UDP-203"
    assert result[CONF_MODEL] == MODEL_UDP203


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "BDP-103_OPPO BDP-103_REPORT ADDRESS TO OREMOTE:192.168.1.5:48360\x00",
            {CONF_HOST: "192.168.1.5", CONF_PORT: 48360, CONF_NAME: "OPPO BDP-103", CONF_MODEL: MODEL_BDP10X},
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
    """Known replies parse; an invalid host falls back to the sender address."""
    assert _parse_oremote_reply(message, SENDER) == expected


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("0.0.0.0", SENDER),  # noqa: S104 - test data, not a bind address
        ("0.1.2.3", SENDER),
        ("0.255.255.255", SENDER),
        ("1.0.0.1", "1.0.0.1"),
        ("127.0.0.1", SENDER),
        ("224.0.0.251", SENDER),
        ("239.255.255.250", SENDER),
        ("255.255.255.255", SENDER),
        ("240.0.0.1", SENDER),
        ("169.254.1.2", SENDER),
        ("192.168.1.5", "192.168.1.5"),
    ],
)
def test_parse_unusable_host_uses_sender(host: str, expected: str) -> None:
    """A host in the reply that cannot be connected to falls back to the sender address."""
    result = _parse_oremote_reply(f"X_Player_REPORT ADDRESS TO OREMOTE:{host}:23", SENDER)
    assert result is not None
    assert result[CONF_HOST] == expected


def test_datagram_uses_source_address_as_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reply without a usable host starts a flow with the source address of the datagram."""
    flows: list[dict[str, str | int]] = []

    def create_flow(hass: object, domain: str, *, context: object, data: dict[str, str | int]) -> None:
        del hass, domain, context
        flows.append(data)

    monkeypatch.setattr(discovery.discovery_flow, "async_create_flow", create_flow)
    protocol = _DiscoveryProtocol(cast("HomeAssistant", object()))
    protocol.datagram_received(b"X_Player_REPORT ADDRESS TO OREMOTE:0.0.0.0:23", ("192.0.2.77", 7624))
    assert len(flows) == 1
    assert flows[0][CONF_HOST] == "192.0.2.77"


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

    def async_add_executor_job(self, target: object) -> asyncio.Future[FakeSocket]:
        """Return the future of the job, as Home Assistant does, in place of running the target."""
        del target
        return self.job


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

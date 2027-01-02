"""Tests for the config flow: host normalization, the user step and the reconfigure step."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import ipaddress
from types import SimpleNamespace
from typing import Any, ClassVar

from custom_components.oppo_udp import config_flow
from custom_components.oppo_udp.config_flow import OppoUDPConfigFlow, _normalize_host
from custom_components.oppo_udp.const import (
    CONF_MODEL,
    DOMAIN,
    MODEL_BDP10X,
    MODEL_BDP83,
    MODEL_MAGNETAR,
    MODEL_UDP203,
    OPPO_MODELS,
)
from custom_components.oppo_udp.media_player import MagnetarMediaPlayer, OppoUDPMediaPlayer
from custom_components.oppo_udp.oppo_client import PowerState
from custom_components.oppo_udp.streaming_client import ConnectResult
from hypothesis import example, given, strategies as st
import probatio as vol
import pytest

from homeassistant.config_entries import (
    SOURCE_INTEGRATION_DISCOVERY,
    SOURCE_RECONFIGURE,
    SOURCE_SSDP,
    SOURCE_USER,
    ConfigEntryState,
)
from homeassistant.const import CONF_HOST, CONF_MAC, CONF_NAME, CONF_PORT
from homeassistant.data_entry_flow import AbortFlow, FlowResultType
from homeassistant.helpers.service_info.ssdp import ATTR_UPNP_FRIENDLY_NAME, ATTR_UPNP_MODEL_NAME, SsdpServiceInfo


@dataclass
class FakeEntry:
    """Config entry with the fields the flow uses."""

    data: dict[str, Any]
    unique_id: str | None
    entry_id: str = "entry1"
    source: str = SOURCE_USER
    state: ConfigEntryState = ConfigEntryState.LOADED
    update_listeners: list[Any] = field(default_factory=list[Any])


class FakeFlowManager:
    """Other flows in progress, given by their unique IDs; records each abort in ``events``."""

    def __init__(self, events: list[str]) -> None:
        """Start with no other flows."""
        self.unique_ids: list[str] = []
        self.events = events

    def async_progress_by_handler(
        self, handler: str, *, match_context: dict[str, Any] | None = None, **_kwargs: Any
    ) -> list[Any]:
        """Return the other flows whose unique ID matches."""
        del handler
        wanted = (match_context or {}).get("unique_id")
        return [
            {"flow_id": f"other_{uid}", "context": {"source": SOURCE_USER, "unique_id": uid}}
            for uid in self.unique_ids
            if uid == wanted
        ]

    def async_abort(self, flow_id: str) -> None:
        """Record the abort and remove the flow."""
        self.events.append(f"abort {flow_id}")
        self.unique_ids.remove(flow_id.removeprefix("other_"))


@dataclass
class FakeDevice:
    """Device registry entry with the fields the flow uses."""

    id: str
    identifiers: set[tuple[str, str]]


class FakeRegistry:
    """Device registry of one config entry; records each update in ``events``."""

    def __init__(self, events: list[str]) -> None:
        """Start with no devices."""
        self.devices: list[FakeDevice] = []
        self.events = events

    def async_update_device(self, device_id: str, *, new_identifiers: set[tuple[str, str]]) -> None:
        """Replace the identifiers of a device."""
        self.events.append(f"device {device_id}")
        device = next(d for d in self.devices if d.id == device_id)
        device.identifiers = new_identifiers


class FakeConfigEntries:
    """Config entries with the methods the flow uses."""

    def __init__(self, *entries: FakeEntry) -> None:
        """Store the entries."""
        self.entries = list(entries)
        self.updates: list[dict[str, Any]] = []
        self.reloads: list[str] = []
        # Flow aborts, device updates and reloads in their order.
        self.events: list[str] = []
        self.flow = FakeFlowManager(self.events)

    def async_entry_for_domain_unique_id(self, domain: str, unique_id: str) -> FakeEntry | None:
        """Return the entry with this unique ID."""
        assert domain == DOMAIN
        return next((e for e in self.entries if e.unique_id == unique_id), None)

    def async_get_known_entry(self, entry_id: str) -> FakeEntry:
        """Return the entry with this ID."""
        return next(e for e in self.entries if e.entry_id == entry_id)

    def async_update_entry(self, entry: FakeEntry, **kwargs: Any) -> bool:
        """Record the update, apply data and unique ID, and return True when one of them changed."""
        self.updates.append(kwargs)
        changed = entry.data != kwargs["data"] or entry.unique_id != kwargs["unique_id"]
        entry.data = dict(kwargs["data"])
        entry.unique_id = kwargs["unique_id"]
        return changed

    def async_schedule_reload(self, entry_id: str) -> None:
        """Record the reload."""
        self.reloads.append(entry_id)
        self.events.append(f"reload {entry_id}")


class FakeHass:
    """Only ``config_entries`` and a device registry."""

    def __init__(self, *entries: FakeEntry) -> None:
        """Store the entries."""
        self.config_entries = FakeConfigEntries(*entries)
        self.device_registry = FakeRegistry(self.config_entries.events)


@pytest.fixture
def device_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the fake device registry of ``FakeHass``; all its devices belong to the entry."""

    def async_get(hass: FakeHass) -> FakeRegistry:
        return hass.device_registry

    def async_entries_for_config_entry(registry: FakeRegistry, _entry_id: str) -> list[FakeDevice]:
        return registry.devices

    monkeypatch.setattr(config_flow.dr, "async_get", async_get)
    monkeypatch.setattr(config_flow.dr, "async_entries_for_config_entry", async_entries_for_config_entry)


def make_flow(hass: FakeHass, source: str = SOURCE_USER, entry_id: str | None = None) -> OppoUDPConfigFlow:
    """Create a flow as the flow manager does."""
    flow = OppoUDPConfigFlow()
    flow.hass = hass  # pyright: ignore[reportAttributeAccessIssue]
    flow.handler = DOMAIN
    flow.flow_id = "flow1"
    flow.context = {"source": source}
    if entry_id is not None:
        flow.context["entry_id"] = entry_id
    return flow


@pytest.fixture
def validation(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the connection check; each call is recorded and passes unless ``fail`` is in the list."""
    calls: list[dict[str, Any]] = []

    async def validate(user_input: dict[str, Any]) -> dict[str, str]:
        calls.append(dict(user_input))
        return {"base": "cannot_connect"} if user_input.get(CONF_NAME) == "fail" else {}

    monkeypatch.setattr(OppoUDPConfigFlow, "_async_validate", staticmethod(validate))
    return calls


def suggested(result: Any) -> dict[str, Any]:
    """Return the suggested values of a form."""
    return {
        key.schema: key.description["suggested_value"]
        for key in result["data_schema"].schema
        if key.description and "suggested_value" in key.description
    }


# --- Host normalization ---


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        (" 192.0.2.1 ", "192.0.2.1"),
        ("192.0.2.1:23", "192.0.2.1"),
        ("player.local:23", "player.local"),
        ("[2001:db8::1]", "2001:db8::1"),
        ("[2001:db8::1]:23", "2001:db8::1"),
        ("2001:db8::1", "2001:db8::1"),
        ("2001:DB8::1", "2001:db8::1"),
        ("2001:db8:0::1", "2001:db8::1"),
        ("[2001:DB8:0::1]:23", "2001:db8::1"),
        ("   ", ""),
        ("Player.Local", "player.local"),
        ("[", "["),
        ("a]b", "a]b"),
        ("[Player.Local]", "player.local"),
        ("[ a]:23", "a"),
    ],
)
def test_normalize_host(host: str, expected: str) -> None:
    """Whitespace, brackets and a port are removed."""
    assert _normalize_host(host) == expected


@given(st.text())
@example("[2001:DB8:0::1]:23")
@example("[A]")
def test_normalize_host_never_raises_and_is_idempotent(host: str) -> None:
    """Normalizing twice gives the same result as once, and an IPv6 literal has its short lower-case form."""
    once = _normalize_host(host)
    assert _normalize_host(once) == once
    with contextlib.suppress(ValueError):
        assert once == str(ipaddress.IPv6Address(once))


@pytest.mark.parametrize("port", [0, 65536, -1])
@pytest.mark.parametrize(
    "schema", [config_flow.STEP_USER_DATA_SCHEMA, config_flow.STEP_RECONFIGURE_SCHEMA], ids=["user", "reconfigure"]
)
def test_port_out_of_range_is_a_form_error(schema: Any, port: int) -> None:
    """A port outside 1 to 65535 fails the form schema, so the step and its connection check do not run."""
    with pytest.raises(vol.Invalid) as error:
        schema({CONF_HOST: "192.0.2.1", CONF_PORT: port})
    assert error.value.path == [CONF_PORT]


@pytest.mark.parametrize("port", [1, 23, 65535])
def test_port_in_range_passes(port: int) -> None:
    """A port from 1 to 65535 passes the form schema."""
    assert config_flow.STEP_RECONFIGURE_SCHEMA({CONF_HOST: "192.0.2.1", CONF_PORT: port})[CONF_PORT] == port


# --- Discovery ---


DISCOVERED_HOSTS = [("2001:DB8:0::1", "2001:db8::1"), ("Player.Local", "player.local")]


@pytest.mark.parametrize(("host", "expected"), DISCOVERED_HOSTS)
async def test_integration_discovery_normalizes_host(host: str, expected: str) -> None:
    """A discovered host gets the normal form for the host and the unique ID."""
    flow = make_flow(FakeHass(), SOURCE_INTEGRATION_DISCOVERY)
    result = await flow.async_step_integration_discovery({CONF_HOST: host, CONF_PORT: 23, CONF_NAME: "Player"})
    assert result.get("step_id") == "discovery_confirm"
    assert flow._discovered_host == expected
    assert flow.unique_id == expected


@pytest.mark.parametrize(("host", "expected"), DISCOVERED_HOSTS)
async def test_ssdp_discovery_normalizes_host(host: str, expected: str) -> None:
    """A host from the SSDP location gets the normal form for the host and the unique ID."""
    flow = make_flow(FakeHass(), SOURCE_SSDP)
    netloc = f"[{host}]" if ":" in host else host
    info = SsdpServiceInfo(
        ssdp_usn="usn",
        ssdp_st="st",
        upnp={ATTR_UPNP_MODEL_NAME: "OPPO UDP-203"},
        ssdp_location=f"http://{netloc}:80/description.xml",
    )
    result = await flow.async_step_ssdp(info)
    assert result.get("step_id") == "discovery_confirm"
    assert flow._discovered_host == expected
    assert flow.unique_id == expected


async def test_discovery_confirm_keeps_input_after_failed_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a failed connection check, the Oppo confirm form shows the values the user gave."""

    async def oppo(_data: dict[str, Any]) -> dict[str, str]:
        return {"base": "cannot_connect"}

    monkeypatch.setattr(OppoUDPConfigFlow, "_async_validate_oppo", staticmethod(oppo))
    flow = make_flow(FakeHass(), SOURCE_INTEGRATION_DISCOVERY)
    await flow.async_step_integration_discovery({CONF_HOST: "192.0.2.1", CONF_PORT: 23, CONF_NAME: "Player"})
    result = await flow.async_step_discovery_confirm({CONF_NAME: "Living room", CONF_MODEL: MODEL_BDP10X})
    assert result.get("step_id") == "discovery_confirm"
    assert result.get("errors") == {"base": "cannot_connect"}
    assert suggested(result) == {CONF_NAME: "Living room", CONF_MODEL: MODEL_BDP10X}


async def test_magnetar_confirm_keeps_input_after_failed_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a failed check, the Magnetar confirm form shows the values the user gave."""

    async def magnetar(_data: dict[str, Any]) -> dict[str, str]:
        return {CONF_MAC: "invalid_mac"}

    monkeypatch.setattr(OppoUDPConfigFlow, "_async_validate_magnetar", staticmethod(magnetar))
    flow = make_flow(FakeHass(), SOURCE_INTEGRATION_DISCOVERY)
    await flow.async_step_integration_discovery({CONF_HOST: "192.0.2.5", CONF_MODEL: MODEL_MAGNETAR})
    result = await flow.async_step_magnetar_confirm({CONF_NAME: "Cinema", CONF_MAC: "aa"})
    assert result.get("step_id") == "magnetar_confirm"
    assert result.get("errors") == {CONF_MAC: "invalid_mac"}
    assert suggested(result) == {CONF_NAME: "Cinema", CONF_MAC: "aa"}


def ssdp_info(model_name: str | None, location: str | None, friendly_name: str | None = None) -> SsdpServiceInfo:
    """Return an SSDP discovery of a device with this UPnP model name and location."""
    upnp: dict[str, Any] = {}
    if model_name is not None:
        upnp[ATTR_UPNP_MODEL_NAME] = model_name
    if friendly_name is not None:
        upnp[ATTR_UPNP_FRIENDLY_NAME] = friendly_name
    return SsdpServiceInfo(ssdp_usn="usn", ssdp_st="st", upnp=upnp, ssdp_location=location)


@pytest.mark.parametrize(
    ("model_name", "location"),
    [
        ("OPPO BDP-83", "http://192.0.2.1:80/description.xml"),
        ("oppo udp-203", "http://192.0.2.1:80/description.xml"),
        (None, "http://192.0.2.1:80/description.xml"),
        ("OPPO UDP-203", None),
        ("OPPO UDP-203", ""),
        ("OPPO UDP-203", "description.xml"),
    ],
    ids=["unknown_model", "model_in_lower_case", "no_model", "no_location", "empty_location", "location_without_host"],
)
async def test_ssdp_unknown_device_aborts(model_name: str | None, location: str | None) -> None:
    """An SSDP device with an unknown model, or without a host in its location, aborts and sets no unique ID."""
    flow = make_flow(FakeHass(), SOURCE_SSDP)
    result = await flow.async_step_ssdp(ssdp_info(model_name, location))
    assert result.get("type") is FlowResultType.ABORT
    assert result.get("reason") == "not_oppo_player"
    assert flow.unique_id is None


@pytest.mark.parametrize(
    "discovery_info",
    [
        {CONF_HOST: " 192.0.2.1 ", CONF_PORT: 23, CONF_NAME: "Player"},
        {CONF_HOST: "192.0.2.1", CONF_MODEL: MODEL_MAGNETAR},
    ],
    ids=["oppo", "magnetar"],
)
async def test_integration_discovery_of_configured_host_aborts(discovery_info: dict[str, Any]) -> None:
    """A discovered host that an entry already has aborts the flow and changes nothing."""
    hass = FakeHass(FakeEntry({CONF_HOST: "192.0.2.1"}, "192.0.2.1"))
    flow = make_flow(hass, SOURCE_INTEGRATION_DISCOVERY)
    with pytest.raises(AbortFlow, match="already_configured"):
        await flow.async_step_integration_discovery(discovery_info)
    assert hass.config_entries.updates == []
    assert hass.config_entries.reloads == []


async def test_ssdp_discovery_of_configured_host_aborts() -> None:
    """An SSDP device at a host that an entry already has aborts the flow."""
    hass = FakeHass(FakeEntry({CONF_HOST: "192.0.2.1"}, "192.0.2.1"))
    flow = make_flow(hass, SOURCE_SSDP)
    with pytest.raises(AbortFlow, match="already_configured"):
        await flow.async_step_ssdp(ssdp_info("OPPO UDP-203", "http://192.0.2.1:80/description.xml"))
    assert hass.config_entries.updates == []
    assert hass.config_entries.reloads == []


@dataclass
class ClientScript:
    """What the fake clients of a test answer, and what the connection check did with them."""

    connect: ConnectResult | Exception = ConnectResult.OPENED
    power: PowerState | Exception = PowerState.ON
    # The arguments of each client that was created.
    created: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    # The client methods in the order of their calls.
    calls: list[str] = field(default_factory=list[str])


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> ClientScript:
    """Replace the Oppo and the Magnetar client of the config flow with fakes that follow a script."""
    script = ClientScript()

    class FakeClient:
        async def connect(self) -> ConnectResult:
            script.calls.append("connect")
            if isinstance(script.connect, Exception):
                raise script.connect
            return script.connect

        async def disconnect(self) -> None:
            script.calls.append("disconnect")

    class FakeOppoClient(FakeClient):
        def __init__(self, host: str, *, port: int, use_remote_framing: bool) -> None:
            script.created.append({"host": host, "port": port, "remote": use_remote_framing})

        async def query_power_status(self) -> PowerState:
            script.calls.append("power")
            if isinstance(script.power, Exception):
                raise script.power
            return script.power

    class FakeMagnetarClient(FakeClient):
        def __init__(self, host: str, mac: str, *, port: int) -> None:
            script.created.append({"host": host, "mac": mac, "port": port})

    monkeypatch.setattr(config_flow, "OppoClient", FakeOppoClient)
    monkeypatch.setattr(config_flow, "MagnetarClient", FakeMagnetarClient)
    return script


async def test_discovery_confirm_creates_entry(clients: ClientScript) -> None:
    """A confirmed OREMOTE discovery without a model offers all Oppo models and saves the port of the chosen one."""
    flow = make_flow(FakeHass(), SOURCE_INTEGRATION_DISCOVERY)
    form = await flow.async_step_integration_discovery({CONF_HOST: "192.0.2.1", CONF_PORT: 23, CONF_NAME: "Player"})
    assert form.get("step_id") == "discovery_confirm"
    assert form.get("description_placeholders") == {"host": "192.0.2.1", "port": "23"}
    assert flow.context.get("title_placeholders") == {"name": "Player"}
    schema: Any = form.get("data_schema")
    assert schema({CONF_NAME: "Player", CONF_MODEL: OPPO_MODELS[-1]})[CONF_MODEL] == OPPO_MODELS[-1]
    with pytest.raises(vol.Invalid):
        schema({CONF_NAME: "Player", CONF_MODEL: MODEL_MAGNETAR})

    result = await flow.async_step_discovery_confirm({CONF_NAME: "Living room", CONF_MODEL: MODEL_BDP10X})
    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("title") == "Living room"
    assert result.get("data") == {
        CONF_HOST: "192.0.2.1",
        CONF_PORT: 48360,
        CONF_NAME: "Living room",
        CONF_MODEL: MODEL_BDP10X,
        CONF_MAC: "",
    }
    assert flow.unique_id == "192.0.2.1"
    assert clients.created == [{"host": "192.0.2.1", "port": 48360, "remote": True}]
    assert clients.calls == ["connect", "power", "disconnect"]


async def test_ssdp_confirm_creates_entry(clients: ClientScript) -> None:
    """A confirmed SSDP discovery offers only its model and saves the port of that model."""
    flow = make_flow(FakeHass(), SOURCE_SSDP)
    form = await flow.async_step_ssdp(ssdp_info("OPPO BDP-105D", "http://192.0.2.3:80/description.xml", "Cinema"))
    assert form.get("step_id") == "discovery_confirm"
    assert form.get("description_placeholders") == {"host": "192.0.2.3", "port": "48360"}
    schema: Any = form.get("data_schema")
    assert schema({}) == {CONF_NAME: "Cinema", CONF_MODEL: MODEL_BDP10X}
    with pytest.raises(vol.Invalid):
        schema({CONF_NAME: "Cinema", CONF_MODEL: MODEL_UDP203})

    result = await flow.async_step_discovery_confirm({CONF_NAME: "Cinema", CONF_MODEL: MODEL_BDP10X})
    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("data") == {
        CONF_HOST: "192.0.2.3",
        CONF_PORT: 48360,
        CONF_NAME: "Cinema",
        CONF_MODEL: MODEL_BDP10X,
        CONF_MAC: "",
    }
    assert clients.created == [{"host": "192.0.2.3", "port": 48360, "remote": True}]


async def test_ssdp_without_friendly_name_uses_model() -> None:
    """An SSDP device without a friendly name gets a name from its model."""
    flow = make_flow(FakeHass(), SOURCE_SSDP)
    await flow.async_step_ssdp(ssdp_info("OPPO UDP-203", "http://192.0.2.3:80/description.xml"))
    assert flow._discovered_name == f"Oppo {MODEL_UDP203}"
    assert flow._discovered_port == 23


async def test_magnetar_confirm_creates_entry(clients: ClientScript) -> None:
    """A confirmed Magnetar discovery saves the Magnetar port and the MAC address that the user gave."""
    flow = make_flow(FakeHass(), SOURCE_INTEGRATION_DISCOVERY)
    form = await flow.async_step_integration_discovery({CONF_HOST: "192.0.2.5", CONF_MODEL: MODEL_MAGNETAR})
    assert form.get("step_id") == "magnetar_confirm"
    assert form.get("description_placeholders") == {"host": "192.0.2.5"}
    assert flow.context.get("title_placeholders") == {"name": "Magnetar"}

    result = await flow.async_step_magnetar_confirm({CONF_NAME: "Cinema", CONF_MAC: "aa:bb:cc:dd:ee:ff"})
    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("title") == "Cinema"
    assert result.get("data") == {
        CONF_HOST: "192.0.2.5",
        CONF_PORT: 8102,
        CONF_NAME: "Cinema",
        CONF_MODEL: MODEL_MAGNETAR,
        CONF_MAC: "aa:bb:cc:dd:ee:ff",
    }
    assert flow.unique_id == "192.0.2.5"
    assert clients.created == [{"host": "192.0.2.5", "mac": "aa:bb:cc:dd:ee:ff", "port": 8102}]
    assert clients.calls == ["connect", "disconnect"]


# --- Connection checks ---


@pytest.mark.parametrize(
    ("connect", "power", "errors", "calls"),
    [
        (ConnectResult.OPENED, PowerState.ON, {}, ["connect", "power", "disconnect"]),
        (ConnectResult.ALREADY_OPEN, PowerState.OFF, {}, ["connect", "power", "disconnect"]),
        (ConnectResult.OPENED, PowerState.UNKNOWN, {"base": "cannot_connect"}, ["connect", "power", "disconnect"]),
        (ConnectResult.FAILED, PowerState.ON, {"base": "cannot_connect"}, ["connect", "disconnect"]),
        (RuntimeError("connect"), PowerState.ON, {"base": "cannot_connect"}, ["connect", "disconnect"]),
        (ConnectResult.OPENED, OSError("query"), {"base": "cannot_connect"}, ["connect", "power", "disconnect"]),
    ],
    ids=["on", "off", "unknown_power", "connect_failed", "connect_raises", "query_raises"],
)
async def test_validate_oppo(
    clients: ClientScript,
    connect: ConnectResult | Exception,
    power: PowerState | Exception,
    errors: dict[str, str],
    calls: list[str],
) -> None:
    """The Oppo check passes only with a connection and a known power state, and always disconnects."""
    clients.connect = connect
    clients.power = power
    assert await OppoUDPConfigFlow._async_validate_oppo(user_input()) == errors
    assert clients.calls == calls


@pytest.mark.parametrize(
    ("model", "port", "used_port", "remote"),
    [
        (MODEL_UDP203, 23, 23, False),
        (MODEL_UDP203, 2323, 2323, False),
        (MODEL_BDP83, 23, 19999, True),
        (MODEL_BDP10X, 23, 48360, True),
        (MODEL_BDP10X, 2323, 2323, True),
    ],
)
async def test_validate_oppo_port_and_framing(
    clients: ClientScript, model: str, port: int, used_port: int, remote: bool
) -> None:
    """Port 23 of a pre-20X model becomes the port of the model; the check and the entry data use that port."""
    data = {**user_input(), CONF_MODEL: model, CONF_PORT: port}
    assert await OppoUDPConfigFlow._async_validate_oppo(data) == {}
    assert data[CONF_PORT] == used_port
    assert clients.created == [{"host": "192.0.2.1", "port": used_port, "remote": remote}]


def magnetar_input(mac: str | None = "aa:bb:cc:dd:ee:ff", port: int = 23) -> dict[str, Any]:
    """Return a user step input for a Magnetar player; no MAC key when ``mac`` is None."""
    data: dict[str, Any] = {CONF_HOST: "192.0.2.5", CONF_PORT: port, CONF_NAME: "M", CONF_MODEL: MODEL_MAGNETAR}
    if mac is not None:
        data[CONF_MAC] = mac
    return data


@pytest.mark.parametrize("mac", [None, "", "zz", "aa:bb:cc:dd:ee"])
async def test_validate_magnetar_bad_mac(clients: ClientScript, mac: str | None) -> None:
    """A missing or bad MAC address is a form error, and no connection is opened."""
    assert await OppoUDPConfigFlow._async_validate_magnetar(magnetar_input(mac)) == {CONF_MAC: "invalid_mac"}
    assert clients.created == []
    assert clients.calls == []


@pytest.mark.parametrize(
    ("connect", "errors"),
    [
        (ConnectResult.OPENED, {}),
        (ConnectResult.ALREADY_OPEN, {}),
        (ConnectResult.FAILED, {"base": "cannot_connect"}),
        (RuntimeError("connect"), {"base": "cannot_connect"}),
    ],
    ids=["opened", "already_open", "connect_failed", "connect_raises"],
)
async def test_validate_magnetar(
    clients: ClientScript, connect: ConnectResult | Exception, errors: dict[str, str]
) -> None:
    """The Magnetar check passes with a connection, and always disconnects."""
    clients.connect = connect
    assert await OppoUDPConfigFlow._async_validate_magnetar(magnetar_input()) == errors
    assert clients.calls == ["connect", "disconnect"]


@pytest.mark.parametrize(("port", "used_port"), [(23, 8102), (8102, 8102), (9000, 9000)])
async def test_validate_magnetar_port(clients: ClientScript, port: int, used_port: int) -> None:
    """Port 23 becomes the Magnetar port; the check and the entry data use that port."""
    data = magnetar_input(port=port)
    assert await OppoUDPConfigFlow._async_validate_magnetar(data) == {}
    assert data[CONF_PORT] == used_port
    assert clients.created == [{"host": "192.0.2.5", "mac": "aa:bb:cc:dd:ee:ff", "port": used_port}]


# --- User step ---


def user_input(host: str = "192.0.2.1", name: str = "Player") -> dict[str, Any]:
    """Return a user step input for a UDP-203."""
    return {CONF_HOST: host, CONF_PORT: 23, CONF_NAME: name, CONF_MODEL: MODEL_UDP203, CONF_MAC: ""}


async def test_user_empty_host_is_an_error(validation: list[dict[str, Any]]) -> None:
    """An empty host gives a form error and sets no unique ID."""
    flow = make_flow(FakeHass())
    result = await flow.async_step_user(user_input(host=" [] "))
    assert result.get("type") is FlowResultType.FORM
    assert result.get("errors") == {CONF_HOST: "invalid_host"}
    assert flow.unique_id is None
    assert validation == []


async def test_user_failed_check_keeps_input(validation: list[dict[str, Any]]) -> None:
    """After a failed check the form shows what the user entered."""
    del validation
    flow = make_flow(FakeHass())
    result = await flow.async_step_user(user_input(host="[2001:db8::1]", name="fail"))
    assert result.get("errors") == {"base": "cannot_connect"}
    values = suggested(result)
    assert values[CONF_HOST] == "2001:db8::1"
    assert values[CONF_NAME] == "fail"


class FailingOppoClient:
    """Oppo client whose connection always fails; records the port of each check."""

    ports: ClassVar[list[int]]

    def __init__(self, host: str, *, port: int, use_remote_framing: bool) -> None:
        """Record the port."""
        del host, use_remote_framing
        self.ports.append(port)

    async def connect(self) -> ConnectResult:
        """Fail."""
        return ConnectResult.FAILED

    async def disconnect(self) -> None:
        """Close nothing."""


async def test_user_failed_check_keeps_entered_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a failed check the form shows port 23, not the model port, so a model change gets the right port."""
    ports: list[int] = []
    monkeypatch.setattr(FailingOppoClient, "ports", ports, raising=False)
    monkeypatch.setattr(config_flow, "OppoClient", FailingOppoClient)
    flow = make_flow(FakeHass())
    result = await flow.async_step_user({**user_input(), CONF_MODEL: MODEL_BDP10X})
    assert result.get("errors") == {"base": "cannot_connect"}
    values = suggested(result)
    assert values[CONF_PORT] == 23
    await flow.async_step_user({**values, CONF_MODEL: MODEL_UDP203})
    assert ports == [48360, 23]


async def test_user_creates_entry(validation: list[dict[str, Any]]) -> None:
    """A good input creates an entry with the host as unique ID."""
    del validation
    flow = make_flow(FakeHass())
    result = await flow.async_step_user(user_input(host="Player.Local"))
    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert flow.unique_id == "player.local"


async def test_user_configured_host_aborts(validation: list[dict[str, Any]]) -> None:
    """A host that an entry already has aborts the flow."""
    del validation
    flow = make_flow(FakeHass(FakeEntry({CONF_HOST: "192.0.2.1"}, "192.0.2.1")))
    data = user_input()
    with pytest.raises(AbortFlow, match="already_configured"):
        await flow.async_step_user(data)


# --- Reconfigure step ---


def oppo_entry() -> FakeEntry:
    """Return an entry of a UDP-203."""
    return FakeEntry(
        {CONF_HOST: "192.0.2.1", CONF_PORT: 23, CONF_NAME: "Player", CONF_MODEL: MODEL_UDP203, CONF_MAC: ""},
        "192.0.2.1",
    )


async def test_reconfigure_form_shows_entry_values(validation: list[dict[str, Any]]) -> None:
    """The form shows the host and port of the entry; the MAC only for Magnetar."""
    del validation
    entry = oppo_entry()
    flow = make_flow(FakeHass(entry), SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure()
    assert result.get("type") is FlowResultType.FORM
    assert suggested(result) == {CONF_HOST: "192.0.2.1", CONF_PORT: 23}

    magnetar = FakeEntry(
        {CONF_HOST: "192.0.2.5", CONF_PORT: 8102, CONF_NAME: "M", CONF_MODEL: MODEL_MAGNETAR, CONF_MAC: "aa"},
        "192.0.2.5",
        entry_id="entry2",
    )
    flow = make_flow(FakeHass(magnetar), SOURCE_RECONFIGURE, magnetar.entry_id)
    result = await flow.async_step_reconfigure()
    assert suggested(result) == {CONF_HOST: "192.0.2.5", CONF_PORT: 8102, CONF_MAC: "aa"}


async def test_reconfigure_port_only_keeps_unique_id(validation: list[dict[str, Any]]) -> None:
    """A port change keeps the unique ID and the other data."""
    entry = oppo_entry()
    hass = FakeHass(entry)
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: " 192.0.2.1 ", CONF_PORT: 2323})
    assert result.get("type") is FlowResultType.ABORT
    assert result.get("reason") == "reconfigure_successful"
    assert entry.unique_id == "192.0.2.1"
    assert entry.data[CONF_PORT] == 2323
    assert entry.data[CONF_NAME] == "Player"
    assert hass.config_entries.reloads == [entry.entry_id]
    assert validation[0][CONF_MODEL] == MODEL_UDP203


async def test_reconfigure_entry_without_model_uses_default(validation: list[dict[str, Any]]) -> None:
    """An entry without a model is checked and saved as a UDP-203, the default of the media player setup."""
    entry = oppo_entry()
    del entry.data[CONF_MODEL]
    flow = make_flow(FakeHass(entry), SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: "192.0.2.1", CONF_PORT: 2323})
    assert result.get("reason") == "reconfigure_successful"
    assert validation[0][CONF_MODEL] == MODEL_UDP203
    assert entry.data[CONF_MODEL] == MODEL_UDP203


@pytest.mark.usefixtures("device_registry")
async def test_reconfigure_new_host_moves_unique_id(validation: list[dict[str, Any]]) -> None:
    """A new host becomes the unique ID, the same as for a new entry."""
    entry = oppo_entry()
    flow = make_flow(FakeHass(entry), SOURCE_RECONFIGURE, entry.entry_id)
    await flow.async_step_reconfigure({CONF_HOST: "Player.Local", CONF_PORT: 23})
    assert entry.unique_id == "player.local"
    assert entry.data[CONF_HOST] == "player.local"
    assert len(validation) == 1


@pytest.mark.usefixtures("device_registry")
async def test_reconfigure_new_host_moves_device(validation: list[dict[str, Any]]) -> None:
    """The device of the entry gets the identifier of the new host before the reload."""
    del validation
    entry = oppo_entry()
    hass = FakeHass(entry)
    other_id = ("other", "x")
    hass.device_registry.devices = [FakeDevice("dev1", {(DOMAIN, "192.0.2.1"), other_id})]
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    await flow.async_step_reconfigure({CONF_HOST: "192.0.2.7", CONF_PORT: 23})
    assert hass.device_registry.devices[0].identifiers == {(DOMAIN, "192.0.2.7"), other_id}
    assert hass.config_entries.events == ["device dev1", f"reload {entry.entry_id}"]


@pytest.mark.usefixtures("device_registry")
async def test_reconfigure_keeps_device_that_has_new_host(validation: list[dict[str, Any]]) -> None:
    """When a device of the entry already has the new identifier, no device changes."""
    del validation
    entry = oppo_entry()
    hass = FakeHass(entry)
    hass.device_registry.devices = [
        FakeDevice("old", {(DOMAIN, "192.0.2.1")}),
        FakeDevice("new", {(DOMAIN, "192.0.2.7")}),
    ]
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    await flow.async_step_reconfigure({CONF_HOST: "192.0.2.7", CONF_PORT: 23})
    assert hass.config_entries.events == [f"reload {entry.entry_id}"]
    assert entry.data[CONF_HOST] == "192.0.2.7"


@pytest.mark.parametrize("model", [MODEL_UDP203, MODEL_BDP10X])
def test_device_identifier_matches_entities(model: str) -> None:
    """The config flow and the entities build the same device identifier."""
    client: Any = SimpleNamespace(host="192.0.2.7")
    oppo = OppoUDPMediaPlayer(client, "Player", model, "entry1")
    magnetar = MagnetarMediaPlayer(client, "Player", MODEL_MAGNETAR, "entry1")
    for entity in (oppo, magnetar):
        info = entity.device_info
        assert info is not None
        assert info.get("identifiers") == {config_flow._device_identifier("192.0.2.7")}


async def test_reconfigure_unchanged_address_skips_check(validation: list[dict[str, Any]]) -> None:
    """The same host and port save without a connection check, and an unchanged entry is not reloaded."""
    entry = oppo_entry()
    hass = FakeHass(entry)
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: "192.0.2.1", CONF_PORT: 23})
    assert result.get("reason") == "reconfigure_successful"
    assert validation == []
    assert hass.config_entries.reloads == []


@pytest.mark.usefixtures("device_registry")
@pytest.mark.parametrize(
    ("old_host", "new_host"),
    [("Player.Local", "player.local"), ("2001:DB8::1", "2001:db8::1"), ("2001:db8:0::1", "2001:db8::1")],
)
async def test_reconfigure_case_only_host_change(
    validation: list[dict[str, Any]], old_host: str, new_host: str
) -> None:
    """An entry saved with an older form of its host needs no check; host, unique ID and device get the new form."""
    entry = oppo_entry()
    entry.data = {**entry.data, CONF_HOST: old_host}
    entry.unique_id = old_host.lower()
    hass = FakeHass(entry)
    hass.device_registry.devices = [FakeDevice("dev1", {(DOMAIN, old_host)})]
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: old_host, CONF_PORT: 23})
    assert result.get("reason") == "reconfigure_successful"
    assert validation == []
    assert entry.unique_id == new_host
    assert entry.data[CONF_HOST] == new_host
    assert hass.device_registry.devices[0].identifiers == {(DOMAIN, new_host)}
    assert hass.config_entries.events == ["device dev1", f"reload {entry.entry_id}"]


async def test_reconfigure_default_port_of_pre20x_is_unchanged(validation: list[dict[str, Any]]) -> None:
    """Port 23 for a BDP model is its own port, so an entry with that port is unchanged and keeps it."""
    entry = oppo_entry()
    entry.data = {**entry.data, CONF_MODEL: MODEL_BDP10X, CONF_PORT: 48360}
    flow = make_flow(FakeHass(entry), SOURCE_RECONFIGURE, entry.entry_id)
    await flow.async_step_reconfigure({CONF_HOST: "192.0.2.1", CONF_PORT: 23})
    assert validation == []
    assert entry.data[CONF_PORT] == 48360


def magnetar_entry() -> FakeEntry:
    """Return an entry of a Magnetar player."""
    return FakeEntry(
        {
            CONF_HOST: "192.0.2.5",
            CONF_PORT: 8102,
            CONF_NAME: "M",
            CONF_MODEL: MODEL_MAGNETAR,
            CONF_MAC: "aa:bb:cc:dd:ee:ff",
        },
        "192.0.2.5",
    )


@pytest.mark.parametrize("mac", ["AA-BB-CC-DD-EE-FF", "aa:bb:cc:dd:ee:00"])
async def test_reconfigure_magnetar_mac(validation: list[dict[str, Any]], mac: str) -> None:
    """A new MAC with the same address opens no connection: a connection does not check the MAC."""
    entry = magnetar_entry()
    hass = FakeHass(entry)
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: "192.0.2.5", CONF_PORT: 23, CONF_MAC: mac})
    assert result.get("reason") == "reconfigure_successful"
    assert validation == []
    assert entry.data[CONF_PORT] == 8102
    assert entry.data[CONF_MAC] == mac
    assert hass.config_entries.reloads == [entry.entry_id]


@pytest.mark.usefixtures("device_registry")
async def test_reconfigure_magnetar_new_host_is_checked(validation: list[dict[str, Any]]) -> None:
    """A new host of a Magnetar entry is checked with a connection."""
    entry = magnetar_entry()
    flow = make_flow(FakeHass(entry), SOURCE_RECONFIGURE, entry.entry_id)
    await flow.async_step_reconfigure({CONF_HOST: "192.0.2.6", CONF_PORT: 8102, CONF_MAC: "aa:bb:cc:dd:ee:00"})
    assert len(validation) == 1


async def test_reconfigure_magnetar_bad_mac() -> None:
    """A bad MAC gives a form error before any connection and changes nothing."""
    entry = magnetar_entry()
    hass = FakeHass(entry)
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: "192.0.2.5", CONF_PORT: 8102, CONF_MAC: "zz"})
    assert result.get("errors") == {CONF_MAC: "invalid_mac"}
    assert hass.config_entries.updates == []


@pytest.mark.usefixtures("device_registry")
async def test_reconfigure_takes_over_host_of_other_flow(validation: list[dict[str, Any]]) -> None:
    """A host that another flow in progress has, for example a discovery, is saved, and the other flow ends first."""
    entry = oppo_entry()
    hass = FakeHass(entry)
    hass.config_entries.flow.unique_ids = ["192.0.2.9", "192.0.2.8"]
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: "192.0.2.9", CONF_PORT: 23})
    assert result.get("reason") == "reconfigure_successful"
    assert len(validation) == 1
    assert entry.unique_id == "192.0.2.9"
    assert hass.config_entries.flow.unique_ids == ["192.0.2.8"]
    assert hass.config_entries.events == ["abort other_192.0.2.9", f"reload {entry.entry_id}"]


async def test_reconfigure_failed_check_keeps_other_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a failed check, the other flow of the new host stays and the entry does not change."""

    async def validate(_data: dict[str, Any]) -> dict[str, str]:
        return {"base": "cannot_connect"}

    monkeypatch.setattr(OppoUDPConfigFlow, "_async_validate", staticmethod(validate))
    entry = oppo_entry()
    hass = FakeHass(entry)
    hass.config_entries.flow.unique_ids = ["192.0.2.9"]
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: "192.0.2.9", CONF_PORT: 23})
    assert result.get("errors") == {"base": "cannot_connect"}
    assert hass.config_entries.flow.unique_ids == ["192.0.2.9"]
    assert hass.config_entries.events == []
    assert hass.config_entries.updates == []


async def test_reconfigure_host_of_other_entry_aborts(validation: list[dict[str, Any]]) -> None:
    """A host that another entry has aborts without a change."""
    del validation
    entry = oppo_entry()
    other = FakeEntry({CONF_HOST: "192.0.2.9"}, "192.0.2.9", entry_id="entry2")
    hass = FakeHass(entry, other)
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    with pytest.raises(AbortFlow, match="already_configured"):
        await flow.async_step_reconfigure({CONF_HOST: "192.0.2.9", CONF_PORT: 23})
    assert hass.config_entries.updates == []


async def test_reconfigure_errors_keep_entry(validation: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty host or a failed check shows an error and changes nothing."""
    del validation
    entry = oppo_entry()
    hass = FakeHass(entry)
    flow = make_flow(hass, SOURCE_RECONFIGURE, entry.entry_id)
    result = await flow.async_step_reconfigure({CONF_HOST: "  ", CONF_PORT: 23})
    assert result.get("errors") == {CONF_HOST: "invalid_host"}

    async def fail(_user_input: dict[str, Any]) -> dict[str, str]:
        return {"base": "cannot_connect"}

    monkeypatch.setattr(OppoUDPConfigFlow, "_async_validate", staticmethod(fail))
    result = await flow.async_step_reconfigure({CONF_HOST: "[2001:db8::2]", CONF_PORT: 24})
    assert result.get("errors") == {"base": "cannot_connect"}
    assert suggested(result) == {CONF_HOST: "2001:db8::2", CONF_PORT: 24}
    assert hass.config_entries.updates == []
    assert entry.unique_id == "192.0.2.1"


async def test_validate_picks_check_by_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Magnetar check runs for Magnetar entries, the Oppo check for the others."""
    used: list[str] = []

    async def oppo(_user_input: dict[str, Any]) -> dict[str, str]:
        used.append("oppo")
        return {}

    async def magnetar(_user_input: dict[str, Any]) -> dict[str, str]:
        used.append("magnetar")
        return {}

    monkeypatch.setattr(OppoUDPConfigFlow, "_async_validate_oppo", staticmethod(oppo))
    monkeypatch.setattr(OppoUDPConfigFlow, "_async_validate_magnetar", staticmethod(magnetar))
    await config_flow.OppoUDPConfigFlow._async_validate({CONF_MODEL: MODEL_UDP203})
    await config_flow.OppoUDPConfigFlow._async_validate({CONF_MODEL: MODEL_MAGNETAR})
    assert used == ["oppo", "magnetar"]

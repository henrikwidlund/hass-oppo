"""Config flow for Oppo/Magnetar integration."""

from __future__ import annotations

import ipaddress
import logging
from typing import TYPE_CHECKING, Any, override
from urllib.parse import urlsplit

import probatio as vol

from homeassistant.config_entries import ConfigFlow, ConfigFlowResult
from homeassistant.const import CONF_HOST, CONF_MAC, CONF_NAME, CONF_PORT
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.service_info.ssdp import ATTR_UPNP_FRIENDLY_NAME, ATTR_UPNP_MODEL_NAME

from .const import (
    CONF_MODEL,
    DEFAULT_PORT,
    DOMAIN,
    MAGNETAR_MODELS,
    MAGNETAR_PORT,
    MODEL_BDP10X,
    MODEL_DEFAULT_PORTS,
    MODEL_MAGNETAR,
    MODEL_UDP203,
    MODEL_UDP205,
    MODELS,
    OPPO_MODELS,
    PRE_20X_MODELS,
)
from .magnetar_client import MagnetarClient, parse_mac
from .oppo_client import OppoClient, PowerState
from .streaming_client import ConnectResult

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.helpers.service_info.ssdp import SsdpServiceInfo

# UPnP modelName -> our model constant, for players discovered via SSDP (see
# async_step_ssdp).
_SSDP_MODEL_MAP = {
    "OPPO BDP-103": MODEL_BDP10X,
    "OPPO BDP-103D": MODEL_BDP10X,
    "OPPO BDP-105": MODEL_BDP10X,
    "OPPO BDP-105D": MODEL_BDP10X,
    "OPPO UDP-203": MODEL_UDP203,
    "OPPO UDP-205": MODEL_UDP205,
}

_LOGGER = logging.getLogger(__name__)

# A TCP port. The form rejects other values before any connection check.
_PORT = vol.All(int, vol.Range(min=1, max=65535))

STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_HOST): str,
        vol.Required(CONF_PORT, default=DEFAULT_PORT): _PORT,
        vol.Required(CONF_NAME, default="Oppo UDP-203"): str,
        vol.Required(CONF_MODEL, default=MODEL_UDP203): vol.In(MODELS),
        # Required for Magnetar players (used for Wake-on-LAN); ignored for Oppo.
        vol.Optional(CONF_MAC, default=""): str,
    }
)

STEP_RECONFIGURE_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_HOST): str,
        vol.Required(CONF_PORT): _PORT,
    }
)

STEP_RECONFIGURE_MAGNETAR_SCHEMA = STEP_RECONFIGURE_SCHEMA.extend({vol.Required(CONF_MAC): str})


def _normalize_host(host: str) -> str:
    """Normalize a host from the user or from discovery.

    Strips whitespace, removes IPv6 bracket framing, and discards a trailing
    ``:port`` for plain hostnames or IPv4 literals (the port is configured
    separately). Host names become lower case. A bare IPv6 literal cannot
    carry a port without brackets.
    An IPv6 literal gets its short lower-case form, so "2001:DB8::1" and
    "2001:db8:0::1" give the same host, unique ID and device identifier.
    Text in brackets that is not an IPv6 literal is normalized like a host
    given without brackets.
    """
    normalized = host.strip()
    if normalized.startswith("["):
        end = normalized.find("]")
        if end > 0:
            inner = normalized[1:end]
            try:
                return str(ipaddress.IPv6Address(inner))
            except ValueError:
                # The inner text is shorter, so this ends.
                return _normalize_host(inner)
    if normalized.count(":") >= 2:
        return _short_ipv6(normalized)
    try:
        # Strip again: whitespace before a "#" or "/" stays in the host name.
        return (urlsplit(f"//{normalized}").hostname or normalized).strip()
    except ValueError:
        # For example a single "[": the connection check rejects it later.
        return normalized


def _short_ipv6(host: str) -> str:
    """Return the short lower-case form of an IPv6 literal, or ``host`` when it is not one."""
    try:
        return str(ipaddress.IPv6Address(host))
    except ValueError:
        return host


def _effective_port(model: str, port: int) -> int:
    """Return the port to use: port 23 for a pre-20X or Magnetar model means the model's own port."""
    if port == DEFAULT_PORT:
        if model in MAGNETAR_MODELS:
            return MAGNETAR_PORT
        if model in PRE_20X_MODELS:
            return MODEL_DEFAULT_PORTS[model]
    return port


def _device_identifier(host: str) -> tuple[str, str]:
    """Return the device registry identifier of the player at ``host``.

    It must match the identifier in ``device_info`` of the media player
    entities.
    """
    return DOMAIN, host


class OppoUDPConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Blu-ray player."""

    VERSION = 1

    _discovered_host: str = ""
    _discovered_port: int = DEFAULT_PORT
    _discovered_name: str = ""
    # Set when the discovery mechanism identifies the model: SSDP always
    # does; the legacy OREMOTE probe does too whenever its reply text
    # matched a known model (see discovery.py's _guess_model_from_oremote_text)
    # - None only for the rare reply that didn't match anything.
    _discovered_model: str | None = None

    @override
    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}

        if user_input is not None:
            # Normalize host so the unique ID, connection test, and the stored
            # config entry all agree (handles bracketed IPv6, stray whitespace,
            # and case-folding for the unique ID lookup).
            normalized_host = _normalize_host(user_input[CONF_HOST])
            user_input = {**user_input, CONF_HOST: normalized_host}
            # The check can change the port, so it gets a copy and the form
            # keeps the port that the user entered.
            data = dict(user_input)

            if not normalized_host:
                errors = {CONF_HOST: "invalid_host"}
            else:
                await self.async_set_unique_id(normalized_host.lower())
                self._abort_if_unique_id_configured()
                errors = await self._async_validate(data)

            if not errors:
                return self.async_create_entry(title=data[CONF_NAME], data=data)

        return self.async_show_form(
            step_id="user",
            # After a failed check, show what the user entered.
            data_schema=self.add_suggested_values_to_schema(STEP_USER_DATA_SCHEMA, user_input),
            errors=errors,
        )

    async def async_step_reconfigure(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Change the host, port and (for Magnetar) MAC address of an existing entry.

        The unique ID of an entry is its host. When the host changes, the
        unique ID follows the new host, the same as for a new entry, so
        discovery of the new address finds the entry and the old address is
        free for another player. Another flow of the new host, for example a
        discovery after the player got a new address, does not stop the
        change: the save aborts that flow, and a failed check keeps it.
        Another entry with the new host aborts the change. An entry whose
        host does not change keeps its unique ID, unless the unique ID has an
        older form of the host.
        The entity unique ID uses the entry ID, so it does not
        change, and the device of the entry moves to the new host.

        The connection check runs only when the host or the port changes.
        The entry's own client stays connected during the flow, and some
        players can accept only one control connection, so a check of the same
        address can fail. A connection does not check the Magnetar MAC
        address, so a new MAC with the same address is only checked for its
        form. A save with no change does not reload the entry.
        """
        entry = self._get_reconfigure_entry()
        # The same default as the media player setup uses.
        model = entry.data.get(CONF_MODEL, MODEL_UDP203)
        is_magnetar = model in MAGNETAR_MODELS
        schema = STEP_RECONFIGURE_MAGNETAR_SCHEMA if is_magnetar else STEP_RECONFIGURE_SCHEMA
        errors: dict[str, str] = {}

        if user_input is not None:
            host = _normalize_host(user_input[CONF_HOST])
            user_input = {**user_input, CONF_HOST: host}
            if not host:
                errors = {CONF_HOST: "invalid_host"}
            else:
                data: dict[str, Any] = {**entry.data, **user_input, CONF_MODEL: model}
                unique_id = host.lower()
                # A new host, or the same host in an older form (for example
                # an IPv6 literal before its short form was used).
                new_unique_id = entry.unique_id != unique_id
                if new_unique_id:
                    # A discovery flow of the new host does not stop the
                    # reconfigure: the save below aborts it.
                    await self.async_set_unique_id(unique_id, raise_on_progress=False)
                    # Another entry already uses the new host.
                    self._abort_if_unique_id_configured()
                data[CONF_PORT] = _effective_port(model, data[CONF_PORT])
                errors = await self._async_check_reconfigure(entry, data, is_magnetar=is_magnetar)
                # After a failed check, the flow keeps the unique ID of the new
                # host while the form is open. A discovery of that host aborts
                # with already_in_progress until the form closes.
                if not errors:
                    return self._save_reconfigure(entry, data, new_unique_id=new_unique_id)

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(schema, user_input or entry.data),
            errors=errors,
        )

    async def _async_check_reconfigure(
        self, entry: ConfigEntry, data: dict[str, Any], *, is_magnetar: bool
    ) -> dict[str, str]:
        """Check the new data of a reconfigure and return the form errors.

        The connection check runs only when the host or the port differs from
        the entry. With the same address, only the form of a Magnetar MAC
        address is checked.
        """
        same_host = data[CONF_HOST].lower() == _normalize_host(str(entry.data.get(CONF_HOST, ""))).lower()
        if not same_host or data[CONF_PORT] != entry.data.get(CONF_PORT):
            return await self._async_validate(data)
        if is_magnetar and parse_mac(str(data.get(CONF_MAC, ""))) is None:
            # A connection does not check the MAC address, so only its form is checked.
            return {CONF_MAC: "invalid_mac"}
        return {}

    def _save_reconfigure(self, entry: ConfigEntry, data: dict[str, Any], *, new_unique_id: bool) -> ConfigFlowResult:
        """Save the checked data of a reconfigure and end the flow.

        ``new_unique_id`` is True when the unique ID of the entry changes to
        the host in ``data``.
        """
        host: str = data[CONF_HOST]
        old_host = str(entry.data.get(CONF_HOST, ""))
        unique_id = host.lower()
        if new_unique_id:
            # The entry takes over the new host, so the other
            # flows of that host, for example a discovery, end.
            for flow in self._async_in_progress(include_uninitialized=True, match_context={"unique_id": unique_id}):
                self.hass.config_entries.flow.async_abort(flow["flow_id"])
        if host != old_host:
            self._move_device(entry.entry_id, old_host, host)
        # A save with no change keeps the running connection.
        return self.async_update_reload_and_abort(
            entry, unique_id=unique_id, data=data, reload_even_if_entry_is_unchanged=False
        )

    @override
    async def async_step_integration_discovery(self, discovery_info: dict[str, Any]) -> ConfigFlowResult:
        """Handle a player found via auto-discovery.

        ``discovery_info`` comes from one of two mechanisms (see
        ``discovery.py``): the legacy OREMOTE probe (host/port/name, plus a
        model whenever the reply text matched one), or the Magnetar SSDP
        probe (host only, flagged by ``CONF_MODEL``).
        """
        host = _normalize_host(str(discovery_info[CONF_HOST]))
        await self.async_set_unique_id(host.lower())
        self._abort_if_unique_id_configured()
        self._discovered_host = host

        if discovery_info.get(CONF_MODEL) == MODEL_MAGNETAR:
            self._discovered_port = MAGNETAR_PORT
            self._discovered_name = "Magnetar"
            self.context["title_placeholders"] = {"name": self._discovered_name}
            return await self.async_step_magnetar_confirm()

        # ``discovery.py`` gives the port as an int.
        port: int = discovery_info[CONF_PORT]
        self._discovered_port = port
        self._discovered_name = str(discovery_info[CONF_NAME])
        self._discovered_model = discovery_info.get(CONF_MODEL)
        self.context["title_placeholders"] = {"name": self._discovered_name}
        return await self.async_step_discovery_confirm()

    @override
    async def async_step_ssdp(self, discovery_info: SsdpServiceInfo) -> ConfigFlowResult:
        """Handle a player found via UPnP/SSDP.

        BDP-103/103D/105/105D and UDP-203/205 expose a standard UPnP device
        (for DLNA) that Home Assistant's core ``ssdp`` component already
        discovers on its own, matched here by manufacturer + modelName (see
        manifest.json).
        """
        model = _SSDP_MODEL_MAP.get(str(discovery_info.upnp.get(ATTR_UPNP_MODEL_NAME)))
        host = urlsplit(discovery_info.ssdp_location or "").hostname
        if model is None or not host:
            return self.async_abort(reason="not_oppo_player")
        host = _short_ipv6(host)

        await self.async_set_unique_id(host.lower())
        self._abort_if_unique_id_configured()

        self._discovered_host = host
        self._discovered_port = MODEL_DEFAULT_PORTS[model]
        self._discovered_name = str(discovery_info.upnp.get(ATTR_UPNP_FRIENDLY_NAME) or f"Oppo {model}")
        self._discovered_model = model
        self.context["title_placeholders"] = {"name": self._discovered_name}
        return await self.async_step_discovery_confirm()

    async def async_step_discovery_confirm(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Confirm setup of an Oppo player found via SSDP or the legacy OREMOTE probe.

        Both mechanisms yield a host, a control port and a name (see
        ``discovery.py`` and ``async_step_ssdp``), so they share this one
        confirmation step; only the model choices offered differ -- fixed to
        a single option whenever the model is already known (SSDP always
        knows it; OREMOTE does too whenever its reply text matched one),
        otherwise every non-Magnetar model, for the user to pick manually.
        """
        errors: dict[str, str] = {}

        if self._discovered_model is not None:
            model_candidates = [self._discovered_model]
            default_model = self._discovered_model
        else:
            model_candidates = OPPO_MODELS
            default_model = OPPO_MODELS[0]

        if user_input is not None:
            data: dict[str, Any] = {
                CONF_HOST: self._discovered_host,
                CONF_PORT: self._discovered_port,
                CONF_NAME: user_input[CONF_NAME],
                CONF_MODEL: user_input[CONF_MODEL],
                CONF_MAC: "",
            }
            errors = await self._async_validate_oppo(data)
            if not errors:
                return self.async_create_entry(title=data[CONF_NAME], data=data)

        return self.async_show_form(
            step_id="discovery_confirm",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(
                    {
                        vol.Required(CONF_NAME, default=self._discovered_name): str,
                        vol.Required(CONF_MODEL, default=default_model): vol.In(model_candidates),
                    }
                ),
                user_input,
            ),
            description_placeholders={"host": self._discovered_host, "port": str(self._discovered_port)},
            errors=errors,
        )

    async def async_step_magnetar_confirm(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Confirm setup of a Magnetar player found via the SSDP probe.

        The probe only yields an IP (see ``discovery.py``): the model, name
        and port are fixed, but the MAC address needed for Wake-on-LAN isn't
        in the reply, so it's still asked for here.
        """
        errors: dict[str, str] = {}

        if user_input is not None:
            data: dict[str, Any] = {
                CONF_HOST: self._discovered_host,
                CONF_PORT: self._discovered_port,
                CONF_NAME: user_input[CONF_NAME],
                CONF_MODEL: MODEL_MAGNETAR,
                CONF_MAC: user_input[CONF_MAC],
            }
            errors = await self._async_validate_magnetar(data)
            if not errors:
                return self.async_create_entry(title=data[CONF_NAME], data=data)

        return self.async_show_form(
            step_id="magnetar_confirm",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(
                    {
                        vol.Required(CONF_NAME, default=self._discovered_name): str,
                        vol.Required(CONF_MAC, default=""): str,
                    }
                ),
                user_input,
            ),
            description_placeholders={"host": self._discovered_host},
            errors=errors,
        )

    def _move_device(self, entry_id: str, old_host: str, new_host: str) -> None:
        """Move the device of the entry from the identifier of ``old_host`` to the one of ``new_host``.

        Runs before the reload, so the entity keeps its device. When a device
        of the entry already has the new identifier, nothing changes and the
        entity uses that device.
        """
        registry = dr.async_get(self.hass)
        old_id = _device_identifier(old_host)
        new_id = _device_identifier(new_host)
        devices = dr.async_entries_for_config_entry(registry, entry_id)
        if any(new_id in device.identifiers for device in devices):
            return
        for device in devices:
            if old_id in device.identifiers:
                registry.async_update_device(device.id, new_identifiers=(device.identifiers - {old_id}) | {new_id})

    @classmethod
    async def _async_validate(cls, user_input: dict[str, Any]) -> dict[str, str]:
        """Validate an entry with the check for its model."""
        if user_input[CONF_MODEL] in MAGNETAR_MODELS:
            return await cls._async_validate_magnetar(user_input)
        return await cls._async_validate_oppo(user_input)

    @staticmethod
    async def _async_validate_oppo(user_input: dict[str, Any]) -> dict[str, str]:
        """Validate an Oppo entry by querying power status.

        Pre-20X models (BDP-83/93/95/103/105) frame commands with the IP
        ``REMOTE`` protocol and listen on model-specific ports. For these
        models, port 23 (the UDP-20X default) means the port of the model.
        Any other port is used as given, so a non-standard setup can set its
        own port, but not port 23.
        """
        model = user_input[CONF_MODEL]
        use_remote = model in PRE_20X_MODELS
        user_input[CONF_PORT] = _effective_port(model, user_input[CONF_PORT])
        client = OppoClient(user_input[CONF_HOST], port=user_input[CONF_PORT], use_remote_framing=use_remote)
        try:
            if await client.connect() is not ConnectResult.FAILED:
                power_state = await client.query_power_status()
                if power_state != PowerState.UNKNOWN:
                    return {}
            return {"base": "cannot_connect"}
        except Exception:
            _LOGGER.exception("Unexpected exception during connection test")
            return {"base": "cannot_connect"}
        finally:
            # Always close the connection that the test opened.
            await client.disconnect()

    @staticmethod
    async def _async_validate_magnetar(user_input: dict[str, Any]) -> dict[str, str]:
        """Validate a Magnetar entry: require a MAC and confirm the port opens.

        Magnetar players answer commands with ``ack`` only - there is no query
        to confirm identity, so a successful TCP connection is the strongest
        check available. Port 23 (the Oppo default) means the Magnetar control
        port (8102). Any other port is used as given, so a non-standard setup
        can set its own port, but not port 23.
        """
        if parse_mac(user_input.get(CONF_MAC, "")) is None:
            return {CONF_MAC: "invalid_mac"}

        port = user_input[CONF_PORT] = _effective_port(MODEL_MAGNETAR, user_input[CONF_PORT])
        client = MagnetarClient(user_input[CONF_HOST], user_input[CONF_MAC], port=port)
        try:
            if await client.connect() is not ConnectResult.FAILED:
                return {}
            return {"base": "cannot_connect"}
        except Exception:
            _LOGGER.exception("Unexpected exception during connection test")
            return {"base": "cannot_connect"}
        finally:
            await client.disconnect()

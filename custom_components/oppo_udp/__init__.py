"""The Oppo/Magnetar integration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.const import Platform
from homeassistant.helpers import config_validation as cv

from .artwork import async_acquire_artwork_service, async_release_artwork_service
from .const import DOMAIN
from .discovery import async_start_oppo_discovery, start_magnetar_discovery

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import ConfigType

PLATFORMS: list[Platform] = [Platform.MEDIA_PLAYER]

# This integration has no YAML configuration - only config entries.
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)


async def async_setup(hass: HomeAssistant, _config: ConfigType) -> bool:
    """Set up the Oppo/Magnetar integration.

    Starts the legacy OREMOTE probe and the Magnetar probe once for the whole
    domain. Home Assistant calls this function when it first sets up a config
    entry of the domain, so the probes run only after one player is set up.
    Before that, only the SSDP matchers in manifest.json find players.
    """
    await async_start_oppo_discovery(hass)
    start_magnetar_discovery(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Blu-ray player from a config entry."""
    # One artwork service for all players keeps the MusicBrainz rate limit.
    async_acquire_artwork_service(hass, entry.entry_id)
    try:
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except BaseException:
        # Home Assistant does not unload an entry whose setup failed.
        async_release_artwork_service(hass, entry.entry_id)
        raise
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded:
        async_release_artwork_service(hass, entry.entry_id)
    return unloaded

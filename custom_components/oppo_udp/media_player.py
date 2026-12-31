"""Media player platform for Oppo/Magnetar Blu-ray Players."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, Any, override

from homeassistant.components.media_player import (
    ATTR_MEDIA_VOLUME_LEVEL,
    ATTR_MEDIA_VOLUME_MUTED,
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
    MediaType,
    RepeatMode as HARepeatMode,
)
from homeassistant.const import CONF_HOST, CONF_NAME, CONF_PORT
from homeassistant.core import CALLBACK_TYPE, HassJob, HomeAssistant, State, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_platform
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.util import dt as dt_util

from .artwork import async_get_artwork_service
from .const import (
    ARC_HDMI_OUT,
    ARC_HDMI_OUT_1,
    ARC_HDMI_OUT_2,
    BLU_RAY_PLAYER,
    COAXIAL,
    CONF_MAC,
    CONF_MODEL,
    DEFAULT_PORT,
    DOMAIN,
    HDMI_BACK,
    HDMI_FRONT,
    HDMI_IN,
    INPUT_SOURCES_BDP10X,
    INPUT_SOURCES_UDP203,
    INPUT_SOURCES_UDP205,
    MAGNETAR_MODELS,
    MAGNETAR_PORT,
    MODEL_BDP10X,
    MODEL_DEFAULT_PORTS,
    MODEL_UDP203,
    MODEL_UDP205,
    OPTICAL,
    PRE_20X_MODELS,
    SRC_RESP_ARC_HDMI_OUT,
    SRC_RESP_ARC_HDMI_OUT_1,
    SRC_RESP_ARC_HDMI_OUT_2,
    SRC_RESP_BD_PLAYER,
    SRC_RESP_COAXIAL,
    SRC_RESP_COAXIAL_IN,
    SRC_RESP_HDMI_BACK,
    SRC_RESP_HDMI_FRONT,
    SRC_RESP_HDMI_IN,
    SRC_RESP_OPTICAL,
    SRC_RESP_OPTICAL_IN,
    SRC_RESP_USB_AUDIO,
    SRC_RESP_USB_AUDIO_IN,
    USB_AUDIO,
)
from .magnetar_client import MagnetarClient, MagnetarPlayState, MagnetarPushEvent, MagnetarVolumeUpdate
from .oppo_client import OppoClient, PlaybackStatus, PowerState, RepeatMode
from .oppo_http_client import query_music_play_info
from .streaming_client import ConnectResult

_LOGGER = logging.getLogger(__name__)

# Player ACKs PON before it can reliably accept SVM. Wait this long after
# a power-on transition before sending the verbose-mode command.
_VERBOSE_MODE_POWER_ON_DELAY = 1.0

# How long to wait before retrying the control connection after a failure.
_RECONNECT_INTERVAL = 30

# Pre-20X players: how often to poll the state while the player sends no
# status updates.
_POLL_INTERVAL = 5

# Pre-20X players: wait between remote keys in the input source menu and
# after the last key.
_MENU_KEY_INTERVAL = 0.7

# Threshold to not query movie data if we most likely are in a title screen
# that doesn't allow for querying that info.
_SHORT_MOVE_THRESHOLD_SECONDS = 300

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping
    from datetime import datetime

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.helpers.entity_platform import AddEntitiesCallback

    from .artwork import AlbumArtworkService


@dataclass
class _Snapshot:
    """All entity state populated from the player."""

    power_state: PowerState = PowerState.UNKNOWN
    playback_status: PlaybackStatus = PlaybackStatus.UNKNOWN
    volume_level: float | None = None
    is_muted: bool = False
    media_title: str | None = None
    media_album: str | None = None
    media_artist: str | None = None
    media_position: int | None = None
    media_position_updated_at: datetime | None = None
    media_duration: int | None = None
    current_source: str | None = None
    disc_type: str | None = None
    audio_type: str | None = None
    subtitle_type: str | None = None
    aspect_ratio: str | None = None
    three_d: str | None = None
    hdr_status: str | None = None
    video_resolution: str | None = None
    repeat: HARepeatMode = HARepeatMode.OFF
    shuffle: bool = False


_OPPO_TO_HA_REPEAT: dict[RepeatMode, HARepeatMode] = {
    RepeatMode.OFF: HARepeatMode.OFF,
    RepeatMode.CHAPTER: HARepeatMode.ONE,
    RepeatMode.TITLE: HARepeatMode.ONE,
    RepeatMode.ALL: HARepeatMode.ALL,
    # Shuffle and Random are surfaced via the separate `shuffle` property.
    RepeatMode.SHUFFLE: HARepeatMode.OFF,
    RepeatMode.RANDOM: HARepeatMode.OFF,
}

_OPPO_SHUFFLE_MODES: frozenset[RepeatMode] = frozenset({RepeatMode.SHUFFLE, RepeatMode.RANDOM})

_QIS_REPLY_TO_SOURCE_NAME: dict[str, str] = {
    # UDP-20X
    SRC_RESP_BD_PLAYER: BLU_RAY_PLAYER,
    SRC_RESP_HDMI_IN: HDMI_IN,
    SRC_RESP_ARC_HDMI_OUT: ARC_HDMI_OUT,
    SRC_RESP_OPTICAL_IN: OPTICAL,
    SRC_RESP_COAXIAL_IN: COAXIAL,
    SRC_RESP_USB_AUDIO_IN: USB_AUDIO,
    # BDP-103/105
    SRC_RESP_HDMI_FRONT: HDMI_FRONT,
    SRC_RESP_HDMI_BACK: HDMI_BACK,
    SRC_RESP_ARC_HDMI_OUT_1: ARC_HDMI_OUT_1,
    SRC_RESP_ARC_HDMI_OUT_2: ARC_HDMI_OUT_2,
    SRC_RESP_OPTICAL: OPTICAL,
    SRC_RESP_COAXIAL: COAXIAL,
    SRC_RESP_USB_AUDIO: USB_AUDIO,
}

_ACTIVE_PLAYBACK = frozenset({PlaybackStatus.PLAY, PlaybackStatus.PAUSE})

_AUDIO_DISC_TYPES = frozenset({"cdda", "hdcd", "sacd", "dvd-audio"})
# Disc types that do not say which disc is in the player, for example after
# a failed QDT.
_UNKNOWN_DISC_TYPES: frozenset[str | None] = frozenset({None, "unknown", "unknown-disc"})

# Only the UDP-20X players expose the aspect-ratio, 3D, HDR and track-metadata
# queries (QAR/Q3D/QHS/QTN/QTA/QTP).
_FULL_METADATA_MODELS = frozenset({MODEL_UDP203, MODEL_UDP205})

# Magnetar push-state media types (see MagnetarPlayState), grouped for
# media_content_type. The exact <state> vocabulary is unconfirmed (no live
# device to check against), so only the common values are mapped; anything
# else leaves the previous playback status in place rather than guessing.
_MAGNETAR_AUDIO_MEDIA_TYPES = frozenset({"cd", "sacd", "audio"})
_MAGNETAR_VIDEO_MEDIA_TYPES = frozenset({"bd", "vcd", "dvd", "video"})
_MAGNETAR_STATE_TO_PLAYBACK = {
    "playing": PlaybackStatus.PLAY,
    "pause": PlaybackStatus.PAUSE,
    "stop": PlaybackStatus.STOP,
}


def _parse_hhmmss(time_str: str) -> int | None:
    """Parse HH:MM:SS to seconds."""
    parts = time_str.split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


class _ReconnectScheduler:
    """Connection scheduling shared by the Oppo and Magnetar entities.

    Every attempt to start the streaming session of an entity runs through
    this class: the first one (``run_now``) and each retry after a delay
    (``schedule``). Both entities reconnect the same way (wait, then retry if
    the streaming reader is still not running) but against a different client
    type, so this takes the check and the connect action as callbacks instead
    of depending on either entity.

    The check is on the reader, not on the socket: a command can open the
    socket again on its own, and that does not restart the streaming session.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        interval: float,
        is_streaming: Callable[[], bool],
        reconnect: Callable[[], Coroutine[Any, Any, None]],
        task_name: str,
    ) -> None:
        self._hass = hass
        self._interval = interval
        self._task_name = task_name
        self._is_streaming = is_streaming
        self._reconnect = reconnect
        self._unsub: CALLBACK_TYPE | None = None
        self._task: asyncio.Task[None] | None = None
        self._stopped = False

    def schedule(self) -> None:
        """Schedule a reconnection attempt, replacing any pending one. Does nothing after ``stop()``."""
        if self._stopped:
            return
        self._cancel_timer()
        self._unsub = async_call_later(self._hass, self._interval, HassJob(self._on_fire))

    async def stop(self) -> None:
        """Cancel any pending or running reconnection and ignore later schedules."""
        self._stopped = True
        self._cancel_timer()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            # ``_handle_done`` logs other errors.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    def _cancel_timer(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    @callback
    def run_now(self) -> None:
        """Start a connection attempt at once, unless one already runs or ``stop()`` was called."""
        if self._stopped or (self._task is not None and not self._task.done()):
            return
        self._cancel_timer()
        task = self._hass.async_create_background_task(self._reconnect(), self._task_name)
        task.add_done_callback(self._handle_done)
        self._task = task

    @callback
    def _on_fire(self, _now: datetime) -> None:
        self._unsub = None
        if self._stopped or self._is_streaming():
            return
        # A running attempt schedules the next retry itself when it ends.
        self.run_now()

    def _handle_done(self, task: asyncio.Task[None]) -> None:
        """Schedule a retry when an attempt ends without a running reader."""
        if task.cancelled():
            return
        if (exc := task.exception()) is not None:
            _LOGGER.error("Connection attempt %s failed", task.get_name(), exc_info=exc)
        if not self._is_streaming():
            self.schedule()


class _ArtworkFetcher:
    """Album-artwork fetch coordination shared by the Oppo and Magnetar entities.

    Both entities feed it the same three fields (artist/album/track) once
    they're known and get a resolved cover URL back; only how those fields
    are derived (and when it's worth trying at all) differs per entity, so
    that part stays in each entity's own ``_schedule_artwork_fetch``.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        service: AlbumArtworkService,
        host: str,
        on_update: Callable[[], None],
    ) -> None:
        self._hass = hass
        self._service = service
        self._host = host
        self._on_update = on_update
        self._task: asyncio.Task[None] | None = None
        self._last_key: tuple[str | None, ...] = ()
        self.image_url: str | None = None

    def schedule(self, artist: str | None, album: str | None, track: str | None, *, clear_without_key: bool) -> None:
        """Start a fetch if the artist/album/track key changed.

        Without an artist, or without both album and track, no cover can be
        found. Then the image is cleared when ``clear_without_key`` is True,
        and kept otherwise, for a player that can report a track before its
        metadata.
        """
        if not artist or (not album and not track):
            if clear_without_key:
                self.clear()
            return
        key: tuple[str | None, ...] = (artist, album) if album else (artist, None, track)
        if key == self._last_key:
            return
        self._last_key = key
        self.cancel()
        # A lookup waits for the MusicBrainz rate limit and can take long, so
        # Home Assistant must not wait for it, for example at startup.
        task = self._hass.async_create_background_task(
            self._fetch(artist, album, track),
            f"oppo_udp_artwork[{self._host}]",
        )
        task.add_done_callback(self._handle_done)
        self._task = task

    def cancel(self) -> None:
        """Cancel any pending fetch task."""
        task = self._task
        if task is not None and not task.done():
            task.cancel()
        self._task = None

    def reset(self) -> None:
        """Clear the resolved image and dedup key (e.g. on disconnect)."""
        self.cancel()
        self._last_key = ()
        self.image_url = None

    def clear(self) -> None:
        """Run ``reset`` and write the state when an image was shown."""
        shown = self.image_url is not None
        self.reset()
        if shown:
            self._on_update()

    async def close(self) -> None:
        """Cancel any in-flight fetch, clear the image and wait until the fetch ends."""
        task = self._task
        self.reset()
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _handle_done(self, task: asyncio.Task[None]) -> None:
        """Drain the fetch task's result to keep the loop quiet."""
        with contextlib.suppress(asyncio.CancelledError):
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                _LOGGER.debug("Artwork task raised for host %s", self._host, exc_info=exc)

    async def _fetch(self, artist: str, album: str | None, track: str | None) -> None:
        try:
            url = await self._service.get_cover_url(artist, album, track)
        except Exception:
            _LOGGER.debug("Error fetching artwork", exc_info=True)
            self._last_key = ()
            return
        self._task = None
        if url is None:
            # Ask the service again at the next track change of the same
            # album. Its cache answers a no-match without a request, and an
            # error is retried after the short error cache time.
            self._last_key = ()
        # A cache hit can end the fetch inside ``schedule``, while the caller
        # still changes the entity state. Write only when the image changed.
        if url == self.image_url:
            return
        self.image_url = url
        self._on_update()


PLAYBACK_TO_STATE = {
    PlaybackStatus.PLAY: MediaPlayerState.PLAYING,
    PlaybackStatus.PAUSE: MediaPlayerState.PAUSED,
    PlaybackStatus.STOP: MediaPlayerState.IDLE,
    PlaybackStatus.FAST_FORWARD: MediaPlayerState.PLAYING,
    PlaybackStatus.FAST_REWIND: MediaPlayerState.PLAYING,
    PlaybackStatus.SLOW_FORWARD: MediaPlayerState.PLAYING,
    PlaybackStatus.SLOW_REWIND: MediaPlayerState.PLAYING,
    PlaybackStatus.STEP: MediaPlayerState.PAUSED,
    PlaybackStatus.HOME_MENU: MediaPlayerState.IDLE,
    PlaybackStatus.MEDIA_CENTER: MediaPlayerState.IDLE,
    PlaybackStatus.SCREEN_SAVER: MediaPlayerState.IDLE,
    PlaybackStatus.DISC_MENU: MediaPlayerState.IDLE,
    PlaybackStatus.NO_DISC: MediaPlayerState.IDLE,
    PlaybackStatus.LOADING: MediaPlayerState.BUFFERING,
    PlaybackStatus.OPEN: MediaPlayerState.IDLE,
    PlaybackStatus.CLOSE: MediaPlayerState.IDLE,
    PlaybackStatus.SETUP: MediaPlayerState.IDLE,
}


_SERVICES_REGISTERED_KEY = f"{DOMAIN}_services_registered"


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Oppo/Magnetar media player from a config entry."""
    host = config_entry.data[CONF_HOST]
    model = config_entry.data.get(CONF_MODEL, "UDP-203")

    entity: MediaPlayerEntity
    if model in MAGNETAR_MODELS:
        name = config_entry.data.get(CONF_NAME, "Magnetar")
        port = config_entry.data.get(CONF_PORT, MAGNETAR_PORT)
        mac = config_entry.data[CONF_MAC]
        magnetar_client = MagnetarClient(host, mac, port=port)
        entity = MagnetarMediaPlayer(magnetar_client, name, model, config_entry.entry_id)
    else:
        name = config_entry.data.get(CONF_NAME, "Oppo UDP-20X")
        port = config_entry.data.get(CONF_PORT, MODEL_DEFAULT_PORTS.get(model, DEFAULT_PORT))
        client = OppoClient(host, port=port, use_remote_framing=model in PRE_20X_MODELS)
        entity = OppoUDPMediaPlayer(client, name, model, config_entry.entry_id)
    async_add_entities([entity])

    # Entity services are global to the integration. Register them only once
    # so a reload or a second config entry does not raise.
    if not hass.data.get(_SERVICES_REGISTERED_KEY):
        platform = entity_platform.async_get_current_platform()
        for service_name, method in _ENTITY_SERVICES:
            platform.async_register_entity_service(service_name, None, method)
        hass.data[_SERVICES_REGISTERED_KEY] = True


_ENTITY_SERVICES: tuple[tuple[str, str], ...] = (
    ("dimmer", "async_dimmer"),
    ("pure_audio_toggle", "async_pure_audio_toggle"),
    ("info_toggle", "async_info_toggle"),
    ("audio_language_toggle", "async_audio_language_toggle"),
    ("subtitle_toggle", "async_subtitle_toggle"),
    ("zoom", "async_zoom"),
    ("eject", "async_eject"),
    ("fast_forward", "async_fast_forward"),
    ("fast_reverse", "async_fast_reverse"),
    ("power_toggle", "async_power_toggle"),
)


class OppoUDPMediaPlayer(MediaPlayerEntity):
    """Representation of an Oppo/Magnetar media player."""

    _attr_has_entity_name = True
    _attr_media_image_remotely_accessible = True
    _attr_name = None
    _attr_should_poll = False
    _attr_translation_key = "oppo_udp"

    def __init__(
        self,
        client: OppoClient,
        name: str,
        model: str,
        entry_id: str,
    ) -> None:
        """Initialize the Oppo/Magnetar media player."""
        self._client = client
        self._name = name
        self._attr_unique_id = f"oppo_udp_{entry_id}"
        self._model = model
        self._entry_id = entry_id

        # All player-derived state lives in a single snapshot object so a
        # rebuild can atomically swap it out without leaving any field stale.
        self._snapshot = _Snapshot()
        self._reconnect_scheduler: _ReconnectScheduler | None = None
        self._rebuild_in_progress = False
        self._rebuild_pending = False
        # Title/chapter from the most recent @UTC frame, for detecting the
        # content change that warrants a metadata rebuild. Kept off ``_snapshot``
        # so a rebuild's atomic swap can't reset it - that would make the next
        # frame look like a change and trigger an endless rebuild loop. Reset
        # only on playback invalidation.
        self._last_progress_title: int | None = None
        self._last_progress_chapter: int | None = None
        # Pending verbose-mode task, kept so unload / a fresh power-on
        # transition can cancel the previous delayed SVM send.
        self._verbose_mode_task: asyncio.Task[None] | None = None
        # Set right before SVM is sent. Cleared by ``_cancel_verbose_mode_task``.
        self._verbose_mode_requested = False
        # Every task this entity starts, so removal can cancel them all.
        self._tasks: set[asyncio.Task[None]] = set()
        self._is_pre_20x = model in PRE_20X_MODELS
        # Pre-20X only: polls the state until the first status update arrives.
        self._poll_task: asyncio.Task[None] | None = None
        # Poll task that ends after its current rebuild or wait, after the first status update.
        self._poll_finishing_task: asyncio.Task[None] | None = None
        # Set when the first status update of this session arrives.
        self._status_seen = False
        # Set when the player did not answer SVL or SIS in this session.
        self._svl_ignored = False
        self._sis_ignored = False
        # Volume steps: the newest target, and whether a step loop runs.
        self._volume_target: int | None = None
        self._volume_stepping = False
        # Serializes volume step loops and input menu key sequences.
        self._keys_lock = asyncio.Lock()

        # Album artwork - fetched async from MusicBrainz/Cover Art Archive,
        # only for models that expose track metadata (UDP-20X, and pre-20X
        # through HTTP port 436).
        self._artwork: _ArtworkFetcher | None = None

        # Input sources per model. BDP-83/93/95 have no input-source control, so
        # they get an empty map and SELECT_SOURCE is not advertised.
        source_maps: dict[str, dict[str, int]] = {
            MODEL_UDP205: INPUT_SOURCES_UDP205,
            MODEL_UDP203: INPUT_SOURCES_UDP203,
            MODEL_BDP10X: INPUT_SOURCES_BDP10X,
        }
        self._source_map = source_maps.get(model, {})
        self._source_list = list(self._source_map.keys())
        # Only UDP-20X players support the aspect-ratio/3D/HDR/track-metadata
        self._supports_full_metadata = model in _FULL_METADATA_MODELS
        # Pre-20X players expose track title/album/artist via their own
        # HTTP-436 JSON API instead (no equivalent telnet query exists).
        self._supports_http_metadata = self._is_pre_20x

    @property
    @override
    def device_info(self) -> DeviceInfo | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return device info."""
        return DeviceInfo(
            identifiers={(DOMAIN, self._client.host)},
            name=self._name,
            manufacturer="Oppo Digital",
            model=self._model,
        )

    @property
    @override
    def supported_features(self) -> MediaPlayerEntityFeature:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the supported features."""
        features = (
            MediaPlayerEntityFeature.TURN_ON
            | MediaPlayerEntityFeature.TURN_OFF
            | MediaPlayerEntityFeature.PLAY
            | MediaPlayerEntityFeature.PAUSE
            | MediaPlayerEntityFeature.STOP
            | MediaPlayerEntityFeature.NEXT_TRACK
            | MediaPlayerEntityFeature.PREVIOUS_TRACK
            | MediaPlayerEntityFeature.VOLUME_SET
            | MediaPlayerEntityFeature.VOLUME_STEP
            | MediaPlayerEntityFeature.VOLUME_MUTE
            | MediaPlayerEntityFeature.REPEAT_SET
            | MediaPlayerEntityFeature.SHUFFLE_SET
        )
        # BDP-83/93/95 have no input-source control.
        if self._source_map:
            features |= MediaPlayerEntityFeature.SELECT_SOURCE
        return features

    @property
    @override
    def available(self) -> bool:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return if the entity is currently available."""
        return self._client.streaming

    @property
    @override
    def state(self) -> MediaPlayerState | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the state of the player."""
        if self._snapshot.power_state == PowerState.OFF:
            return MediaPlayerState.OFF
        if self._snapshot.power_state == PowerState.UNKNOWN:
            return None
        return PLAYBACK_TO_STATE.get(self._snapshot.playback_status, MediaPlayerState.IDLE)

    @property
    @override
    def volume_level(self) -> float | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return volume level (0..1)."""
        return self._snapshot.volume_level

    @property
    @override
    def is_volume_muted(self) -> bool:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return True if volume is muted."""
        return self._snapshot.is_muted

    @property
    @override
    def media_title(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media title."""
        return self._snapshot.media_title

    @property
    @override
    def media_album_name(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media album."""
        return self._snapshot.media_album

    @property
    @override
    def media_artist(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media artist."""
        return self._snapshot.media_artist

    @property
    @override
    def media_image_url(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return album art URL fetched from Cover Art Archive."""
        return self._artwork.image_url if self._artwork else None

    @property
    @override
    def media_position(self) -> int | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media position in seconds."""
        return self._snapshot.media_position

    @property
    @override
    def media_position_updated_at(self) -> datetime | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return when media_position was last updated."""
        return self._snapshot.media_position_updated_at

    @property
    @override
    def media_duration(self) -> int | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media duration in seconds."""
        return self._snapshot.media_duration

    @property
    @override
    def media_content_type(self) -> MediaType | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the content type."""
        if self._snapshot.disc_type in _AUDIO_DISC_TYPES:
            return MediaType.MUSIC
        if self._snapshot.disc_type in ("bd-mv", "dvd-video", "uhbd", "data-disc"):
            return MediaType.VIDEO
        return None

    @property
    @override
    def source(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return current source."""
        return self._snapshot.current_source

    @property
    @override
    def source_list(self) -> list[str]:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the available sources."""
        return self._source_list

    @property
    @override
    def repeat(self) -> HARepeatMode | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return current repeat mode."""
        return self._snapshot.repeat

    @property
    @override
    def shuffle(self) -> bool | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return True when shuffle/random playback is active."""
        return self._snapshot.shuffle

    @property
    @override
    def extra_state_attributes(self) -> Mapping[str, Any] | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return extra state attributes."""
        attrs: dict[str, str] = {}
        if self._snapshot.disc_type:
            attrs["disc_type"] = self._snapshot.disc_type
        if self._snapshot.audio_type:
            attrs["audio_type"] = self._snapshot.audio_type
        if self._snapshot.subtitle_type:
            attrs["subtitle_type"] = self._snapshot.subtitle_type
        if self._snapshot.aspect_ratio:
            attrs["aspect_ratio"] = self._snapshot.aspect_ratio
        if self._snapshot.three_d:
            attrs["three_d"] = self._snapshot.three_d
        if self._snapshot.hdr_status:
            attrs["hdr_status"] = self._snapshot.hdr_status
        if self._snapshot.video_resolution:
            attrs["video_resolution"] = self._snapshot.video_resolution
        return attrs

    @override
    async def async_added_to_hass(self) -> None:
        """Run when entity is added to hass."""
        await super().async_added_to_hass()
        # Home Assistant can add the same entity again after removing it.
        self._client.reopen()
        self._reconnect_scheduler = _ReconnectScheduler(
            self.hass,
            interval=_RECONNECT_INTERVAL,
            is_streaming=lambda: self._client.streaming,
            reconnect=self._connect_and_stream,
            task_name=f"oppo_udp_reconnect[{self._client.host}]",
        )
        if (self._supports_full_metadata or self._supports_http_metadata) and (
            artwork_service := async_get_artwork_service(self.hass)
        ) is not None:
            self._artwork = _ArtworkFetcher(self.hass, artwork_service, self._client.host, self.async_write_ha_state)
        self._reconnect_scheduler.run_now()

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Run when entity is removed from hass."""
        if self._reconnect_scheduler is not None:
            await self._reconnect_scheduler.stop()
        # Disconnect before cancelling the tasks: no new events arrive, and
        # commands of running tasks fail at once.
        await self._client.disconnect()
        self._verbose_mode_task = None
        self._rebuild_in_progress = False
        self._rebuild_pending = False
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._artwork is not None:
            await self._artwork.close()
        # The entity object can be added again, so start that from a clean state.
        self._reset_session_state()

    async def _connect_and_stream(self) -> None:
        """Connect and start streaming updates. The scheduler retries if no reader runs at the end."""
        if await self._client.connect() is ConnectResult.FAILED:
            return

        # Query initial state
        await self._fetch_initial_state()
        if not self._client.connected:
            return
        self._status_seen = False
        self._svl_ignored = False
        self._sis_ignored = False
        # Start the reader / dispatcher so streaming events can be received
        # even before we send the SVM command.
        await self._client.start_streaming(
            self._on_streaming_event,
            on_disconnect=self._handle_disconnect,
        )
        # Availability follows the reader, so write the state after the start attempt.
        self.async_write_ha_state()
        # Verbose mode only makes sense to send while the player is on. If
        # it's off now, the UPW=on status update, a polled power-on, turn on
        # or power toggle sends SVM 3. If verbose mode was set in an earlier
        # session, the player keeps it across power cycles and sends status
        # updates again.
        #
        # `_fetch_initial_state` swallows errors without resetting the
        # snapshot, so a transient failure can leave `power_state` at any
        # stale value (UNKNOWN on first connect, OFF/etc. on later
        # reconnects). Whenever we cannot confirm ON, re-query once so we
        # don't skip the verbose-mode bootstrap and end up with no streaming
        # events to recover.
        if self._snapshot.power_state != PowerState.ON:
            try:
                fresh_power = await self._client.query_power_status()
            except Exception:
                _LOGGER.debug("Power status re-query failed", exc_info=True)
            else:
                self._snapshot.power_state = fresh_power
                self.async_write_ha_state()
        if not self._client.streaming:
            return
        if self._is_pre_20x and not self._status_seen:
            self._start_poll()
        if self._snapshot.power_state == PowerState.ON:
            self._schedule_ensure_verbose_mode()
        else:
            # Cannot confirm ON - make sure no leftover task from an earlier
            # cycle keeps sleeping toward a now-pointless SVM send.
            self._cancel_verbose_mode_task()

    async def _fetch_initial_state(self) -> None:
        """Fetch a full snapshot from the player after connecting."""
        try:
            self._snapshot = await self._build_snapshot()
        except Exception:
            _LOGGER.debug("Error fetching initial state", exc_info=True)
        self.async_write_ha_state()
        # A polled rebuild with no change does not schedule a fetch, so a
        # pre-20X player gets its first cover here.
        self._schedule_artwork_fetch()

    async def _build_snapshot(self) -> _Snapshot:
        """Build a fresh snapshot by querying the player.

        Constructs a new ``_Snapshot`` locally and only assigns into it.
        Callers swap the returned snapshot in atomically so any field the
        rebuild does not populate is reset to its dataclass default - no
        stale carry-over from the previous snapshot.
        """
        snapshot = _Snapshot()
        snapshot.power_state = await self._client.query_power_status()
        if snapshot.power_state == PowerState.ON:
            await self._populate_powered_on(snapshot)
        return snapshot

    async def _populate_powered_on(self, snapshot: _Snapshot) -> None:
        """Populate the supplied snapshot with the player's current state."""
        snapshot.playback_status = await self._client.query_playback_status()

        volume, muted = await self._client.query_volume()
        snapshot.is_muted = muted
        if volume is not None:
            snapshot.volume_level = volume / 100.0

        # BDP-83/93/95 have no input-source query (QIS). Skip it so we don't
        # send an unsupported command that the player may not answer (which
        # would stall the rebuild until the command times out).
        if self._source_map:
            _, raw = await self._client.query_input_source()
            if raw:
                snapshot.current_source = self._map_input_source_response(raw)

        snapshot.disc_type = (await self._client.query_disc_type()).value

        # HDMI output resolution is reported by the player whenever it is on,
        # not just during active playback.
        snapshot.video_resolution = await self._client.query_hdmi_resolution()

        # Only poll active playback details (and repeat/HDR) if actually
        # playing/paused with a known disc type - querying repeat or playback
        # sensors at the home menu can return stale or error responses.
        if snapshot.playback_status in (
            PlaybackStatus.PLAY,
            PlaybackStatus.PAUSE,
        ) and snapshot.disc_type not in ("unknown", "unknown-disc", "data-disc"):
            await self._populate_active_playback(snapshot)

    async def _populate_active_playback(self, snapshot: _Snapshot) -> None:
        """Populate fields only available during active playback."""
        is_movie = snapshot.disc_type in ("bd-mv", "dvd-video", "uhbd")

        # Repeat / shuffle are only meaningful with active playback.
        # Oppo reports them in the same query - Shuffle/Random surface
        # as ``shuffle=True`` with repeat falling back to OFF.
        repeat_mode = await self._client.query_repeat_mode()
        snapshot.repeat = _OPPO_TO_HA_REPEAT.get(repeat_mode, HARepeatMode.OFF)
        snapshot.shuffle = repeat_mode in _OPPO_SHUFFLE_MODES

        # For movie discs use total elapsed/remaining (QEL/QRE) which matches
        # the streaming @UTC time code (E/R) and reports full movie progress.
        # For audio discs use track elapsed/remaining (QTE/QTR).
        if is_movie:
            elapsed = await self._client.query_total_elapsed_time()
            remaining = await self._client.query_total_remaining_time()
        else:
            elapsed = await self._client.query_track_elapsed_time()
            remaining = await self._client.query_track_remaining_time()
        if elapsed is not None:
            self._set_media_position(snapshot, elapsed)
        if elapsed is not None and remaining is not None:
            snapshot.media_duration = elapsed + remaining

        # If elapsed is 0, we're likely at a title/menu screen - querying
        # further details can produce errors and lock up the player.
        if not elapsed or not remaining:
            return

        # Track metadata (only available/relevant for audio discs). UDP-20X
        # players expose QTN/QTA/QTP over telnet; pre-20X players have no
        # telnet equivalent, but expose the same info via their own HTTP-436
        # JSON API (id3info in /getmusicplayinfo).
        if not is_movie and self._supports_full_metadata:
            snapshot.media_title = await self._client.query_track_name()
            snapshot.media_album = await self._client.query_track_album()
            snapshot.media_artist = await self._client.query_track_performer()
        elif not is_movie and self._supports_http_metadata:
            info = await query_music_play_info(self.hass, self._client.host)
            if info is not None:
                snapshot.media_title = info.title
                snapshot.media_album = info.album
                snapshot.media_artist = info.artist

        # Audio type (always available during active playback)
        snapshot.audio_type = await self._client.query_audio_type()

        # Movies shorter than 300s are most likely a title screen. Avoid
        # querying subtitle/aspect-ratio/3D/HDR info as it could lock up the
        # player if it's not in a state where that info is available.
        short_movie = (
            is_movie and (duration := snapshot.media_duration) is not None and duration < _SHORT_MOVE_THRESHOLD_SECONDS
        )

        if not is_movie:
            return

        if short_movie:
            return

        # Subtitle info (only relevant for video discs)
        snapshot.subtitle_type = await self._client.query_subtitle_type()

        # Video-only attributes (aspect ratio / 3D / HDR) are UDP-20X only - a
        # snapshot rebuild fully refreshes them instead of relying on the next
        # streaming event.
        if not self._supports_full_metadata:
            return

        snapshot.aspect_ratio = await self._client.query_aspect_ratio()
        # 3D is only meaningful on Blu-Ray movie discs.
        if snapshot.disc_type == "bd-mv":
            snapshot.three_d = await self._client.query_three_d_status()
        # HDR is only meaningful on Ultra HD Blu-Ray discs.
        if snapshot.disc_type == "uhbd":
            snapshot.hdr_status = await self._client.query_hdr_status()

    @callback
    def _handle_disconnect(self) -> None:
        """Handle connection loss - mark unavailable and schedule reconnect."""
        self._reset_session_state()
        self.async_write_ha_state()
        if self._reconnect_scheduler is not None:
            self._reconnect_scheduler.schedule()

    def _reset_session_state(self) -> None:
        """Drop all state of the current session. Used on connection loss and on removal."""
        # Disconnect invalidates any in-flight delayed SVM send - drop it so
        # it can't fire against a freshly reconnected (and possibly off)
        # player.
        self._cancel_verbose_mode_task()
        # Drop the whole snapshot so HA does not show stale media data while
        # we are disconnected, and re-arm the @UTC progress cursor. Reconnect
        # rebuilds via `_fetch_initial_state`, but that swallows errors - if it
        # fails, the snapshot stays empty and a stale cursor would let the first
        # post-reconnect time-code frame look "unchanged" and skip the rebuild,
        # leaving metadata empty until some other invalidating event.
        self._snapshot = _Snapshot()
        self._reset_progress_cursor()
        self._stop_poll()
        self._rebuild_pending = False
        self._status_seen = False
        self._svl_ignored = False
        self._sis_ignored = False

    def _start_poll(self) -> None:
        """Start polling the state, replacing any running poll."""
        self._stop_poll()
        self._poll_task = self._create_task(self._poll_state(), "oppo_udp_poll_state", background=True)

    def _stop_poll(self) -> None:
        """Cancel the poll tasks at once."""
        for task in (self._poll_task, self._poll_finishing_task):
            if task is not None and not task.done():
                task.cancel()
        self._poll_task = None
        self._poll_finishing_task = None

    def _finish_poll(self) -> None:
        """Let the poll end by itself: after the rebuild that runs now, or after its current wait.

        A pending rebuild still runs.
        """
        if self._poll_task is not None:
            self._poll_finishing_task = self._poll_task
            self._poll_task = None

    async def _poll_state(self) -> None:
        """Rebuild the snapshot at a fixed interval.

        Some pre-20X firmware ignores ``SVM`` and sends no status updates.
        The loop ends when ``_poll_task`` no longer points to it or the reader
        stops. A rebuild that already runs is finished first.
        """
        # Home Assistant starts tasks eagerly, so ``_poll_task`` is set only
        # after the first await. Check it after the sleep.
        this_task = asyncio.current_task()
        while True:
            await asyncio.sleep(_POLL_INTERVAL)
            if self._poll_task is not this_task or not self._client.streaming:
                return
            if not self._can_run_polled_rebuild():
                continue
            await self._run_polled_rebuild()
            if self._poll_task is not this_task:
                return

    def _can_run_polled_rebuild(self) -> bool:
        """Return True when the poll runs and no rebuild, step loop or key sequence runs.

        Commands of a key sequence or a step loop would drop the result.
        """
        return (
            self._poll_task is not None
            and not self._poll_task.done()
            and not self._rebuild_in_progress
            and not self._volume_stepping
            and not self._keys_lock.locked()
        )

    async def _read_state_after_power_on(self) -> None:
        """Read the state once after a power-on when ``_can_run_polled_rebuild()`` allows it.

        A command right after the power-on then sees the player as on. The
        read runs in its own task, so a cancel of the service call does not
        stop the rebuild and lose a rebuild that a status update requested.
        """
        if self._can_run_polled_rebuild():
            task = self._create_task(self._run_polled_rebuild(), "oppo_udp_read_after_power_on")
            await asyncio.shield(task)

    async def _run_polled_rebuild(self) -> None:
        """Run one polled rebuild. The caller checks that no rebuild runs."""
        self._rebuild_in_progress = True
        try:
            await self._rebuild_snapshot(polled=True)
        except Exception:
            _LOGGER.debug("Error in polled rebuild", exc_info=True)

    @callback
    def _on_streaming_event(self, event: tuple[str, str]) -> None:
        """Let the poll end on the first status update, then handle the event."""
        # "unknown" also covers command replies that arrive after their timeout.
        if not self._status_seen and event[0] != "unknown":
            self._status_seen = True
            if self._poll_task is not None:
                _LOGGER.debug("Status updates received, stop polling")
                self._finish_poll()
        self._handle_streaming_event(event)

    @callback
    def _handle_streaming_event(self, event: tuple[str, str]) -> None:
        """Handle a streaming event from the player."""
        event_type = event[0]

        if event_type == "power":
            if event[1] == "on":
                # Reset every field so any leftover from before the power
                # cycle is gone while the rebuild runs. Write immediately so
                # the UI reflects ON without waiting for the rebuild to land.
                self._snapshot = _Snapshot(power_state=PowerState.ON)
                self._reset_progress_cursor()
                self.async_write_ha_state()
                # The player only reliably accepts SVM while on. Catch the case where
                # it was powered up externally and verbose mode might have been reverted.
                self._schedule_ensure_verbose_mode()
                self._schedule_rebuild_snapshot()
                return
            self._snapshot = _Snapshot(power_state=PowerState.OFF)
            self._apply_power_off()

        elif event_type == "playback":
            prev_status = self._snapshot.playback_status
            self._snapshot.playback_status = self._streaming_playback_to_enum(event[1])
            # Transition from non-active to active playback - full rebuild
            was_active = prev_status in (PlaybackStatus.PLAY, PlaybackStatus.PAUSE)
            is_active = self._snapshot.playback_status in (
                PlaybackStatus.PLAY,
                PlaybackStatus.PAUSE,
            )
            if is_active and not was_active:
                # Push play/pause state immediately; rebuild fills in metadata.
                self.async_write_ha_state()
                self._schedule_rebuild_snapshot()
                return
            if not is_active:
                self._clear_playback_metadata()

        elif event_type == "volume":
            if event[1] == "mute":
                self._snapshot.is_muted = True
            else:
                self._snapshot.is_muted = False
                with contextlib.suppress(ValueError):
                    self._snapshot.volume_level = int(event[1]) / 100.0

        elif event_type == "disc_type":
            self._snapshot.disc_type = event[1]
            # Disc change invalidates everything tied to the previous disc:
            # playback metadata (title/album/artist, audio/subtitle types,
            # repeat/shuffle/HDR, position/duration) and video pipeline
            # attributes. Preserve playback_status - its own streaming event
            # will deliver the new value.
            self._handle_invalidating_change()
            return

        elif event_type == "input_source":
            self._snapshot.current_source = self._map_input_source_response(event[1])
            # Source change can invalidate the entire playback domain -
            # same scope as a disc change.
            self._handle_invalidating_change()
            return

        elif event_type == "audio_type":
            self._snapshot.audio_type = event[1]

        elif event_type == "subtitle_type":
            self._snapshot.subtitle_type = event[1]

        elif event_type == "aspect_ratio":
            self._snapshot.aspect_ratio = event[1].lower()

        elif event_type == "three_d":
            self._snapshot.three_d = event[1]

        elif event_type == "video_resolution":
            self._snapshot.video_resolution = event[1]
            # Player can renegotiate HDMI mid-playback (HDR↔SDR, Dolby Vision
            # fallback). Re-query HDR while a UHD disc is actively playing.
            if self._is_uhd_active_playback():
                self._create_task(self._refresh_hdr(), "oppo_udp_refresh_hdr")

        elif event_type == "time_code":
            self._handle_time_code_event(event[1])
            return  # _handle_time_code_event calls async_write_ha_state if needed

        self.async_write_ha_state()

    @staticmethod
    def _is_active_playback(snapshot: _Snapshot) -> bool:
        """True when the player is on and playing or paused."""
        return snapshot.power_state == PowerState.ON and snapshot.playback_status in _ACTIVE_PLAYBACK

    def _is_uhd_active_playback(self) -> bool:
        """True when a UHD Blu-Ray is actively playing/paused past the title screen.

        Movies shorter than 300s are most likely a title screen - avoid
        querying HDR status as it could lock up the player if it's not in a
        state where that info is available.
        """
        duration = self._snapshot.media_duration
        return (
            self._snapshot.disc_type == "uhbd"
            and self._snapshot.playback_status in (PlaybackStatus.PLAY, PlaybackStatus.PAUSE)
            and duration is not None
            and duration >= _SHORT_MOVE_THRESHOLD_SECONDS
        )

    def _schedule_ensure_verbose_mode(self) -> None:
        """Schedule the delayed SVM send, replacing any pending one.

        Multiple power-on signals can arrive back-to-back (initial
        connect, UPW=on streaming event, a polled power-on, an explicit
        ``turn_on`` or power toggle). Cancel any in-flight verbose-mode task before
        starting a new one so we never end up with two delayed SVM sends
        racing.
        """
        self._cancel_verbose_mode_task()
        task = self._create_task(self._ensure_verbose_mode(), "oppo_udp_ensure_verbose_mode")
        # Consume the task result so a cancellation (or any stray exception
        # that escaped the body) does not surface as
        # "Task exception was never retrieved" in the event loop logs.
        task.add_done_callback(self._handle_verbose_mode_task_done)
        self._verbose_mode_task = task

    def _create_task(
        self, coro: Coroutine[Any, Any, None], name: str, *, background: bool = False
    ) -> asyncio.Task[None]:
        """Start a task that removal cancels.

        Use ``background`` for a task that can run for a long time. Home
        Assistant does not wait for background tasks, for example at startup,
        and cancels them when it stops.
        """
        full_name = f"{name}[{self._client.host}]"
        task = (
            self.hass.async_create_background_task(coro, full_name)
            if background
            else self.hass.async_create_task(coro, name=full_name)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _cancel_verbose_mode_task(self) -> None:
        """Cancel any pending verbose-mode task.

        The task drains itself via ``_handle_verbose_mode_task_done`` once
        cancellation lands, so callers in sync contexts don't need to await
        it. ``async_will_remove_from_hass`` awaits it with all other entity
        tasks. Clears ``_verbose_mode_requested``, so the next power-on
        sends SVM again.
        """
        self._verbose_mode_requested = False
        task = self._verbose_mode_task
        if task is not None and not task.done():
            task.cancel()
        self._verbose_mode_task = None

    def _handle_verbose_mode_task_done(self, task: asyncio.Task[None]) -> None:
        """Drain the verbose-mode task's result to keep the loop quiet."""
        with contextlib.suppress(asyncio.CancelledError):
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                _LOGGER.debug("Verbose-mode task raised for host %s", self._client.host, exc_info=exc)

    def _schedule_artwork_fetch(self) -> None:
        """Start an artwork fetch if the track changed and the model supports it.

        A known disc type that is not an audio disc clears the image. An
        unknown disc type, for example after a failed QDT, keeps it. A track
        without metadata keeps it too: a rebuild at the start of a CD track
        can read the track before its metadata.
        """
        if self._artwork is None:
            return
        snap = self._snapshot
        if snap.disc_type not in _AUDIO_DISC_TYPES:
            if snap.disc_type not in _UNKNOWN_DISC_TYPES:
                self._artwork.clear()
            return
        self._artwork.schedule(snap.media_artist, snap.media_album, snap.media_title, clear_without_key=False)

    async def _ensure_verbose_mode(self) -> None:
        """Send ``SVM 3`` to enable detailed streaming updates.

        Only safe to call while the player is on - the player ignores ``SVM``
        when powered off and ``QVM`` cannot be relied on to report the
        retained mode either. Sending the command immediately after a PON
        ACK is too aggressive: the player needs a moment after power-on
        before it will reliably honor SVM 3, so we wait first. Failures are
        logged at debug level and otherwise swallowed: the next power-on /
        turn-on event will retry.
        """
        try:
            await asyncio.sleep(_VERBOSE_MODE_POWER_ON_DELAY)
            # Recheck after the wait - if the player went off again during
            # the delay, skip the SVM send.
            if self._snapshot.power_state == PowerState.ON:
                self._verbose_mode_requested = True
                if not await self._client.set_verbose_mode(3):
                    _LOGGER.debug("Failed to enable verbose mode")
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOGGER.debug("Error enabling verbose mode", exc_info=True)

    async def _refresh_hdr(self) -> None:
        """Query HDR status and update the snapshot in place."""
        try:
            self._snapshot.hdr_status = await self._client.query_hdr_status()
        except Exception:
            _LOGGER.debug("Error refreshing HDR status", exc_info=True)
            return
        self.async_write_ha_state()

    def _handle_invalidating_change(self) -> None:
        """Apply the common cleanup for disc/input-source streaming events.

        Drops stale playback metadata and video attributes immediately so the
        UI doesn't keep showing old values while the async rebuild runs.
        """
        self._clear_playback_metadata()
        self._clear_video_state()
        self.async_write_ha_state()
        self._schedule_rebuild_snapshot()

    def _schedule_rebuild_snapshot(self) -> None:
        """Schedule a rebuild task, coalescing concurrent requests.

        A request that arrives while a rebuild is in flight is not dropped -
        it sets a pending flag, and one additional rebuild is run when the
        current rebuild finishes so any state-invalidating event observed
        mid-rebuild is still reflected in the final snapshot.
        """
        if self._rebuild_in_progress:
            self._rebuild_pending = True
            return
        self._rebuild_in_progress = True
        self._create_task(self._rebuild_snapshot(), "oppo_udp_rebuild_snapshot")

    def _handle_time_code_event(self, value: str) -> None:
        """Handle a streaming time code event: ``<title> <chapter> <type> HH:MM:SS``.

        Applies the position from the stream, triggering a full metadata rebuild
        when the title (or, on audio discs, the track) changes.
        """
        parts = value.split()
        if len(parts) < 4:
            return

        # Title is the content-change key; the chapter only matters on audio
        # discs (where it is the track number - the title stays 001). Parse them
        # independently so a malformed chapter can't suppress title-change
        # detection. Both are digit strings per the protocol.
        title = int(parts[0]) if parts[0].isdigit() else None
        chapter = int(parts[1]) if parts[1].isdigit() else None
        if title is not None:
            # Video chapters increment routinely and their metadata has its own
            # events, so only a title change (or an audio track change) rebuilds.
            is_audio = self._snapshot.disc_type in _AUDIO_DISC_TYPES
            chapter_changed = is_audio and chapter is not None and chapter != self._last_progress_chapter
            if title != self._last_progress_title or chapter_changed:
                self._last_progress_title = title
                if chapter is not None:
                    self._last_progress_chapter = chapter
                # Apply the current sample immediately to avoid a visible
                # position freeze/jump while waiting for the rebuild.
                self._parse_time_code_event(value)
                self.async_write_ha_state()
                self._schedule_rebuild_snapshot()
                return

        # No content change - apply the frame, writing state only if the
        # position or duration moved.
        if self._parse_time_code_event(value):
            self.async_write_ha_state()

    def _clear_playback_metadata(self) -> None:
        """Clear fields tied to the currently-playing content.

        Shared by playback-stop, disc-change and input-source-change handlers -
        all three invalidate position, track metadata, repeat/shuffle and HDR.
        ``playback_status`` is intentionally preserved: callers either keep the
        streaming-supplied value or leave the previous one in place. Video
        attributes (aspect ratio / 3D / HDMI resolution) are cleared by
        ``_clear_video_state`` on the disc/source paths only - the player
        keeps reporting them across playback-active transitions.
        """
        self._snapshot.media_position = None
        self._snapshot.media_position_updated_at = None
        self._snapshot.media_duration = None
        self._snapshot.media_title = None
        self._snapshot.media_album = None
        self._snapshot.media_artist = None
        self._snapshot.audio_type = None
        self._snapshot.subtitle_type = None
        self._snapshot.repeat = HARepeatMode.OFF
        self._snapshot.shuffle = False
        self._snapshot.hdr_status = None
        # Playback domain invalidated - re-arm the @UTC change detector so the
        # next time-code event rebuilds against fresh metadata.
        self._reset_progress_cursor()
        if self._artwork is not None:
            self._artwork.reset()

    def _reset_progress_cursor(self) -> None:
        """Re-arm the streaming @UTC title/chapter change detector."""
        self._last_progress_title = None
        self._last_progress_chapter = None

    def _clear_video_state(self) -> None:
        """Clear video-only attributes (aspect ratio, 3D, HDR, HDMI resolution)."""
        self._snapshot.aspect_ratio = None
        self._snapshot.three_d = None
        self._snapshot.hdr_status = None
        self._snapshot.video_resolution = None

    def _streaming_event_invalidated_rebuild(self, new_snapshot: _Snapshot) -> bool:
        """Return True if a streaming event made the rebuild result stale.

        Streaming events mutate ``self._snapshot`` in place while the async
        rebuild is in flight. If the rebuild was building a powered-on
        snapshot but the player flipped to OFF (or the connection dropped
        and ``_handle_disconnect`` reset everything) we must not overwrite
        that more recent state with the stale rebuild.
        """
        current = self._snapshot.power_state
        return current != new_snapshot.power_state and current in (PowerState.OFF, PowerState.UNKNOWN)

    async def _rebuild_snapshot(self, *, polled: bool = False) -> None:
        """Re-poll all state from the player and swap snapshots atomically.

        Args:
            polled: True for a polled rebuild (``_run_polled_rebuild``). The result is then
                not checked with ``_streaming_event_invalidated_rebuild``. It
                is dropped when the snapshot was replaced, a status update
                arrived or a control command was requested while it was built, or
                when nothing changed or the power state is unknown. After the
                swap, ``_apply_polled_transition`` runs.
        """
        old_snapshot = self._snapshot
        status_seen = self._status_seen
        control_count = self._client.control_count
        new_snapshot: _Snapshot | None = None
        try:
            new_snapshot = await self._build_snapshot()
        except Exception:
            _LOGGER.debug("Error rebuilding snapshot", exc_info=True)
        finally:
            self._rebuild_in_progress = False

        # If an invalidating streaming event arrived during the rebuild, the
        # result we just built is already stale - skip the swap entirely and
        # let the follow-up rebuild produce the snapshot that gets applied.
        if self._rebuild_pending:
            self._rebuild_pending = False
            self._schedule_rebuild_snapshot()
            return

        if new_snapshot is None:
            return
        # QVL reports no level while muted. Keep the last known level.
        if new_snapshot.is_muted and new_snapshot.volume_level is None:
            new_snapshot.volume_level = self._snapshot.volume_level
        if polled:
            # A power-off command, a power status update or a disconnect
            # replaces the snapshot. Other status updates and command results
            # change it in place, so the result would overwrite newer values.
            if (
                self._snapshot is not old_snapshot
                or self._status_seen != status_seen
                or self._client.control_count != control_count
                # A failed QPW gives an almost empty snapshot.
                or new_snapshot.power_state == PowerState.UNKNOWN
            ):
                return
            # Keep the time stamp when the position did not move, so a paused
            # player does not change the state at each poll.
            if (
                new_snapshot.media_position is not None
                and new_snapshot.media_position == old_snapshot.media_position
                and old_snapshot.media_position_updated_at is not None
            ):
                new_snapshot.media_position_updated_at = old_snapshot.media_position_updated_at
            if new_snapshot == old_snapshot:
                return
        elif self._streaming_event_invalidated_rebuild(new_snapshot):
            return
        # Atomic swap - any field the rebuild didn't populate falls back to
        # its dataclass default, so no stale value can survive. Kept values:
        # the volume level while muted and, for polls, the time stamp of a
        # position that did not move.
        self._snapshot = new_snapshot
        if polled:
            self._apply_polled_transition(old_snapshot, new_snapshot)
        self.async_write_ha_state()
        self._schedule_artwork_fetch()

    def _apply_power_off(self) -> None:
        """Run the side effects of a power-off.

        Cancels the delayed SVM send, so it does not go to a player that is
        off, and resets the progress cursor and the album art.
        """
        self._cancel_verbose_mode_task()
        self._reset_progress_cursor()
        if self._artwork is not None:
            self._artwork.reset()

    def _apply_polled_transition(self, old: _Snapshot, new: _Snapshot) -> None:
        """Run the side effects of the status updates that a polled change replaces.

        All transition side effects of a polled swap are here. Each one names the
        status update in ``_handle_streaming_event`` that does the same.
        """
        if old.power_state != PowerState.ON and new.power_state == PowerState.ON:
            # "power" on: progress cursor reset and SVM. SVM only once per
            # power-on, because firmware that ignores it blocks commands for
            # the reply timeout.
            self._reset_progress_cursor()
            if not self._verbose_mode_requested:
                self._schedule_ensure_verbose_mode()
        elif old.power_state == PowerState.ON and new.power_state != PowerState.ON:
            # "power" off.
            self._apply_power_off()
        if (
            new.disc_type != old.disc_type
            or new.current_source != old.current_source
            or (self._is_active_playback(old) and not self._is_active_playback(new))
        ):
            # "disc_type", "input_source", and "playback" that leaves play or
            # pause: ``_clear_playback_metadata`` resets the progress cursor
            # and the album art.
            self._reset_progress_cursor()
            if self._artwork is not None:
                self._artwork.reset()

    @staticmethod
    def _streaming_playback_to_enum(status: str) -> PlaybackStatus:
        """Convert streaming playback string to PlaybackStatus enum."""
        mapping = {
            "play": PlaybackStatus.PLAY,
            "pause": PlaybackStatus.PAUSE,
            "stop": PlaybackStatus.STOP,
            "fast_forward": PlaybackStatus.FAST_FORWARD,
            "fast_rewind": PlaybackStatus.FAST_REWIND,
            "slow_forward": PlaybackStatus.SLOW_FORWARD,
            "slow_rewind": PlaybackStatus.SLOW_REWIND,
            "step": PlaybackStatus.STEP,
            "home_menu": PlaybackStatus.HOME_MENU,
            "media_center": PlaybackStatus.MEDIA_CENTER,
            "screen_saver": PlaybackStatus.SCREEN_SAVER,
            "disc_menu": PlaybackStatus.DISC_MENU,
            "no_disc": PlaybackStatus.NO_DISC,
            "loading": PlaybackStatus.LOADING,
            "open": PlaybackStatus.OPEN,
            "close": PlaybackStatus.CLOSE,
        }
        return mapping.get(status, PlaybackStatus.UNKNOWN)

    @staticmethod
    def _map_input_source_response(raw: str) -> str:
        """Map a raw input source response to a friendly name."""
        return _QIS_REPLY_TO_SOURCE_NAME.get(raw, raw)

    def _parse_time_code_event(self, value: str) -> bool:
        """Parse a streaming time code event: '<title> <chapter> <type> HH:MM:SS'.

        Returns True only if the media position or duration changed, so the
        caller can skip a redundant state write for an unchanged value.
        """
        parts = value.split()
        if len(parts) < 4:
            return False
        time_type = parts[2]
        seconds = self._parse_time_str(parts[3])
        if seconds is None:
            return False

        snapshot = self._snapshot
        # Elapsed time (E total / T title / C chapter-track) -> media position.
        if time_type in ("E", "T", "C"):
            if snapshot.media_position == seconds:
                return False
            self._set_media_position(snapshot, seconds)
            return True
        # Remaining time -> total duration (elapsed + remaining). Title/chapter
        # remaining (X/K) is only a valid duration once the elapsed position is
        # known; total remaining (R) also stands alone as a fallback before then.
        if time_type == "R":
            duration = snapshot.media_position + seconds if snapshot.media_position is not None else seconds
        elif time_type in ("X", "K") and snapshot.media_position is not None:
            duration = snapshot.media_position + seconds
        else:
            return False
        if snapshot.media_duration == duration:
            return False
        snapshot.media_duration = duration
        return True

    @staticmethod
    def _set_media_position(snapshot: _Snapshot, seconds: int) -> None:
        """Update position and timestamp together for HA progress interpolation."""
        snapshot.media_position = seconds
        snapshot.media_position_updated_at = dt_util.utcnow()

    @staticmethod
    def _parse_time_str(time_str: str) -> int | None:
        """Parse HH:MM:SS to seconds."""
        parts = time_str.split(":")
        if len(parts) != 3:
            return None
        try:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        except ValueError:
            return None

    # --- Commands ---

    @override
    async def async_turn_on(self) -> None:
        """Turn the player on and re-enable verbose streaming updates."""
        if not await self._client.power_on():
            return
        await self._read_state_after_power_on()
        # PON ACK means the player accepted the power-on, but it needs a
        # short grace period before it reliably honors SVM 3. Fire and forget,
        # so the service call does not wait for this delay;
        # `_ensure_verbose_mode` waits before it sends the command.
        self._schedule_ensure_verbose_mode()

    @override
    async def async_turn_off(self) -> None:
        """Turn the player off."""
        if await self._client.power_off():
            self._snapshot = _Snapshot(power_state=PowerState.OFF)
            self._apply_power_off()
            self.async_write_ha_state()

    @override
    async def async_media_play(self) -> None:
        """Send play command."""
        if self._snapshot.playback_status != PlaybackStatus.PLAY:
            await self._client.play_pause_toggle(playing=False)

    @override
    async def async_media_pause(self) -> None:
        """Send pause command."""
        if self._snapshot.playback_status == PlaybackStatus.PLAY:
            await self._client.play_pause_toggle(playing=True)

    @override
    async def async_media_stop(self) -> None:
        """Send stop command."""
        await self._client.stop()

    @override
    async def async_media_next_track(self) -> None:
        """Send next track command."""
        await self._client.next_track()

    @override
    async def async_media_previous_track(self) -> None:
        """Send previous track command."""
        await self._client.previous_track()

    @override
    async def async_set_volume_level(self, volume: float) -> None:
        """Set volume level (0..1).

        Pre-20X players that do not answer ``SVL`` step with ``VUP``/``VDN``.
        """
        vol_int = round(volume * 100)
        if not self._svl_ignored:
            reply = await self._client.set_volume(vol_int)
            if reply.answered:
                if reply.value is not None:
                    self._snapshot.volume_level = reply.value / 100.0
                    self.async_write_ha_state()
                return
            if not self._can_mark_set_command_ignored():
                return
            _LOGGER.debug("No reply to SVL, use VUP/VDN steps in this session")
            self._svl_ignored = True
        await self._step_volume(vol_int)

    def _can_mark_set_command_ignored(self) -> bool:
        """Return True when a set command without reply means the firmware ignores it.

        Only pre-20X players fall back. A player that is off or not connected
        also gives no reply, so that case does not count.
        """
        return self._is_pre_20x and self._client.streaming and self._snapshot.power_state == PowerState.ON

    async def _step_volume(self, target: int) -> None:
        """Step the volume with ``VUP``/``VDN`` toward the newest target.

        A call made while a step loop runs only sets a new target and returns
        before the volume is set. Errors of the running loop go to its own
        caller, and a cancel of that caller ends the loop. The loop stops at
        the target, when a step does not move the level toward the target, or
        when a step moves past the target, unless a new target came in
        meanwhile.

        Raises:
            HomeAssistantError: The player is not on or is muted, the level
                cannot be read, or a step is not accepted.
        """
        if self._snapshot.power_state != PowerState.ON:
            msg = "The player is off or its power state is unknown"
            raise HomeAssistantError(msg)
        self._volume_target = target
        if self._volume_stepping:
            return
        self._volume_stepping = True
        try:
            async with self._keys_lock:
                current, muted = await self._client.query_volume()
                if current is None:
                    if muted:
                        self._snapshot.is_muted = True
                    msg = "Cannot set the volume while muted" if muted else "Cannot read the volume level"
                    raise HomeAssistantError(msg)
                self._snapshot.is_muted = False
                self._snapshot.volume_level = current / 100.0
                while (goal := self._volume_target) != current:
                    step_up = goal > current
                    level = await (self._client.volume_up if step_up else self._client.volume_down)()
                    if level is None:
                        msg = "The player did not accept a volume key"
                        raise HomeAssistantError(msg)
                    moved = (level > current) if step_up else (level < current)
                    current = level
                    self._snapshot.volume_level = current / 100.0
                    # Stop when the level did not move toward the goal or moved
                    # past it, unless a new target came in meanwhile.
                    if goal == self._volume_target and (not moved or (current > goal if step_up else current < goal)):
                        break
        finally:
            self._volume_target = None
            self._volume_stepping = False
            self.async_write_ha_state()

    @override
    async def async_volume_up(self) -> None:
        """Turn volume up."""
        result = await self._client.volume_up()
        if result is not None:
            self._snapshot.volume_level = result / 100.0
            self.async_write_ha_state()

    @override
    async def async_volume_down(self) -> None:
        """Turn volume down."""
        result = await self._client.volume_down()
        if result is not None:
            self._snapshot.volume_level = result / 100.0
            self.async_write_ha_state()

    @override
    async def async_mute_volume(self, mute: bool) -> None:
        """Mute/unmute the volume."""
        # Only toggle if the desired state differs from current
        if mute == self._snapshot.is_muted:
            return
        result = await self._client.mute_toggle()
        if result is not None:
            self._snapshot.is_muted = result
            self.async_write_ha_state()

    @override
    async def async_select_source(self, source: str) -> None:
        """Select an input source.

        Pre-20X players that do not answer ``SIS`` use the input menu keys.
        """
        source_id = self._source_map.get(source)
        if source_id is None:
            return
        if not self._sis_ignored:
            reply = await self._client.set_input_source(source_id)
            if reply.answered:
                if reply.value is not None:
                    self._snapshot.current_source = self._map_input_source_response(reply.value)
                    self.async_write_ha_state()
                return
            if not self._can_mark_set_command_ignored():
                return
            _LOGGER.debug("No reply to SIS, use the input menu keys in this session")
            self._sis_ignored = True
        await self._select_source_with_keys(source_id)

    async def _select_source_with_keys(self, target: int) -> None:
        """Select an input source with the remote keys of the input menu.

        ``SRC`` opens the menu with the cursor on the current input. The menu
        order matches the ``QIS`` numbers. A cancel while ``SRC`` waits for
        its reply, or an error or a cancel after ``SRC`` is accepted and
        before ``SEL`` is accepted, sends ``RET`` to close the menu. The poll
        or a status update reports the new source.

        Raises:
            HomeAssistantError: The player is not on, the current input cannot be
                read, or a key is not accepted.
        """
        if self._snapshot.power_state != PowerState.ON:
            msg = "The player is off or its power state is unknown"
            raise HomeAssistantError(msg)
        async with self._keys_lock:
            _, raw = await self._client.query_input_source()
            if raw is None:
                msg = "Cannot read the current input source"
                raise HomeAssistantError(msg)
            number = raw.partition(" ")[0]
            if not (number.isascii() and number.isdecimal()):
                msg = f"Cannot read the current input source: {raw!r}"
                raise HomeAssistantError(msg)
            current = int(number)
            if current not in self._source_map.values():
                msg = f"Unknown current input source: {raw!r}"
                raise HomeAssistantError(msg)
            if current == target:
                return
            try:
                accepted = await self._client.input_menu()
            except asyncio.CancelledError:
                # INPUT can be sent already, so the menu can be open.
                await self._close_input_menu()
                raise
            if not accepted:
                msg = "The player did not accept the INPUT key"
                raise HomeAssistantError(msg)
            try:
                await self._navigate_input_menu(current, target)
            except Exception, asyncio.CancelledError:
                await self._close_input_menu()
                raise
            # Give the player time to switch, so a queued call reads the new input.
            await asyncio.sleep(_MENU_KEY_INTERVAL)

    async def _close_input_menu(self) -> None:
        """Press RETURN to close the input menu, also while the calling task is cancelled.

        RETURN runs in its own tracked task, so a second cancel of the caller
        does not stop it.
        """
        task = self._create_task(self._press_return(), "oppo_udp_close_input_menu")
        await asyncio.shield(task)

    async def _press_return(self) -> None:
        """Press RETURN. The result does not matter."""
        with contextlib.suppress(Exception):
            await self._client.return_back()

    async def _navigate_input_menu(self, current: int, target: int) -> None:
        """Move the cursor of the open input menu from ``current`` to ``target`` and press ENTER."""
        key = self._client.navigate_down if target > current else self._client.navigate_up
        for _ in range(abs(target - current)):
            await asyncio.sleep(_MENU_KEY_INTERVAL)
            if not await key():
                msg = "The player did not accept a navigation key in the input menu"
                raise HomeAssistantError(msg)
        await asyncio.sleep(_MENU_KEY_INTERVAL)
        if not await self._client.select():
            msg = "The player did not accept the ENTER key in the input menu"
            raise HomeAssistantError(msg)

    async def async_dimmer(self) -> None:
        """Cycle the front-panel dimmer."""
        await self._client.dimmer()

    async def async_pure_audio_toggle(self) -> None:
        """Toggle Pure Audio mode."""
        await self._client.pure_audio_toggle()

    async def async_info_toggle(self) -> None:
        """Show/hide on-screen display."""
        await self._client.info_toggle()

    async def async_audio_language_toggle(self) -> None:
        """Cycle audio language/channel."""
        await self._client.audio_language_toggle()

    async def async_subtitle_toggle(self) -> None:
        """Cycle subtitle language."""
        await self._client.subtitle_toggle()

    async def async_zoom(self) -> None:
        """Cycle zoom / aspect-ratio mode."""
        await self._client.zoom()

    async def async_eject(self) -> None:
        """Toggle the disc tray open/closed."""
        await self._client.eject_toggle()

    async def async_fast_forward(self) -> None:
        """Fast forward (cycles through the player's FF speeds)."""
        await self._client.fast_forward()

    async def async_fast_reverse(self) -> None:
        """Fast reverse (cycles through the player's rewind speeds)."""
        await self._client.fast_reverse()

    async def async_power_toggle(self) -> None:
        """Toggle power, mirroring turn_on/turn_off bookkeeping."""
        new_state = await self._client.power_toggle()
        if new_state == PowerState.ON:
            await self._read_state_after_power_on()
            self._schedule_ensure_verbose_mode()
        elif new_state == PowerState.OFF:
            self._snapshot = _Snapshot(power_state=PowerState.OFF)
            self._apply_power_off()
            self.async_write_ha_state()

    @override
    async def async_set_repeat(self, repeat: HARepeatMode) -> None:
        """Set repeat mode (clears shuffle on the player)."""
        if repeat == HARepeatMode.OFF:
            oppo_mode = RepeatMode.OFF
        elif repeat == HARepeatMode.ALL:
            oppo_mode = RepeatMode.ALL
        else:
            # HARepeatMode.ONE - Oppo distinguishes chapter (video) from title/track (audio).
            oppo_mode = RepeatMode.TITLE if self._snapshot.disc_type in _AUDIO_DISC_TYPES else RepeatMode.CHAPTER
        new_mode = await self._client.set_repeat_mode(oppo_mode)
        self._apply_repeat_mode_response(new_mode)

    @override
    async def async_set_shuffle(self, shuffle: bool) -> None:
        """Set shuffle on/off (sends ``SRP SHF`` or ``SRP OFF``)."""
        if shuffle == self._snapshot.shuffle:
            return
        # The Oppo player has one combined repeat/shuffle setting, so enabling
        # shuffle clears the current repeat mode and vice versa.
        target = RepeatMode.SHUFFLE if shuffle else RepeatMode.OFF
        new_mode = await self._client.set_repeat_mode(target)
        self._apply_repeat_mode_response(new_mode)

    def _apply_repeat_mode_response(self, new_mode: RepeatMode) -> None:
        """Update repeat/shuffle from a SRP response and push state."""
        mapped = _OPPO_TO_HA_REPEAT.get(new_mode)
        if mapped is None:
            return
        self._snapshot.repeat = mapped
        self._snapshot.shuffle = new_mode in _OPPO_SHUFFLE_MODES
        # No streaming event reports repeat changes, so push state ourselves.
        self.async_write_ha_state()


class MagnetarMediaPlayer(MediaPlayerEntity, RestoreEntity):  # pyright: ignore[reportIncompatibleVariableOverride]
    """Representation of a Magnetar player.

    Most commands are fire-and-forget: acknowledged with ``ack`` and nothing
    else. Sending ``#APP`` right after connecting (see ``MagnetarClient``)
    makes the player start pushing real power/playback/volume/now-playing
    state on the same connection, which is used here when available.
    Power/playback/mute/volume are tracked optimistically as a fallback for
    when the push connection is down (e.g. right after HA restarts, before
    the socket reconnects) - ``assumed_state`` reflects which is currently in
    effect, and the last assumed state is restored across restarts.
    """

    _attr_has_entity_name = True
    _attr_media_image_remotely_accessible = True
    _attr_name = None
    _attr_should_poll = False
    _attr_translation_key = "magnetar"

    def __init__(
        self,
        client: MagnetarClient,
        name: str,
        model: str,
        entry_id: str,
    ) -> None:
        """Initialize the Magnetar media player."""
        self._client = client
        self._name = name
        self._model = model
        self._attr_unique_id = f"oppo_udp_{entry_id}"
        # Optimistic fallback state - used until/unless the push channel is up.
        self._power_state = PowerState.UNKNOWN
        self._playback_status = PlaybackStatus.UNKNOWN
        self._is_muted = False
        self._volume_level: float | None = None
        # Real state from the push channel (see MagnetarClient / _handle_push_event).
        self._push_active = False
        self._play_state: MagnetarPlayState | None = None
        self._media_content_type: MediaType | None = None
        self._media_title: str | None = None
        self._media_artist: str | None = None
        self._media_album: str | None = None
        self._media_position: int | None = None
        self._media_position_updated_at: datetime | None = None
        self._media_duration: int | None = None
        self._reconnect_scheduler: _ReconnectScheduler | None = None
        self._artwork: _ArtworkFetcher | None = None

    @property
    @override
    def device_info(self) -> DeviceInfo | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return device info."""
        return DeviceInfo(
            identifiers={(DOMAIN, self._client.host)},
            name=self._name,
            manufacturer="Magnetar",
            model=self._model,
        )

    @property
    @override
    def supported_features(self) -> MediaPlayerEntityFeature:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the supported features.

        Volume is step-only and mute is a blind toggle - the protocol has no
        set-volume command and no way to read the current level. Source
        selection and repeat/shuffle are likewise unavailable.
        """
        return (
            MediaPlayerEntityFeature.TURN_ON
            | MediaPlayerEntityFeature.TURN_OFF
            | MediaPlayerEntityFeature.PLAY
            | MediaPlayerEntityFeature.PAUSE
            | MediaPlayerEntityFeature.STOP
            | MediaPlayerEntityFeature.NEXT_TRACK
            | MediaPlayerEntityFeature.PREVIOUS_TRACK
            | MediaPlayerEntityFeature.VOLUME_STEP
            | MediaPlayerEntityFeature.VOLUME_MUTE
        )

    @property
    @override
    def available(self) -> bool:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Always available.

        The player gives no reachability signal, and power-on races the socket:
        a deep-sleeping player takes ~30s to accept TCP after Wake-on-LAN. Tying
        availability to the live connection would hide the (correct) optimistic
        state we set on power-on. Commands open the connection on demand.
        """
        return True

    @property
    @override
    def assumed_state(self) -> bool:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return True until the push channel has confirmed real state.

        Once ``#APP`` has been acknowledged with at least one push update,
        state is real rather than assumed (see class docstring).
        """
        return not self._push_active

    @property
    @override
    def state(self) -> MediaPlayerState | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the player state (real once the push channel is up, optimistic otherwise)."""
        if self._power_state == PowerState.OFF:
            return MediaPlayerState.OFF
        if self._power_state == PowerState.UNKNOWN:
            return None
        return PLAYBACK_TO_STATE.get(self._playback_status, MediaPlayerState.IDLE)

    @property
    @override
    def is_volume_muted(self) -> bool:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the last known mute state (real once the push channel is up)."""
        return self._is_muted

    @property
    @override
    def volume_level(self) -> float | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the last known volume level (0..1), if the push channel has reported one."""
        return self._volume_level

    @property
    @override
    def media_content_type(self) -> MediaType | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the content type of the current now-playing media."""
        return self._media_content_type

    @property
    @override
    def media_title(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media title."""
        return self._media_title

    @property
    @override
    def media_artist(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media artist."""
        return self._media_artist

    @property
    @override
    def media_album_name(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media album."""
        return self._media_album

    @property
    @override
    def media_position(self) -> int | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media position in seconds."""
        return self._media_position

    @property
    @override
    def media_position_updated_at(self) -> datetime | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return when media_position was last updated."""
        return self._media_position_updated_at

    @property
    @override
    def media_duration(self) -> int | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the media duration in seconds."""
        return self._media_duration

    @property
    @override
    def media_image_url(self) -> str | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return album art URL fetched from Cover Art Archive."""
        return self._artwork.image_url if self._artwork else None

    @property
    @override
    def extra_state_attributes(self) -> Mapping[str, Any] | None:  # pyright: ignore [reportIncompatibleVariableOverride]
        """Return the push fields with no standard media_player property equivalent."""
        play_state = self._play_state
        if play_state is None:
            return None
        attrs: dict[str, str] = {"media_type": play_state.media_type}
        if play_state.repeat_mode:
            attrs["repeat_mode"] = play_state.repeat_mode
        for field in ("hdr", "four_k", "color_space", "deep_color", "frame_rate", "channel", "frequency"):
            value = getattr(play_state, field)
            if value:
                attrs[field] = value
        return attrs

    @override
    async def async_added_to_hass(self) -> None:
        """Run when entity is added to hass.

        Restore the last assumed state we wrote before this restart (used as
        a fallback until the push channel confirms real state), then connect
        and start the push channel - retried automatically if it fails now
        (e.g. the player is off at HA startup).
        """
        await super().async_added_to_hass()
        # Home Assistant can add the same entity again after removing it.
        self._client.reopen()
        self._reconnect_scheduler = _ReconnectScheduler(
            self.hass,
            interval=_RECONNECT_INTERVAL,
            is_streaming=lambda: self._client.streaming,
            reconnect=self._connect_and_stream,
            task_name=f"oppo_udp_reconnect[{self._client.host}]",
        )
        if (artwork_service := async_get_artwork_service(self.hass)) is not None:
            self._artwork = _ArtworkFetcher(self.hass, artwork_service, self._client.host, self.async_write_ha_state)
        last_state = await self.async_get_last_state()
        if last_state is not None:
            self._restore_state(last_state)
        self.async_write_ha_state()
        self._reconnect_scheduler.run_now()

    def _restore_state(self, last_state: State) -> None:
        """Restore optimistic state from the previous run."""
        if last_state.state == MediaPlayerState.OFF:
            self._power_state = PowerState.OFF
        elif last_state.state in (
            MediaPlayerState.PLAYING,
            MediaPlayerState.PAUSED,
            MediaPlayerState.IDLE,
            MediaPlayerState.ON,
        ):
            self._power_state = PowerState.ON
            self._playback_status = {
                MediaPlayerState.PLAYING: PlaybackStatus.PLAY,
                MediaPlayerState.PAUSED: PlaybackStatus.PAUSE,
            }.get(last_state.state, PlaybackStatus.STOP)
        muted = last_state.attributes.get(ATTR_MEDIA_VOLUME_MUTED)
        if isinstance(muted, bool):
            self._is_muted = muted
        volume = last_state.attributes.get(ATTR_MEDIA_VOLUME_LEVEL)
        if isinstance(volume, (int, float)):
            self._volume_level = float(volume)

    async def _connect_and_stream(self) -> None:
        """Connect, enable the push channel, and start streaming.

        The scheduler retries if no reader runs at the end.
        """
        result = await self._client.connect()
        if result is ConnectResult.FAILED:
            # There's no way to tell "player is off" from "player is unreachable
            # on the network" - treat both as off rather than leaving the last assumed
            # power state in place.
            self._power_state = PowerState.OFF
            self.async_write_ha_state()
            return
        # TCP connect succeeding doesn't mean the player is on - Magnetar's network
        # stack stays reachable in deep sleep, but doesn't respond to commands or
        # send messages, so we assume player is off as default when connectable.
        # A socket that a command already opened keeps the state that command set.
        if result is ConnectResult.OPENED:
            self._power_state = PowerState.OFF
            self.async_write_ha_state()
        await self._client.enable_metadata_push()
        if not self._client.connected:
            return
        await self._client.start_streaming(self._handle_push_event, on_disconnect=self._handle_disconnect)

    @callback
    def _handle_disconnect(self) -> None:
        """Handle push-channel loss: treat the player as off (see
        `_connect_and_stream`), drop real now-playing data, and schedule a
        reconnect.
        """
        self._reset_session_state()
        self.async_write_ha_state()
        if self._reconnect_scheduler is not None:
            self._reconnect_scheduler.schedule()

    def _reset_session_state(self) -> None:
        """Drop all state of the push session. Used on connection loss and on removal."""
        self._power_state = PowerState.OFF
        self._push_active = False
        self._play_state = None
        self._media_content_type = None
        self._media_title = None
        self._media_artist = None
        self._media_album = None
        self._media_position = None
        self._media_position_updated_at = None
        self._media_duration = None
        if self._artwork is not None:
            self._artwork.reset()

    @callback
    def _handle_push_event(self, event: MagnetarPushEvent) -> None:
        """Handle a push event from the player (see MagnetarClient)."""
        self._push_active = True
        if isinstance(event, MagnetarPlayState):
            self._apply_play_state(event)
        elif isinstance(event, MagnetarVolumeUpdate):
            self._apply_volume_update(event)
        else:
            self._apply_power_off()
        self.async_write_ha_state()

    def _apply_power_off(self) -> None:
        """Handle a synthetic power-off push (see MagnetarPowerOff).

        Not a disconnect - the push channel is still up, this is the proxy
        telling us the player itself went quiet - so unlike
        `_handle_disconnect`, `_push_active` stays True and no reconnect is
        scheduled.
        """
        self._power_state = PowerState.OFF
        self._play_state = None
        self._media_content_type = None
        self._media_title = None
        self._media_artist = None
        self._media_album = None
        self._media_position = None
        self._media_position_updated_at = None
        self._media_duration = None
        if self._artwork is not None:
            self._artwork.reset()

    def _apply_play_state(self, event: MagnetarPlayState) -> None:
        """Update real power/playback/now-playing state from a push update."""
        self._power_state = PowerState.ON
        playback = _MAGNETAR_STATE_TO_PLAYBACK.get(event.state.strip().lower())
        if playback is not None:
            self._playback_status = playback
        elif event.state:
            _LOGGER.debug("Unrecognized Magnetar playback state %r", event.state)

        self._play_state = event
        if event.media_type in _MAGNETAR_AUDIO_MEDIA_TYPES:
            self._media_content_type = MediaType.MUSIC
        elif event.media_type in _MAGNETAR_VIDEO_MEDIA_TYPES:
            self._media_content_type = MediaType.VIDEO
        else:
            self._media_content_type = None

        self._media_title = event.track_title or event.title or event.file_name
        self._media_artist = event.disc_artist or event.artist
        self._media_album = event.disc_title
        self._media_duration = _parse_hhmmss(event.total_time) if event.total_time else None
        position = _parse_hhmmss(event.curr_time) if event.curr_time else None
        if position is not None:
            self._media_position = position
            self._media_position_updated_at = dt_util.utcnow()
        self._schedule_artwork_fetch()

    def _apply_volume_update(self, event: MagnetarVolumeUpdate) -> None:
        """Update real volume/mute state from a push update."""
        self._is_muted = event.muted
        if event.volume is not None:
            self._volume_level = event.volume / 100.0

    def _schedule_artwork_fetch(self) -> None:
        """Start an artwork fetch if the now-playing track changed.

        Media that is not music has no album cover, and a track without
        metadata has no key, so in both cases the image is cleared.
        """
        if self._artwork is None:
            return
        if self._media_content_type != MediaType.MUSIC:
            self._artwork.clear()
            return
        self._artwork.schedule(self._media_artist, self._media_album, self._media_title, clear_without_key=True)

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Run when entity is removed from hass."""
        if self._reconnect_scheduler is not None:
            await self._reconnect_scheduler.stop()
        await self._client.disconnect()
        if self._artwork is not None:
            await self._artwork.close()
        # The entity object can be added again, so start that from a clean state.
        self._reset_session_state()

    def _set_power(self, power: PowerState, playback: PlaybackStatus) -> None:
        """Set the assumed power/playback state and push it to Home Assistant."""
        self._power_state = power
        self._playback_status = playback
        self.async_write_ha_state()

    # --- Commands ---
    #
    # The player never reports state, so it is tracked optimistically. The
    # fire-and-forget power semantics (Wake-on-LAN, ignoring the send result)
    # live in ``MagnetarClient``, which returns the assumed ``PowerState``; the
    # entity just reflects it. Playback and mute, by contrast, are only
    # meaningful when the player is reachable, so they reflect the send result.

    @override
    async def async_turn_on(self) -> None:
        """Turn the player on (state is assumed - see MagnetarClient)."""
        self._set_power(await self._client.power_on(), PlaybackStatus.STOP)

    @override
    async def async_turn_off(self) -> None:
        """Turn the player off (state is assumed)."""
        self._set_power(await self._client.power_off(), PlaybackStatus.UNKNOWN)

    async def async_power_toggle(self) -> None:
        """Toggle power.

        Direction is resolved from the last assumed state (restored across
        restarts); from off/unknown this wakes the player like ``turn_on``.
        """
        if self._power_state == PowerState.ON:
            self._set_power(await self._client.power_off(), PlaybackStatus.UNKNOWN)
        else:
            self._set_power(await self._client.power_on(), PlaybackStatus.STOP)

    @override
    async def async_media_play(self) -> None:
        """Start playback, reflecting whether the command was sent."""
        if await self._client.play():
            self._power_state = PowerState.ON
            self._playback_status = PlaybackStatus.PLAY
            self.async_write_ha_state()

    @override
    async def async_media_pause(self) -> None:
        """Pause playback, reflecting whether the command was sent."""
        if await self._client.pause():
            self._playback_status = PlaybackStatus.PAUSE
            self.async_write_ha_state()

    @override
    async def async_media_stop(self) -> None:
        """Stop playback, reflecting whether the command was sent."""
        if await self._client.stop():
            self._playback_status = PlaybackStatus.STOP
            self.async_write_ha_state()

    @override
    async def async_media_next_track(self) -> None:
        """Send next track command."""
        await self._client.next_track()

    @override
    async def async_media_previous_track(self) -> None:
        """Send previous track command."""
        await self._client.previous_track()

    @override
    async def async_volume_up(self) -> None:
        """Raise volume by one step."""
        await self._client.volume_up()

    @override
    async def async_volume_down(self) -> None:
        """Lower volume by one step."""
        await self._client.volume_down()

    @override
    async def async_mute_volume(self, mute: bool) -> None:
        """Toggle mute (blind - the player reports no mute state)."""
        if mute == self._is_muted:
            return
        if await self._client.mute_toggle():
            self._is_muted = mute
            self.async_write_ha_state()

    async def async_dimmer(self) -> None:
        """Cycle the front-panel dimmer."""
        await self._client.dimmer()

    async def async_pure_audio_toggle(self) -> None:
        """Toggle Pure Tone mode."""
        await self._client.pure_audio_toggle()

    async def async_info_toggle(self) -> None:
        """Show/hide on-screen display."""
        await self._client.info_toggle()

    async def async_audio_language_toggle(self) -> None:
        """Cycle audio language/channel."""
        await self._client.audio_language_toggle()

    async def async_subtitle_toggle(self) -> None:
        """Cycle subtitle language."""
        await self._client.subtitle_toggle()

    async def async_zoom(self) -> None:
        """Cycle zoom / aspect-ratio mode."""
        await self._client.zoom()

    async def async_eject(self) -> None:
        """Toggle the disc tray open/closed."""
        await self._client.eject_toggle()

    async def async_fast_forward(self) -> None:
        """Fast forward (cycles through the player's FF speeds)."""
        await self._client.fast_forward()

    async def async_fast_reverse(self) -> None:
        """Fast reverse (cycles through the player's rewind speeds)."""
        await self._client.fast_reverse()

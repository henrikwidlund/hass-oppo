"""Media player platform for Oppo/Magnetar Blu-ray Players."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field, replace
import logging
from time import monotonic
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
from .oppo_client import DiscType, OppoClient, PlaybackStatus, PowerState, RepeatMode
from .oppo_http_client import HttpQueryError, query_music_play_info
from .parse_util import parse_ascii_int, parse_hhmmss
from .streaming_client import ConnectResult
from .task_util import cancel_and_wait, request_cancel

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
_SHORT_MOVIE_THRESHOLD_SECONDS = 300

# A new position is written only when it differs by more than this from the
# position that Home Assistant computes from the last written one.
_POSITION_DRIFT_SECONDS = 2.0

# Highest hours value accepted in the HH:MM:SS time of a status update or a
# Magnetar push message.
_MAX_HOURS = 999

# Wait before the one extra rebuild after a rebuild that ran at the start of
# an audio track (elapsed time 0), where the track details are not queried.
_METADATA_RETRY_DELAY = 2.0

# Pre-20X HTTP metadata: after this many queries in a row with no HTTP reply,
# the query is skipped for the backoff time.
_HTTP_FAILURE_LIMIT = 3
_HTTP_BACKOFF_SECONDS = 600.0

# Magnetar: how long an assumed ON state is kept after a power-on while no
# push message confirms it. It covers three connect attempts: they start
# ``_RECONNECT_INTERVAL`` after the end of the attempt before, and a failed
# attempt takes up to the connect timeout (3 seconds).
_MAGNETAR_POWER_ON_GRACE = 75.0

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping, Set as AbstractSet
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
    # The position and time stamp written to Home Assistant. A time code that
    # matches the position Home Assistant computes from them does not change
    # them (see ``_position_is_current``).
    media_position: int | None = None
    media_position_updated_at: datetime | None = None
    # The last elapsed time that the player reported. The duration is computed
    # from it. Not part of the entity state, so it does not count in ``==``.
    elapsed: int | None = field(default=None, compare=False)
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
    # Names of the fields written while a rebuild runs, or None when no
    # rebuild tracks this snapshot. ``__init__`` does not set it, so the
    # class default None applies until ``track_writes``.
    _written: set[str] | None = field(default=None, init=False, repr=False, compare=False)

    @override
    def __setattr__(self, name: str, value: object) -> None:
        """Set a field and record its name while writes are tracked."""
        object.__setattr__(self, name, value)
        if (written := self._written) is not None:
            written.add(name)

    def track_writes(self) -> None:
        """Start to record the names of the fields that are written."""
        object.__setattr__(self, "_written", set())

    def take_writes(self) -> AbstractSet[str]:
        """Stop recording and return the names of the fields written since ``track_writes``."""
        written = self._written
        object.__setattr__(self, "_written", None)
        return written if written is not None else frozenset()


# Snapshot fields that a rebuild keeps or replaces only together.
_POSITION_FIELDS = ("media_position", "media_position_updated_at", "elapsed")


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

# Playback states in which content is loaded: the player reports a position
# and playback details. ``PLAYBACK_TO_STATE`` shows them as playing or paused.
_ACTIVE_PLAYBACK = frozenset(
    {
        PlaybackStatus.PLAY,
        PlaybackStatus.PAUSE,
        PlaybackStatus.FAST_FORWARD,
        PlaybackStatus.FAST_REWIND,
        PlaybackStatus.SLOW_FORWARD,
        PlaybackStatus.SLOW_REWIND,
        PlaybackStatus.STEP,
    }
)
# Playback value of a status update to its PlaybackStatus.
_STREAMING_PLAYBACK_TO_STATUS: dict[str, PlaybackStatus] = {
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

# DiscType is a StrEnum, so these sets also match the plain strings that
# status updates give.
_AUDIO_DISC_TYPES = frozenset({DiscType.CD_AUDIO, DiscType.HDCD, DiscType.SACD, DiscType.DVD_AUDIO})
_MOVIE_DISC_TYPES = frozenset({DiscType.BLURAY_MOVIE, DiscType.DVD_VIDEO, DiscType.ULTRA_HD_BLURAY})
_VIDEO_DISC_TYPES = _MOVIE_DISC_TYPES | {DiscType.DATA_DISC}
# Disc types with no playback details to query.
_NO_DETAILS_DISC_TYPES = frozenset({DiscType.UNKNOWN, DiscType.UNKNOWN_DISC, DiscType.DATA_DISC})
# Disc types that do not say which disc is in the player, for example after
# a failed QDT.
_UNKNOWN_DISC_TYPES: frozenset[str | None] = frozenset({None, DiscType.UNKNOWN, DiscType.UNKNOWN_DISC})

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


def _position_is_current(
    position: int | None,
    updated_at: datetime | None,
    new_position: int,
    *,
    playing: bool,
) -> bool:
    """Return True when ``new_position`` matches the position Home Assistant shows.

    While playing, Home Assistant moves the written position forward from
    ``updated_at``. A new position within ``_POSITION_DRIFT_SECONDS`` of that
    needs no state write.
    """
    if position is None or updated_at is None:
        return False
    expected = float(position)
    if playing:
        expected += (dt_util.utcnow() - updated_at).total_seconds()
    return abs(new_position - expected) <= _POSITION_DRIFT_SECONDS


def _log_failed_command(host: str, name: str, *, warn: bool) -> None:
    """Log that the player at ``host`` did not accept a command.

    ``warn`` is False when a warning would only repeat a known state: the
    player is not reachable, or it is off and the command is not a power-on.
    """
    if warn:
        _LOGGER.warning("Player %s did not accept the %s command", host, name)
    else:
        _LOGGER.debug("Player %s did not accept the %s command", host, name)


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
        # ``_handle_done`` logs an error of the attempt at error level, and
        # ``cancel_and_wait`` also logs it at debug level.
        await cancel_and_wait(task)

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
        """Cancel any pending fetch task without waiting.

        ``close`` waits for the task with ``cancel_and_wait``, which does not
        cancel it a second time.
        """
        request_cancel(self._task)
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
        await cancel_and_wait(task)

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
    model = config_entry.data.get(CONF_MODEL, MODEL_UDP203)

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
    """Representation of an Oppo media player."""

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
        """Initialize the Oppo media player."""
        self._client = client
        self._name = name
        self._attr_unique_id = f"oppo_udp_{entry_id}"
        self._model = model
        self._entry_id = entry_id

        # All player-derived state lives in a single snapshot object so a
        # rebuild can atomically swap it out without leaving any field stale.
        # A query result read after an await is written only into the
        # snapshot it was read for, because a power update or a reset can
        # replace the snapshot during the await. Command replies go into the
        # current snapshot: the client sends one command at a time under its
        # lock, so a reply is at least as new as a rebuild that ran before it.
        # The QVL read inside a volume command counts as part of the reply of
        # that command.
        self._snapshot = _Snapshot()
        self._reconnect_scheduler: _ReconnectScheduler | None = None
        self._rebuild_in_progress = False
        self._rebuild_pending = False
        # Waits, then runs the one extra rebuild after a rebuild at the start
        # of an audio track. None while it does not wait.
        self._metadata_retry_task: asyncio.Task[None] | None = None
        # Pre-20X HTTP metadata: queries in a row with no HTTP reply, and the
        # ``monotonic()`` time until which the query is skipped.
        self._http_failures = 0
        self._http_skip_until: float | None = None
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
        # Only UDP-20X players support the aspect-ratio/3D/HDR/track-metadata queries.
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
        if self._snapshot.disc_type in _VIDEO_DISC_TYPES:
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
        """Run when entity is removed from hass.

        If the removal is cancelled while it waits for the reconnect attempt,
        it still closes the connection, cancels the tasks and drops the session state.
        """
        try:
            if self._reconnect_scheduler is not None:
                await self._reconnect_scheduler.stop()
        finally:
            try:
                # Disconnect before cancelling the tasks: no new events arrive, and
                # commands of running tasks fail at once.
                await self._client.disconnect()
                self._verbose_mode_task = None
                self._rebuild_in_progress = False
                self._rebuild_pending = False
                tasks = list(self._tasks)
                for task in tasks:
                    request_cancel(task)
                # A cancel of the removal while it waits does not cancel the
                # tasks again, so their cleanup runs to its end.
                for task in tasks:
                    await cancel_and_wait(task)
                if self._artwork is not None:
                    await self._artwork.close()
            finally:
                # A cancel of the removal can skip the code above. Each task
                # still gets one cancel request here; a task that already has
                # one is not cancelled again, and this does not wait. The
                # reset also cancels the artwork fetch. Done callbacks run
                # later, so the set does not change in this loop.
                for task in self._tasks:
                    request_cancel(task)
                # The entity object can be added again, so start that from a clean state.
                self._reset_session_state()

    async def _connect_and_stream(self) -> None:
        """Connect and start streaming updates. The scheduler retries if no reader runs at the end."""
        if await self._client.connect() is ConnectResult.FAILED:
            return

        # A new session asks the HTTP API again. ``_reset_session_state``
        # does not run before every attempt: an attempt that ends with no
        # reader is tried again without a disconnect. Reset before the first
        # read, so a query of that read with no reply counts.
        self._reset_http_backoff()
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
        snapshot = self._snapshot
        if snapshot.power_state != PowerState.ON:
            try:
                fresh_power = await self._client.query_power_status()
            except Exception:
                _LOGGER.debug("Power status re-query failed", exc_info=True)
            else:
                # A power update or a disconnect during the query replaced
                # the snapshot with a newer power state.
                if self._snapshot is snapshot:
                    snapshot.power_state = fresh_power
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
        if muted is None:
            # QVL failed: keep the last known mute state and volume level.
            last = self._snapshot
            snapshot.is_muted = last.is_muted
            snapshot.volume_level = last.volume_level
        else:
            snapshot.is_muted = muted
            if volume is not None:
                snapshot.volume_level = volume / 100.0

        # BDP-83/93/95 have no input-source query (QIS). Skip it so we don't
        # send an unsupported command that the player may not answer (which
        # would stall the rebuild until the command times out).
        if self._source_map:
            raw = await self._client.query_input_source()
            if raw:
                snapshot.current_source = self._map_input_source_response(raw)

        snapshot.disc_type = (await self._client.query_disc_type()).value

        # HDMI output resolution is reported by the player whenever it is on,
        # not just during active playback.
        snapshot.video_resolution = await self._client.query_hdmi_resolution()

        # Only poll active playback details (and repeat/HDR) if content is
        # loaded (see ``_ACTIVE_PLAYBACK``) with a known disc type - querying
        # repeat or playback sensors at the home menu can return stale or
        # error responses.
        if snapshot.playback_status in _ACTIVE_PLAYBACK and snapshot.disc_type not in _NO_DETAILS_DISC_TYPES:
            await self._populate_active_playback(snapshot)

    async def _populate_active_playback(self, snapshot: _Snapshot) -> None:
        """Populate fields only available during active playback."""
        is_movie = snapshot.disc_type in _MOVIE_DISC_TYPES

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

        # With no elapsed or remaining time (None or 0), we're likely at a
        # title/menu screen - querying further details can produce errors
        # and lock up the player. An audio track also starts at 0; see
        # ``_needs_metadata_retry``.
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
            await self._populate_http_metadata(snapshot)

        # Audio type (always available during active playback)
        snapshot.audio_type = await self._client.query_audio_type()

        # Movies shorter than 300s are most likely a title screen. Avoid
        # querying subtitle/aspect-ratio/3D/HDR info as it could lock up the
        # player if it's not in a state where that info is available.
        short_movie = (
            is_movie and (duration := snapshot.media_duration) is not None and duration < _SHORT_MOVIE_THRESHOLD_SECONDS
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
        if snapshot.disc_type == DiscType.BLURAY_MOVIE:
            snapshot.three_d = await self._client.query_three_d_status()
        # HDR is only meaningful on Ultra HD Blu-Ray discs.
        if snapshot.disc_type == DiscType.ULTRA_HD_BLURAY:
            snapshot.hdr_status = await self._client.query_hdr_status()

    async def _populate_http_metadata(self, snapshot: _Snapshot) -> None:
        """Set title, album and artist from the HTTP API of a pre-20X player.

        A player without this API costs the request timeout on each query.
        After ``_HTTP_FAILURE_LIMIT`` queries in a row with no HTTP reply,
        the query is skipped for ``_HTTP_BACKOFF_SECONDS``. After that time,
        each further query with no reply starts the skip time again. Any
        HTTP reply, also one without metadata, resets the count.
        """
        if (skip_until := self._http_skip_until) is not None:
            if monotonic() < skip_until:
                return
            self._http_skip_until = None
        info = await query_music_play_info(self.hass, self._client.host)
        if info is HttpQueryError.NO_REPLY:
            self._http_failures += 1
            if self._http_failures >= _HTTP_FAILURE_LIMIT:
                _LOGGER.debug(
                    "No reply from the HTTP API of %s, skip it for %d seconds", self._client.host, _HTTP_BACKOFF_SECONDS
                )
                self._http_skip_until = monotonic() + _HTTP_BACKOFF_SECONDS
            return
        self._http_failures = 0
        if info is not None:
            snapshot.media_title = info.title
            snapshot.media_album = info.album
            snapshot.media_artist = info.artist

    def _reset_http_backoff(self) -> None:
        """Forget the HTTP queries with no reply, so the next rebuild queries again."""
        self._http_failures = 0
        self._http_skip_until = None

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
        self._cancel_metadata_retry()
        self._rebuild_pending = False
        self._status_seen = False
        self._svl_ignored = False
        self._sis_ignored = False
        self._reset_http_backoff()
        if self._artwork is not None:
            self._artwork.reset()

    def _start_poll(self) -> None:
        """Start polling the state, replacing any running poll."""
        self._stop_poll()
        self._poll_task = self._create_task(self._poll_state(), "oppo_udp_poll_state", background=True)

    def _stop_poll(self) -> None:
        """Cancel the poll tasks at once."""
        request_cancel(self._poll_task)
        request_cancel(self._poll_finishing_task)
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
        event_type, value = event

        match event_type:
            case "unknown":
                # A frame that changes no state, for example a late command reply.
                return

            case "time_code":
                self._handle_time_code_event(value)
                return  # _handle_time_code_event calls async_write_ha_state if needed

            case "power":
                if self._apply_power_event(value):
                    return

            case "playback":
                if self._apply_playback_event(value):
                    return

            case "volume":
                self._apply_volume_event(value)

            case "disc_type":
                self._snapshot.disc_type = value
                # Disc change invalidates everything tied to the previous disc:
                # playback metadata (title/album/artist, audio/subtitle types,
                # repeat/shuffle/HDR, position/duration) and video pipeline
                # attributes. Preserve playback_status - its own streaming event
                # will deliver the new value.
                self._handle_invalidating_change()
                return

            case "input_source":
                self._snapshot.current_source = self._map_input_source_response(value)
                # Source change can invalidate the entire playback domain -
                # same scope as a disc change.
                self._handle_invalidating_change()
                return

            case "audio_type":
                self._snapshot.audio_type = value

            case "subtitle_type":
                self._snapshot.subtitle_type = value

            case "aspect_ratio":
                self._snapshot.aspect_ratio = value.lower()

            case "three_d":
                self._snapshot.three_d = value

            case "video_resolution":
                self._snapshot.video_resolution = value
                # Player can renegotiate HDMI mid-playback (HDR↔SDR, Dolby Vision
                # fallback). Re-query HDR while a UHD disc is actively playing.
                if self._is_uhd_active_playback():
                    self._create_task(self._refresh_hdr(), "oppo_udp_refresh_hdr")

            case _:
                # Other event types change no field.
                pass

        self.async_write_ha_state()

    def _apply_power_event(self, value: str) -> bool:
        """Apply a "power" status update.

        Returns True when the state is already written and a rebuild is
        scheduled, so the caller must not write it again.
        """
        if value == "on":
            self._apply_power_on()
            return True
        self._snapshot = _Snapshot(power_state=PowerState.OFF)
        self._apply_power_off()
        return False

    def _apply_power_on(self) -> None:
        """Show the player as on with no other state, then send SVM and rebuild.

        Used for a "power" on status update and for an accepted power-on
        command that no read confirmed.
        """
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

    def _finish_power_on_command(self) -> None:
        """Set the state after an accepted power-on command and the read that follows it.

        When the snapshot is not on, no read confirmed the power-on, for
        example on a player that is not polled. Without verbose mode no
        "power" status update comes, so the power-on is applied here. PON
        ACK means the player accepted the power-on, but it needs a short
        grace period before it reliably honors SVM 3. The SVM send runs in
        its own task, so the service call does not wait for this delay;
        ``_ensure_verbose_mode`` waits before it sends the command.
        """
        if self._snapshot.power_state == PowerState.ON:
            self._schedule_ensure_verbose_mode()
        else:
            self._apply_power_on()

    def _apply_volume_event(self, value: str) -> None:
        """Apply a "volume" status update: "mute" or a level."""
        if value == "mute":
            self._snapshot.is_muted = True
            return
        self._snapshot.is_muted = False
        # A value outside 0 to 100 keeps the last level.
        if (level := parse_ascii_int(value, 100)) is not None:
            self._snapshot.volume_level = level / 100.0

    def _apply_playback_event(self, value: str) -> bool:
        """Apply a "playback" status update.

        Returns True when the state is already written and a rebuild is
        scheduled, so the caller must not write it again.
        """
        prev_status = self._snapshot.playback_status
        self._snapshot.playback_status = self._streaming_playback_to_enum(value)
        # Transition from non-active to active playback - full rebuild
        was_active = prev_status in _ACTIVE_PLAYBACK
        is_active = self._snapshot.playback_status in _ACTIVE_PLAYBACK
        if is_active and not was_active:
            # Push play/pause state immediately; rebuild fills in metadata.
            self.async_write_ha_state()
            self._schedule_rebuild_snapshot()
            return True
        if not is_active:
            self._clear_playback_metadata()
        elif prev_status != self._snapshot.playback_status:
            # A change between two active states, for example play <-> pause
            # or play <-> fast forward, keeps the metadata. Home Assistant
            # moves the position only while the state is playing, so write
            # the last reported position with a new time stamp.
            snapshot = self._snapshot
            if snapshot.elapsed is not None:
                self._set_media_position(snapshot, snapshot.elapsed)
        return False

    @staticmethod
    def _is_active_playback(snapshot: _Snapshot) -> bool:
        """True when the player is on and its playback status is in ``_ACTIVE_PLAYBACK``."""
        return snapshot.power_state == PowerState.ON and snapshot.playback_status in _ACTIVE_PLAYBACK

    def _is_uhd_active_playback(self) -> bool:
        """True when a UHD Blu-Ray is in active playback (``_ACTIVE_PLAYBACK``) past the title screen.

        Movies shorter than 300s are most likely a title screen - avoid
        querying HDR status as it could lock up the player if it's not in a
        state where that info is available.
        """
        duration = self._snapshot.media_duration
        return (
            self._snapshot.disc_type == DiscType.ULTRA_HD_BLURAY
            and self._snapshot.playback_status in _ACTIVE_PLAYBACK
            and duration is not None
            and duration >= _SHORT_MOVIE_THRESHOLD_SECONDS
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
        request_cancel(self._verbose_mode_task)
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
        """Query HDR status and update the snapshot in place.

        The caller starts it only while a UHD disc plays. The reply is dropped
        when, while the query ran, the snapshot was replaced or a UHD disc no
        longer plays (for example after a disc change or a stop), because the
        reply can then describe an older state.
        """
        snapshot = self._snapshot
        try:
            hdr_status = await self._client.query_hdr_status()
        except Exception:
            _LOGGER.debug("Error refreshing HDR status", exc_info=True)
            return
        if self._snapshot is not snapshot or not self._is_uhd_active_playback():
            return
        snapshot.hdr_status = hdr_status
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
        mid-rebuild is still reflected in the final snapshot. A request also
        replaces a waiting metadata retry (``_schedule_metadata_retry``).
        """
        self._cancel_metadata_retry()
        if self._rebuild_in_progress:
            self._rebuild_pending = True
            return
        self._rebuild_in_progress = True
        self._create_task(self._rebuild_snapshot(), "oppo_udp_rebuild_snapshot")

    @staticmethod
    def _needs_metadata_retry(snapshot: _Snapshot) -> bool:
        """Return True when a rebuild read an audio track at elapsed time 0.

        ``_populate_active_playback`` then did not query the track details,
        so title, album and artist are empty.
        """
        return (
            snapshot.elapsed == 0
            and snapshot.disc_type in _AUDIO_DISC_TYPES
            and snapshot.playback_status in _ACTIVE_PLAYBACK
        )

    def _schedule_metadata_retry(self) -> None:
        """Start the wait for one extra rebuild, replacing a waiting one."""
        self._cancel_metadata_retry()
        self._metadata_retry_task = self._create_task(self._run_metadata_retry(), "oppo_udp_metadata_retry")

    def _cancel_metadata_retry(self) -> None:
        """Cancel a metadata retry that still waits. A retry rebuild that already runs goes on."""
        request_cancel(self._metadata_retry_task)
        self._metadata_retry_task = None

    async def _run_metadata_retry(self) -> None:
        """Wait ``_METADATA_RETRY_DELAY``, then run one rebuild that starts no further retry.

        Does nothing when a rebuild runs or a poll is active at that time:
        both read the track details themselves.
        """
        await asyncio.sleep(_METADATA_RETRY_DELAY)
        # From here on a new rebuild request must not cancel this task: it
        # sets the pending flag while the rebuild below runs.
        self._metadata_retry_task = None
        if self._rebuild_in_progress or self._poll_task is not None:
            return
        self._rebuild_in_progress = True
        await self._rebuild_snapshot(metadata_retry=True)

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
        # detection. Both are 3-digit strings per the protocol; values up to 9999 are allowed.
        title = parse_ascii_int(parts[0], 9999)
        chapter = parse_ascii_int(parts[1], 9999)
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
                self._parse_time_code_event(value, force=True)
                self.async_write_ha_state()
                self._schedule_rebuild_snapshot()
                return

        # No content change - apply the frame, writing state only if the
        # position moved away from the one Home Assistant computes, or the
        # duration changed.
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
        self._snapshot.elapsed = None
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

    def _power_state_makes_rebuild_stale(self, new_snapshot: _Snapshot) -> bool:
        """Return True when the current power state makes the rebuild result stale.

        That is the case when the power state of ``self._snapshot`` is OFF
        and the one of ``new_snapshot`` is not. The caller checks it after
        the snapshot identity, so it covers an OFF written in place while
        the rebuild ran, for example by the QPW re-query in
        ``_connect_and_stream``. A power-off status update and the reset of
        ``_handle_disconnect`` replace the snapshot, so the identity check
        catches them.

        A current UNKNOWN does not make the result stale: it only says that
        an earlier QPW failed. ``_keep_rebuild_result`` does not copy an
        UNKNOWN that was written in place to the result.
        """
        return self._snapshot.power_state == PowerState.OFF and new_snapshot.power_state != PowerState.OFF

    async def _rebuild_snapshot(self, *, polled: bool = False, metadata_retry: bool = False) -> None:
        """Re-poll all state from the player and swap snapshots atomically.

        A rebuild that is not polled and read an audio track at elapsed time
        0 starts one metadata retry after its swap, unless a poll runs (see
        ``_needs_metadata_retry``).

        Args:
            polled: True for a polled rebuild (``_run_polled_rebuild``). The result is then
                not checked with ``_power_state_makes_rebuild_stale``. It
                is dropped when the snapshot was replaced, a status update
                arrived or a control command was requested while it was built, or
                when nothing changed or the power state is unknown. After the
                swap, ``_apply_polled_transition`` runs.
            metadata_retry: True for the rebuild of ``_run_metadata_retry``,
                which starts no further retry.
        """
        old_snapshot = self._snapshot
        # Record the fields that status updates or command results write in
        # place while the rebuild runs. A polled rebuild drops its result
        # after a status update or a control command instead.
        if not polled:
            old_snapshot.track_writes()
        status_seen = self._status_seen
        control_count = self._client.control_count
        new_snapshot: _Snapshot | None = None
        written: AbstractSet[str] = frozenset()
        try:
            new_snapshot = await self._build_snapshot()
        except Exception:
            _LOGGER.debug("Error rebuilding snapshot", exc_info=True)
        finally:
            self._rebuild_in_progress = False
            if not polled:
                written = old_snapshot.take_writes()

        # If an invalidating streaming event arrived during the rebuild, the
        # result we just built is already stale - skip the swap entirely and
        # let the follow-up rebuild produce the snapshot that gets applied.
        if self._rebuild_pending:
            self._rebuild_pending = False
            self._schedule_rebuild_snapshot()
            return

        if new_snapshot is None:
            return
        # Read here, because ``_keep_rebuild_result`` can copy a newer
        # elapsed time into the result.
        retry_wanted = not polled and not metadata_retry and self._needs_metadata_retry(new_snapshot)
        # QVL reports no level while muted. Keep the last known level.
        if new_snapshot.is_muted and new_snapshot.volume_level is None:
            new_snapshot.volume_level = self._snapshot.volume_level
        if polled:
            # Command results and status updates other than power change the
            # snapshot in place, so the result would overwrite newer values.
            if (
                self._status_seen != status_seen
                or self._client.control_count != control_count
                or not self._keep_polled_result(old_snapshot, new_snapshot)
            ):
                return
        elif not self._keep_rebuild_result(old_snapshot, new_snapshot, written):
            return
        # Atomic swap - any field the rebuild didn't populate falls back to
        # its dataclass default, so no stale value can survive. Kept values:
        # the volume level while muted, for polls the written position that
        # did not move away, and otherwise the fields written in place while
        # the rebuild ran.
        self._snapshot = new_snapshot
        if polled:
            self._apply_polled_transition(old_snapshot, new_snapshot)
        self.async_write_ha_state()
        self._schedule_artwork_fetch()
        # A poll reads the track details at its next rebuild.
        if retry_wanted and self._poll_task is None:
            self._schedule_metadata_retry()

    def _keep_polled_result(self, old_snapshot: _Snapshot, new_snapshot: _Snapshot) -> bool:
        """Return True when the result of a polled rebuild must replace the snapshot.

        Keeps the written position in ``new_snapshot`` when it did not move away.
        """
        if (
            # A power-off command, an accepted power-on command that no read
            # confirmed (``_finish_power_on_command``), a power status update
            # or a disconnect replaces the snapshot.
            self._snapshot is not old_snapshot
            # A failed QPW gives an almost empty snapshot.
            or new_snapshot.power_state == PowerState.UNKNOWN
        ):
            return False
        # Keep the written position and its time stamp when the new
        # position matches the one Home Assistant computes, so a playing
        # or paused player does not change the state at each poll.
        if (
            new_snapshot.media_position is not None
            and new_snapshot.playback_status == old_snapshot.playback_status
            and _position_is_current(
                old_snapshot.media_position,
                old_snapshot.media_position_updated_at,
                new_snapshot.media_position,
                playing=PLAYBACK_TO_STATE.get(new_snapshot.playback_status) == MediaPlayerState.PLAYING,
            )
        ):
            new_snapshot.media_position = old_snapshot.media_position
            new_snapshot.media_position_updated_at = old_snapshot.media_position_updated_at
        return new_snapshot != old_snapshot

    def _keep_rebuild_result(self, old_snapshot: _Snapshot, new_snapshot: _Snapshot, written: AbstractSet[str]) -> bool:
        """Return True when the result of a rebuild that is not polled must replace the snapshot.

        Copies the fields in ``written``, which were written in place while
        the rebuild ran, to ``new_snapshot``. A power state UNKNOWN is not
        copied: the power state that the rebuild read stays.
        """
        if self._snapshot is not old_snapshot or self._power_state_makes_rebuild_stale(new_snapshot):
            # A power update, a power-off command, an accepted power-on
            # command that no read confirmed (``_finish_power_on_command``),
            # a disconnect or the read after a reconnect replaced the
            # snapshot, or an OFF was written in place, so the result is older.
            return False
        if new_snapshot.power_state == PowerState.UNKNOWN:
            # A failed QPW gives an almost empty snapshot.
            return False
        # The rebuild may have queried these values before the writes, so
        # the written values win, also when a field went back to the value
        # it had at the start.
        read_power = new_snapshot.power_state
        for name in written:
            setattr(new_snapshot, name, getattr(old_snapshot, name))
        if old_snapshot.power_state == PowerState.UNKNOWN:
            # A QPW that failed while the rebuild ran can write UNKNOWN in
            # place. It says nothing about the player, so the read value stays.
            new_snapshot.power_state = read_power
        # The position, its time stamp and the elapsed time belong
        # together: when one of them was written, keep all three.
        if not written.isdisjoint(_POSITION_FIELDS):
            for name in _POSITION_FIELDS:
                setattr(new_snapshot, name, getattr(old_snapshot, name))
        return True

    def _apply_power_off(self) -> None:
        """Run the side effects of a power-off.

        Cancels the delayed SVM send, so it does not go to a player that is
        off, cancels a waiting metadata retry, and resets the progress cursor
        and the album art.
        """
        self._cancel_verbose_mode_task()
        self._cancel_metadata_retry()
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
            # "disc_type", "input_source", and "playback" that leaves active
            # playback: ``_clear_playback_metadata`` resets the progress cursor
            # and the album art.
            self._reset_progress_cursor()
            if self._artwork is not None:
                self._artwork.reset()

    @staticmethod
    def _streaming_playback_to_enum(status: str) -> PlaybackStatus:
        """Convert streaming playback string to PlaybackStatus enum."""
        return _STREAMING_PLAYBACK_TO_STATUS.get(status, PlaybackStatus.UNKNOWN)

    @staticmethod
    def _map_input_source_response(raw: str) -> str:
        """Map a raw input source response to a friendly name."""
        return _QIS_REPLY_TO_SOURCE_NAME.get(raw, raw)

    def _parse_time_code_event(self, value: str, *, force: bool = False) -> bool:
        """Parse a streaming time code event: '<title> <chapter> <type> HH:MM:SS'.

        Returns True only if the written position or the duration changed, so
        the caller can skip a state write. An elapsed time that matches the
        position Home Assistant computes keeps the written position and its
        time stamp, unless ``force`` is set.
        """
        parts = value.split()
        if len(parts) < 4:
            return False
        time_type = parts[2]
        seconds = parse_hhmmss(parts[3], _MAX_HOURS)
        if seconds is None:
            return False

        snapshot = self._snapshot
        # Elapsed time (E total / T title / C chapter-track) -> media position.
        if time_type in ("E", "T", "C"):
            snapshot.elapsed = seconds
            if not force and _position_is_current(
                snapshot.media_position,
                snapshot.media_position_updated_at,
                seconds,
                playing=self.state == MediaPlayerState.PLAYING,
            ):
                return False
            self._set_media_position(snapshot, seconds)
            return True
        # Remaining time -> total duration (elapsed + remaining). Title/chapter
        # remaining (X/K) is only a valid duration once the elapsed position is
        # known; total remaining (R) also stands alone as a fallback before then.
        elapsed = snapshot.elapsed
        if time_type == "R":
            duration = elapsed + seconds if elapsed is not None else seconds
        elif time_type in ("X", "K") and elapsed is not None:
            duration = elapsed + seconds
        else:
            return False
        if snapshot.media_duration == duration:
            return False
        snapshot.media_duration = duration
        return True

    @staticmethod
    def _set_media_position(snapshot: _Snapshot, seconds: int) -> None:
        """Update position and timestamp together for HA progress interpolation."""
        snapshot.elapsed = seconds
        snapshot.media_position = seconds
        snapshot.media_position_updated_at = dt_util.utcnow()

    # --- Commands ---

    @override
    async def async_turn_on(self) -> None:
        """Turn the player on and re-enable verbose streaming updates."""
        if not await self._client.power_on():
            # Off is the normal state before a power-on, so it still warns.
            _log_failed_command(self._client.host, "turn_on", warn=self.available)
            return
        await self._read_state_after_power_on()
        self._finish_power_on_command()

    @override
    async def async_turn_off(self) -> None:
        """Turn the player off."""
        if not await self._client.power_off():
            self._check_command("turn_off", accepted=False)
            return
        self._snapshot = _Snapshot(power_state=PowerState.OFF)
        self._apply_power_off()
        self.async_write_ha_state()

    @override
    async def async_media_play(self) -> None:
        """Send play command."""
        if self._snapshot.playback_status != PlaybackStatus.PLAY:
            self._check_command("media_play", accepted=await self._client.play_pause_toggle(playing=False))

    @override
    async def async_media_pause(self) -> None:
        """Send pause command while content plays, also in a fast or slow mode.

        PAU can act as a toggle, so it is not sent in any other status. PAUSE
        and STEP already show as paused.
        """
        status = self._snapshot.playback_status
        if status in _ACTIVE_PLAYBACK and PLAYBACK_TO_STATE.get(status) == MediaPlayerState.PLAYING:
            self._check_command("media_pause", accepted=await self._client.play_pause_toggle(playing=True))

    @override
    async def async_media_stop(self) -> None:
        """Send stop command."""
        self._check_command("media_stop", accepted=await self._client.stop())

    @override
    async def async_media_next_track(self) -> None:
        """Send next track command."""
        self._check_command("media_next_track", accepted=await self._client.next_track())

    @override
    async def async_media_previous_track(self) -> None:
        """Send previous track command."""
        self._check_command("media_previous_track", accepted=await self._client.previous_track())

    @override
    async def async_set_volume_level(self, volume: float) -> None:
        """Set volume level (0..1).

        Pre-20X players that do not answer ``SVL`` step with ``VUP``/``VDN``.
        """
        vol_int = round(volume * 100)
        if not self._svl_ignored:
            reply = await self._client.set_volume(vol_int)
            if reply.answered:
                # An error reply has no value.
                self._check_command("volume_set", accepted=reply.value is not None)
                if reply.value is not None:
                    self._snapshot.volume_level = reply.value / 100.0
                    self.async_write_ha_state()
                return
            if not self._can_mark_set_command_ignored():
                self._check_command("volume_set", accepted=False)
                return
            _LOGGER.debug("No reply to SVL, use VUP/VDN steps in this session")
            self._svl_ignored = True
        await self._step_volume(vol_int)

    def _check_command(self, name: str, *, accepted: bool) -> None:
        """Log the command ``name`` when the player did not accept it.

        ``name`` is the name of the Home Assistant service, for example
        ``media_play``.

        Each caller derives ``accepted`` from the reply shape of its client
        method. The service call does not fail. The log is a warning only
        while the entity is available and the player is not known to be off.
        """
        if not accepted:
            _log_failed_command(
                self._client.host, name, warn=self.available and self._snapshot.power_state != PowerState.OFF
            )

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
                await self._run_volume_steps(await self._read_step_start_volume())
        finally:
            self._volume_target = None
            self._volume_stepping = False
            self.async_write_ha_state()

    async def _read_step_start_volume(self) -> int:
        """Read the level that the volume steps start from and write it to the snapshot.

        Raises:
            HomeAssistantError: The player is muted or the level cannot be read.
        """
        current, muted = await self._client.query_volume()
        if current is None:
            # An unknown mute state (None) keeps the last known one.
            if muted:
                self._snapshot.is_muted = True
            msg = "Cannot set the volume while muted" if muted else "Cannot read the volume level"
            raise HomeAssistantError(msg)
        self._snapshot.is_muted = False
        self._snapshot.volume_level = current / 100.0
        return current

    async def _run_volume_steps(self, current: int) -> None:
        """Send ``VUP``/``VDN`` keys from the level ``current`` until the loop of ``_step_volume`` must stop.

        Raises:
            HomeAssistantError: A step is not accepted.
        """
        # The target is set while ``_step_volume`` runs.
        while (goal := self._volume_target) is not None and goal != current:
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

    @override
    async def async_volume_up(self) -> None:
        """Turn volume up."""
        self._apply_volume_key("volume_up", await self._client.volume_up())

    @override
    async def async_volume_down(self) -> None:
        """Turn volume down."""
        self._apply_volume_key("volume_down", await self._client.volume_down())

    def _apply_volume_key(self, name: str, level: int | None) -> None:
        """Write the level that a VUP or VDN reply gives, or log the failed key.

        While muted, the reply may have no level, so no failure is logged
        then.
        """
        if level is None:
            if not self._snapshot.is_muted:
                self._check_command(name, accepted=False)
            return
        self._snapshot.volume_level = level / 100.0
        self.async_write_ha_state()

    @override
    async def async_mute_volume(self, mute: bool) -> None:
        """Mute/unmute the volume."""
        # Only toggle if the desired state differs from current
        if mute == self._snapshot.is_muted:
            return
        # False is a good UNMUTE reply; only None means failure.
        result = await self._client.mute_toggle()
        self._check_command("volume_mute", accepted=result is not None)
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
            _LOGGER.warning("Player %s has no input source %r for this model", self._client.host, source)
            return
        if not self._sis_ignored:
            reply = await self._client.set_input_source(source_id)
            if reply.answered:
                # An error reply has no value, and a bare "@OK" names no source.
                self._check_command("select_source", accepted=bool(reply.value))
                if reply.value:
                    self._snapshot.current_source = self._map_input_source_response(reply.value)
                    self.async_write_ha_state()
                return
            if not self._can_mark_set_command_ignored():
                self._check_command("select_source", accepted=False)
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
            raw = await self._client.query_input_source()
            if raw is None:
                msg = "Cannot read the current input source"
                raise HomeAssistantError(msg)
            current = parse_ascii_int(raw.partition(" ")[0], 99)
            if current is None:
                msg = f"Cannot read the current input source: {raw!r}"
                raise HomeAssistantError(msg)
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
        self._check_command("dimmer", accepted=(await self._client.dimmer()) is not None)

    async def async_pure_audio_toggle(self) -> None:
        """Toggle Pure Audio mode."""
        self._check_command("pure_audio_toggle", accepted=(await self._client.pure_audio_toggle()) is not None)

    async def async_info_toggle(self) -> None:
        """Show/hide on-screen display."""
        self._check_command("info_toggle", accepted=await self._client.info_toggle())

    async def async_audio_language_toggle(self) -> None:
        """Cycle audio language/channel."""
        self._check_command("audio_language_toggle", accepted=await self._client.audio_language_toggle())

    async def async_subtitle_toggle(self) -> None:
        """Cycle subtitle language."""
        self._check_command("subtitle_toggle", accepted=await self._client.subtitle_toggle())

    async def async_zoom(self) -> None:
        """Cycle zoom / aspect-ratio mode."""
        self._check_command("zoom", accepted=(await self._client.zoom()) is not None)

    async def async_eject(self) -> None:
        """Toggle the disc tray open/closed."""
        self._check_command("eject", accepted=(await self._client.eject_toggle()) is not None)

    async def async_fast_forward(self) -> None:
        """Fast forward (cycles through the player's FF speeds)."""
        self._check_command("fast_forward", accepted=await self._client.fast_forward())

    async def async_fast_reverse(self) -> None:
        """Fast reverse (cycles through the player's rewind speeds)."""
        self._check_command("fast_reverse", accepted=await self._client.fast_reverse())

    async def async_power_toggle(self) -> None:
        """Toggle power, mirroring turn_on/turn_off bookkeeping."""
        was_off = self._snapshot.power_state == PowerState.OFF
        new_state = await self._client.power_toggle()
        if new_state == PowerState.ON:
            await self._read_state_after_power_on()
            self._finish_power_on_command()
        elif new_state == PowerState.OFF:
            self._snapshot = _Snapshot(power_state=PowerState.OFF)
            self._apply_power_off()
            self.async_write_ha_state()
        elif was_off:
            # A toggle from off is a power-on, so it warns like turn_on.
            _log_failed_command(self._client.host, "power_toggle", warn=self.available)
        else:
            self._check_command("power_toggle", accepted=False)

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
        self._apply_repeat_mode_response("repeat_set", new_mode)

    @override
    async def async_set_shuffle(self, shuffle: bool) -> None:
        """Set shuffle on/off (sends ``SRP SHF`` or ``SRP OFF``)."""
        if shuffle == self._snapshot.shuffle:
            return
        # The Oppo player has one combined repeat/shuffle setting, so enabling
        # shuffle clears the current repeat mode and vice versa.
        target = RepeatMode.SHUFFLE if shuffle else RepeatMode.OFF
        new_mode = await self._client.set_repeat_mode(target)
        self._apply_repeat_mode_response("shuffle_set", new_mode)

    def _apply_repeat_mode_response(self, name: str, new_mode: RepeatMode) -> None:
        """Update repeat/shuffle from a SRP response and push state.

        An error reply or no reply gives ``RepeatMode.UNKNOWN``, which logs
        the failed command ``name``.
        """
        mapped = _OPPO_TO_HA_REPEAT.get(new_mode)
        if mapped is None:
            self._check_command(name, accepted=False)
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
    Power/playback/mute are tracked optimistically as a fallback for
    when the push connection is down (e.g. right after HA restarts, before
    the socket reconnects) - ``assumed_state`` reflects which is currently in
    effect. The volume level is known only from push updates. The last mute
    state and volume level are restored across restarts; the power state is
    not, because the first connect sets it.

    A power-on sets an assumed ON state and starts a grace time of
    ``_MAGNETAR_POWER_ON_GRACE`` seconds, because a player that wakes up
    takes a while to connect and to push its state. In that time a failed or
    new connection and a connection loss do not set OFF. A play state or a
    power-off push ends the grace time. When it ends with no such push, the
    state is set to OFF.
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
        # Cancels the timer of the power-on grace time. None while no grace time runs.
        self._power_on_grace_unsub: CALLBACK_TYPE | None = None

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

        Volume is step-only and mute is a toggle - the client has no
        set-volume command, no discrete mute command and no query for the
        level or the mute state. Both are known only from push updates.
        Source selection and repeat/shuffle are likewise unavailable.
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
        for name in ("hdr", "four_k", "color_space", "deep_color", "frame_rate", "channel", "frequency"):
            value = getattr(play_state, name)
            if value:
                attrs[name] = value
        return attrs

    @override
    async def async_added_to_hass(self) -> None:
        """Run when entity is added to hass.

        Restore the last mute state and volume level (used as a fallback
        until the push channel reports them), then connect and start the
        push channel - retried automatically if it fails now (e.g. the
        player is off at HA startup).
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
        """Restore the mute state and the volume level from the previous run.

        The power and playback state are not restored: the first connect
        attempt sets the power state a few seconds after startup.
        """
        muted = last_state.attributes.get(ATTR_MEDIA_VOLUME_MUTED)
        if isinstance(muted, bool):
            self._is_muted = muted
        volume = last_state.attributes.get(ATTR_MEDIA_VOLUME_LEVEL)
        # Home Assistant levels are 0 to 1. NaN fails the range check.
        if isinstance(volume, (int, float)) and not isinstance(volume, bool) and 0 <= volume <= 1:
            self._volume_level = float(volume)

    async def _connect_and_stream(self) -> None:
        """Connect, enable the push channel, and start streaming.

        The scheduler retries if no reader runs at the end.
        """
        result = await self._client.connect()
        if result is ConnectResult.FAILED:
            # There's no way to tell "player is off" from "player is unreachable
            # on the network" - treat both as off rather than leaving the last assumed
            # power state in place. The power-on grace time keeps the assumed ON.
            self._set_off_unless_power_on_grace()
            return
        # TCP connect succeeding doesn't mean the player is on - Magnetar's network
        # stack stays reachable in deep sleep, but doesn't respond to commands or
        # send messages, so we assume player is off as default when connectable.
        # A socket that a command already opened keeps the state that command set.
        if result is ConnectResult.OPENED:
            self._set_off_unless_power_on_grace()
        await self._client.enable_metadata_push()
        if not self._client.connected:
            return
        await self._client.start_streaming(self._handle_push_event, on_disconnect=self._handle_disconnect)

    def _set_off_unless_power_on_grace(self) -> None:
        """Set the power state to OFF and write it, unless the power-on grace time runs."""
        if self._power_on_grace_unsub is not None:
            return
        self._power_state = PowerState.OFF
        self.async_write_ha_state()

    def _start_power_on_grace(self) -> None:
        """Start the power-on grace time, replacing one that runs."""
        self._cancel_power_on_grace()
        self._power_on_grace_unsub = async_call_later(
            self.hass, _MAGNETAR_POWER_ON_GRACE, HassJob(self._on_power_on_grace_end)
        )

    def _cancel_power_on_grace(self) -> None:
        """End the power-on grace time without a state change."""
        if self._power_on_grace_unsub is not None:
            self._power_on_grace_unsub()
            self._power_on_grace_unsub = None

    @callback
    def _on_power_on_grace_end(self, _now: datetime) -> None:
        """Set OFF when the grace time ends: no play state or power-off push came since the power-on."""
        self._power_on_grace_unsub = None
        self._power_state = PowerState.OFF
        self.async_write_ha_state()

    @callback
    def _handle_disconnect(self) -> None:
        """Handle push-channel loss: treat the player as off (see
        `_connect_and_stream`) unless the power-on grace time runs, drop real
        now-playing data, and schedule a reconnect.
        """
        self._reset_session_state()
        self.async_write_ha_state()
        if self._reconnect_scheduler is not None:
            self._reconnect_scheduler.schedule()

    def _reset_session_state(self) -> None:
        """Drop all state of the push session. Used on connection loss and on removal.

        The power state stays as it is while the power-on grace time runs.
        """
        if self._power_on_grace_unsub is None:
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
        """Handle a push event from the player (see MagnetarClient).

        Writes the state only when it changed. A position that matches the
        one Home Assistant computes is not a change.
        """
        changed = not self._push_active
        self._push_active = True
        if isinstance(event, MagnetarVolumeUpdate):
            changed |= self._apply_volume_update(event)
        else:
            # A play state or a power-off push gives the real power state.
            self._cancel_power_on_grace()
            if isinstance(event, MagnetarPlayState):
                changed |= self._apply_play_state(event)
            else:
                self._apply_power_off()
                changed = True
        if changed:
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

    def _apply_play_state(self, event: MagnetarPlayState) -> bool:
        """Update real power/playback/now-playing state from a push update.

        Returns True when the entity state changed. The position and its
        time stamp change only when the position differs from the one Home
        Assistant computes, or together with another change. So a paused
        player keeps its time stamp.
        """
        prev = self._play_state
        prev_power = self._power_state
        prev_playback = self._playback_status
        self._power_state = PowerState.ON
        playback = _MAGNETAR_STATE_TO_PLAYBACK.get(event.state.strip().lower())
        if playback is not None:
            self._playback_status = playback
        elif event.state:
            _LOGGER.debug("Unrecognized Magnetar playback state %r", event.state)

        self._play_state = event
        # The player sends the current time about once per second. Only the
        # other fields can change the attributes below.
        changed = (
            prev is None
            or prev_power != PowerState.ON
            or prev_playback != self._playback_status
            or replace(prev, curr_time=event.curr_time) != event
        )
        if changed:
            self._apply_media_info(event)

        media_changed = changed
        position = parse_hhmmss(event.curr_time, _MAX_HOURS) if event.curr_time else None
        # With another change, for example play <-> pause, the position gets a
        # new time stamp, so Home Assistant computes from the right start.
        if position is not None and (
            changed
            or not _position_is_current(
                self._media_position,
                self._media_position_updated_at,
                position,
                playing=self.state == MediaPlayerState.PLAYING,
            )
        ):
            self._media_position = position
            self._media_position_updated_at = dt_util.utcnow()
            changed = True
        # A cache hit can write the state at once, so the position must be set first.
        if media_changed:
            self._schedule_artwork_fetch()
        return changed

    def _apply_media_info(self, event: MagnetarPlayState) -> None:
        """Set the content type, title, artist, album and duration from a push update."""
        if event.media_type in _MAGNETAR_AUDIO_MEDIA_TYPES:
            self._media_content_type = MediaType.MUSIC
        elif event.media_type in _MAGNETAR_VIDEO_MEDIA_TYPES:
            self._media_content_type = MediaType.VIDEO
        else:
            self._media_content_type = None

        self._media_title = event.track_title or event.title or event.file_name
        self._media_artist = event.disc_artist or event.artist
        self._media_album = event.disc_title
        self._media_duration = parse_hhmmss(event.total_time, _MAX_HOURS) if event.total_time else None

    def _apply_volume_update(self, event: MagnetarVolumeUpdate) -> bool:
        """Update real volume/mute state from a push update. Returns True when it changed.

        A mute state or a volume that the update does not give (None) keeps the last value.
        """
        old = (self._is_muted, self._volume_level)
        if event.muted is not None:
            self._is_muted = event.muted
        if event.volume is not None:
            self._volume_level = event.volume / 100.0
        return (self._is_muted, self._volume_level) != old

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
        """Run when entity is removed from hass.

        If the removal is cancelled while it waits for the reconnect attempt,
        it still closes the connection and drops the session state.
        """
        # First, so the timer cannot fire during the waits below.
        self._cancel_power_on_grace()
        try:
            if self._reconnect_scheduler is not None:
                await self._reconnect_scheduler.stop()
        finally:
            try:
                await self._client.disconnect()
                if self._artwork is not None:
                    await self._artwork.close()
            finally:
                # A power-on during the waits above can start the timer again.
                self._cancel_power_on_grace()
                # The entity object can be added again, so start that from a clean state.
                self._reset_session_state()

    def _set_power(self, power: PowerState, playback: PlaybackStatus) -> None:
        """Set the assumed power/playback state and push it to Home Assistant."""
        self._power_state = power
        self._playback_status = playback
        self.async_write_ha_state()

    def _check_command(self, name: str, *, accepted: bool) -> None:
        """Log the command ``name`` when the client could not send it.

        ``name`` is the name of the Home Assistant service, for example
        ``media_play``.

        The service call does not fail. The log is a warning only while the
        player is not known to be off.
        """
        if not accepted:
            _log_failed_command(self._client.host, name, warn=self._power_state != PowerState.OFF)

    # --- Commands ---
    #
    # Without the push channel the player reports no state, so it is tracked
    # optimistically. The fire-and-forget power semantics (Wake-on-LAN,
    # ignoring the send result) live in ``MagnetarClient``, which returns the
    # assumed ``PowerState``; the entity just reflects it. Playback and mute,
    # by contrast, are only meaningful when the player is reachable, so they
    # reflect the send result.

    @override
    async def async_turn_on(self) -> None:
        """Turn the player on (state is assumed - see MagnetarClient).

        Starts the power-on grace time (see the class docstring). Starts a
        connect attempt, unless the push reader already runs.

        When push updates already show the player as on, the command is
        still sent, but no grace time starts and the playback state stays.
        The assumed state is written only when the grace time of this call
        still runs after the command: a turn off, a removal or a play state
        push during the command ends it, and their state stays.
        """
        grace: CALLBACK_TYPE | None = None
        if not (self._push_active and self._power_state == PowerState.ON):
            # Started before the wait, so a removal or a turn off during the
            # wait cancels it.
            self._start_power_on_grace()
            grace = self._power_on_grace_unsub
        try:
            power = await self._client.power_on()
        except BaseException:
            # Also a cancel of the service call. The power-on may not have been sent.
            if grace is not None and self._power_on_grace_unsub is grace:
                self._cancel_power_on_grace()
            raise
        if grace is not None and self._power_on_grace_unsub is grace:
            self._set_power(power, PlaybackStatus.STOP)
        if self._reconnect_scheduler is not None and not self._client.streaming:
            self._reconnect_scheduler.run_now()

    @override
    async def async_turn_off(self) -> None:
        """Turn the player off (state is assumed) and end the power-on grace time."""
        power = await self._client.power_off()
        # After the wait, so it also ends a grace time that a turn on started during the wait.
        self._cancel_power_on_grace()
        self._set_power(power, PlaybackStatus.UNKNOWN)

    async def async_power_toggle(self) -> None:
        """Toggle power.

        Direction is resolved from the current power state; from off/unknown
        this wakes the player like ``turn_on``.
        """
        if self._power_state == PowerState.ON:
            await self.async_turn_off()
        else:
            await self.async_turn_on()

    @override
    async def async_media_play(self) -> None:
        """Start playback, reflecting whether the command was sent."""
        sent = await self._client.play()
        self._check_command("media_play", accepted=sent)
        if sent:
            self._power_state = PowerState.ON
            self._playback_status = PlaybackStatus.PLAY
            self.async_write_ha_state()

    @override
    async def async_media_pause(self) -> None:
        """Pause playback, reflecting whether the command was sent."""
        sent = await self._client.pause()
        self._check_command("media_pause", accepted=sent)
        if sent:
            self._playback_status = PlaybackStatus.PAUSE
            self.async_write_ha_state()

    @override
    async def async_media_stop(self) -> None:
        """Stop playback, reflecting whether the command was sent."""
        sent = await self._client.stop()
        self._check_command("media_stop", accepted=sent)
        if sent:
            self._playback_status = PlaybackStatus.STOP
            self.async_write_ha_state()

    @override
    async def async_media_next_track(self) -> None:
        """Send next track command."""
        self._check_command("media_next_track", accepted=await self._client.next_track())

    @override
    async def async_media_previous_track(self) -> None:
        """Send previous track command."""
        self._check_command("media_previous_track", accepted=await self._client.previous_track())

    @override
    async def async_volume_up(self) -> None:
        """Raise volume by one step."""
        self._check_command("volume_up", accepted=await self._client.volume_up())

    @override
    async def async_volume_down(self) -> None:
        """Lower volume by one step."""
        self._check_command("volume_down", accepted=await self._client.volume_down())

    @override
    async def async_mute_volume(self, mute: bool) -> None:
        """Toggle mute when ``mute`` differs from the last known mute state.

        The client has only a mute toggle. Push updates report the real mute
        state.
        """
        if mute == self._is_muted:
            return
        sent = await self._client.mute_toggle()
        self._check_command("volume_mute", accepted=sent)
        if sent:
            self._is_muted = mute
            self.async_write_ha_state()

    async def async_dimmer(self) -> None:
        """Cycle the front-panel dimmer."""
        self._check_command("dimmer", accepted=await self._client.dimmer())

    async def async_pure_audio_toggle(self) -> None:
        """Toggle Pure Audio mode."""
        self._check_command("pure_audio_toggle", accepted=await self._client.pure_audio_toggle())

    async def async_info_toggle(self) -> None:
        """Show/hide on-screen display."""
        self._check_command("info_toggle", accepted=await self._client.info_toggle())

    async def async_audio_language_toggle(self) -> None:
        """Cycle audio language/channel."""
        self._check_command("audio_language_toggle", accepted=await self._client.audio_language_toggle())

    async def async_subtitle_toggle(self) -> None:
        """Cycle subtitle language."""
        self._check_command("subtitle_toggle", accepted=await self._client.subtitle_toggle())

    async def async_zoom(self) -> None:
        """Cycle zoom / aspect-ratio mode."""
        self._check_command("zoom", accepted=await self._client.zoom())

    async def async_eject(self) -> None:
        """Toggle the disc tray open/closed."""
        self._check_command("eject", accepted=await self._client.eject_toggle())

    async def async_fast_forward(self) -> None:
        """Fast forward (cycles through the player's FF speeds)."""
        self._check_command("fast_forward", accepted=await self._client.fast_forward())

    async def async_fast_reverse(self) -> None:
        """Fast reverse (cycles through the player's rewind speeds)."""
        self._check_command("fast_reverse", accepted=await self._client.fast_reverse())

"""Tests for the pre-20X poll and the volume and input source fallbacks."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
from datetime import timedelta
import re
from typing import TYPE_CHECKING, Any, override

from custom_components.oppo_udp import media_player
from custom_components.oppo_udp.const import HDMI_BACK, MODEL_BDP10X, MODEL_UDP203, SRC_RESP_HDMI_BACK
from custom_components.oppo_udp.media_player import OppoUDPMediaPlayer, _Snapshot
from custom_components.oppo_udp.oppo_client import (
    DiscType,
    OppoClient,
    PlaybackStatus,
    PowerState,
    RepeatMode,
    SetReply,
)
from custom_components.oppo_udp.oppo_http_client import HttpQueryError, OppoHttpMusicInfo
from custom_components.oppo_udp.task_util import cancel_and_wait, request_cancel
import pytest

from homeassistant.exceptions import HomeAssistantError

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


class FakeHass:
    """Starts tasks eagerly, like Home Assistant, and records the background tasks."""

    def __init__(self) -> None:
        """Start with no background tasks."""
        self.background_tasks: list[asyncio.Task[None]] = []

    def async_create_task(
        self, coro: Coroutine[Any, Any, None], name: str | None = None, *, eager_start: bool = True
    ) -> asyncio.Task[None]:
        """Start a task."""
        return asyncio.Task(coro, name=name, eager_start=eager_start)

    def async_create_background_task(
        self, coro: Coroutine[Any, Any, None], name: str, *, eager_start: bool = True
    ) -> asyncio.Task[None]:
        """Start a background task."""
        task = asyncio.Task(coro, name=name, eager_start=eager_start)
        self.background_tasks.append(task)
        return task


class FakeClient:
    """Player model with the client methods the entity uses."""

    host = "192.0.2.1"

    def __init__(self) -> None:
        """Start with a player that is on and ignores set commands."""
        self.streaming = True
        self.connected = True
        self.power = PowerState.ON
        self.volume = 20
        self.volume_step = 1
        self.muted = False
        # QVL gets no reply.
        self.qvl_fails = False
        self.playback = PlaybackStatus.STOP
        self.input = 0
        self.qis_raw: str | None = None
        self.qis_no_reply = False
        self.answer_set_commands = False
        # Answer set commands with an error reply.
        self.set_command_error = False
        self.volume_max = 100
        # Keys whose reply arrived.
        self.completed_keys: list[str] = []
        self.failing_keys: set[str] = set()
        self.commands: list[str] = []
        self.control_count = 0
        self.qvl_count = 0
        self.writes = 0
        # When set, this key waits on it, so a test can hold the input menu.
        self.key_gate: tuple[str, asyncio.Event] | None = None
        self.builds = 0
        # When set, QPW waits on it, so a test can hold a rebuild.
        self.build_gate: asyncio.Event | None = None
        self.on_start_streaming: Callable[[Callable[[tuple[str, str]], None]], None] | None = None

    def _control(self, command: str) -> None:
        self.control_count += 1
        self.commands.append(command)

    async def _key(self, command: str) -> bool:
        self._control(command)
        await asyncio.sleep(0)
        if self.key_gate is not None and self.key_gate[0] == command:
            await self.key_gate[1].wait()
        self.completed_keys.append(command)
        return command not in self.failing_keys

    async def connect(self) -> media_player.ConnectResult:
        """Open the connection."""
        return media_player.ConnectResult.OPENED

    async def disconnect(self) -> None:
        """Close the connection."""
        self.streaming = False
        self.connected = False

    async def start_streaming(self, callback: Callable[[tuple[str, str]], None], on_disconnect: Any = None) -> None:
        """Start the reader."""
        del on_disconnect
        if self.on_start_streaming is not None:
            self.on_start_streaming(callback)

    async def query_power_status(self) -> PowerState:
        """Return the power state."""
        self.builds += 1
        if self.build_gate is not None:
            await self.build_gate.wait()
        return self.power

    async def query_playback_status(self) -> PlaybackStatus:
        """Return the playback status, stopped by default."""
        return self.playback

    async def query_volume(self) -> tuple[int | None, bool | None]:
        """Return the volume, or no volume and an unknown mute state when QVL fails."""
        self.qvl_count += 1
        if self.qvl_fails:
            return None, None
        if self.muted:
            return None, True
        return self.volume, False

    async def query_input_source(self) -> str | None:
        """Return the input source."""
        if self.qis_no_reply:
            return None
        if self.qis_raw is not None:
            return self.qis_raw
        return f"{self.input} INPUT"

    async def query_disc_type(self) -> DiscType:
        """Return no disc."""
        return DiscType.NO_DISC

    async def query_hdmi_resolution(self) -> str | None:
        """Return no resolution."""
        return None

    async def power_on(self) -> bool:
        """Turn the player on."""
        self._control("PON")
        self.power = PowerState.ON
        return True

    async def power_toggle(self) -> PowerState:
        """Toggle the power and return the new state."""
        self._control("POW")
        self.power = PowerState.OFF if self.power == PowerState.ON else PowerState.ON
        return self.power

    async def set_verbose_mode(self, mode: int) -> bool:
        """Ignore SVM."""
        self._control(f"SVM {mode}")
        return False

    async def set_volume(self, volume: int) -> SetReply[int]:
        """Answer SVL only when set commands are answered."""
        self._control(f"SVL {volume}")
        if self.set_command_error:
            return SetReply(answered=True, value=None)
        if not self.answer_set_commands:
            return SetReply(answered=False, value=None)
        self.volume = volume
        return SetReply(answered=True, value=volume)

    async def set_input_source(self, source_id: int) -> SetReply[str]:
        """Answer SIS only when set commands are answered."""
        self._control(f"SIS {source_id}")
        if self.set_command_error:
            return SetReply(answered=True, value=None)
        if not self.answer_set_commands:
            return SetReply(answered=False, value=None)
        self.input = source_id
        return SetReply(answered=True, value=f"{source_id} INPUT")

    async def volume_up(self) -> int | None:
        """Step the volume up."""
        if not await self._key("VUP"):
            return None
        self.volume = min(self.volume_max, self.volume + self.volume_step)
        return self.volume

    async def volume_down(self) -> int | None:
        """Step the volume down."""
        if not await self._key("VDN"):
            return None
        self.volume = max(0, self.volume - self.volume_step)
        return self.volume

    async def mute_toggle(self) -> bool | None:
        """Toggle mute."""
        if not await self._key("MUT"):
            return None
        self.muted = not self.muted
        return self.muted

    async def input_menu(self) -> bool:
        """Press INPUT."""
        return await self._key("SRC")

    async def navigate_up(self) -> bool:
        """Press up."""
        return await self._key("NUP")

    async def navigate_down(self) -> bool:
        """Press down."""
        return await self._key("NDN")

    async def select(self) -> bool:
        """Press ENTER."""
        return await self._key("SEL")

    async def return_back(self) -> bool:
        """Press RETURN."""
        return await self._key("RET")


class TrackClient(FakeClient):
    """Player that plays an audio disc and answers the playback detail queries."""

    def __init__(self) -> None:
        """Start 30 seconds into a CD track."""
        super().__init__()
        self.playback = PlaybackStatus.PLAY
        self.disc = DiscType.CD_AUDIO
        self.elapsed: int | None = 30
        self.remaining: int | None = 200

    @override
    async def query_disc_type(self) -> DiscType:
        """Return the disc type."""
        return self.disc

    async def query_repeat_mode(self) -> RepeatMode:
        """Return repeat off."""
        return RepeatMode.OFF

    async def query_track_elapsed_time(self) -> int | None:
        """Return the elapsed time."""
        return self.elapsed

    async def query_track_remaining_time(self) -> int | None:
        """Return the remaining time."""
        return self.remaining

    async def query_total_elapsed_time(self) -> int | None:
        """Return the elapsed time."""
        return self.elapsed

    async def query_total_remaining_time(self) -> int | None:
        """Return the remaining time."""
        return self.remaining

    async def query_track_name(self) -> str | None:
        """Return the track name."""
        return "Song"

    async def query_track_album(self) -> str | None:
        """Return the album."""
        return "Album"

    async def query_track_performer(self) -> str | None:
        """Return the artist."""
        return "Artist"

    async def query_audio_type(self) -> str | None:
        """Return the audio type."""
        return "PCM"

    async def play_pause_toggle(self, *, playing: bool) -> bool:
        """Accept PAU or PLA."""
        self._control("PAU" if playing else "PLA")
        return True


@pytest.fixture(autouse=True)
def no_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the poll, menu key and verbose-mode waits."""
    monkeypatch.setattr(media_player, "_POLL_INTERVAL", 0)
    monkeypatch.setattr(media_player, "_VERBOSE_MODE_POWER_ON_DELAY", 0)
    monkeypatch.setattr(media_player, "_MENU_KEY_INTERVAL", 0)


NAVIGATION_KEY_ERROR = "The player did not accept a navigation key in the input menu"


def make_entity(client: FakeClient, model: str = MODEL_BDP10X) -> OppoUDPMediaPlayer:
    """Create an entity that is on and counts its state writes in ``client.writes``."""
    entity = OppoUDPMediaPlayer(client, "Test", model, "entry")  # pyright: ignore[reportArgumentType]
    entity.hass = FakeHass()  # pyright: ignore[reportAttributeAccessIssue]

    def count_write() -> None:
        client.writes += 1

    entity.async_write_ha_state = count_write  # pyright: ignore[reportAttributeAccessIssue]
    entity._snapshot.power_state = PowerState.ON
    return entity


def exact(message: str) -> str:
    """Return a pattern for ``pytest.raises`` that matches only this message."""
    return f"^{re.escape(message)}$"


async def spin(rounds: int = 50) -> None:
    """Let other tasks run."""
    for _ in range(rounds):
        await asyncio.sleep(0)


async def stop(entity: OppoUDPMediaPlayer) -> None:
    """Cancel all tasks of the entity and wait until they end.

    ``_stop_poll`` already cancels the poll tasks, so the cancel here must not
    cancel them a second time.
    """
    entity._stop_poll()
    tasks = list(entity._tasks)
    for task in tasks:
        request_cancel(task)
    for task in tasks:
        await cancel_and_wait(task)


async def test_poll_runs_with_eager_tasks() -> None:
    """The poll rebuilds the snapshot although the task starts eagerly."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    client.volume = 35
    await spin()
    assert client.builds > 1
    assert entity._snapshot.volume_level == 0.35
    await stop(entity)


async def test_status_update_stops_poll_unknown_does_not() -> None:
    """A late command reply does not stop the poll, a status update does."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    entity._on_streaming_event(("unknown", "SVL OK 20"))
    poll = entity._poll_task
    assert poll is not None
    entity._on_streaming_event(("volume", "30"))
    assert entity._poll_task is None
    await spin()
    # The poll ends by itself, it is not cancelled.
    assert poll.done()
    assert not poll.cancelled()
    builds = client.builds
    await spin()
    assert client.builds == builds
    await stop(entity)


async def test_soft_stop_runs_pending_rebuild() -> None:
    """A rebuild requested during a polled rebuild runs after the poll stops."""
    client = FakeClient()
    entity = make_entity(client)
    client.build_gate = asyncio.Event()
    entity._start_poll()
    await spin()
    assert entity._rebuild_in_progress
    builds = client.builds
    entity._on_streaming_event(("power", "on"))
    assert entity._poll_task is None
    assert entity._rebuild_pending
    client.volume = 44
    client.build_gate.set()
    await spin()
    assert client.builds == builds + 1
    assert not entity._rebuild_pending
    assert entity._snapshot.volume_level == 0.44
    await stop(entity)


async def test_finishing_poll_ends_after_its_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finishing poll ends right after its rebuild, without another sleep."""
    client = FakeClient()
    entity = make_entity(client)
    client.build_gate = asyncio.Event()
    entity._start_poll()
    await spin()
    assert entity._rebuild_in_progress
    poll = entity._poll_task
    assert poll is not None
    monkeypatch.setattr(media_player, "_POLL_INTERVAL", 3600)
    entity._on_streaming_event(("volume", "30"))
    client.build_gate.set()
    await spin()
    assert poll.done()
    assert not poll.cancelled()
    await stop(entity)


async def test_cancelled_turn_on_keeps_pending_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancel of turn on during its read does not lose a requested rebuild."""
    # The poll sleeps, so the only rebuild is the read of turn on.
    monkeypatch.setattr(media_player, "_POLL_INTERVAL", 3600)
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    entity._start_poll()
    client.build_gate = asyncio.Event()
    turn_on = asyncio.create_task(entity.async_turn_on())
    await spin()
    assert entity._rebuild_in_progress
    builds = client.builds
    # The read runs in a short task that removal cancels and Home Assistant waits for.
    read = next(t for t in entity._tasks if t.get_name().startswith("oppo_udp_read_after_power_on"))
    assert isinstance(entity.hass, FakeHass)
    assert read not in entity.hass.background_tasks
    entity._on_streaming_event(("power", "on"))
    assert entity._rebuild_pending
    turn_on.cancel()
    await spin()
    assert turn_on.cancelled()
    client.build_gate.set()
    await spin()
    assert client.builds > builds
    assert not entity._rebuild_pending
    assert not entity._rebuild_in_progress
    await stop(entity)


async def test_status_update_before_poll_start_skips_poll() -> None:
    """A status update during the stream start means no poll is needed."""
    client = FakeClient()
    client.on_start_streaming = lambda callback: callback(("volume", "25"))
    entity = make_entity(client)
    await entity._connect_and_stream()
    assert entity._poll_task is None
    await stop(entity)


async def test_udp20x_does_not_poll() -> None:
    """UDP-20X players only use status updates."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    await entity._connect_and_stream()
    assert entity._poll_task is None
    await stop(entity)


@pytest.mark.parametrize(("command_sent", "expected"), [(True, 0.2), (False, 0.5)])
async def test_polled_result_dropped_after_control_command(command_sent: bool, expected: float) -> None:
    """A command sent during a polled rebuild drops its result."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.volume_level = 0.2
    client.build_gate = asyncio.Event()
    entity._start_poll()
    await spin()
    client.volume = 50
    if command_sent:
        client.control_count += 1
    entity._finish_poll()
    client.build_gate.set()
    await spin()
    assert entity._snapshot.volume_level == expected
    await stop(entity)


async def test_polled_result_dropped_when_snapshot_replaced() -> None:
    """A power-off during a polled rebuild drops its result."""
    client = FakeClient()
    entity = make_entity(client)
    client.build_gate = asyncio.Event()
    entity._start_poll()
    await spin()
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    entity._finish_poll()
    client.build_gate.set()
    await spin()
    assert entity._snapshot.power_state == PowerState.OFF
    await stop(entity)


async def test_polled_result_dropped_after_status_update() -> None:
    """A status update during a polled rebuild wins over its result."""
    client = FakeClient()
    entity = make_entity(client)
    client.build_gate = asyncio.Event()
    entity._start_poll()
    await spin()
    client.volume = 50
    entity._on_streaming_event(("volume", "30"))
    client.build_gate.set()
    await spin()
    assert entity._snapshot.volume_level == 0.3
    await stop(entity)


async def test_poll_without_change_does_not_write() -> None:
    """A polled result equal to the snapshot writes no state."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    await spin()
    writes = client.writes
    builds = client.builds
    await spin()
    assert client.builds > builds
    assert client.writes == writes
    await stop(entity)


async def test_poll_keeps_volume_level_while_muted() -> None:
    """A muted player keeps its last known volume level on a poll."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.volume_level = 0.25

    async def build() -> _Snapshot:
        return _Snapshot(power_state=PowerState.ON, is_muted=True, volume_level=None)

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=True)
    assert entity._snapshot.is_muted
    assert entity._snapshot.volume_level == 0.25


async def test_poll_muted_without_change_does_not_write() -> None:
    """The kept level counts in the equality check, so a muted poll with no change writes nothing."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot = _Snapshot(power_state=PowerState.ON, is_muted=True, volume_level=0.25)

    async def build() -> _Snapshot:
        return _Snapshot(power_state=PowerState.ON, is_muted=True, volume_level=None)

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=True)
    assert client.writes == 0
    assert entity._snapshot.volume_level == 0.25


async def test_rebuild_keeps_volume_level_while_muted() -> None:
    """A rebuild after a status update also keeps the last known level while muted."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.volume_level = 0.25

    async def build() -> _Snapshot:
        return _Snapshot(power_state=PowerState.ON, is_muted=True, volume_level=None)

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot()
    assert entity._snapshot.is_muted
    assert entity._snapshot.volume_level == 0.25


async def test_poll_keeps_position_time_stamp() -> None:
    """A position that did not move keeps its time stamp."""
    client = FakeClient()
    entity = make_entity(client)
    stamp = media_player.dt_util.utcnow()
    entity._snapshot.media_position = 10
    entity._snapshot.media_position_updated_at = stamp

    async def build() -> _Snapshot:
        return _Snapshot(power_state=PowerState.ON, media_position=10, media_position_updated_at=None)

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=True)
    assert entity._snapshot.media_position_updated_at == stamp


class FakeArtwork:
    """Records album art resets and fetches in order."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls: list[str] = []

    @property
    def resets(self) -> int:
        """Return the number of resets."""
        return self.calls.count("reset")

    def reset(self) -> None:
        """Record a reset."""
        self.calls.append("reset")

    def clear(self) -> None:
        """Record a clear."""
        self.calls.append("clear")

    def schedule(self, artist: str | None, album: str | None, track: str | None, *, clear_without_key: bool) -> None:
        """Record a fetch."""
        del artist, album, track, clear_without_key
        self.calls.append("schedule")


@pytest.mark.parametrize(
    ("playback", "disc_type", "source", "resets"),
    [
        (PlaybackStatus.STOP, "cdda", None, 1),
        (PlaybackStatus.PLAY, "sacd", None, 1),
        (PlaybackStatus.PLAY, "cdda", "HDMI Back", 1),
        (PlaybackStatus.PAUSE, "cdda", None, 0),
        (PlaybackStatus.FAST_FORWARD, "cdda", None, 0),
    ],
)
async def test_poll_clears_album_art(playback: PlaybackStatus, disc_type: str, source: str | None, resets: int) -> None:
    """A polled stop, disc change or source change clears the album art and the progress cursor."""
    client = FakeClient()
    entity = make_entity(client)
    artwork = FakeArtwork()
    entity._artwork = artwork  # pyright: ignore[reportAttributeAccessIssue]
    entity.async_write_ha_state = lambda: artwork.calls.append("write")  # pyright: ignore[reportAttributeAccessIssue]
    entity._snapshot.playback_status = PlaybackStatus.PLAY
    entity._snapshot.disc_type = "cdda"
    entity._last_progress_title = 1

    async def build() -> _Snapshot:
        return _Snapshot(
            power_state=PowerState.ON, playback_status=playback, disc_type=disc_type, current_source=source
        )

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=True)
    assert artwork.resets == resets
    # A reset after the fetch would drop the new album art.
    assert artwork.calls[-1] == "schedule"
    # The transition runs before the state write.
    assert artwork.calls.index("write") > (artwork.calls.index("reset") if resets else -1)
    assert (entity._last_progress_title is None) == bool(resets)


@pytest.mark.parametrize("old_power", [PowerState.OFF, PowerState.UNKNOWN])
@pytest.mark.parametrize(("requested", "svm_sent"), [(False, True), (True, False)])
async def test_polled_power_on_sends_svm(old_power: PowerState, requested: bool, svm_sent: bool) -> None:
    """A polled power-on sends SVM unless it was sent in this power cycle."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.power_state = old_power
    # Same disc and source as the poll reads, so only the power branch resets the cursor.
    entity._snapshot.disc_type = DiscType.NO_DISC.value
    entity._snapshot.current_source = "0 INPUT"
    entity._verbose_mode_requested = requested
    entity._last_progress_title = 1
    entity._start_poll()
    await spin()
    assert entity._snapshot.power_state == PowerState.ON
    assert entity._last_progress_title is None
    assert ("SVM 3" in client.commands) == svm_sent
    await stop(entity)


async def test_disconnect_cancels_finishing_poll() -> None:
    """A disconnect also cancels a poll that finishes its last rebuild."""
    client = FakeClient()
    entity = make_entity(client)
    client.build_gate = asyncio.Event()
    entity._start_poll()
    await spin()
    task = entity._poll_task
    assert task is not None
    entity._on_streaming_event(("volume", "30"))
    assert entity._poll_finishing_task is task
    entity._handle_disconnect()
    await spin(2)
    assert task.cancelled()


async def test_polled_power_off_cancels_svm() -> None:
    """A polled power-off cancels a waiting verbose-mode task."""
    client = FakeClient()
    entity = make_entity(client)
    client.power = PowerState.OFF
    artwork = FakeArtwork()
    entity._artwork = artwork  # pyright: ignore[reportAttributeAccessIssue]
    verbose_task = entity._create_task(asyncio.sleep(3600), "sleep")
    entity._verbose_mode_task = verbose_task
    entity._verbose_mode_requested = True
    entity._last_progress_title = 1
    entity._start_poll()
    await spin()
    assert entity._snapshot.power_state == PowerState.OFF
    assert verbose_task.cancelled()
    assert not entity._verbose_mode_requested
    assert entity._last_progress_title is None
    assert artwork.resets >= 1
    await stop(entity)


async def test_svm_once_per_power_cycle() -> None:
    """A polled power-on sends SVM once, and again after a polled power-off."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.power_state = PowerState.OFF
    await entity.async_turn_on()
    entity._start_poll()
    await spin()
    assert client.commands == ["PON", "SVM 3"]
    await spin()
    assert client.commands == ["PON", "SVM 3"]
    client.power = PowerState.OFF
    await spin()
    client.power = PowerState.ON
    await spin()
    assert client.commands == ["PON", "SVM 3", "SVM 3"]
    await stop(entity)


async def test_poll_drops_unknown_power() -> None:
    """A polled result with unknown power keeps the old state."""
    client = FakeClient()
    entity = make_entity(client)
    client.power = PowerState.UNKNOWN
    entity._start_poll()
    await spin()
    assert entity._snapshot.power_state == PowerState.ON
    await stop(entity)


async def test_connect_starts_poll() -> None:
    """A pre-20X connect without status updates starts the poll."""
    client = FakeClient()
    entity = make_entity(client)
    await entity._connect_and_stream()
    assert entity._poll_task is not None
    await stop(entity)


async def test_connect_no_poll_when_reader_stops() -> None:
    """No poll starts when the reader stops during the connect."""
    client = FakeClient()
    entity = make_entity(client)

    def stop_reader(callback: Callable[[tuple[str, str]], None]) -> None:
        del callback
        client.streaming = False

    client.on_start_streaming = stop_reader
    await entity._connect_and_stream()
    assert entity._poll_task is None
    await stop(entity)


async def test_poll_ends_when_reader_stops() -> None:
    """The poll ends when the reader stops."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    task = entity._poll_task
    assert task is not None
    client.streaming = False
    await spin(5)
    assert task.done()
    await stop(entity)


async def test_disconnect_cancels_poll() -> None:
    """A disconnect cancels the poll at once."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    task = entity._poll_task
    assert task is not None
    entity._handle_disconnect()
    await spin(2)
    assert task.cancelled()
    assert entity._poll_task is None


async def test_removal_cancels_poll() -> None:
    """Removal cancels the poll."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    task = entity._poll_task
    assert task is not None
    await entity.async_will_remove_from_hass()
    assert task.done()
    assert not entity._tasks


async def test_removal_cancels_finishing_poll() -> None:
    """Removal also cancels a poll that finishes its last rebuild."""
    client = FakeClient()
    entity = make_entity(client)
    client.build_gate = asyncio.Event()
    entity._start_poll()
    await spin()
    task = entity._poll_task
    assert task is not None
    entity._on_streaming_event(("volume", "30"))
    await entity.async_will_remove_from_hass()
    assert task.cancelled()


@pytest.mark.parametrize("model", [MODEL_BDP10X, MODEL_UDP203])
@pytest.mark.parametrize("path", ["event", "turn_off", "power_toggle", "disconnect"])
async def test_power_off_paths(path: str, model: str) -> None:
    """Every power-off path and a disconnect clear the SVM flag and the album art."""
    client = FakeClient()
    entity = make_entity(client, model)
    artwork = FakeArtwork()
    entity._artwork = artwork  # pyright: ignore[reportAttributeAccessIssue]
    entity._verbose_mode_requested = True
    entity._last_progress_title = 1

    async def power_off() -> bool:
        return True

    async def power_toggle() -> PowerState:
        return PowerState.OFF

    client.power_off = power_off  # pyright: ignore[reportAttributeAccessIssue]
    client.power_toggle = power_toggle
    if path == "event":
        entity._on_streaming_event(("power", "off"))
    elif path == "turn_off":
        await entity.async_turn_off()
    elif path == "power_toggle":
        await entity.async_power_toggle()
    else:
        entity._handle_disconnect()
    assert not entity._verbose_mode_requested
    assert entity._last_progress_title is None
    assert artwork.resets == 1
    if path != "disconnect":
        assert entity._snapshot.power_state == PowerState.OFF


@pytest.mark.parametrize("busy", ["volume", "source"])
async def test_poll_waits_for_key_sequences(busy: str) -> None:
    """The poll does not rebuild while a step loop or an input menu sequence runs, and goes on after it."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    await spin()
    if busy == "volume":
        entity._volume_stepping = True
        builds = client.builds
        await spin()
        entity._volume_stepping = False
    else:
        async with entity._keys_lock:
            builds = client.builds
            await spin()
    assert client.builds == builds
    # The poll goes on when the sequence ends.
    await spin()
    assert client.builds > builds
    await stop(entity)


async def test_volume_steps_when_svl_ignored() -> None:
    """No SVL reply: step with VUP and skip SVL for the rest of the session."""
    client = FakeClient()
    entity = make_entity(client)
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.23)
    assert client.volume == 23
    assert client.commands == ["SVL 23", "VUP", "VUP", "VUP"]
    # One state write at the end of the loop.
    assert client.writes == 1
    client.commands.clear()
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.21)
    assert client.commands == ["VDN", "VDN"]
    assert client.writes == 2
    assert entity._snapshot.volume_level == 0.21


async def test_volume_no_fallback_when_off() -> None:
    """No SVL reply from a player that is off does not switch to steps."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.power_state = PowerState.OFF
    await entity.async_set_volume_level(0.5)
    assert client.commands == ["SVL 50"]
    assert not entity._svl_ignored


async def test_volume_answered_svl() -> None:
    """An answered SVL needs no steps."""
    client = FakeClient()
    client.answer_set_commands = True
    entity = make_entity(client)
    await entity.async_set_volume_level(0.57)
    assert client.commands == ["SVL 57"]
    assert entity._snapshot.volume_level == 0.57


async def test_volume_newest_target_wins() -> None:
    """A call during a step loop only changes the target of that loop."""
    client = FakeClient()
    entity = make_entity(client)
    entity._svl_ignored = True
    first = asyncio.create_task(entity.async_set_volume_level(0.30))
    await spin(5)
    await entity.async_set_volume_level(0.25)
    assert entity._volume_stepping
    async with asyncio.timeout(1):
        await first
    assert client.volume == 25
    assert client.qvl_count == 1
    assert not entity._volume_stepping


async def test_volume_new_target_after_step_that_does_not_move() -> None:
    """A step that does not move does not end the loop when a new target came in."""
    client = FakeClient()
    client.volume_max = 20
    gate = asyncio.Event()
    client.key_gate = ("VUP", gate)
    entity = make_entity(client)
    entity._svl_ignored = True
    first = asyncio.create_task(entity.async_set_volume_level(0.30))
    await spin(5)
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.10)
    gate.set()
    async with asyncio.timeout(1):
        await first
    assert client.volume == 10


@pytest.mark.parametrize("model", [MODEL_BDP10X, MODEL_UDP203])
@pytest.mark.parametrize("case", ["error_reply", "not_streaming", "off"])
async def test_no_fallback(model: str, case: str) -> None:
    """An error reply, or no reply while not streaming or off, does not switch to the fallbacks."""
    client = FakeClient()
    entity = make_entity(client, model)
    if case == "error_reply":
        client.set_command_error = True
    elif case == "not_streaming":
        client.streaming = False
    else:
        entity._snapshot.power_state = PowerState.OFF
    await entity.async_set_volume_level(0.5)
    await entity.async_select_source(entity._source_list[1])
    assert client.commands == ["SVL 50", "SIS 1"]
    assert not entity._svl_ignored
    assert not entity._sis_ignored


@pytest.mark.parametrize(("volume", "key"), [(0.5, "VUP"), (0.1, "VDN")])
async def test_volume_step_that_does_not_move_stops(volume: float, key: str) -> None:
    """A step that does not change the level ends the loop, up and down."""
    client = FakeClient()
    client.volume_step = 0
    entity = make_entity(client)
    entity._svl_ignored = True
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(volume)
    assert client.commands == [key]


async def test_volume_step_clears_mute() -> None:
    """A level from QVL means the player is not muted."""
    client = FakeClient()
    entity = make_entity(client)
    entity._svl_ignored = True
    entity._snapshot.is_muted = True
    await entity.async_set_volume_level(0.21)
    assert entity._snapshot.is_muted is False


async def test_command_results_write_state() -> None:
    """Command results are written to the state at once."""
    client = FakeClient()
    client.answer_set_commands = True
    entity = make_entity(client)
    commands: tuple[Callable[[], Coroutine[Any, Any, None]], ...] = (
        entity.async_volume_up,
        entity.async_volume_down,
        lambda: entity.async_mute_volume(mute=True),
        lambda: entity.async_set_volume_level(0.4),
        lambda: entity.async_select_source("HDMI Back"),
    )
    for count, command in enumerate(commands, start=1):
        await command()
        assert client.writes == count


@pytest.mark.parametrize(("start", "expected"), [(20, 26), (30, 24)])
async def test_volume_stops_past_target(start: int, expected: int) -> None:
    """A step size of 2 ends one past an odd target, up and down."""
    client = FakeClient()
    client.volume = start
    client.volume_step = 2
    entity = make_entity(client)
    entity._svl_ignored = True
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.25)
    assert client.volume == expected


async def test_volume_muted_raises() -> None:
    """Steps need the level, which a muted player does not report."""
    client = FakeClient()
    client.muted = True
    entity = make_entity(client)
    entity._svl_ignored = True
    with pytest.raises(HomeAssistantError, match=exact("Cannot set the volume while muted")):
        await entity.async_set_volume_level(0.5)
    assert not entity._volume_stepping
    assert entity._snapshot.is_muted
    # The error path also writes the state once.
    assert client.writes == 1


async def test_volume_unknown_level_raises() -> None:
    """A failed QVL raises and keeps the last known mute state."""
    client = FakeClient()
    client.qvl_fails = True
    entity = make_entity(client)
    entity._svl_ignored = True
    entity._snapshot.is_muted = True
    with pytest.raises(HomeAssistantError, match=exact("Cannot read the volume level")):
        await entity.async_set_volume_level(0.5)
    assert entity._snapshot.is_muted


async def test_volume_key_without_reply_raises() -> None:
    """A step without reply raises."""
    client = FakeClient()
    client.failing_keys = {"VUP"}
    entity = make_entity(client)
    entity._svl_ignored = True
    with pytest.raises(HomeAssistantError, match=exact("The player did not accept a volume key")):
        await entity.async_set_volume_level(0.5)


@pytest.mark.parametrize(
    ("current", "target", "keys"),
    [
        (0, 5, ["SRC", "NDN", "NDN", "NDN", "NDN", "NDN", "SEL"]),
        (5, 3, ["SRC", "NUP", "NUP", "SEL"]),
        (2, 2, []),
    ],
)
async def test_source_keys_when_sis_ignored(current: int, target: int, keys: list[str]) -> None:
    """No SIS reply: use the input menu keys without wrap."""
    client = FakeClient()
    client.input = current
    entity = make_entity(client)
    name = next(name for name, number in entity._source_map.items() if number == target)
    await entity.async_select_source(name)
    assert client.commands == [f"SIS {target}", *keys]
    assert entity._sis_ignored


async def test_source_failed_key_closes_menu() -> None:
    """A key without reply closes the menu with RET and raises."""
    client = FakeClient()
    client.failing_keys = {"NDN"}
    entity = make_entity(client)
    entity._sis_ignored = True
    with pytest.raises(HomeAssistantError, match=exact(NAVIGATION_KEY_ERROR)):
        await entity.async_select_source("HDMI Back")
    assert client.commands == ["SRC", "NDN", "RET"]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("", "Cannot read the current input source: ''"),
        ("X INPUT", "Cannot read the current input source: 'X INPUT'"),
        ("² INPUT", "Cannot read the current input source: '² INPUT'"),
        ("\u0663 INPUT", "Cannot read the current input source: '\u0663 INPUT'"),
        ("99 INPUT", "Unknown current input source: '99 INPUT'"),
    ],
)
async def test_source_unknown_input_raises(raw: str, message: str) -> None:
    """The key path needs the current input number, and the error shows the reply."""
    client = FakeClient()
    client.qis_raw = raw
    entity = make_entity(client)
    entity._sis_ignored = True
    with pytest.raises(HomeAssistantError, match=exact(message)):
        await entity.async_select_source("HDMI Back")
    assert client.commands == []


async def test_udp20x_no_source_fallback() -> None:
    """UDP-20X players never use the input menu keys."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    await entity.async_select_source("HDMI In")
    assert client.commands == ["SIS 1"]
    assert not entity._sis_ignored


async def test_connect_resets_session_flags() -> None:
    """A new session starts with SVL and SIS and waits for status updates again."""
    client = FakeClient()
    entity = make_entity(client)
    entity._svl_ignored = entity._sis_ignored = entity._status_seen = True
    await entity._connect_and_stream()
    assert not entity._svl_ignored
    assert not entity._sis_ignored
    assert not entity._status_seen
    await stop(entity)


async def test_source_calls_run_one_after_another() -> None:
    """A second source call waits for the first one and its settle wait."""
    client = FakeClient()
    gate = asyncio.Event()
    client.key_gate = ("SEL", gate)
    entity = make_entity(client)
    entity._sis_ignored = True
    first = asyncio.create_task(entity.async_select_source("HDMI Front"))
    await spin(5)
    second = asyncio.create_task(entity.async_select_source("Blu-Ray Player"))
    await spin(5)
    assert client.commands == ["SRC", "NDN", "SEL"]
    client.input = 1
    gate.set()
    async with asyncio.timeout(1):
        await first
        await second
    assert client.commands == ["SRC", "NDN", "SEL", "SRC", "NUP", "SEL"]


async def test_session_reset_clears_flags() -> None:
    """A disconnect resets the per-session state."""
    client = FakeClient()
    entity = make_entity(client)
    entity._svl_ignored = entity._sis_ignored = entity._status_seen = entity._rebuild_pending = True
    entity._reset_session_state()
    assert not entity._svl_ignored
    assert not entity._sis_ignored
    assert not entity._status_seen
    assert not entity._rebuild_pending


def test_set_reply_is_not_a_flag() -> None:
    """SetReply raises when used as a bool."""
    with pytest.raises(TypeError, match=exact("Check SetReply.answered and SetReply.value")):
        bool(SetReply(answered=True, value=1))


async def test_source_input_key_without_reply_raises() -> None:
    """INPUT without reply raises and sends no RET."""
    client = FakeClient()
    client.failing_keys = {"SRC"}
    entity = make_entity(client)
    entity._sis_ignored = True
    with pytest.raises(HomeAssistantError, match=exact("The player did not accept the INPUT key")):
        await entity.async_select_source("HDMI Back")
    assert client.commands == ["SRC"]


async def test_source_enter_without_reply_closes_menu() -> None:
    """ENTER without reply closes the menu with RET."""
    client = FakeClient()
    client.failing_keys = {"SEL"}
    entity = make_entity(client)
    entity._sis_ignored = True
    with pytest.raises(HomeAssistantError, match=exact("The player did not accept the ENTER key in the input menu")):
        await entity.async_select_source("HDMI Front")
    assert client.commands == ["SRC", "NDN", "SEL", "RET"]


async def test_source_cancel_closes_menu() -> None:
    """A cancel while the menu is open sends RET."""
    client = FakeClient()
    gate = asyncio.Event()
    client.key_gate = ("NDN", gate)
    entity = make_entity(client)
    entity._sis_ignored = True
    task = asyncio.create_task(entity.async_select_source("HDMI Back"))
    await spin(5)
    task.cancel()
    await spin(5)
    assert task.cancelled()
    assert client.commands == ["SRC", "NDN", "RET"]


async def test_source_cancel_during_input_key_closes_menu() -> None:
    """A cancel while waiting for the INPUT reply sends RET."""
    client = FakeClient()
    gate = asyncio.Event()
    client.key_gate = ("SRC", gate)
    entity = make_entity(client)
    entity._sis_ignored = True
    task = asyncio.create_task(entity.async_select_source("HDMI Back"))
    await spin(5)
    task.cancel()
    await spin(5)
    assert task.cancelled()
    assert client.commands == ["SRC", "RET"]


async def test_source_second_cancel_does_not_stop_ret() -> None:
    """RET is shielded, so a second cancel does not stop it."""
    client = FakeClient()
    nav_gate = asyncio.Event()
    client.key_gate = ("NDN", nav_gate)
    entity = make_entity(client)
    entity._sis_ignored = True
    task = asyncio.create_task(entity.async_select_source("HDMI Back"))
    await spin(5)
    ret_gate = asyncio.Event()
    client.key_gate = ("RET", ret_gate)
    task.cancel()
    await spin(5)
    task.cancel()
    await spin(5)
    assert task.cancelled()
    # RET runs in a short task that removal cancels and Home Assistant waits for.
    ret = next(t for t in entity._tasks if t.get_name().startswith("oppo_udp_close_input_menu"))
    assert isinstance(entity.hass, FakeHass)
    assert ret not in entity.hass.background_tasks
    ret_gate.set()
    await spin(5)
    assert client.completed_keys[-1] == "RET"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, SetReply(answered=False, value=None)),
        ("@ER INVALID", SetReply(answered=True, value=None)),
        ("@OK 30", SetReply(answered=True, value=30)),
        ("@OK MUTE", SetReply(answered=True, value=None)),
    ],
)
async def test_client_set_volume_reply(raw: str | None, expected: SetReply[int]) -> None:
    """The client maps SVL replies to SetReply."""
    client = OppoClient("192.0.2.1")

    async def send(command: str) -> str | None:
        del command
        return raw

    client._send_command = send
    reply = await client.set_volume(30)
    assert (reply.answered, reply.value) == (expected.answered, expected.value)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, SetReply(answered=False, value=None)),
        ("@ER INVALID", SetReply(answered=True, value=None)),
        ("@OK 2 HDMI-BACK", SetReply(answered=True, value="2 HDMI-BACK")),
    ],
)
async def test_client_set_input_source_reply(raw: str | None, expected: SetReply[str]) -> None:
    """The client maps SIS replies to SetReply."""
    client = OppoClient("192.0.2.1")

    async def send(command: str) -> str | None:
        del command
        return raw

    client._send_command = send
    reply = await client.set_input_source(2)
    assert (reply.answered, reply.value) == (expected.answered, expected.value)


async def test_client_control_count() -> None:
    """Only commands that are not queries count, also ones that fail."""
    client = OppoClient("192.0.2.1")
    # A closed client fails each command at once.
    await client.disconnect()
    await client.query_power_status()
    assert client.control_count == 0
    await client.set_volume(5)
    await client.volume_up()
    assert client.control_count == 2


async def test_poll_skips_while_rebuild_runs() -> None:
    """The poll does not start a rebuild while another one runs, and goes on after it."""
    client = FakeClient()
    entity = make_entity(client)
    entity._rebuild_in_progress = True
    entity._start_poll()
    await spin()
    assert client.builds == 0
    # The poll goes on when the rebuild ends.
    entity._rebuild_in_progress = False
    await spin()
    assert client.builds > 0
    await stop(entity)


async def test_source_no_qis_reply_raises() -> None:
    """The key path needs a QIS reply."""
    client = FakeClient()
    client.qis_no_reply = True
    entity = make_entity(client)
    entity._sis_ignored = True
    with pytest.raises(HomeAssistantError, match=exact("Cannot read the current input source")):
        await entity.async_select_source("HDMI Back")
    assert client.commands == []


async def test_volume_at_target_sends_no_keys() -> None:
    """A target equal to the level sends no keys and shows the level read with QVL."""
    client = FakeClient()
    entity = make_entity(client)
    entity._svl_ignored = True
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.2)
    assert client.commands == []
    assert client.qvl_count == 1
    assert entity._snapshot.volume_level == 0.2


@pytest.mark.parametrize("power", [PowerState.OFF, PowerState.UNKNOWN])
@pytest.mark.parametrize("command", ["volume", "source"])
async def test_fallback_raises_when_off(command: str, power: PowerState) -> None:
    """The fallbacks raise and send nothing when the player is not on."""
    client = FakeClient()
    entity = make_entity(client)
    entity._svl_ignored = entity._sis_ignored = True
    entity._snapshot.power_state = power
    call = entity.async_set_volume_level(0.5) if command == "volume" else entity.async_select_source("HDMI Back")
    with pytest.raises(HomeAssistantError, match=exact("The player is off or its power state is unknown")):
        await call
    assert client.commands == []
    assert client.qvl_count == 0


async def test_volume_waits_for_input_menu() -> None:
    """A volume step loop waits until an input menu sequence ends."""
    client = FakeClient()
    gate = asyncio.Event()
    client.key_gate = ("SEL", gate)
    entity = make_entity(client)
    entity._svl_ignored = entity._sis_ignored = True
    source = asyncio.create_task(entity.async_select_source("HDMI Front"))
    await spin(5)
    volume = asyncio.create_task(entity.async_set_volume_level(0.21))
    await spin(5)
    # A new target while the loop waits for the lock.
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.23)
    assert client.commands == ["SRC", "NDN", "SEL"]
    gate.set()
    async with asyncio.timeout(1):
        await source
        await volume
    assert client.commands == ["SRC", "NDN", "SEL", "VUP", "VUP", "VUP"]
    assert client.qvl_count == 1


async def test_svm_flag_set_when_sent() -> None:
    """SVM sent in this power cycle is not sent again by a polled power-on."""
    client = FakeClient()
    entity = make_entity(client)
    entity._schedule_ensure_verbose_mode()
    await spin()
    assert client.commands == ["SVM 3"]
    # Snapshot replaced without the power-off side effects.
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    entity._start_poll()
    await spin()
    assert entity._snapshot.power_state == PowerState.ON
    assert client.commands == ["SVM 3"]
    await stop(entity)


async def test_svm_flag_set_before_send() -> None:
    """A polled power-on while SVM waits for its reply does not send SVM again."""
    client = FakeClient()
    entity = make_entity(client)
    gate = asyncio.Event()
    sent: list[int] = []

    async def set_verbose_mode(mode: int) -> bool:
        sent.append(mode)
        await gate.wait()
        return False

    client.set_verbose_mode = set_verbose_mode
    entity._schedule_ensure_verbose_mode()
    await spin()
    assert sent == [3]
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    entity._start_poll()
    await spin()
    assert entity._snapshot.power_state == PowerState.ON
    assert sent == [3]
    gate.set()
    await stop(entity)


async def test_initial_fetch_does_not_keep_muted_level() -> None:
    """A muted connect shows no level, also when an old level is known."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.volume_level = 0.25

    async def build() -> _Snapshot:
        return _Snapshot(power_state=PowerState.ON, is_muted=True, volume_level=None)

    entity._build_snapshot = build
    await entity._fetch_initial_state()
    assert entity._snapshot.volume_level is None


async def test_settle_wait_after_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The key path waits between keys and after ENTER, inside the lock."""
    monkeypatch.setattr(media_player, "_MENU_KEY_INTERVAL", 0.7)
    client = FakeClient()
    entity = make_entity(client)
    entity._sis_ignored = True
    waits: list[tuple[float, bool]] = []
    real_sleep = asyncio.sleep
    # This patches asyncio.sleep for every caller in the test, not only media_player.

    async def record(delay: float) -> None:
        # The fake keys yield with a zero wait.
        if delay:
            waits.append((delay, entity._keys_lock.locked()))
        await real_sleep(0)

    monkeypatch.setattr(media_player.asyncio, "sleep", record)
    await entity.async_select_source("HDMI Front")
    assert waits == [(0.7, True), (0.7, True), (0.7, True)]


async def test_volume_new_target_after_step_away() -> None:
    """A step that moved away from the goal still updates the level when a new target came in."""
    client = FakeClient()
    gate = asyncio.Event()
    client.key_gate = ("VUP", gate)
    entity = make_entity(client)
    entity._svl_ignored = True
    first = asyncio.create_task(entity.async_set_volume_level(0.30))
    await spin(5)
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.18)
    # The level went down by remote meanwhile, so VUP gives 16, below the start level.
    client.volume = 15
    gate.set()
    client.key_gate = None
    async with asyncio.timeout(1):
        await first
    assert client.volume == 18
    assert client.commands == ["VUP", "VUP", "VUP"]


async def test_volume_cancel_ends_loop() -> None:
    """A cancel of the loop caller ends the loop and clears its state."""
    client = FakeClient()
    gate = asyncio.Event()
    client.key_gate = ("VUP", gate)
    entity = make_entity(client)
    entity._svl_ignored = True
    first = asyncio.create_task(entity.async_set_volume_level(0.30))
    await spin(5)
    first.cancel()
    await spin(5)
    assert first.cancelled()
    assert not entity._volume_stepping
    assert entity._volume_target is None
    client.key_gate = None
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.22)
    assert client.qvl_count == 2
    assert client.volume == 22


async def test_volume_failed_step_keeps_reached_level() -> None:
    """A step that fails keeps the level of the steps before it."""
    client = FakeClient()
    entity = make_entity(client)
    entity._svl_ignored = True
    real_volume_up = client.volume_up
    presses = 0

    async def volume_up() -> int | None:
        nonlocal presses
        presses += 1
        if presses == 3:
            return None
        return await real_volume_up()

    client.volume_up = volume_up
    async with asyncio.timeout(1):
        with pytest.raises(HomeAssistantError, match=exact("The player did not accept a volume key")):
            await entity.async_set_volume_level(0.30)
    assert entity._snapshot.volume_level == 0.22
    assert client.writes == 1


async def test_poll_is_background_task() -> None:
    """The poll is a background task, so Home Assistant does not wait for it at startup."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    assert isinstance(entity.hass, FakeHass)
    assert entity._poll_task in entity.hass.background_tasks
    assert entity._poll_task in entity._tasks
    await stop(entity)


async def test_poll_survives_error() -> None:
    """An error in a polled rebuild does not end the poll."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.power_state = PowerState.OFF
    calls = 0

    def fail_once(old: _Snapshot, new: _Snapshot) -> None:
        nonlocal calls
        del old, new
        calls += 1
        if calls == 1:
            raise RuntimeError

    entity._apply_polled_transition = fail_once
    entity._start_poll()
    await spin()
    builds = client.builds
    assert calls == 1
    await spin()
    assert client.builds > builds
    assert entity._poll_task is not None
    assert not entity._poll_task.done()
    await stop(entity)


async def test_volume_new_target_after_step_past_goal() -> None:
    """A step past the goal does not end the loop when a new target came in."""
    client = FakeClient()
    client.volume_step = 2
    gate = asyncio.Event()
    client.key_gate = ("VUP", gate)
    entity = make_entity(client)
    entity._svl_ignored = True
    first = asyncio.create_task(entity.async_set_volume_level(0.21))
    await spin(5)
    async with asyncio.timeout(1):
        await entity.async_set_volume_level(0.30)
    client.key_gate = None
    gate.set()
    async with asyncio.timeout(1):
        await first
    assert client.volume == 30


async def test_turn_on_reads_state_while_polling() -> None:
    """Turn on reads the state at once, so a command right after it sees the player as on."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    entity._start_poll()
    builds = client.builds
    await entity.async_turn_on()
    assert client.builds == builds + 1
    assert entity._snapshot.power_state == PowerState.ON
    await spin()
    # The task scheduled by turn on replaces the one from the polled power-on.
    assert client.commands.count("SVM 3") == 1
    await stop(entity)


@pytest.mark.parametrize("command", ["turn_on", "power_toggle"])
@pytest.mark.parametrize("old_power", [PowerState.OFF, PowerState.UNKNOWN])
async def test_power_on_without_poll_sets_on(command: str, old_power: PowerState) -> None:
    """Without a poll, an accepted power-on sets the player on, sends SVM and rebuilds once."""
    client = FakeClient()
    client.power = PowerState.OFF
    entity = make_entity(client, MODEL_UDP203)
    old = _Snapshot(power_state=old_power, media_title="Old")
    entity._snapshot = old
    entity._last_progress_title = 1
    client.build_gate = asyncio.Event()
    await (entity.async_turn_on() if command == "turn_on" else entity.async_power_toggle())
    # The state is on and written before the rebuild ends.
    assert entity._snapshot is not old
    assert entity._snapshot.power_state == PowerState.ON
    assert entity._snapshot.media_title is None
    assert entity._last_progress_title is None
    assert client.writes == 1
    assert entity._rebuild_in_progress
    client.volume = 35
    client.build_gate.set()
    await spin()
    assert client.builds == 1
    assert entity._snapshot.volume_level == 0.35
    assert client.commands.count("SVM 3") == 1
    await stop(entity)


async def test_power_on_when_already_on_only_sends_svm() -> None:
    """An accepted power-on of a player that is known to be on keeps the snapshot and starts no rebuild."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    snapshot = entity._snapshot
    await entity.async_turn_on()
    await spin()
    assert entity._snapshot is snapshot
    assert client.builds == 0
    assert client.writes == 0
    assert client.commands == ["PON", "SVM 3"]
    await stop(entity)


async def test_new_entity_polled_power_on_sends_svm() -> None:
    """A new entity has not sent SVM, so the first polled power-on sends it."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.power_state = PowerState.OFF
    entity._start_poll()
    await spin()
    assert entity._snapshot.power_state == PowerState.ON
    assert "SVM 3" in client.commands
    await stop(entity)


async def test_short_tasks_are_not_background_tasks() -> None:
    """Only the poll is a background task, so Home Assistant waits for the other tasks."""
    client = FakeClient()
    entity = make_entity(client)
    entity._schedule_ensure_verbose_mode()
    assert isinstance(entity.hass, FakeHass)
    assert entity._verbose_mode_task is not None
    assert entity._verbose_mode_task not in entity.hass.background_tasks
    await stop(entity)


@pytest.mark.parametrize("model", [MODEL_BDP10X, MODEL_UDP203])
def test_http_metadata_only_pre_20x(model: str) -> None:
    """Only pre-20X players read track metadata over HTTP."""
    entity = make_entity(FakeClient(), model)
    assert entity._supports_http_metadata is (model == MODEL_BDP10X)


async def test_rebuild_after_status_update_skips_poll_checks() -> None:
    """A rebuild after a status update applies its result also when a command was sent meanwhile."""
    client = FakeClient()
    entity = make_entity(client)

    async def build() -> _Snapshot:
        client.control_count += 1
        return _Snapshot(power_state=PowerState.ON, volume_level=0.4)

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot()
    assert entity._snapshot.volume_level == 0.4


@pytest.mark.parametrize("polled", [True, False])
async def test_rebuild_unmuted_without_level_shows_no_level(polled: bool) -> None:
    """Only a muted player keeps the last known level; a failed read when not muted shows no level."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.volume_level = 0.25

    async def build() -> _Snapshot:
        return _Snapshot(power_state=PowerState.ON, is_muted=False, volume_level=None)

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=polled)
    assert entity._snapshot.volume_level is None


async def test_poll_moved_position_gets_new_time_stamp() -> None:
    """A position that moved takes the time stamp of the poll."""
    client = FakeClient()
    entity = make_entity(client)
    old_stamp = media_player.dt_util.utcnow()
    new_stamp = old_stamp + timedelta(seconds=5)
    entity._snapshot.media_position = 10
    entity._snapshot.media_position_updated_at = old_stamp

    async def build() -> _Snapshot:
        return _Snapshot(power_state=PowerState.ON, media_position=15, media_position_updated_at=new_stamp)

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=True)
    assert entity._snapshot.media_position_updated_at == new_stamp


def test_source_reply_maps_to_name() -> None:
    """A known QIS or SIS reply maps to the source name."""
    assert OppoUDPMediaPlayer._map_input_source_response(SRC_RESP_HDMI_BACK) == HDMI_BACK


async def test_source_number_is_first_word() -> None:
    """The current input number is the first word of the QIS reply."""
    client = FakeClient()
    client.qis_raw = "1 HDMI FRONT"
    entity = make_entity(client)
    entity._sis_ignored = True
    await entity.async_select_source(HDMI_BACK)
    assert client.commands == ["SRC", "NDN", "SEL"]


async def test_source_failed_return_keeps_key_error() -> None:
    """An error of RET does not hide the error of the key that failed."""
    client = FakeClient()
    client.failing_keys = {"NDN"}
    entity = make_entity(client)
    entity._sis_ignored = True

    async def return_back() -> bool:
        raise ConnectionError

    client.return_back = return_back
    with pytest.raises(HomeAssistantError, match=exact(NAVIGATION_KEY_ERROR)):
        await entity.async_select_source(HDMI_BACK)


@pytest.mark.parametrize(("volume", "command"), [(-5, "SVL 0"), (0, "SVL 0"), (100, "SVL 100"), (150, "SVL 100")])
async def test_client_set_volume_clamps(volume: int, command: str) -> None:
    """The client sends SVL with the level clamped to 0..100."""
    client = OppoClient("192.0.2.1")
    sent: list[str] = []

    async def send(command: str) -> str | None:
        sent.append(command)
        return None

    client._send_command = send
    await client.set_volume(volume)
    assert sent == [command]


async def test_client_set_input_source_command() -> None:
    """The client sends SIS with the source number."""
    client = OppoClient("192.0.2.1")
    sent: list[str] = []

    async def send(command: str) -> str | None:
        sent.append(command)
        return None

    client._send_command = send
    await client.set_input_source(2)
    assert sent == ["SIS 2"]


async def test_turn_on_no_read_while_rebuild_runs() -> None:
    """Turn on does not start a second rebuild while one runs: it sets the player on and asks for a rebuild."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    entity._start_poll()
    entity._rebuild_in_progress = True
    builds = client.builds
    await entity.async_turn_on()
    assert client.builds == builds
    assert entity._snapshot.power_state == PowerState.ON
    assert entity._rebuild_pending
    entity._rebuild_pending = False
    entity._rebuild_in_progress = False
    await stop(entity)


@pytest.mark.parametrize("read_power", [PowerState.OFF, PowerState.UNKNOWN])
async def test_power_on_with_poll_and_unconfirmed_read_sets_on(
    read_power: PowerState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a poll, a read after the power-on that does not give ON still sets the player on and sends SVM."""
    # The poll sleeps, so the only polled rebuild is the read after the power-on.
    monkeypatch.setattr(media_player, "_POLL_INTERVAL", 3600)
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    entity._start_poll()
    gate = asyncio.Event()
    queries = 0

    async def query_power_status() -> PowerState:
        # The first query is the read; the second one is the rebuild after it, which is held.
        nonlocal queries
        queries += 1
        if queries > 1:
            await gate.wait()
        return read_power

    client.query_power_status = query_power_status
    await entity.async_turn_on()
    assert queries == 2
    assert entity._snapshot.power_state == PowerState.ON
    assert entity._rebuild_in_progress
    await spin()
    assert client.commands == ["PON", "SVM 3"]
    await stop(entity)


async def test_power_toggle_on_reads_state_while_polling() -> None:
    """Power toggle to on reads the state at once, like turn on."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    client.power = PowerState.OFF
    entity._start_poll()
    builds = client.builds
    await entity.async_power_toggle()
    assert client.builds == builds + 1
    assert entity._snapshot.power_state == PowerState.ON
    await spin()
    # The task scheduled by power toggle replaces the one from the polled power-on.
    assert client.commands.count("SVM 3") == 1
    await stop(entity)


async def test_turn_on_no_read_during_key_sequence() -> None:
    """Turn on does not read the state while a key sequence holds the lock."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    builds = client.builds
    async with entity._keys_lock:
        await entity.async_turn_on()
    assert client.builds == builds
    await stop(entity)


async def test_turn_on_no_read_after_poll_ended() -> None:
    """Turn on does not read the state when the poll task has ended."""
    client = FakeClient()
    entity = make_entity(client)
    entity._start_poll()
    poll = entity._poll_task
    assert poll is not None
    poll.cancel()
    await spin()
    assert poll.done()
    builds = client.builds
    await entity.async_turn_on()
    assert client.builds == builds
    await stop(entity)


@pytest.mark.parametrize("command", ["turn_on", "power_toggle"])
async def test_power_on_read_runs_before_svm_schedule(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The read after a power-on runs before SVM is scheduled."""
    # The poll sleeps, so the only rebuild is the read after the power-on.
    monkeypatch.setattr(media_player, "_POLL_INTERVAL", 3600)
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot = _Snapshot(power_state=PowerState.OFF)
    client.power = PowerState.OFF
    entity._start_poll()
    schedule = entity._schedule_ensure_verbose_mode
    # Records whether the read was still running at each SVM schedule.
    read_running: list[bool] = []

    def record() -> None:
        read_running.append(entity._rebuild_in_progress)
        schedule()

    entity._schedule_ensure_verbose_mode = record
    client.build_gate = asyncio.Event()
    call = asyncio.create_task(entity.async_turn_on() if command == "turn_on" else entity.async_power_toggle())
    await spin()
    assert entity._rebuild_in_progress
    assert read_running == []
    client.build_gate.set()
    async with asyncio.timeout(1):
        await call
    assert read_running
    assert not any(read_running)
    await stop(entity)


async def test_source_cancel_in_settle_wait_sends_no_return(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancel in the wait after ENTER sends no RET, because ENTER closed the menu."""
    monkeypatch.setattr(media_player, "_MENU_KEY_INTERVAL", 0.7)
    client = FakeClient()
    entity = make_entity(client)
    entity._sis_ignored = True
    real_sleep = asyncio.sleep
    settle = asyncio.Event()

    async def hold_after_enter(delay: float) -> None:
        if delay and "SEL" in client.commands:
            await settle.wait()
        await real_sleep(0)

    monkeypatch.setattr(media_player.asyncio, "sleep", hold_after_enter)
    task = asyncio.create_task(entity.async_select_source("HDMI Front"))
    await spin(10)
    assert client.commands == ["SRC", "NDN", "SEL"]
    task.cancel()
    await spin(5)
    assert task.cancelled()
    assert client.commands == ["SRC", "NDN", "SEL"]
    await stop(entity)


@pytest.mark.parametrize(("reply", "accepted"), [(None, False), ("@ER INVALID", False), ("@OK", True)])
async def test_client_input_menu(reply: str | None, accepted: bool) -> None:
    """The client sends SRC and accepts only an OK reply."""
    client = OppoClient("192.0.2.1")
    sent: list[str] = []

    async def send(command: str) -> str | None:
        sent.append(command)
        return reply

    client._send_command = send
    assert await client.input_menu() is accepted
    assert sent == ["SRC"]


async def test_source_other_error_sends_return() -> None:
    """An error that is not a Home Assistant error also closes the menu with RET."""
    client = FakeClient()
    entity = make_entity(client)
    entity._sis_ignored = True

    async def navigate_down() -> bool:
        raise ConnectionError

    client.navigate_down = navigate_down
    with pytest.raises(ConnectionError):
        await entity.async_select_source("HDMI Front")
    await spin()
    assert client.commands[-1] == "RET"
    await stop(entity)


# --- HTTP metadata backoff ---


class HttpApi:
    """Replaces ``query_music_play_info`` and ``monotonic`` of the entity module."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Start with an API that gives no reply, at time 1000."""
        self.calls = 0
        self.result: OppoHttpMusicInfo | HttpQueryError | None = HttpQueryError.NO_REPLY
        self.now = 1000.0
        monkeypatch.setattr(media_player, "query_music_play_info", self.query)
        monkeypatch.setattr(media_player, "monotonic", lambda: self.now)

    async def query(self, hass: object, host: str) -> OppoHttpMusicInfo | HttpQueryError | None:
        """Count the query and return the result."""
        del hass, host
        self.calls += 1
        return self.result


async def rebuild(entity: OppoUDPMediaPlayer) -> None:
    """Run one rebuild that is not polled."""
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot()


async def test_http_query_skipped_after_three_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three queries in a row with no reply stop the HTTP query for 10 minutes."""
    api = HttpApi(monkeypatch)
    entity = make_entity(TrackClient())
    for _ in range(5):
        await rebuild(entity)
    assert api.calls == 3
    api.now += 599
    await rebuild(entity)
    assert api.calls == 3
    api.now += 1
    await rebuild(entity)
    assert api.calls == 4
    # One more query with no reply starts the skip time again.
    await rebuild(entity)
    assert api.calls == 4


@pytest.mark.parametrize("reply", [None, OppoHttpMusicInfo(title="T", album="A", artist="R")])
async def test_http_reply_resets_failure_count(
    monkeypatch: pytest.MonkeyPatch, reply: OppoHttpMusicInfo | None
) -> None:
    """A reply, also one without metadata, resets the count of queries with no reply."""
    api = HttpApi(monkeypatch)
    entity = make_entity(TrackClient())
    await rebuild(entity)
    await rebuild(entity)
    api.result = reply
    await rebuild(entity)
    assert entity._snapshot.media_title == (reply.title if reply else None)
    api.result = HttpQueryError.NO_REPLY
    await rebuild(entity)
    await rebuild(entity)
    await rebuild(entity)
    assert api.calls == 6


async def test_http_backoff_reset_on_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connection loss ends the skip time, so the next session queries again."""
    api = HttpApi(monkeypatch)
    entity = make_entity(TrackClient())
    for _ in range(4):
        await rebuild(entity)
    assert api.calls == 3
    entity._handle_disconnect()
    await rebuild(entity)
    assert api.calls == 4
    await rebuild(entity)
    assert api.calls == 5


async def test_http_backoff_reset_on_connect_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connect attempt with no disconnect before it also ends the skip time: its first read queries again."""
    api = HttpApi(monkeypatch)
    entity = make_entity(TrackClient())
    for _ in range(4):
        await rebuild(entity)
    assert api.calls == 3
    await entity._connect_and_stream()
    assert api.calls == 4
    await stop(entity)

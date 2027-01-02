"""Tests for entity state handling: rebuilds, position writes, restore and command results."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, override

from custom_components.oppo_udp import media_player
from custom_components.oppo_udp.const import (
    CONF_MAC,
    CONF_MODEL,
    HDMI_IN,
    MAGNETAR_PORT,
    MODEL_BDP9X,
    MODEL_BDP10X,
    MODEL_BDP83,
    MODEL_DEFAULT_PORTS,
    MODEL_MAGNETAR,
    MODEL_UDP203,
    MODEL_UDP205,
    OPPO_MODELS,
    PRE_20X_MODELS,
    SRC_RESP_HDMI_IN,
)
from custom_components.oppo_udp.magnetar_client import (
    MagnetarClient,
    MagnetarPlayState,
    MagnetarPowerOff,
    MagnetarPushEvent,
    MagnetarVolumeUpdate,
)
from custom_components.oppo_udp.media_player import (
    MagnetarMediaPlayer,
    OppoUDPMediaPlayer,
    _ArtworkFetcher,
    _ReconnectScheduler,
)
from custom_components.oppo_udp.oppo_client import (
    DiscType,
    OppoClient,
    PlaybackStatus,
    PowerState,
    RepeatMode,
    SetReply,
)
from custom_components.oppo_udp.oppo_http_client import OppoHttpMusicInfo
from hypothesis import given, settings, strategies as st
import pytest

from homeassistant import const as ha_const
from homeassistant.components.media_player import (
    ATTR_MEDIA_VOLUME_LEVEL,
    ATTR_MEDIA_VOLUME_MUTED,
    MediaPlayerEntityFeature,
    MediaPlayerState,
    MediaType,
    RepeatMode as HARepeatMode,
    const as mp_const,
)
from homeassistant.core import State

from .test_pre20x_fallbacks import FakeArtwork, FakeClient, FakeHass, HttpApi, TrackClient, make_entity, spin, stop

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from homeassistant.core import HassJob


class Clock:
    """Replaces ``dt_util.utcnow`` with a time that a test moves by hand."""

    def __init__(self) -> None:
        """Start at a fixed time."""
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        """Return the current time."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Move the time forward."""
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Use a hand-moved clock for position time stamps."""
    fake = Clock()
    monkeypatch.setattr(media_player.dt_util, "utcnow", fake)
    return fake


class FailingClient(FakeClient):
    """Player that does not accept the stop and dimmer commands."""

    async def stop(self) -> bool:
        """Do not accept STP."""
        self._control("STP")
        return False

    async def dimmer(self) -> str | None:
        """Do not accept DIM."""
        self._control("DIM")
        return None


class RejectingClient(FakeClient):
    """Player that answers each command with an error reply."""

    def __init__(self) -> None:
        """Fail the volume and mute keys and the set commands."""
        super().__init__()
        self.failing_keys = {"VUP", "VDN", "MUT"}
        self.set_command_error = True

    @override
    async def power_on(self) -> bool:
        """Do not accept PON."""
        self._control("PON")
        return False

    async def power_off(self) -> bool:
        """Do not accept POF."""
        self._control("POF")
        return False

    @override
    async def power_toggle(self) -> PowerState:
        """Do not accept POW."""
        self._control("POW")
        return PowerState.UNKNOWN

    async def set_repeat_mode(self, mode: RepeatMode) -> RepeatMode:
        """Do not accept SRP."""
        self._control(f"SRP {mode}")
        return RepeatMode.UNKNOWN


class FakeMagnetarClient:
    """Magnetar client with the methods the tests use."""

    host = "192.0.2.2"

    def __init__(self) -> None:
        """Start with a client that accepts nothing and whose reader does not run."""
        self.disconnected = False
        self.streaming = False
        self.connected = True
        self.connect_result = media_player.ConnectResult.OPENED
        self.power_on_calls = 0
        # When set, the power command waits on it, so a test can hold a turn on or a turn off.
        self.power_on_gate: asyncio.Event | None = None
        self.power_off_gate: asyncio.Event | None = None
        self.disconnect_gate: asyncio.Event | None = None
        # When set, the power-on command raises it.
        self.power_on_error: Exception | None = None

    async def connect(self) -> media_player.ConnectResult:
        """Return ``connect_result``."""
        return self.connect_result

    async def enable_metadata_push(self) -> bool:
        """Accept the identify command."""
        return True

    async def start_streaming(self, callback: Any, on_disconnect: Any = None) -> None:
        """Start no reader."""
        del callback, on_disconnect

    async def power_on(self) -> PowerState:
        """Count the call, wait for ``power_on_gate`` when it is set, and return the assumed state."""
        self.power_on_calls += 1
        if self.power_on_error is not None:
            raise self.power_on_error
        if self.power_on_gate is not None:
            await self.power_on_gate.wait()
        return PowerState.ON

    async def power_off(self) -> PowerState:
        """Wait for ``power_off_gate`` when it is set, and return the assumed state."""
        if self.power_off_gate is not None:
            await self.power_off_gate.wait()
        return PowerState.OFF

    async def next_track(self) -> bool:
        """Do not accept the command."""
        return False

    async def mute_toggle(self) -> bool:
        """Do not accept the command."""
        return False

    async def disconnect(self) -> None:
        """Wait for ``disconnect_gate`` when it is set, and close the connection."""
        if self.disconnect_gate is not None:
            await self.disconnect_gate.wait()
        self.disconnected = True


def make_magnetar() -> tuple[MagnetarMediaPlayer, list[int]]:
    """Create a Magnetar entity and a one-item list that counts its state writes."""
    entity = MagnetarMediaPlayer(FakeMagnetarClient(), "Test", MODEL_MAGNETAR, "entry")  # pyright: ignore[reportArgumentType]
    entity.hass = FakeHass()  # pyright: ignore[reportAttributeAccessIssue]
    writes = [0]

    def count_write() -> None:
        writes[0] += 1

    entity.async_write_ha_state = count_write  # pyright: ignore[reportAttributeAccessIssue]
    return entity, writes


def play_state(curr_time: str, state: str = "playing", title: str = "Song") -> MagnetarPlayState:
    """Return a CD play state push."""
    return MagnetarPlayState(
        media_type="cd",
        state=state,
        curr_idx="1",
        total_count="10",
        curr_time=curr_time,
        total_time="00:05:00",
        repeat_mode="",
        track_title=title,
    )


# --- Numbers in status updates ---


@pytest.mark.parametrize(
    "frame",
    [
        "\u00b2 001 E 00:00:10",
        "1" * 5000 + " 001 E 00:00:10",
        "001 " + "2" * 5000 + " E 00:00:10",
        "\u0661 001 E 00:00:10",
    ],
)
async def test_time_code_with_bad_numbers(frame: str) -> None:
    """A time code whose title or chapter is not a short ASCII number does not raise or rebuild."""
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", frame))
    assert not entity._rebuild_in_progress
    assert entity._last_progress_title == 1
    assert entity._snapshot.media_position == 10
    assert client.writes == 1


@pytest.mark.parametrize("value", ["\u00b2", "1" * 5000, "\u0661\u0665", "-5", "1000", "101", "999"])
async def test_volume_event_with_bad_number(value: str) -> None:
    """A volume update that is not a short ASCII number keeps the level."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.volume_level = 0.3
    entity._handle_streaming_event(("volume", value))
    assert entity._snapshot.volume_level == 0.3


# --- Rebuild ---


async def test_rebuild_keeps_fields_set_during_rebuild(clock: Clock) -> None:
    """Values that status updates set while a rebuild runs win over the values it queried."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.playback_status = PlaybackStatus.PLAY
    entity._snapshot.audio_type = "old"
    # The time code below is for the current title, so it does not ask for another rebuild.
    entity._last_progress_title = 1
    client.build_gate = asyncio.Event()
    entity._schedule_rebuild_snapshot()
    await spin()
    assert entity._rebuild_in_progress
    entity._handle_streaming_event(("volume", "30"))
    entity._handle_streaming_event(("audio_type", "DTS-HD"))
    entity._handle_streaming_event(("subtitle_type", "English"))
    entity._handle_streaming_event(("aspect_ratio", "16WW"))
    entity._handle_streaming_event(("three_d", "2D"))
    entity._handle_streaming_event(("video_resolution", "4K"))
    entity._handle_streaming_event(("playback", "pause"))
    entity._handle_streaming_event(("time_code", "001 001 E 00:10:00"))
    client.build_gate.set()
    await spin()
    assert not entity._rebuild_in_progress
    snapshot = entity._snapshot
    assert snapshot.volume_level == 0.3
    assert snapshot.audio_type == "DTS-HD"
    assert snapshot.subtitle_type == "English"
    assert snapshot.aspect_ratio == "16ww"
    assert snapshot.three_d == "2D"
    assert snapshot.video_resolution == "4K"
    assert snapshot.playback_status == PlaybackStatus.PAUSE
    assert snapshot.media_position == 600
    assert snapshot.media_position_updated_at == clock.now
    await stop(entity)


async def test_rebuild_keeps_position_group_after_pause(clock: Clock) -> None:
    """A pause during a rebuild gives a new time stamp for the same position; the rebuild keeps all three fields."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.playback_status = PlaybackStatus.PLAY
    entity._set_media_position(entity._snapshot, 10)
    client.build_gate = asyncio.Event()
    entity._schedule_rebuild_snapshot()
    await spin()
    assert entity._rebuild_in_progress
    clock.advance(1)
    entity._handle_streaming_event(("playback", "pause"))
    client.build_gate.set()
    await spin()
    assert not entity._rebuild_in_progress
    snapshot = entity._snapshot
    assert snapshot.playback_status == PlaybackStatus.PAUSE
    assert snapshot.media_position == 10
    assert snapshot.elapsed == 10
    assert snapshot.media_position_updated_at == clock.now
    await stop(entity)


async def test_rebuild_without_events_uses_queried_values() -> None:
    """A rebuild with no status update in between applies what it queried."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.volume_level = 0.9
    entity._snapshot.audio_type = "old"
    client.volume = 40
    entity._schedule_rebuild_snapshot()
    await spin()
    assert entity._snapshot.volume_level == 0.4
    assert entity._snapshot.audio_type is None
    await stop(entity)


async def test_rebuild_power_off_during_rebuild_wins() -> None:
    """A power-off status update during a rebuild is not overwritten."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    client.build_gate = asyncio.Event()
    entity._schedule_rebuild_snapshot()
    await spin()
    entity._handle_streaming_event(("power", "off"))
    client.build_gate.set()
    await spin()
    assert entity._snapshot.power_state == PowerState.OFF
    await stop(entity)


async def test_stop_during_rebuild_drops_played_media() -> None:
    """A stop while the rebuild of a play start runs keeps the cleared media fields; no second rebuild runs."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.playback_status = PlaybackStatus.STOP
    gate = asyncio.Event()
    builds: list[PlaybackStatus] = []

    async def build() -> media_player._Snapshot:
        status = PlaybackStatus.PLAY if not builds else PlaybackStatus.STOP
        builds.append(status)
        if len(builds) == 1:
            await gate.wait()
        snapshot = media_player._Snapshot(power_state=PowerState.ON, playback_status=status)
        if status == PlaybackStatus.PLAY:
            snapshot.media_title = "Song"
            snapshot.repeat = HARepeatMode.ALL
            entity._set_media_position(snapshot, 30)
        return snapshot

    entity._build_snapshot = build
    entity._handle_streaming_event(("playback", "play"))
    await spin()
    assert entity._rebuild_in_progress
    entity._handle_streaming_event(("playback", "stop"))
    gate.set()
    await spin()
    assert builds == [PlaybackStatus.PLAY]
    snapshot = entity._snapshot
    assert snapshot.playback_status == PlaybackStatus.STOP
    assert snapshot.media_title is None
    assert snapshot.media_position is None
    assert snapshot.repeat == HARepeatMode.OFF
    await stop(entity)


class HdrClient(FakeClient):
    """Player whose QHS reply waits for ``hdr_gate``."""

    def __init__(self) -> None:
        """Start with a closed gate."""
        super().__init__()
        self.hdr_gate = asyncio.Event()

    async def query_hdr_status(self) -> str | None:
        """Answer QHS after the gate opens."""
        await self.hdr_gate.wait()
        return "HDR10"


def play_uhd(snapshot: media_player._Snapshot) -> media_player._Snapshot:
    """Make ``snapshot`` a UHD disc that plays past the title screen."""
    snapshot.disc_type = "uhbd"
    snapshot.playback_status = PlaybackStatus.PLAY
    snapshot.media_duration = 3600
    return snapshot


@pytest.mark.parametrize(
    ("event", "kept"),
    [(("audio_type", "DTS"), True), (("disc_type", "bd-mv"), False), (("playback", "stop"), False)],
)
async def test_hdr_reply_after_uhd_play_ends_is_dropped(event: tuple[str, str], kept: bool) -> None:
    """A QHS reply that arrives after a disc change or a stop is not written; without such a change it is."""
    client = HdrClient()
    entity = make_entity(client, MODEL_UDP203)
    play_uhd(entity._snapshot)
    never = asyncio.Event()

    async def build() -> media_player._Snapshot:
        await never.wait()
        return media_player._Snapshot()

    entity._build_snapshot = build
    entity._handle_streaming_event(("video_resolution", "4K"))
    entity._handle_streaming_event(event)
    client.hdr_gate.set()
    await spin()
    assert (entity._snapshot.hdr_status == "HDR10") == kept
    await stop(entity)


async def test_hdr_reply_after_rebuild_swap_is_dropped() -> None:
    """A QHS reply is not written when a rebuild swapped in a new snapshot while the query waited.

    The new snapshot also plays a UHD disc, so only the snapshot identity drops the reply.
    """
    client = HdrClient()
    entity = make_entity(client, MODEL_UDP203)
    old = play_uhd(entity._snapshot)
    built = asyncio.Event()

    async def build() -> media_player._Snapshot:
        await built.wait()
        return play_uhd(media_player._Snapshot(power_state=PowerState.ON))

    entity._build_snapshot = build
    entity._handle_streaming_event(("video_resolution", "4K"))
    entity._schedule_rebuild_snapshot()
    built.set()
    await spin()
    assert entity._snapshot is not old
    assert entity._is_uhd_active_playback()
    writes = client.writes
    client.hdr_gate.set()
    await spin()
    assert entity._snapshot.hdr_status is None
    assert old.hdr_status is None
    assert client.writes == writes
    await stop(entity)


async def test_power_reply_after_power_update_is_dropped() -> None:
    """The QPW re-query after a connect does not overwrite a power update that came while it waited."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    gate = asyncio.Event()
    power = PowerState.OFF
    calls = 0

    async def query_power_status() -> PowerState:
        # The reply gives the state at the time of the query.
        nonlocal calls
        calls += 1
        value = power
        if calls == 2:
            await gate.wait()
        return value

    async def build() -> media_player._Snapshot:
        return media_player._Snapshot(power_state=await query_power_status())

    client.query_power_status = query_power_status
    entity._build_snapshot = build
    task = asyncio.create_task(entity._connect_and_stream())
    await spin()
    assert calls == 2
    power = PowerState.ON
    entity._handle_streaming_event(("power", "on"))
    gate.set()
    async with asyncio.timeout(5):
        await task
    assert entity._snapshot.power_state == PowerState.ON
    await stop(entity)


async def test_rebuild_drops_result_after_snapshot_was_replaced() -> None:
    """A rebuild result is dropped when a new snapshot replaced the one it started from."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    gate = asyncio.Event()

    async def build() -> media_player._Snapshot:
        await gate.wait()
        return media_player._Snapshot(power_state=PowerState.ON, media_title="Old")

    entity._build_snapshot = build
    entity._schedule_rebuild_snapshot()
    assert entity._rebuild_in_progress
    # The read after a reconnect replaces the snapshot.
    entity._snapshot = media_player._Snapshot(power_state=PowerState.ON, media_title="New")
    gate.set()
    await spin()
    assert not entity._rebuild_in_progress
    assert entity._snapshot.media_title == "New"
    await stop(entity)


# Steps whose result does not depend on the snapshot before them. The start
# snapshot and the rebuild result agree on the fields that a step reads
# (mute and shuffle), so a step gives the same result in both orders.
_PLAYBACK_STEPS = st.tuples(st.just("playback"), st.sampled_from(["play", "pause"]))
_EVENT_STEPS = st.one_of(
    st.tuples(st.just("volume"), st.sampled_from(["mute", "30", "90"])),
    st.tuples(st.just("audio_type"), st.sampled_from(["a0", "a1"])),
    st.tuples(st.just("subtitle_type"), st.sampled_from(["s0", "s1"])),
    st.tuples(st.just("aspect_ratio"), st.sampled_from(["r0", "r1"])),
    st.tuples(st.just("three_d"), st.sampled_from(["2D", "3D"])),
    st.tuples(st.just("video_resolution"), st.sampled_from(["v0", "v1"])),
)
_COMMAND_STEPS = st.one_of(
    st.tuples(st.just("set_volume"), st.sampled_from(["0.3", "0.9"])),
    st.tuples(st.just("volume_up"), st.just("")),
    st.tuples(st.just("volume_down"), st.just("")),
    st.tuples(st.just("select_source"), st.sampled_from(["0", "1"])),
    st.tuples(st.just("mute"), st.sampled_from(["on", "off"])),
    st.tuples(st.just("repeat"), st.sampled_from(["off", "all", "one"])),
    st.tuples(st.just("shuffle"), st.sampled_from(["on", "off"])),
)


class RepeatClient(FakeClient):
    """Player that accepts each repeat mode."""

    async def set_repeat_mode(self, mode: RepeatMode) -> RepeatMode:
        """Set the repeat mode."""
        self._control(f"SRP {mode}")
        await asyncio.sleep(0)
        return mode


async def run_steps(steps: list[tuple[str, str]], *, gated: bool) -> media_player._Snapshot:
    """Run a rebuild and the steps, during the rebuild or after it, and return the final snapshot."""
    client = RepeatClient()
    client.answer_set_commands = True
    entity = make_entity(client, MODEL_UDP203)
    snapshot = entity._snapshot
    snapshot.playback_status = PlaybackStatus.PLAY
    snapshot.volume_level = 0.3
    snapshot.audio_type = "a0"
    snapshot.subtitle_type = "s0"
    snapshot.aspect_ratio = "r0"
    snapshot.three_d = "2D"
    snapshot.video_resolution = "v0"
    gate = asyncio.Event()

    async def build() -> media_player._Snapshot:
        if gated:
            await gate.wait()
        return media_player._Snapshot(
            power_state=PowerState.ON,
            playback_status=PlaybackStatus.PLAY,
            volume_level=0.9,
            audio_type="a1",
            subtitle_type="s1",
            aspect_ratio="r1",
            three_d="3D",
            video_resolution="v1",
            current_source=entity._source_list[2],
            repeat=HARepeatMode.ALL,
        )

    entity._build_snapshot = build
    entity._schedule_rebuild_snapshot()
    assert entity._rebuild_in_progress == gated
    for kind, value in steps:
        if kind == "set_volume":
            await entity.async_set_volume_level(float(value))
        elif kind == "volume_up":
            await entity.async_volume_up()
        elif kind == "volume_down":
            await entity.async_volume_down()
        elif kind == "select_source":
            await entity.async_select_source(entity._source_list[int(value)])
        elif kind == "mute":
            await entity.async_mute_volume(value == "on")
        elif kind == "repeat":
            await entity.async_set_repeat(HARepeatMode(value))
        elif kind == "shuffle":
            await entity.async_set_shuffle(value == "on")
        else:
            entity._handle_streaming_event((kind, value))
        await spin(5)
    gate.set()
    await spin()
    assert not entity._rebuild_in_progress
    await stop(entity)
    return entity._snapshot


@given(
    st.lists(_PLAYBACK_STEPS | _EVENT_STEPS | _COMMAND_STEPS, max_size=6),
    st.booleans(),
    st.lists(_EVENT_STEPS | _COMMAND_STEPS, max_size=4),
)
# Each example runs two event loops, which can take more than the default 200 ms.
@settings(deadline=None)
def test_writes_during_rebuild_win(first: list[tuple[str, str]], stopped: bool, last: list[tuple[str, str]]) -> None:
    """Status updates and command results during a rebuild give the same state as after the rebuild.

    This also holds when a field goes back to the value it had when the rebuild started. A
    playback stop comes after all play and pause updates, as a play after a stop starts a new
    rebuild.
    """
    steps = [*first, *([("playback", "stop")] if stopped else []), *last]
    during = asyncio.run(run_steps(steps, gated=True))
    after = asyncio.run(run_steps(steps, gated=False))
    assert during == after
    assert during.elapsed == after.elapsed


def test_value_back_to_start_during_rebuild_wins() -> None:
    """A volume that goes 30 -> 90 -> 30 during a rebuild keeps 30, not the queried level."""
    steps = [("volume", "90"), ("volume", "30")]
    during = asyncio.run(run_steps(steps, gated=True))
    assert during.volume_level == 0.3


# --- Position writes (Oppo) ---


def playing_oppo(disc_type: str = "bd-mv") -> tuple[OppoUDPMediaPlayer, FakeClient]:
    """Return a UDP-203 entity that plays title 1, chapter 1."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.playback_status = PlaybackStatus.PLAY
    entity._snapshot.disc_type = disc_type
    entity._last_progress_title = 1
    entity._last_progress_chapter = 1
    return entity, client


async def test_on_schedule_position_writes_nothing(clock: Clock) -> None:
    """A playing position that matches the computed one keeps the written position and time stamp."""
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", "001 001 E 00:00:10"))
    assert client.writes == 1
    stamp = entity._snapshot.media_position_updated_at
    for second in range(11, 20):
        clock.advance(1)
        entity._handle_streaming_event(("time_code", f"001 001 E 00:00:{second}"))
    assert client.writes == 1
    assert entity._snapshot.media_position == 10
    assert entity._snapshot.media_position_updated_at == stamp
    assert entity._snapshot.elapsed == 19


async def test_seek_writes_at_once(clock: Clock) -> None:
    """A position far from the computed one is written at once."""
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", "001 001 E 00:00:10"))
    clock.advance(1)
    entity._handle_streaming_event(("time_code", "001 001 E 00:05:00"))
    assert client.writes == 2
    assert entity._snapshot.media_position == 300
    assert entity._snapshot.media_position_updated_at == clock.now


async def test_pause_writes_position_with_new_stamp(clock: Clock) -> None:
    """A pause writes the last reported position; paused frames then write nothing."""
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", "001 001 E 00:00:10"))
    clock.advance(1)
    entity._handle_streaming_event(("time_code", "001 001 E 00:00:11"))
    clock.advance(0.5)
    entity._handle_streaming_event(("playback", "pause"))
    assert client.writes == 2
    assert entity._snapshot.media_position == 11
    assert entity._snapshot.media_position_updated_at == clock.now
    stamp = clock.now
    for _ in range(5):
        clock.advance(1)
        entity._handle_streaming_event(("time_code", "001 001 E 00:00:11"))
    assert client.writes == 2
    assert entity._snapshot.media_position_updated_at == stamp


async def test_pause_without_elapsed_keeps_no_position(clock: Clock) -> None:
    """Play <-> pause before any time code writes the state and sets no position."""
    del clock
    entity, client = playing_oppo()
    assert entity._snapshot.elapsed is None
    entity._handle_streaming_event(("playback", "pause"))
    assert entity._snapshot.playback_status == PlaybackStatus.PAUSE
    assert entity._snapshot.media_position is None
    assert entity._snapshot.media_position_updated_at is None
    entity._handle_streaming_event(("playback", "play"))
    assert entity._snapshot.media_position is None
    assert client.writes == 2
    assert not entity._rebuild_in_progress


async def test_track_change_writes_at_once(clock: Clock) -> None:
    """An audio track change writes the new position at once, also when it looks on schedule."""
    entity, client = playing_oppo("cdda")
    # Hold the rebuild that the track change starts.
    client.build_gate = asyncio.Event()
    entity._handle_streaming_event(("time_code", "001 001 C 00:00:01"))
    clock.advance(1)
    entity._handle_streaming_event(("time_code", "001 002 C 00:00:02"))
    assert client.writes == 2
    assert entity._snapshot.media_position == 2
    assert entity._snapshot.media_position_updated_at == clock.now
    await stop(entity)


async def test_duration_uses_reported_elapsed(clock: Clock) -> None:
    """The duration comes from the last reported elapsed time, so it stays the same while playing."""
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", "001 001 E 00:00:10"))
    entity._handle_streaming_event(("time_code", "001 001 R 00:01:30"))
    assert entity._snapshot.media_duration == 100
    writes = client.writes
    for second in range(11, 15):
        clock.advance(1)
        entity._handle_streaming_event(("time_code", f"001 001 E 00:00:{second}"))
        entity._handle_streaming_event(("time_code", f"001 001 R 00:01:{30 - (second - 10)}"))
    assert entity._snapshot.media_duration == 100
    assert client.writes == writes


async def test_poll_on_schedule_keeps_position(clock: Clock) -> None:
    """A polled position that matches the computed one keeps the written position and stamp."""
    client = FakeClient()
    entity = make_entity(client)
    entity._snapshot.playback_status = PlaybackStatus.PLAY
    entity._snapshot.media_position = 10
    entity._snapshot.media_position_updated_at = clock.now
    stamp = clock.now
    clock.advance(5)

    async def build() -> media_player._Snapshot:
        snapshot = media_player._Snapshot(power_state=PowerState.ON, playback_status=PlaybackStatus.PLAY)
        entity._set_media_position(snapshot, 15)
        return snapshot

    entity._build_snapshot = build
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=True)
    assert client.writes == 0
    assert entity._snapshot.media_position == 10
    assert entity._snapshot.media_position_updated_at == stamp


# --- Position writes (Magnetar) ---


async def test_magnetar_writes_only_changes(clock: Clock) -> None:
    """Pushes write only for a change; an on-schedule position keeps its time stamp."""
    entity, writes = make_magnetar()
    entity._handle_push_event(play_state("00:00:10"))
    assert writes[0] == 1
    stamp = entity._media_position_updated_at
    for second in range(11, 16):
        clock.advance(1)
        entity._handle_push_event(play_state(f"00:00:{second}"))
    assert writes[0] == 1
    assert entity._media_position == 10
    assert entity._media_position_updated_at == stamp
    entity._handle_push_event(MagnetarVolumeUpdate(muted=False, volume=None))
    assert writes[0] == 1
    entity._handle_push_event(MagnetarVolumeUpdate(muted=True, volume=None))
    assert writes[0] == 2


class CachedCover:
    """Artwork service whose lookup is a cache hit: it returns without waiting."""

    async def get_cover_url(self, artist: str, album: str | None, track: str | None) -> str | None:
        """Return a cover URL for the album."""
        del artist, track
        return f"https://example.org/{album}"


async def test_magnetar_cache_hit_writes_full_state(clock: Clock) -> None:
    """An artwork cache hit during a push writes a state that already has the new position."""
    del clock
    entity, _ = make_magnetar()
    written: list[tuple[str | None, int | None]] = []

    def on_update() -> None:
        written.append((entity._media_title, entity._media_position))

    entity._artwork = _ArtworkFetcher(entity.hass, CachedCover(), "192.0.2.2", on_update)  # pyright: ignore[reportArgumentType]
    event = replace(play_state("00:01:00"), disc_title="Album", disc_artist="Artist")
    entity._handle_push_event(event)
    assert written == [("Song", 60)]


async def test_oppo_disconnect_clears_artwork() -> None:
    """A connection loss drops the cover, so a reconnect to a player that is off shows none."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._artwork = _ArtworkFetcher(entity.hass, CachedCover(), "192.0.2.1", entity.async_write_ha_state)  # pyright: ignore[reportArgumentType]
    entity._artwork.schedule("Artist", "Album", None, clear_without_key=True)
    assert entity.media_image_url == "https://example.org/Album"
    entity._handle_disconnect()
    assert entity.media_image_url is None
    assert entity._artwork._last_key == ()


class SlowCover:
    """Artwork service whose lookup waits until cancelled, then needs ``release`` to finish its cleanup."""

    def __init__(self) -> None:
        """Start with no lookup running."""
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cleanup_done = False
        # Cancel requests that the lookup task has when the cancel arrives.
        self.cancel_requests = 0

    async def get_cover_url(self, artist: str, album: str | None, track: str | None) -> str | None:
        """Wait forever; on a cancel, wait for ``release`` before the cancel ends the lookup."""
        del artist, album, track
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            task = asyncio.current_task()
            assert task is not None
            self.cancel_requests = task.cancelling()
            await self.release.wait()
            self.cleanup_done = True
            raise
        return None


async def test_artwork_close_cancels_fetch_once() -> None:
    """``close`` sends one cancel request to the fetch and waits for its cleanup."""
    hass = FakeHass()
    service = SlowCover()
    fetcher = _ArtworkFetcher(hass, service, "192.0.2.1", lambda: None)  # pyright: ignore[reportArgumentType]
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    (task,) = hass.background_tasks
    async with asyncio.timeout(1):
        await service.started.wait()
    close = asyncio.create_task(fetcher.close())
    await spin()
    assert not close.done()
    assert service.cancel_requests == 1
    service.release.set()
    async with asyncio.timeout(1):
        await close
    assert service.cleanup_done
    assert task.cancelled()


async def test_magnetar_seek_pause_and_track_change_write(clock: Clock) -> None:
    """A seek, a pause and a track change each write at once with a new time stamp."""
    entity, writes = make_magnetar()
    entity._handle_push_event(play_state("00:00:10"))
    clock.advance(1)
    entity._handle_push_event(play_state("00:02:00"))
    assert writes[0] == 2
    assert entity._media_position == 120
    clock.advance(1)
    entity._handle_push_event(play_state("00:02:01", state="pause"))
    assert writes[0] == 3
    assert entity._media_position == 121
    assert entity._media_position_updated_at == clock.now
    stamp = clock.now
    clock.advance(10)
    entity._handle_push_event(play_state("00:02:01", state="pause"))
    assert writes[0] == 3
    assert entity._media_position_updated_at == stamp
    clock.advance(1)
    entity._handle_push_event(play_state("00:02:01", state="playing"))
    assert writes[0] == 4
    assert entity._media_position_updated_at == clock.now
    clock.advance(1)
    entity._handle_push_event(play_state("00:00:00", title="Next song"))
    assert writes[0] == 5
    assert entity._media_title == "Next song"
    assert entity._media_position == 0


async def test_magnetar_push_after_assumed_off_refills_media(clock: Clock) -> None:
    """The same push after an assumed power-off sets the player on again and writes the media fields."""
    entity, writes = make_magnetar()
    entity._handle_push_event(play_state("00:00:10"))
    assert writes[0] == 1
    # Only the power differs from the last push: the playback state stays the same.
    entity._set_power(PowerState.OFF, PlaybackStatus.PLAY)
    assert writes[0] == 2
    entity._media_title = None
    clock.advance(1)
    entity._handle_push_event(play_state("00:00:11"))
    assert writes[0] == 3
    assert entity._power_state == PowerState.ON
    assert entity._playback_status == PlaybackStatus.PLAY
    assert entity._media_title == "Song"
    assert entity._media_position == 11
    assert entity._media_position_updated_at == clock.now


async def test_magnetar_first_push_writes_without_change(clock: Clock) -> None:
    """The first push of a session writes the state, also when its values equal the current ones."""
    del clock
    entity, writes = make_magnetar()
    entity._handle_push_event(MagnetarVolumeUpdate(muted=False, volume=None))
    assert writes[0] == 1
    assert entity._push_active
    entity._handle_push_event(MagnetarVolumeUpdate(muted=False, volume=None))
    assert writes[0] == 1
    entity._push_active = False
    entity._handle_push_event(MagnetarVolumeUpdate(muted=False, volume=None))
    assert writes[0] == 2


def test_magnetar_restore_without_power() -> None:
    """The restore keeps mute and volume but not the power or playback state."""
    entity, _ = make_magnetar()
    entity._restore_state(
        State("media_player.test", "playing", {ATTR_MEDIA_VOLUME_MUTED: True, ATTR_MEDIA_VOLUME_LEVEL: 0.5})
    )
    assert entity._power_state == PowerState.UNKNOWN
    assert entity._playback_status == PlaybackStatus.UNKNOWN
    assert entity.state is None
    assert entity._is_muted
    assert entity._volume_level == 0.5


@pytest.mark.parametrize("volume", [1.5, -0.1, float("nan"), True, "0.5"])
def test_magnetar_restore_skips_bad_volume(volume: object) -> None:
    """A stored volume level outside 0 to 1, or not a number, is not restored."""
    entity, _ = make_magnetar()
    entity._restore_state(State("media_player.test", "off", {ATTR_MEDIA_VOLUME_LEVEL: volume}))
    assert entity._volume_level is None


@pytest.mark.parametrize("volume", [0, 1, 0.25])
def test_magnetar_restore_keeps_volume_in_range(volume: float) -> None:
    """A stored volume level from 0 to 1 is restored."""
    entity, _ = make_magnetar()
    entity._restore_state(State("media_player.test", "off", {ATTR_MEDIA_VOLUME_LEVEL: volume}))
    assert entity._volume_level == volume


# --- Command results ---


def warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warning messages."""
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize(
    ("power", "streaming", "warned"),
    [(PowerState.ON, True, True), (PowerState.OFF, True, False), (PowerState.ON, False, False)],
)
async def test_failed_command_logs(
    caplog: pytest.LogCaptureFixture, power: PowerState, streaming: bool, warned: bool
) -> None:
    """A command the player does not accept logs a warning, but not while it is off or unavailable."""
    caplog.set_level(logging.DEBUG)
    client = FailingClient()
    client.streaming = streaming
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.power_state = power
    await entity.async_media_stop()
    await entity.async_dimmer()
    expected = [
        "Player 192.0.2.1 did not accept the media_stop command",
        "Player 192.0.2.1 did not accept the dimmer command",
    ]
    assert warnings(caplog) == (expected if warned else [])
    assert all(m in caplog.text for m in expected)


async def test_accepted_command_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """An accepted command logs no warning; an empty OK reply counts as accepted."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)

    async def zoom() -> str | None:
        return ""

    client.zoom = zoom  # pyright: ignore[reportAttributeAccessIssue]
    await entity.async_zoom()
    assert warnings(caplog) == []


async def call_volume_up(entity: OppoUDPMediaPlayer) -> None:
    """Press volume up."""
    await entity.async_volume_up()


async def call_volume_down(entity: OppoUDPMediaPlayer) -> None:
    """Press volume down."""
    await entity.async_volume_down()


async def call_mute(entity: OppoUDPMediaPlayer) -> None:
    """Mute."""
    await entity.async_mute_volume(True)


async def call_unmute(entity: OppoUDPMediaPlayer) -> None:
    """Unmute a muted player."""
    entity._snapshot.is_muted = True
    await entity.async_mute_volume(False)


async def call_set_volume(entity: OppoUDPMediaPlayer) -> None:
    """Set the volume level."""
    await entity.async_set_volume_level(0.5)


async def call_turn_on(entity: OppoUDPMediaPlayer) -> None:
    """Turn on."""
    await entity.async_turn_on()


async def call_turn_off(entity: OppoUDPMediaPlayer) -> None:
    """Turn off."""
    await entity.async_turn_off()


async def call_power_toggle(entity: OppoUDPMediaPlayer) -> None:
    """Toggle the power."""
    await entity.async_power_toggle()


async def call_repeat(entity: OppoUDPMediaPlayer) -> None:
    """Set repeat all."""
    await entity.async_set_repeat(HARepeatMode.ALL)


async def call_shuffle(entity: OppoUDPMediaPlayer) -> None:
    """Turn shuffle on."""
    await entity.async_set_shuffle(True)


async def call_select_source(entity: OppoUDPMediaPlayer) -> None:
    """Select the HDMI input."""
    await entity.async_select_source("HDMI In")


COMMANDS = [
    (call_volume_up, "volume_up"),
    (call_volume_down, "volume_down"),
    (call_mute, "volume_mute"),
    (call_unmute, "volume_mute"),
    (call_set_volume, "volume_set"),
    (call_turn_off, "turn_off"),
    (call_repeat, "repeat_set"),
    (call_shuffle, "shuffle_set"),
    (call_select_source, "select_source"),
]


@pytest.mark.parametrize(("call", "name"), COMMANDS)
@pytest.mark.parametrize(("power", "warned"), [(PowerState.ON, True), (PowerState.OFF, False)])
async def test_rejected_command_logs(
    caplog: pytest.LogCaptureFixture,
    call: Callable[[OppoUDPMediaPlayer], Coroutine[Any, Any, None]],
    name: str,
    power: PowerState,
    warned: bool,
) -> None:
    """An error reply to a power, volume, mute, unmute, repeat, shuffle or source command is logged.

    The call does not raise.
    """
    caplog.set_level(logging.DEBUG)
    client = RejectingClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.power_state = power
    await call(entity)
    message = f"Player 192.0.2.1 did not accept the {name} command"
    assert warnings(caplog) == ([message] if warned else [])
    assert message in caplog.text
    assert entity._snapshot.power_state == power


@pytest.mark.parametrize("command", [(call_turn_on, "turn_on"), (call_power_toggle, "power_toggle")])
@pytest.mark.parametrize(
    ("power", "streaming", "warned"),
    [(PowerState.OFF, True, True), (PowerState.ON, True, True), (PowerState.OFF, False, False)],
)
async def test_rejected_turn_on_logs(
    caplog: pytest.LogCaptureFixture,
    command: tuple[Callable[[OppoUDPMediaPlayer], Coroutine[Any, Any, None]], str],
    power: PowerState,
    streaming: bool,
    warned: bool,
) -> None:
    """A rejected power-on or power toggle warns also while the player is off.

    It does not warn while the entity is unavailable.
    """
    call, name = command
    caplog.set_level(logging.DEBUG)
    client = RejectingClient()
    client.streaming = streaming
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.power_state = power
    await call(entity)
    message = f"Player 192.0.2.1 did not accept the {name} command"
    assert warnings(caplog) == ([message] if warned else [])
    assert message in caplog.text
    assert entity._snapshot.power_state == power


async def test_unknown_event_writes_nothing() -> None:
    """A frame that the client reports as unknown, for example a late reply, writes no state."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._handle_streaming_event(("unknown", "QVL OK 30"))
    assert client.writes == 0


@pytest.mark.parametrize(("call", "name"), [(call_select_source, "select_source"), (call_set_volume, "volume_set")])
async def test_unanswered_set_command_logs(
    caplog: pytest.LogCaptureFixture, call: Callable[[OppoUDPMediaPlayer], Coroutine[Any, Any, None]], name: str
) -> None:
    """A UDP-20X player that does not answer SIS or SVL logs the failed command."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    await call(entity)
    assert warnings(caplog) == [f"Player 192.0.2.1 did not accept the {name} command"]
    assert not entity._svl_ignored
    assert not entity._sis_ignored


async def test_bare_ok_to_sis_keeps_source(caplog: pytest.LogCaptureFixture) -> None:
    """A bare "@OK" reply to SIS names no source: the source stays and the command is logged."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.current_source = entity._source_list[0]

    async def set_input_source(source_id: int) -> SetReply[str]:
        del source_id
        return SetReply(answered=True, value="")

    client.set_input_source = set_input_source
    await entity.async_select_source(entity._source_list[1])
    assert entity._snapshot.current_source == entity._source_list[0]
    assert client.writes == 0
    assert warnings(caplog) == ["Player 192.0.2.1 did not accept the select_source command"]


def test_command_names_are_service_names() -> None:
    """Each name of a failed command log is a Home Assistant or entity service, so users can find it."""
    source = Path(media_player.__file__).read_text(encoding="utf-8")
    names = set(
        re.findall(
            r"(?:_check_command|_log_failed_command|_apply_volume_key|_apply_repeat_mode_response)\("
            + r'\s*(?:self\._client\.host,\s*)?"(\w+)"',
            source,
        )
    )
    # The calls of ``_log_failed_command`` give the host first.
    assert {"turn_on", "power_toggle"} <= names
    services = {value for key, value in vars(ha_const).items() if key.startswith("SERVICE_") and isinstance(value, str)}
    services |= {mp_const.SERVICE_SELECT_SOURCE}
    services |= {name for name, _ in media_player._ENTITY_SERVICES}
    assert names
    assert names <= services


@pytest.mark.parametrize("call", [call_volume_up, call_volume_down])
async def test_volume_key_while_muted_logs_nothing(
    caplog: pytest.LogCaptureFixture, call: Callable[[OppoUDPMediaPlayer], Coroutine[Any, Any, None]]
) -> None:
    """A volume key reply without a level while muted is not logged as a failed command."""
    caplog.set_level(logging.DEBUG)
    client = RejectingClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.is_muted = True
    await call(entity)
    assert "did not accept" not in caplog.text


async def test_accepted_commands_log_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """Accepted volume, mute, unmute, set volume and power toggle commands log no failure."""
    caplog.set_level(logging.DEBUG)
    client = FakeClient()
    client.answer_set_commands = True
    entity = make_entity(client, MODEL_UDP203)
    await entity.async_volume_up()
    await entity.async_volume_down()
    await entity.async_mute_volume(True)
    assert entity._snapshot.is_muted
    # The client returns False for a good UNMUTE reply.
    await entity.async_mute_volume(False)
    assert entity._snapshot.is_muted is False
    await entity.async_set_volume_level(0.4)
    await entity.async_power_toggle()
    assert "did not accept" not in caplog.text


@pytest.mark.parametrize(
    ("power", "warned"), [(PowerState.ON, True), (PowerState.UNKNOWN, True), (PowerState.OFF, False)]
)
async def test_magnetar_failed_command_logs(caplog: pytest.LogCaptureFixture, power: PowerState, warned: bool) -> None:
    """A Magnetar command that was not sent warns unless the player is off."""
    entity, _ = make_magnetar()
    entity._power_state = power
    await entity.async_media_next_track()
    assert bool(warnings(caplog)) == warned


async def test_magnetar_failed_mute_logs(caplog: pytest.LogCaptureFixture) -> None:
    """A mute toggle that was not sent warns and keeps the mute state."""
    entity, writes = make_magnetar()
    entity._power_state = PowerState.ON
    await entity.async_mute_volume(True)
    assert warnings(caplog) == ["Player 192.0.2.2 did not accept the volume_mute command"]
    assert not entity._is_muted
    assert writes[0] == 0


async def test_unknown_source_warns(caplog: pytest.LogCaptureFixture) -> None:
    """An unknown source name logs a warning and sends nothing."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    await entity.async_select_source("Nowhere")
    assert warnings(caplog) == ["Player 192.0.2.1 has no input source 'Nowhere' for this model"]
    assert client.commands == []


# --- Removal ---


def slow_scheduler(hass: Any, release: asyncio.Event) -> _ReconnectScheduler:
    """Return a scheduler whose attempt needs ``release`` before it ends after a cancel."""

    async def reconnect() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
            raise

    scheduler = _ReconnectScheduler(
        hass, interval=30, is_streaming=lambda: False, reconnect=reconnect, task_name="test_reconnect"
    )
    scheduler.run_now()
    return scheduler


async def test_cancelled_removal_still_cleans_up() -> None:
    """A cancel of the removal while it waits for the reconnect attempt still disconnects and resets."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.volume_level = 0.5
    task = entity._create_task(wait_forever(), "test_wait")
    release = asyncio.Event()
    entity._reconnect_scheduler = slow_scheduler(entity.hass, release)
    removal = asyncio.create_task(entity.async_will_remove_from_hass())
    await spin()
    assert not removal.done()
    removal.cancel()
    await spin()
    assert removal.cancelled()
    assert not client.connected
    assert entity._snapshot.volume_level is None
    assert task.cancelled()
    release.set()
    await spin()


async def wait_forever() -> None:
    """Wait until cancelled."""
    await asyncio.Event().wait()


async def test_cancel_while_removal_waits_for_task_cleanup() -> None:
    """A cancel of the removal while a task cleans up sends that task no second cancel."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    cleaning = asyncio.Event()
    release = asyncio.Event()
    done: list[bool] = []

    async def slow_cleanup() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            done.append(True)

    task = entity._create_task(slow_cleanup(), "test_cleanup")
    removal = asyncio.create_task(entity.async_will_remove_from_hass())
    async with asyncio.timeout(1):
        await cleaning.wait()
    removal.cancel()
    await spin()
    assert removal.cancelled()
    assert task.cancelling() == 1
    assert not task.done()
    release.set()
    async with asyncio.timeout(1):
        await asyncio.wait((task,))
    assert done == [True]
    assert task.cancelled()


async def test_cancel_during_disconnect_still_cancels_tasks() -> None:
    """A cancel of the removal while it disconnects still cancels every entity task."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    disconnecting = asyncio.Event()

    async def slow_disconnect() -> None:
        disconnecting.set()
        await asyncio.Event().wait()

    client.disconnect = slow_disconnect
    task = entity._create_task(wait_forever(), "test_wait")
    removal = asyncio.create_task(entity.async_will_remove_from_hass())
    async with asyncio.timeout(1):
        await disconnecting.wait()
    removal.cancel()
    await spin()
    assert removal.cancelled()
    assert task.cancelled()
    assert not entity._tasks


async def test_cancelled_magnetar_removal_still_cleans_up() -> None:
    """The Magnetar removal also disconnects after a cancel."""
    entity, _ = make_magnetar()
    release = asyncio.Event()
    entity._reconnect_scheduler = slow_scheduler(entity.hass, release)
    entity._media_title = "Song"
    removal = asyncio.create_task(entity.async_will_remove_from_hass())
    await spin()
    removal.cancel()
    await spin()
    assert removal.cancelled()
    client = entity._client
    assert isinstance(client, FakeMagnetarClient)
    assert client.disconnected
    assert entity._media_title is None
    release.set()
    await spin()


# --- Power-on without a poll, unknown power and mute ---


async def test_rebuild_drops_unknown_power() -> None:
    """A rebuild after a status update whose QPW failed keeps the old state and writes nothing."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.volume_level = 0.5
    client.power = PowerState.UNKNOWN
    entity._schedule_rebuild_snapshot()
    await spin()
    assert client.builds == 1
    assert entity._snapshot.power_state == PowerState.ON
    assert entity._snapshot.volume_level == 0.5
    assert client.writes == 0
    await stop(entity)


async def test_rebuild_after_unknown_power_is_kept() -> None:
    """A rebuild that reads ON replaces a snapshot whose power state is unknown, for example after a failed QPW."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot = media_player._Snapshot()
    assert entity.state is None
    client.volume = 35
    entity._schedule_rebuild_snapshot()
    await spin()
    assert entity._snapshot.power_state == PowerState.ON
    assert entity._snapshot.volume_level == 0.35
    assert client.writes == 1
    await stop(entity)


async def test_rebuild_does_not_copy_unknown_power_written_in_place() -> None:
    """A power state UNKNOWN written in place while a rebuild runs does not replace the ON that the rebuild read."""
    client = FakeClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot = media_player._Snapshot()
    client.build_gate = asyncio.Event()
    entity._schedule_rebuild_snapshot()
    await spin()
    assert entity._rebuild_in_progress
    # The failed QPW of the read after a connect writes this.
    entity._snapshot.power_state = PowerState.UNKNOWN
    entity._snapshot.volume_level = 0.6
    client.build_gate.set()
    await spin()
    assert entity._snapshot.power_state == PowerState.ON
    # Other written fields are still copied.
    assert entity._snapshot.volume_level == 0.6
    await stop(entity)


@pytest.mark.parametrize("polled", [True, False])
@pytest.mark.parametrize("muted", [True, False])
async def test_failed_qvl_keeps_mute_state_and_level(polled: bool, muted: bool) -> None:
    """A rebuild whose QVL fails keeps the last known mute state and volume level."""
    client = FakeClient()
    client.qvl_fails = True
    entity = make_entity(client, MODEL_UDP203)
    old = entity._snapshot
    old.is_muted = muted
    old.volume_level = 0.25
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=polled)
    assert entity._snapshot is not old
    assert entity._snapshot.is_muted is muted
    assert entity._snapshot.volume_level == 0.25


async def test_magnetar_volume_update_without_mute_keeps_mute(clock: Clock) -> None:
    """A volume push with an unknown mute state keeps the last mute state and sets the level."""
    del clock
    entity, _ = make_magnetar()
    entity._is_muted = True
    entity._handle_push_event(MagnetarVolumeUpdate(muted=None, volume=40))
    assert entity._is_muted
    assert entity._volume_level == 0.4


# --- Fast, slow and step playback ---


@pytest.mark.parametrize("mode", ["fast_forward", "fast_rewind", "slow_forward", "slow_rewind", "step"])
async def test_fast_slow_step_keep_metadata(clock: Clock, mode: str) -> None:
    """A change from play to a fast, slow or step mode and back keeps the media fields and starts no rebuild."""
    del clock
    entity, client = playing_oppo("cdda")
    entity._snapshot.media_title = "Song"
    entity._snapshot.media_duration = 200
    entity._set_media_position(entity._snapshot, 10)
    for value in (mode, "play"):
        entity._handle_streaming_event(("playback", value))
        assert entity._snapshot.media_title == "Song"
        assert entity._snapshot.media_duration == 200
        assert entity._snapshot.media_position == 10
        assert entity._last_progress_title == 1
        assert not entity._rebuild_in_progress
    assert client.builds == 0
    assert client.writes == 2


@pytest.mark.parametrize(
    ("status", "sent"),
    [
        (PlaybackStatus.PLAY, True),
        (PlaybackStatus.FAST_FORWARD, True),
        (PlaybackStatus.FAST_REWIND, True),
        (PlaybackStatus.SLOW_FORWARD, True),
        (PlaybackStatus.SLOW_REWIND, True),
        (PlaybackStatus.STEP, False),
        (PlaybackStatus.PAUSE, False),
        (PlaybackStatus.STOP, False),
        (PlaybackStatus.HOME_MENU, False),
        (PlaybackStatus.UNKNOWN, False),
    ],
)
async def test_media_pause_sends_pau_only_while_content_plays(status: PlaybackStatus, sent: bool) -> None:
    """Pause sends PAU in play and in the fast and slow modes, and nothing in step or any other status."""
    client = TrackClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.playback_status = status
    await entity.async_media_pause()
    assert client.commands == (["PAU"] if sent else [])


async def test_rebuild_during_fast_forward_reads_track_details() -> None:
    """A rebuild while the player fast forwards reads position and track details."""
    client = TrackClient()
    client.playback = PlaybackStatus.FAST_FORWARD
    entity = make_entity(client, MODEL_UDP203)
    entity._schedule_rebuild_snapshot()
    await spin()
    assert entity._snapshot.playback_status == PlaybackStatus.FAST_FORWARD
    assert entity._snapshot.media_title == "Song"
    assert entity._snapshot.media_position == 30
    assert entity._snapshot.media_duration == 230
    await stop(entity)


# --- Metadata retry at the start of an audio track ---


@pytest.fixture
def no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the wait before the metadata retry."""
    monkeypatch.setattr(media_player, "_METADATA_RETRY_DELAY", 0)


def track_start_oppo(playback: PlaybackStatus = PlaybackStatus.PLAY) -> tuple[OppoUDPMediaPlayer, TrackClient]:
    """Return a UDP-203 entity whose player is at the start of a CD track."""
    client = TrackClient()
    client.playback = playback
    client.elapsed = 0
    return make_entity(client, MODEL_UDP203), client


@pytest.mark.usefixtures("no_retry_wait")
async def test_track_start_rebuild_retries_once() -> None:
    """A rebuild at elapsed time 0 of an audio track runs one more rebuild, which reads the track details."""
    entity, client = track_start_oppo()
    entity._schedule_rebuild_snapshot()
    assert client.builds == 1
    assert entity._snapshot.media_title is None
    retry = entity._metadata_retry_task
    assert retry is not None
    assert retry in entity._tasks
    client.elapsed = 2
    await spin()
    assert client.builds == 2
    assert entity._snapshot.media_title == "Song"
    assert entity._metadata_retry_task is None
    await stop(entity)


@pytest.mark.usefixtures("no_retry_wait")
async def test_paused_track_at_zero_does_not_loop() -> None:
    """A track that stays paused at 0:00 gets one retry rebuild and no further one."""
    entity, client = track_start_oppo(PlaybackStatus.PAUSE)
    entity._schedule_rebuild_snapshot()
    await spin()
    assert client.builds == 2
    assert entity._metadata_retry_task is None
    await spin()
    assert client.builds == 2
    await stop(entity)


@pytest.mark.parametrize("case", ["movie", "no_elapsed", "poll", "polled_rebuild"])
@pytest.mark.usefixtures("no_retry_wait")
async def test_no_metadata_retry(case: str) -> None:
    """No retry for a movie disc, an unknown elapsed time, a running poll or a polled rebuild."""
    entity, client = track_start_oppo()
    if case == "movie":
        client.disc = DiscType.BLURAY_MOVIE
    elif case == "no_elapsed":
        client.elapsed = None
    elif case == "poll":
        entity._poll_task = entity._create_task(wait_forever(), "test_poll")
    entity._rebuild_in_progress = True
    await entity._rebuild_snapshot(polled=case == "polled_rebuild")
    assert client.builds == 1
    assert entity._metadata_retry_task is None
    await stop(entity)


@pytest.mark.parametrize("action", ["power_off", "turn_off", "disconnect", "rebuild_request"])
async def test_waiting_metadata_retry_is_cancelled(action: str) -> None:
    """A power-off, a disconnect and a newer rebuild request cancel a retry that still waits."""
    entity, client = track_start_oppo()
    entity._schedule_rebuild_snapshot()
    retry = entity._metadata_retry_task
    assert retry is not None

    async def power_off() -> bool:
        return True

    client.power_off = power_off  # pyright: ignore[reportAttributeAccessIssue]
    # The newer rebuild is held, so it starts no retry of its own here.
    client.build_gate = asyncio.Event()
    if action == "power_off":
        entity._handle_streaming_event(("power", "off"))
    elif action == "turn_off":
        await entity.async_turn_off()
    elif action == "disconnect":
        entity._handle_disconnect()
    else:
        entity._schedule_rebuild_snapshot()
    assert entity._metadata_retry_task is None
    await spin()
    assert retry.cancelled()
    assert client.builds == (2 if action == "rebuild_request" else 1)
    await stop(entity)


@pytest.mark.usefixtures("no_retry_wait")
async def test_rebuild_request_during_retry_rebuild_runs_after_it() -> None:
    """A rebuild request while the retry rebuild runs does not cancel it; one more rebuild follows."""
    entity, client = track_start_oppo()
    entity._schedule_rebuild_snapshot()
    client.build_gate = asyncio.Event()
    await spin()
    assert client.builds == 2
    assert entity._rebuild_in_progress
    entity._schedule_rebuild_snapshot()
    assert entity._rebuild_pending
    client.elapsed = 2
    client.build_gate.set()
    await spin()
    assert client.builds == 3
    assert not entity._rebuild_pending
    assert entity._snapshot.media_title == "Song"
    await stop(entity)


async def test_removal_cancels_waiting_metadata_retry() -> None:
    """The removal of the entity cancels a retry that still waits and drops its handle."""
    entity, _ = track_start_oppo()
    entity._schedule_rebuild_snapshot()
    retry = entity._metadata_retry_task
    assert retry is not None
    await entity.async_will_remove_from_hass()
    assert retry.cancelled()
    assert entity._metadata_retry_task is None


@pytest.mark.parametrize("busy", ["rebuild", "poll"])
@pytest.mark.usefixtures("no_retry_wait")
async def test_metadata_retry_skipped_after_wait(busy: str) -> None:
    """A retry whose wait ends while a rebuild runs, or after a poll started, runs no rebuild."""
    entity, client = track_start_oppo()
    entity._schedule_rebuild_snapshot()
    assert entity._metadata_retry_task is not None
    if busy == "rebuild":
        entity._rebuild_in_progress = True
    else:
        entity._poll_task = entity._create_task(wait_forever(), "test_poll")
    await spin()
    assert client.builds == 1
    assert entity._metadata_retry_task is None
    entity._rebuild_in_progress = False
    await stop(entity)


async def test_metadata_retry_starts_when_time_code_moved_during_rebuild() -> None:
    """A rebuild that read elapsed time 0 starts the retry also when a time code moved the elapsed time meanwhile."""
    entity, client = track_start_oppo()
    entity._snapshot.disc_type = "cdda"
    entity._snapshot.playback_status = PlaybackStatus.PLAY
    # The time code below is for the current track, so it does not ask for another rebuild.
    entity._last_progress_title = 1
    entity._last_progress_chapter = 1
    client.build_gate = asyncio.Event()
    entity._schedule_rebuild_snapshot()
    await spin()
    assert entity._rebuild_in_progress
    entity._handle_streaming_event(("time_code", "001 001 C 00:00:01"))
    assert not entity._rebuild_pending
    client.build_gate.set()
    await spin()
    assert client.builds == 1
    # The written elapsed time wins over the 0 that the rebuild read.
    assert entity._snapshot.elapsed == 1
    assert entity._snapshot.media_title is None
    assert entity._metadata_retry_task is not None
    await stop(entity)


# --- Magnetar power-on grace time ---


class Timer:
    """One ``async_call_later`` call."""

    def __init__(self, delay: float, job: HassJob[[datetime], None]) -> None:
        """Keep the delay and the job."""
        self.delay = delay
        self.job = job
        self.cancelled = False

    def cancel(self) -> None:
        """Record the cancel."""
        self.cancelled = True

    def fire(self) -> None:
        """Run the job, as Home Assistant does when the delay is over."""
        self.job.target(datetime.now(UTC))


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> list[Timer]:
    """Replace ``async_call_later`` and return the list of its calls."""
    created: list[Timer] = []

    def call_later(hass: object, delay: float, job: HassJob[[datetime], None]) -> Callable[[], None]:
        del hass
        timer = Timer(delay, job)
        created.append(timer)
        return timer.cancel

    monkeypatch.setattr(media_player, "async_call_later", call_later)
    return created


def magnetar_client(entity: MagnetarMediaPlayer) -> FakeMagnetarClient:
    """Return the fake client of the entity."""
    client = entity._client
    assert isinstance(client, FakeMagnetarClient)
    return client


@pytest.mark.parametrize("result", [media_player.ConnectResult.FAILED, media_player.ConnectResult.OPENED])
@pytest.mark.parametrize("grace", [True, False])
async def test_magnetar_connect_in_power_on_grace_keeps_on(
    timers: list[Timer], result: media_player.ConnectResult, grace: bool
) -> None:
    """A failed or new connection sets OFF, but not in the 75 seconds after a power-on."""
    entity, writes = make_magnetar()
    if grace:
        await entity.async_turn_on()
        assert [timer.delay for timer in timers] == [75]
    else:
        entity._power_state = PowerState.ON
    written = writes[0]
    magnetar_client(entity).connect_result = result
    await entity._connect_and_stream()
    assert entity._power_state == (PowerState.ON if grace else PowerState.OFF)
    assert writes[0] == (written if grace else written + 1)


@pytest.mark.parametrize(
    ("event", "ends"),
    [
        (play_state("00:00:10"), True),
        (MagnetarPowerOff(), True),
        (MagnetarVolumeUpdate(muted=False, volume=10), False),
    ],
)
async def test_magnetar_push_ends_power_on_grace(timers: list[Timer], event: MagnetarPushEvent, ends: bool) -> None:
    """A play state or a power-off push ends the grace time; a volume push does not."""
    entity, _ = make_magnetar()
    await entity.async_turn_on()
    entity._handle_push_event(event)
    assert timers[0].cancelled == ends
    assert (entity._power_on_grace_unsub is None) == ends


async def test_magnetar_power_on_grace_end_sets_off(timers: list[Timer]) -> None:
    """The end of the grace time with no play state or power-off push sets OFF and writes the state."""
    entity, writes = make_magnetar()
    await entity.async_turn_on()
    assert entity._power_state == PowerState.ON
    written = writes[0]
    timers[0].fire()
    assert entity._power_state == PowerState.OFF
    assert writes[0] == written + 1
    assert entity._power_on_grace_unsub is None


@pytest.mark.parametrize("action", ["turn_on", "turn_off", "removal"])
async def test_magnetar_power_on_grace_timer_is_cancelled(timers: list[Timer], action: str) -> None:
    """A new power-on, a power-off and the removal cancel the timer of the grace time."""
    entity, _ = make_magnetar()
    await entity.async_turn_on()
    if action == "turn_on":
        await entity.async_turn_on()
        assert len(timers) == 2
        assert not timers[1].cancelled
    elif action == "turn_off":
        await entity.async_turn_off()
    else:
        await entity.async_will_remove_from_hass()
    assert timers[0].cancelled
    assert (entity._power_on_grace_unsub is None) == (action != "turn_on")


async def test_magnetar_disconnect_in_power_on_grace_keeps_on(timers: list[Timer]) -> None:
    """A connection loss in the grace time keeps the assumed ON; the end of the grace time sets OFF."""
    entity, _ = make_magnetar()
    await entity.async_turn_on()
    entity._handle_disconnect()
    assert entity._power_state == PowerState.ON
    timers[0].fire()
    assert entity._power_state == PowerState.OFF


@pytest.mark.parametrize("streaming", [False, True])
async def test_magnetar_power_on_starts_connect_attempt(timers: list[Timer], streaming: bool) -> None:
    """A power-on starts a connect attempt at once, unless the push reader already runs."""
    del timers
    entity, _ = make_magnetar()
    magnetar_client(entity).streaming = streaming
    attempts = 0

    async def reconnect() -> None:
        nonlocal attempts
        attempts += 1

    entity._reconnect_scheduler = _ReconnectScheduler(
        entity.hass, interval=30, is_streaming=lambda: True, reconnect=reconnect, task_name="test_reconnect"
    )
    await entity.async_turn_on()
    await spin()
    assert attempts == (0 if streaming else 1)


async def test_magnetar_turn_on_while_push_shows_on_starts_no_grace(timers: list[Timer], clock: Clock) -> None:
    """A turn on while push updates show the player as on sends the command, starts no grace time, keeps the state."""
    del clock
    entity, writes = make_magnetar()
    client = magnetar_client(entity)
    entity._handle_push_event(play_state("00:00:10"))
    assert entity._push_active
    written = writes[0]
    await entity.async_turn_on()
    assert client.power_on_calls == 1
    assert timers == []
    assert entity._power_on_grace_unsub is None
    assert entity._power_state == PowerState.ON
    assert entity._playback_status == PlaybackStatus.PLAY
    assert writes[0] == written


@pytest.mark.parametrize("action", ["removal", "turn_off"])
async def test_magnetar_grace_ends_when_removed_or_turned_off_during_turn_on(timers: list[Timer], action: str) -> None:
    """A removal or a turn off that ends while turn on waits for the power-on command leaves OFF and no timer."""
    entity, writes = make_magnetar()
    client = magnetar_client(entity)
    client.power_on_gate = asyncio.Event()
    turn_on = asyncio.create_task(entity.async_turn_on())
    await spin()
    assert not turn_on.done()
    if action == "removal":
        await entity.async_will_remove_from_hass()
    else:
        await entity.async_turn_off()
    written = writes[0]
    client.power_on_gate.set()
    async with asyncio.timeout(1):
        await turn_on
    assert timers
    assert all(timer.cancelled for timer in timers)
    assert entity._power_on_grace_unsub is None
    assert entity._power_state == PowerState.OFF
    assert writes[0] == written


async def test_magnetar_push_during_turn_on_keeps_its_playback_state(timers: list[Timer], clock: Clock) -> None:
    """A play state push while turn on waits for the power-on command keeps its state; turn on writes nothing."""
    del clock
    entity, writes = make_magnetar()
    client = magnetar_client(entity)
    client.power_on_gate = asyncio.Event()
    turn_on = asyncio.create_task(entity.async_turn_on())
    await spin()
    entity._handle_push_event(play_state("00:00:10"))
    written = writes[0]
    client.power_on_gate.set()
    async with asyncio.timeout(1):
        await turn_on
    assert [timer.cancelled for timer in timers] == [True]
    assert entity._power_state == PowerState.ON
    assert entity._playback_status == PlaybackStatus.PLAY
    assert writes[0] == written


@pytest.mark.parametrize("failure", ["error", "cancel"])
async def test_magnetar_failed_turn_on_ends_grace(timers: list[Timer], failure: str) -> None:
    """A power-on command that raises or is cancelled ends the grace time and writes no assumed state."""
    entity, writes = make_magnetar()
    entity._power_state = PowerState.OFF
    client = magnetar_client(entity)
    if failure == "error":
        client.power_on_error = OSError("no route")
        with pytest.raises(OSError, match="no route"):
            await entity.async_turn_on()
    else:
        client.power_on_gate = asyncio.Event()
        turn_on = asyncio.create_task(entity.async_turn_on())
        await spin()
        turn_on.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn_on
    assert [timer.cancelled for timer in timers] == [True]
    assert entity._power_on_grace_unsub is None
    assert entity._power_state == PowerState.OFF
    assert writes[0] == 0


@pytest.mark.parametrize("first_ends", ["cancelled", "returns"])
async def test_magnetar_overlapping_turn_on_keeps_grace_and_state_of_second(
    timers: list[Timer], first_ends: str
) -> None:
    """A turn on that ends after a second turn on completed leaves the timer and the state of the second call."""
    entity, writes = make_magnetar()
    entity._power_state = PowerState.OFF
    client = magnetar_client(entity)
    gate = asyncio.Event()
    client.power_on_gate = gate
    first = asyncio.create_task(entity.async_turn_on())
    await spin()
    assert not first.done()
    # Only the first call waits.
    client.power_on_gate = None
    await entity.async_turn_on()
    assert [timer.cancelled for timer in timers] == [True, False]
    assert entity._power_state == PowerState.ON
    written = writes[0]
    if first_ends == "cancelled":
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    else:
        gate.set()
        async with asyncio.timeout(1):
            await first
    assert [timer.cancelled for timer in timers] == [True, False]
    assert entity._power_on_grace_unsub is not None
    assert entity._power_state == PowerState.ON
    assert writes[0] == written


async def test_magnetar_turn_on_during_removal_leaves_no_timer(timers: list[Timer]) -> None:
    """A turn on that runs while the removal waits for the disconnect leaves no timer."""
    entity, _ = make_magnetar()
    client = magnetar_client(entity)
    client.disconnect_gate = asyncio.Event()
    removal = asyncio.create_task(entity.async_will_remove_from_hass())
    await spin()
    assert not removal.done()
    await entity.async_turn_on()
    assert [timer.cancelled for timer in timers] == [False]
    client.disconnect_gate.set()
    async with asyncio.timeout(1):
        await removal
    assert [timer.cancelled for timer in timers] == [True]
    assert entity._power_on_grace_unsub is None
    assert entity._power_state == PowerState.OFF


async def test_magnetar_turn_off_ends_grace_of_turn_on_during_its_wait(timers: list[Timer]) -> None:
    """A turn off that waits for its command while a turn on starts the grace time still ends it."""
    entity, _ = make_magnetar()
    client = magnetar_client(entity)
    client.power_off_gate = asyncio.Event()
    turn_off = asyncio.create_task(entity.async_turn_off())
    await spin()
    assert not turn_off.done()
    await entity.async_turn_on()
    assert [timer.cancelled for timer in timers] == [False]
    client.power_off_gate.set()
    async with asyncio.timeout(1):
        await turn_off
    assert [timer.cancelled for timer in timers] == [True]
    assert entity._power_on_grace_unsub is None
    assert entity._power_state == PowerState.OFF


async def test_magnetar_power_toggle_starts_and_ends_grace(timers: list[Timer]) -> None:
    """A power toggle from off starts the grace time like turn on; the next toggle ends it like turn off."""
    entity, _ = make_magnetar()
    entity._power_state = PowerState.OFF
    await entity.async_power_toggle()
    assert entity._power_state == PowerState.ON
    assert [(timer.delay, timer.cancelled) for timer in timers] == [(media_player._MAGNETAR_POWER_ON_GRACE, False)]
    await entity.async_power_toggle()
    assert entity._power_state == PowerState.OFF
    assert [timer.cancelled for timer in timers] == [True]
    assert entity._power_on_grace_unsub is None


# --- Snapshot build queries ---

# The queries of every build for a player that is on and has input sources.
BASE_QUERIES = ["QPW", "QPL", "QVL", "QIS", "QDT", "QHD"]


class QueryClient(FakeClient):
    """Player that answers every state query and records the query codes in order."""

    def __init__(self) -> None:
        """Start 30 seconds into a Blu-ray movie of 2 hours."""
        super().__init__()
        self.queries: list[str] = []
        self.reopened = False
        self.playback = PlaybackStatus.PLAY
        self.disc = DiscType.BLURAY_MOVIE
        self.qis_raw = SRC_RESP_HDMI_IN
        self.repeat_mode = RepeatMode.OFF
        self.elapsed: int | None = 30
        self.remaining: int | None = 7170

    def reopen(self) -> None:
        """Record the call."""
        self.reopened = True

    @override
    async def query_power_status(self) -> PowerState:
        """Record QPW and return the power state."""
        self.queries.append("QPW")
        return await super().query_power_status()

    @override
    async def query_playback_status(self) -> PlaybackStatus:
        """Record QPL and return the playback status."""
        self.queries.append("QPL")
        return await super().query_playback_status()

    @override
    async def query_volume(self) -> tuple[int | None, bool | None]:
        """Record QVL and return the volume."""
        self.queries.append("QVL")
        return await super().query_volume()

    @override
    async def query_input_source(self) -> str | None:
        """Record QIS and return the input source."""
        self.queries.append("QIS")
        return await super().query_input_source()

    @override
    async def query_disc_type(self) -> DiscType:
        """Record QDT and return the disc type."""
        self.queries.append("QDT")
        return self.disc

    @override
    async def query_hdmi_resolution(self) -> str | None:
        """Record QHD and return the resolution."""
        self.queries.append("QHD")
        return "1080P24"

    async def query_repeat_mode(self) -> RepeatMode:
        """Record QRP and return the repeat mode."""
        self.queries.append("QRP")
        return self.repeat_mode

    async def query_total_elapsed_time(self) -> int | None:
        """Record QEL and return the elapsed time."""
        self.queries.append("QEL")
        return self.elapsed

    async def query_total_remaining_time(self) -> int | None:
        """Record QRE and return the remaining time."""
        self.queries.append("QRE")
        return self.remaining

    async def query_track_elapsed_time(self) -> int | None:
        """Record QTE and return the elapsed time."""
        self.queries.append("QTE")
        return self.elapsed

    async def query_track_remaining_time(self) -> int | None:
        """Record QTR and return the remaining time."""
        self.queries.append("QTR")
        return self.remaining

    async def query_track_name(self) -> str | None:
        """Record QTN and return the track name."""
        self.queries.append("QTN")
        return "Song"

    async def query_track_album(self) -> str | None:
        """Record QTA and return the album."""
        self.queries.append("QTA")
        return "Album"

    async def query_track_performer(self) -> str | None:
        """Record QTP and return the artist."""
        self.queries.append("QTP")
        return "Artist"

    async def query_audio_type(self) -> str | None:
        """Record QAT and return the audio type."""
        self.queries.append("QAT")
        return "DTS"

    async def query_subtitle_type(self) -> str | None:
        """Record QST and return the subtitle type."""
        self.queries.append("QST")
        return "ENG"

    async def query_aspect_ratio(self) -> str | None:
        """Record QAR and return the aspect ratio."""
        self.queries.append("QAR")
        return "16ww"

    async def query_three_d_status(self) -> str | None:
        """Record Q3D and return the 3D status."""
        self.queries.append("Q3D")
        return "3d"

    async def query_hdr_status(self) -> str | None:
        """Record QHS and return the HDR status."""
        self.queries.append("QHS")
        return "hdr10"


async def build_snapshot(client: QueryClient, model: str = MODEL_UDP203) -> media_player._Snapshot:
    """Build one snapshot for ``model`` from the answers of ``client``."""
    return await make_entity(client, model)._build_snapshot()


@pytest.mark.parametrize("power", [PowerState.OFF, PowerState.UNKNOWN])
async def test_build_power_not_on_queries_only_power(power: PowerState) -> None:
    """A player that is off, or whose QPW fails, gets no other query and an empty snapshot."""
    client = QueryClient()
    client.power = power
    snapshot = await build_snapshot(client)
    assert client.queries == ["QPW"]
    assert snapshot == media_player._Snapshot(power_state=power)


@pytest.mark.parametrize(
    "playback",
    [
        PlaybackStatus.STOP,
        PlaybackStatus.SETUP,
        PlaybackStatus.HOME_MENU,
        PlaybackStatus.MEDIA_CENTER,
        PlaybackStatus.SCREEN_SAVER,
        PlaybackStatus.DISC_MENU,
        PlaybackStatus.NO_DISC,
        PlaybackStatus.LOADING,
        PlaybackStatus.OPEN,
        PlaybackStatus.CLOSE,
        PlaybackStatus.UNKNOWN,
    ],
)
async def test_build_without_active_playback_queries_no_details(playback: PlaybackStatus) -> None:
    """A playback status with no loaded content gets the base queries only."""
    client = QueryClient()
    client.playback = playback
    snapshot = await build_snapshot(client)
    assert client.queries == BASE_QUERIES
    assert snapshot == media_player._Snapshot(
        power_state=PowerState.ON,
        playback_status=playback,
        volume_level=0.2,
        current_source=HDMI_IN,
        disc_type="bd-mv",
        video_resolution="1080P24",
    )
    assert snapshot.elapsed is None


@pytest.mark.parametrize("disc", [DiscType.UNKNOWN, DiscType.UNKNOWN_DISC, DiscType.DATA_DISC])
async def test_build_disc_without_details_queries_no_details(disc: DiscType) -> None:
    """An unknown disc or a data disc gets the base queries only, also while it plays."""
    client = QueryClient()
    client.disc = disc
    snapshot = await build_snapshot(client)
    assert client.queries == BASE_QUERIES
    assert snapshot.disc_type == disc.value
    assert snapshot.media_position is None
    assert snapshot.audio_type is None


@pytest.mark.parametrize(
    ("disc", "gated_queries", "three_d", "hdr"),
    [
        (DiscType.BLURAY_MOVIE, ["Q3D"], "3d", None),
        (DiscType.ULTRA_HD_BLURAY, ["QHS"], None, "hdr10"),
        (DiscType.DVD_VIDEO, [], None, None),
    ],
)
async def test_build_movie_disc_uses_total_times_and_video_queries(
    clock: Clock, disc: DiscType, gated_queries: list[str], three_d: str | None, hdr: str | None
) -> None:
    """A movie disc reads QEL/QRE and the video details; Q3D only for Blu-ray, QHS only for UHD."""
    client = QueryClient()
    client.disc = disc
    snapshot = await build_snapshot(client)
    assert client.queries == [*BASE_QUERIES, "QRP", "QEL", "QRE", "QAT", "QST", "QAR", *gated_queries]
    assert snapshot == media_player._Snapshot(
        power_state=PowerState.ON,
        playback_status=PlaybackStatus.PLAY,
        volume_level=0.2,
        current_source=HDMI_IN,
        disc_type=disc.value,
        video_resolution="1080P24",
        media_position=30,
        media_position_updated_at=clock.now,
        media_duration=7200,
        audio_type="DTS",
        subtitle_type="ENG",
        aspect_ratio="16ww",
        three_d=three_d,
        hdr_status=hdr,
    )
    assert snapshot.elapsed == 30


@pytest.mark.parametrize("disc", [DiscType.CD_AUDIO, DiscType.HDCD, DiscType.SACD, DiscType.DVD_AUDIO])
async def test_build_audio_disc_uses_track_times_and_track_queries(clock: Clock, disc: DiscType) -> None:
    """An audio disc reads QTE/QTR and the track details, and no video details."""
    client = QueryClient()
    client.disc = disc
    snapshot = await build_snapshot(client)
    assert client.queries == [*BASE_QUERIES, "QRP", "QTE", "QTR", "QTN", "QTA", "QTP", "QAT"]
    assert snapshot == media_player._Snapshot(
        power_state=PowerState.ON,
        playback_status=PlaybackStatus.PLAY,
        volume_level=0.2,
        current_source=HDMI_IN,
        disc_type=disc.value,
        video_resolution="1080P24",
        media_position=30,
        media_position_updated_at=clock.now,
        media_duration=7200,
        media_title="Song",
        media_album="Album",
        media_artist="Artist",
        audio_type="DTS",
    )
    assert snapshot.elapsed == 30


@pytest.mark.parametrize(
    ("disc", "time_queries"), [(DiscType.CD_AUDIO, ["QTE", "QTR"]), (DiscType.BLURAY_MOVIE, ["QEL", "QRE"])]
)
@pytest.mark.parametrize(
    ("elapsed", "remaining", "duration"), [(0, 200, 200), (None, 200, None), (30, 0, 30), (30, None, None)]
)
async def test_build_without_elapsed_or_remaining_skips_details(
    disc: DiscType, time_queries: list[str], elapsed: int | None, remaining: int | None, duration: int | None
) -> None:
    """An elapsed or remaining time of 0 or None ends the build after the time queries.

    A known elapsed time still sets the position.
    """
    client = QueryClient()
    client.disc = disc
    client.repeat_mode = RepeatMode.ALL
    client.elapsed = elapsed
    client.remaining = remaining
    snapshot = await build_snapshot(client)
    assert client.queries == [*BASE_QUERIES, "QRP", *time_queries]
    assert snapshot.media_position == elapsed
    assert snapshot.elapsed == elapsed
    assert snapshot.media_duration == duration
    assert snapshot.repeat == HARepeatMode.ALL
    assert snapshot.media_title is None
    assert snapshot.audio_type is None
    assert snapshot.subtitle_type is None


@pytest.mark.parametrize(("remaining", "video_details"), [(269, False), (270, True)])
async def test_build_short_movie_skips_video_details(remaining: int, video_details: bool) -> None:
    """A movie shorter than 300 seconds reads the audio type and no subtitle, aspect ratio or 3D details."""
    client = QueryClient()
    client.remaining = remaining
    snapshot = await build_snapshot(client)
    details = ["QST", "QAR", "Q3D"] if video_details else []
    assert client.queries == [*BASE_QUERIES, "QRP", "QEL", "QRE", "QAT", *details]
    assert snapshot.media_duration == 30 + remaining
    assert snapshot.audio_type == "DTS"
    assert (snapshot.subtitle_type == "ENG") == video_details


async def test_build_pre20x_movie_skips_udp20x_video_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-20X player reads the subtitle type of a movie, and no aspect ratio, 3D, HDR or HTTP metadata."""
    api = HttpApi(monkeypatch)
    client = QueryClient()
    snapshot = await build_snapshot(client, MODEL_BDP10X)
    assert client.queries == [*BASE_QUERIES, "QRP", "QEL", "QRE", "QAT", "QST"]
    assert api.calls == 0
    assert snapshot.subtitle_type == "ENG"
    assert snapshot.aspect_ratio is None
    assert snapshot.three_d is None
    assert snapshot.hdr_status is None


@pytest.mark.parametrize(
    ("info", "expected"),
    [(OppoHttpMusicInfo(title="T", album="A", artist="R"), ("T", "A", "R")), (None, (None, None, None))],
)
async def test_build_pre20x_audio_disc_reads_http_metadata(
    monkeypatch: pytest.MonkeyPatch, info: OppoHttpMusicInfo | None, expected: tuple[str | None, ...]
) -> None:
    """A pre-20X player reads the track details of an audio disc over HTTP, not with QTN/QTA/QTP."""
    api = HttpApi(monkeypatch)
    api.result = info
    client = QueryClient()
    client.disc = DiscType.CD_AUDIO
    snapshot = await build_snapshot(client, MODEL_BDP10X)
    assert client.queries == [*BASE_QUERIES, "QRP", "QTE", "QTR", "QAT"]
    assert api.calls == 1
    assert (snapshot.media_title, snapshot.media_album, snapshot.media_artist) == expected
    assert snapshot.audio_type == "DTS"


async def test_build_pre20x_audio_disc_at_zero_skips_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-20X player at elapsed time 0 of an audio track sends no HTTP query."""
    api = HttpApi(monkeypatch)
    client = QueryClient()
    client.disc = DiscType.CD_AUDIO
    client.elapsed = 0
    await build_snapshot(client, MODEL_BDP10X)
    assert client.queries == [*BASE_QUERIES, "QRP", "QTE", "QTR"]
    assert api.calls == 0


@pytest.mark.parametrize("model", [MODEL_BDP83, MODEL_BDP9X])
async def test_build_model_without_sources_skips_input_query(model: str) -> None:
    """BDP-83/93/95 get no QIS, and the snapshot has no source."""
    client = QueryClient()
    client.playback = PlaybackStatus.STOP
    snapshot = await build_snapshot(client, model)
    assert client.queries == ["QPW", "QPL", "QVL", "QDT", "QHD"]
    assert snapshot.current_source is None


@pytest.mark.parametrize(("raw", "source"), [(SRC_RESP_HDMI_IN, HDMI_IN), ("9 OTHER", "9 OTHER"), (None, None)])
async def test_build_maps_input_source_reply(raw: str | None, source: str | None) -> None:
    """A known QIS reply gives the source name, an unknown one the raw text, and no reply no source."""
    client = QueryClient()
    client.playback = PlaybackStatus.STOP
    client.qis_raw = raw
    client.qis_no_reply = raw is None
    snapshot = await build_snapshot(client)
    assert snapshot.current_source == source


async def test_build_muted_player_has_no_volume_level() -> None:
    """A muted player gives the mute state and no volume level."""
    client = QueryClient()
    client.playback = PlaybackStatus.STOP
    client.muted = True
    snapshot = await build_snapshot(client)
    assert snapshot.is_muted
    assert snapshot.volume_level is None


@pytest.mark.parametrize(
    ("mode", "repeat", "shuffle"),
    [
        (RepeatMode.OFF, HARepeatMode.OFF, False),
        (RepeatMode.CHAPTER, HARepeatMode.ONE, False),
        (RepeatMode.TITLE, HARepeatMode.ONE, False),
        (RepeatMode.ALL, HARepeatMode.ALL, False),
        (RepeatMode.SHUFFLE, HARepeatMode.OFF, True),
        (RepeatMode.RANDOM, HARepeatMode.OFF, True),
        (RepeatMode.UNKNOWN, HARepeatMode.OFF, False),
    ],
)
async def test_build_maps_repeat_mode(mode: RepeatMode, repeat: HARepeatMode, shuffle: bool) -> None:
    """The QRP mode gives the repeat mode and the shuffle flag."""
    client = QueryClient()
    client.repeat_mode = mode
    snapshot = await build_snapshot(client)
    assert snapshot.repeat == repeat
    assert snapshot.shuffle is shuffle


# --- Platform setup ---


class SetupHass(FakeHass):
    """Fake Home Assistant with the ``data`` dict that the platform setup uses."""

    def __init__(self) -> None:
        """Start with no data."""
        super().__init__()
        self.data: dict[str, Any] = {}


class FakeEntry:
    """Config entry with the fields the platform setup reads."""

    def __init__(self, data: dict[str, Any]) -> None:
        """Keep the entry data."""
        self.data = data
        self.entry_id = "entry"


class FakePlatform:
    """Entity platform that records the registered entity services."""

    def __init__(self) -> None:
        """Start with no services."""
        self.services: list[tuple[str, str]] = []

    def async_register_entity_service(self, name: str, schema: object, func: str) -> None:
        """Record the service name and the entity method."""
        del schema
        self.services.append((name, func))


async def set_up_platform(
    monkeypatch: pytest.MonkeyPatch, hass: SetupHass, data: dict[str, Any]
) -> tuple[object, FakePlatform]:
    """Run the platform setup for an entry with ``data`` and return the added entity and the platform."""
    platform = FakePlatform()
    monkeypatch.setattr(media_player.entity_platform, "async_get_current_platform", lambda: platform)
    added: list[object] = []
    await media_player.async_setup_entry(hass, FakeEntry(data), added.extend)  # pyright: ignore[reportArgumentType]
    assert len(added) == 1
    return added[0], platform


@pytest.mark.parametrize("model", OPPO_MODELS)
async def test_setup_entry_oppo_model(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """An OPPO model gets the OPPO entity with the default port and the framing of the model."""
    entity, _ = await set_up_platform(monkeypatch, SetupHass(), {ha_const.CONF_HOST: "192.0.2.1", CONF_MODEL: model})
    assert isinstance(entity, OppoUDPMediaPlayer)
    client = entity._client
    assert isinstance(client, OppoClient)
    assert client.host == "192.0.2.1"
    assert client._port == MODEL_DEFAULT_PORTS[model]
    assert client._use_remote_framing is (model in PRE_20X_MODELS)
    assert entity._model == model
    assert entity._name == "Oppo UDP-20X"
    assert entity.unique_id == "oppo_udp_entry"


async def test_setup_entry_magnetar_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Magnetar model gets the Magnetar entity with the Magnetar port and the MAC address of the entry."""
    data = {ha_const.CONF_HOST: "192.0.2.2", CONF_MODEL: MODEL_MAGNETAR, CONF_MAC: "00:11:22:33:44:55"}
    entity, _ = await set_up_platform(monkeypatch, SetupHass(), data)
    assert isinstance(entity, MagnetarMediaPlayer)
    client = entity._client
    assert isinstance(client, MagnetarClient)
    assert client.host == "192.0.2.2"
    assert client._port == MAGNETAR_PORT
    assert client._mac == "00:11:22:33:44:55"
    assert entity._name == "Magnetar"
    assert entity.unique_id == "oppo_udp_entry"


async def test_setup_entry_without_model_is_udp203(monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry without a model gets the OPPO entity for the UDP-203."""
    entity, _ = await set_up_platform(monkeypatch, SetupHass(), {ha_const.CONF_HOST: "192.0.2.1"})
    assert isinstance(entity, OppoUDPMediaPlayer)
    assert entity._model == MODEL_UDP203
    assert not entity._client._use_remote_framing


@pytest.mark.parametrize("model", [MODEL_BDP10X, MODEL_MAGNETAR])
async def test_setup_entry_uses_name_and_port_of_entry(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """The name and the port of the entry replace the defaults."""
    data = {
        ha_const.CONF_HOST: "192.0.2.1",
        ha_const.CONF_NAME: "Cinema",
        ha_const.CONF_PORT: 1234,
        CONF_MODEL: model,
        CONF_MAC: "00:11:22:33:44:55",
    }
    entity, _ = await set_up_platform(monkeypatch, SetupHass(), data)
    assert isinstance(entity, OppoUDPMediaPlayer | MagnetarMediaPlayer)
    assert entity._name == "Cinema"
    assert entity._client._port == 1234


async def test_setup_entry_registers_services_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entity services are registered by the first entry only."""
    hass = SetupHass()
    _, first = await set_up_platform(monkeypatch, hass, {ha_const.CONF_HOST: "192.0.2.1"})
    _, second = await set_up_platform(monkeypatch, hass, {ha_const.CONF_HOST: "192.0.2.3"})
    assert first.services == list(media_player._ENTITY_SERVICES)
    assert second.services == []


# --- Entity added to Home Assistant ---


def no_artwork_service(hass: object) -> None:
    """Return no artwork service, as when no config entry has acquired it."""
    del hass


async def test_oppo_added_to_hass_reopens_client_and_connects(
    monkeypatch: pytest.MonkeyPatch, timers: list[Timer]
) -> None:
    """The add allows new connections, starts a connect attempt at once and reads the state."""
    monkeypatch.setattr(media_player, "async_get_artwork_service", no_artwork_service)
    client = QueryClient()
    client.playback = PlaybackStatus.STOP
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot = media_player._Snapshot()
    await entity.async_added_to_hass()
    await spin()
    assert client.reopened
    assert entity._reconnect_scheduler is not None
    assert client.queries == BASE_QUERIES
    assert entity._snapshot.power_state == PowerState.ON
    # The reader runs, so no retry is scheduled.
    assert timers == []
    await entity.async_will_remove_from_hass()


@pytest.mark.parametrize("model", [MODEL_UDP203, MODEL_BDP10X])
@pytest.mark.parametrize("with_service", [True, False])
async def test_oppo_added_to_hass_uses_artwork_service(
    monkeypatch: pytest.MonkeyPatch, timers: list[Timer], model: str, with_service: bool
) -> None:
    """The entity fetches album art only when the shared artwork service exists."""
    del timers
    service = CachedCover()

    def artwork_service(hass: object) -> CachedCover:
        del hass
        return service

    monkeypatch.setattr(
        media_player, "async_get_artwork_service", artwork_service if with_service else no_artwork_service
    )
    monkeypatch.setattr(media_player, "_POLL_INTERVAL", 0)
    client = QueryClient()
    client.playback = PlaybackStatus.STOP
    entity = make_entity(client, model)
    await entity.async_added_to_hass()
    assert isinstance(entity._artwork, _ArtworkFetcher) == with_service
    await entity.async_will_remove_from_hass()


class RecordingMagnetarClient(FakeMagnetarClient):
    """Magnetar client that records the connection calls in order."""

    def __init__(self) -> None:
        """Start with no calls and a connection that stays open after the identify command."""
        super().__init__()
        self.calls: list[str] = []
        self.connected_after_identify = True

    def reopen(self) -> None:
        """Record the call."""
        self.calls.append("reopen")

    @override
    async def connect(self) -> media_player.ConnectResult:
        """Record the call and return ``connect_result``."""
        self.calls.append("connect")
        return await super().connect()

    @override
    async def enable_metadata_push(self) -> bool:
        """Record the call and set the connection state."""
        self.calls.append("enable_metadata_push")
        self.connected = self.connected_after_identify
        return self.connected

    @override
    async def start_streaming(self, callback: Any, on_disconnect: Any = None) -> None:
        """Record the call and start no reader."""
        del callback, on_disconnect
        self.calls.append("start_streaming")


def make_recording_magnetar() -> tuple[MagnetarMediaPlayer, RecordingMagnetarClient, list[int]]:
    """Create a Magnetar entity on a recording client, and a one-item list that counts its state writes."""
    entity, writes = make_magnetar()
    client = RecordingMagnetarClient()
    entity._client = client  # pyright: ignore[reportAttributeAccessIssue]
    return entity, client, writes


@pytest.mark.parametrize("restored", [True, False])
async def test_magnetar_added_to_hass_restores_state_and_connects(
    monkeypatch: pytest.MonkeyPatch, timers: list[Timer], restored: bool
) -> None:
    """The add restores mute and volume, writes the state, connects at once and schedules a retry."""
    monkeypatch.setattr(media_player, "async_get_artwork_service", no_artwork_service)
    entity, client, writes = make_recording_magnetar()

    async def last_state() -> State | None:
        if not restored:
            return None
        return State("media_player.test", "playing", {ATTR_MEDIA_VOLUME_MUTED: True, ATTR_MEDIA_VOLUME_LEVEL: 0.5})

    entity.async_get_last_state = last_state
    await entity.async_added_to_hass()
    await spin()
    assert client.calls == ["reopen", "connect", "enable_metadata_push", "start_streaming"]
    assert entity._is_muted == restored
    assert entity._volume_level == (0.5 if restored else None)
    assert entity._artwork is None
    # One write of the add, one of the new connection that sets OFF.
    assert writes[0] == 2
    assert entity._power_state == PowerState.OFF
    assert [timer.delay for timer in timers] == [media_player._RECONNECT_INTERVAL]
    await entity.async_will_remove_from_hass()
    assert timers[0].cancelled


# --- Reconnect scheduler ---


class Attempts:
    """Connect action and reader check of a scheduler under test."""

    def __init__(self) -> None:
        """Start with no runs, no reader and an attempt that ends at once without an error."""
        self.count = 0
        self.streaming = False
        self.error: Exception | None = None
        self.gate: asyncio.Event | None = None

    async def reconnect(self) -> None:
        """Count the run, wait for the gate when one is set, then raise the error when one is set."""
        self.count += 1
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error

    def is_streaming(self) -> bool:
        """Return whether the reader runs."""
        return self.streaming


def make_scheduler(attempts: Attempts) -> _ReconnectScheduler:
    """Return a scheduler with a 30 second interval on ``attempts``."""
    hass: Any = FakeHass()
    return _ReconnectScheduler(
        hass, interval=30, is_streaming=attempts.is_streaming, reconnect=attempts.reconnect, task_name="test_reconnect"
    )


async def test_scheduler_failed_attempt_is_retried_after_interval(timers: list[Timer]) -> None:
    """An attempt that ends without a running reader schedules the next one after the interval."""
    attempts = Attempts()
    scheduler = make_scheduler(attempts)
    scheduler.run_now()
    await spin()
    assert attempts.count == 1
    assert [timer.delay for timer in timers] == [30]
    timers[0].fire()
    await spin()
    assert attempts.count == 2
    assert [timer.delay for timer in timers] == [30, 30]


async def test_scheduler_attempt_with_reader_is_not_retried(timers: list[Timer]) -> None:
    """An attempt that ends with a running reader schedules no retry."""
    attempts = Attempts()
    attempts.streaming = True
    scheduler = make_scheduler(attempts)
    scheduler.run_now()
    await spin()
    assert attempts.count == 1
    assert timers == []


async def test_scheduler_attempt_error_is_logged_and_retried(
    timers: list[Timer], caplog: pytest.LogCaptureFixture
) -> None:
    """An attempt that raises is logged as an error and retried after the interval."""
    attempts = Attempts()
    attempts.error = RuntimeError("boom")
    scheduler = make_scheduler(attempts)
    scheduler.run_now()
    await spin()
    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert [record.getMessage() for record in errors] == ["Connection attempt test_reconnect failed"]
    assert errors[0].exc_info is not None
    assert errors[0].exc_info[1] is attempts.error
    assert [timer.delay for timer in timers] == [30]


async def test_scheduler_timer_runs_no_attempt_while_reader_runs(timers: list[Timer]) -> None:
    """A timer that fires while the reader runs starts no attempt and no new timer."""
    attempts = Attempts()
    scheduler = make_scheduler(attempts)
    scheduler.schedule()
    attempts.streaming = True
    timers[0].fire()
    await spin()
    assert attempts.count == 0
    assert len(timers) == 1


async def test_scheduler_schedule_replaces_pending_timer(timers: list[Timer]) -> None:
    """A second schedule cancels the pending timer and starts a new one."""
    scheduler = make_scheduler(Attempts())
    scheduler.schedule()
    scheduler.schedule()
    assert [timer.cancelled for timer in timers] == [True, False]


async def test_scheduler_run_now_cancels_pending_timer(timers: list[Timer]) -> None:
    """run_now starts an attempt at once and cancels the pending timer."""
    attempts = Attempts()
    attempts.streaming = True
    scheduler = make_scheduler(attempts)
    scheduler.schedule()
    scheduler.run_now()
    assert attempts.count == 1
    assert timers[0].cancelled
    await spin()
    assert len(timers) == 1


async def test_scheduler_run_now_while_attempt_runs_starts_no_second_one(timers: list[Timer]) -> None:
    """run_now does nothing while an attempt runs; that attempt still schedules its retry."""
    attempts = Attempts()
    attempts.gate = asyncio.Event()
    scheduler = make_scheduler(attempts)
    scheduler.run_now()
    scheduler.run_now()
    assert attempts.count == 1
    attempts.gate.set()
    await spin()
    assert attempts.count == 1
    assert [timer.delay for timer in timers] == [30]


@pytest.mark.parametrize("action", ["schedule", "run_now", "timer_fires"])
async def test_scheduler_does_nothing_after_stop(timers: list[Timer], action: str) -> None:
    """stop() cancels the pending timer; a later schedule, run_now or timer starts no attempt and no timer."""
    attempts = Attempts()
    scheduler = make_scheduler(attempts)
    scheduler.schedule()
    await scheduler.stop()
    assert timers[0].cancelled
    if action == "schedule":
        scheduler.schedule()
    elif action == "run_now":
        scheduler.run_now()
    else:
        timers[0].fire()
    await spin()
    assert attempts.count == 0
    assert len(timers) == 1


async def test_scheduler_stop_cancels_running_attempt_without_retry(timers: list[Timer]) -> None:
    """stop() cancels a running attempt and waits for it; the cancelled attempt schedules no retry."""
    attempts = Attempts()
    attempts.gate = asyncio.Event()
    scheduler = make_scheduler(attempts)
    scheduler.run_now()
    task = scheduler._task
    assert task is not None
    assert not task.done()
    await scheduler.stop()
    assert task.cancelled()
    await spin()
    assert attempts.count == 1
    assert timers == []


# --- Time code letters and bad frames ---


@pytest.mark.parametrize("letter", ["E", "T", "C"])
async def test_time_code_elapsed_letter_sets_position(clock: Clock, letter: str) -> None:
    """The total, title and chapter elapsed times (E, T, C) set the position and write the state."""
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", f"001 001 {letter} 00:01:05"))
    assert entity._snapshot.media_position == 65
    assert entity._snapshot.elapsed == 65
    assert entity._snapshot.media_position_updated_at == clock.now
    assert entity._snapshot.media_duration is None
    assert client.writes == 1
    assert not entity._rebuild_in_progress


@pytest.mark.parametrize(
    ("letter", "elapsed", "duration"),
    [("R", None, 90), ("R", 10, 100), ("X", None, None), ("X", 10, 100), ("K", None, None), ("K", 10, 100)],
)
async def test_time_code_remaining_letter_sets_duration(
    clock: Clock, letter: str, elapsed: int | None, duration: int | None
) -> None:
    """A remaining time gives the duration: R also alone, X and K only after an elapsed time."""
    del clock
    entity, client = playing_oppo()
    if elapsed is not None:
        entity._handle_streaming_event(("time_code", f"001 001 E 00:00:{elapsed}"))
    writes = client.writes
    entity._handle_streaming_event(("time_code", f"001 001 {letter} 00:01:30"))
    assert entity._snapshot.media_duration == duration
    assert entity._snapshot.media_position == elapsed
    assert client.writes == writes + (duration is not None)


async def test_time_code_same_duration_writes_nothing(clock: Clock) -> None:
    """A remaining time that gives the duration already set does not write the state."""
    del clock
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", "001 001 R 00:01:30"))
    entity._handle_streaming_event(("time_code", "001 001 R 00:01:30"))
    assert entity._snapshot.media_duration == 90
    assert client.writes == 1


async def test_time_code_accepts_hours_up_to_999(clock: Clock) -> None:
    """A time code of 999 hours is the highest one that sets the position."""
    del clock
    entity, _ = playing_oppo()
    entity._handle_streaming_event(("time_code", "001 001 E 999:59:59"))
    assert entity._snapshot.media_position == 999 * 3600 + 59 * 60 + 59


@pytest.mark.parametrize(
    "frame",
    [
        "",
        "001",
        "001 001 E",
        "001 001 00:00:10",
        "001 001 Z 00:00:10",
        "001 001 e 00:00:10",
        "001 001 EE 00:00:10",
        "001 001 E 00:10",
        "001 001 E 00:00:10:00",
        "001 001 E aa:bb:cc",
        "001 001 E 00:60:00",
        "001 001 E 00:00:60",
        "001 001 E 1000:00:00",
        "001 001 E -1:00:00",
        "001 001 R 00:00:1x",
        "001 001 X \u0660\u0660:00:10",
    ],
)
async def test_time_code_bad_frame_changes_nothing(clock: Clock, frame: str) -> None:
    """A short frame, an unknown time type or a bad time changes no field and writes nothing."""
    del clock
    entity, client = playing_oppo()
    entity._handle_streaming_event(("time_code", frame))
    assert entity._snapshot == media_player._Snapshot(
        power_state=PowerState.ON, playback_status=PlaybackStatus.PLAY, disc_type="bd-mv"
    )
    assert entity._snapshot.elapsed is None
    assert client.writes == 0
    assert not entity._rebuild_in_progress


# --- Supported features and extra state attributes ---

_OPPO_BASE_FEATURES = (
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


@pytest.mark.parametrize(
    ("model", "select_source"),
    [
        (MODEL_UDP203, True),
        (MODEL_UDP205, True),
        (MODEL_BDP10X, True),
        (MODEL_BDP9X, False),
        (MODEL_BDP83, False),
    ],
)
def test_oppo_supported_features(model: str, select_source: bool) -> None:
    """Every OPPO model has the base features; only models with input sources have SELECT_SOURCE."""
    entity = make_entity(FakeClient(), model)
    expected = _OPPO_BASE_FEATURES
    if select_source:
        expected |= MediaPlayerEntityFeature.SELECT_SOURCE
    assert entity.supported_features == expected
    assert bool(entity.source_list) == select_source


def test_magnetar_supported_features() -> None:
    """The Magnetar entity has volume steps and mute, and no volume set, source, repeat or shuffle."""
    entity, _ = make_magnetar()
    assert entity.supported_features == (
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


_OPPO_ATTRIBUTE_FIELDS = [
    "disc_type",
    "audio_type",
    "subtitle_type",
    "aspect_ratio",
    "three_d",
    "hdr_status",
    "video_resolution",
]


def test_oppo_extra_attributes_empty_without_values() -> None:
    """A snapshot without details gives no extra attributes."""
    entity = make_entity(FakeClient(), MODEL_UDP203)
    assert entity.extra_state_attributes == {}


@pytest.mark.parametrize("field", _OPPO_ATTRIBUTE_FIELDS)
def test_oppo_extra_attribute_present_only_when_set(field: str) -> None:
    """Each detail field of the snapshot gives one extra attribute with the same name when it is set."""
    entity = make_entity(FakeClient(), MODEL_UDP203)
    setattr(entity._snapshot, field, "value")
    assert entity.extra_state_attributes == {field: "value"}
    setattr(entity._snapshot, field, "")
    assert entity.extra_state_attributes == {}


def test_oppo_extra_attributes_all_set() -> None:
    """A snapshot with every detail gives all seven extra attributes."""
    entity = make_entity(FakeClient(), MODEL_UDP203)
    for field in _OPPO_ATTRIBUTE_FIELDS:
        setattr(entity._snapshot, field, f"value of {field}")
    assert entity.extra_state_attributes == {field: f"value of {field}" for field in _OPPO_ATTRIBUTE_FIELDS}


def test_magnetar_extra_attributes_none_without_play_state() -> None:
    """Without a play state push the Magnetar entity has no extra attributes."""
    entity, _ = make_magnetar()
    assert entity.extra_state_attributes is None


def test_magnetar_extra_attributes_with_required_fields_only(clock: Clock) -> None:
    """A play state with no optional field gives only the media type."""
    del clock
    entity, _ = make_magnetar()
    entity._handle_push_event(play_state("00:00:10"))
    assert entity.extra_state_attributes == {"media_type": "cd"}


def test_magnetar_extra_attributes_with_all_fields(clock: Clock) -> None:
    """A play state gives the repeat mode and each video and audio detail that it has."""
    del clock
    entity, _ = make_magnetar()
    details = {
        "hdr": "HDR10",
        "four_k": "yes",
        "color_space": "YCbCr 4:4:4",
        "deep_color": "12",
        "frame_rate": "24",
        "channel": "5.1",
        "frequency": "48k",
    }
    entity._handle_push_event(replace(play_state("00:00:10"), media_type="bd", repeat_mode="all", **details))
    assert entity.extra_state_attributes == {"media_type": "bd", "repeat_mode": "all", **details}


# --- Play command ---


@pytest.mark.parametrize(
    ("status", "sent"),
    [
        (PlaybackStatus.PLAY, False),
        (PlaybackStatus.PAUSE, True),
        (PlaybackStatus.STOP, True),
        (PlaybackStatus.FAST_FORWARD, True),
        (PlaybackStatus.SLOW_REWIND, True),
        (PlaybackStatus.STEP, True),
        (PlaybackStatus.HOME_MENU, True),
        (PlaybackStatus.UNKNOWN, True),
    ],
)
async def test_media_play_sends_pla_unless_playing(status: PlaybackStatus, sent: bool) -> None:
    """Play sends PLA in every status but PLAY, where it sends nothing."""
    client = TrackClient()
    entity = make_entity(client, MODEL_UDP203)
    entity._snapshot.playback_status = status
    await entity.async_media_play()
    assert client.commands == (["PLA"] if sent else [])


# --- Any status update ---

_EVENT_TYPES = st.one_of(
    st.sampled_from(
        [
            "unknown",
            "time_code",
            "power",
            "playback",
            "volume",
            "disc_type",
            "input_source",
            "audio_type",
            "subtitle_type",
            "aspect_ratio",
            "three_d",
            "video_resolution",
        ]
    ),
    st.text(max_size=12),
)
_EVENT_VALUES = st.one_of(
    st.text(max_size=24),
    st.sampled_from(
        [
            "on",
            "off",
            "play",
            "pause",
            "stop",
            "mute",
            "50",
            "uhbd",
            "cdda",
            "001 001 E 00:00:10",
            "001 002 C 00:00:00",
            "002 001 R 01:00:00",
        ]
    ),
)


async def run_events(events: list[tuple[str, str]]) -> OppoUDPMediaPlayer:
    """Handle the status updates on a new UDP-203 entity and return the entity."""
    entity = make_entity(QueryClient(), MODEL_UDP203)
    for event in events:
        entity._handle_streaming_event(event)
        await spin(3)
    await stop(entity)
    return entity


# Time codes with four parts, so any text reaches the number and time parsing.
_TIME_CODES = st.tuples(
    st.text(alphabet="0129\u00b2x", min_size=1, max_size=5),
    st.text(alphabet="0129\u00b2x", min_size=1, max_size=5),
    st.sampled_from(["E", "T", "C", "R", "X", "K", "Z"]),
    st.one_of(
        st.text(alphabet="0123456789:-x\u0661", min_size=1, max_size=10),
        st.sampled_from(["00:00:10", "01:00:00", "999:59:59", "1000:00:00", "00:60:00"]),
    ),
).map(" ".join)
_EVENTS = st.one_of(
    st.tuples(_EVENT_TYPES, _EVENT_VALUES),
    st.tuples(st.just("time_code"), _TIME_CODES),
    st.tuples(st.just("volume"), st.text(alphabet="0123456789\u00b2-x", max_size=6)),
)


@given(st.lists(_EVENTS, max_size=8))
# Each example runs an event loop, which can take more than the default 200 ms.
@settings(deadline=None)
def test_any_status_update_keeps_valid_state(events: list[tuple[str, str]]) -> None:
    """Any type and value text is handled without an error and leaves a state that Home Assistant can show."""
    entity = asyncio.run(run_events(events))
    snapshot = entity._snapshot
    assert isinstance(snapshot.power_state, PowerState)
    assert isinstance(snapshot.playback_status, PlaybackStatus)
    assert snapshot.volume_level is None or 0 <= snapshot.volume_level <= 1
    assert snapshot.media_position is None or snapshot.media_position >= 0
    assert snapshot.media_duration is None or snapshot.media_duration >= 0
    assert (snapshot.media_position is None) == (snapshot.media_position_updated_at is None)
    assert entity.state is None or isinstance(entity.state, MediaPlayerState)
    attributes = entity.extra_state_attributes
    assert attributes is not None
    assert all(isinstance(value, str) and value for value in attributes.values())


# --- Magnetar connect results and push messages ---


@pytest.mark.parametrize(
    ("result", "power", "calls"),
    [
        (media_player.ConnectResult.FAILED, PowerState.OFF, ["connect"]),
        (media_player.ConnectResult.OPENED, PowerState.OFF, ["connect", "enable_metadata_push", "start_streaming"]),
        (
            media_player.ConnectResult.ALREADY_OPEN,
            PowerState.ON,
            ["connect", "enable_metadata_push", "start_streaming"],
        ),
    ],
)
async def test_magnetar_connect_result_sets_power_and_starts_push(
    result: media_player.ConnectResult, power: PowerState, calls: list[str]
) -> None:
    """A failed connect sets OFF and ends. A new connection sets OFF and starts the push.

    A connection that is already open keeps the power state and starts the push.
    """
    entity, client, writes = make_recording_magnetar()
    entity._power_state = PowerState.ON
    client.connect_result = result
    await entity._connect_and_stream()
    assert entity._power_state == power
    assert client.calls == calls
    assert writes[0] == (0 if result is media_player.ConnectResult.ALREADY_OPEN else 1)


async def test_magnetar_connection_lost_in_identify_starts_no_reader() -> None:
    """When the connection is lost while the identify command is sent, no reader starts."""
    entity, client, _ = make_recording_magnetar()
    client.connected_after_identify = False
    await entity._connect_and_stream()
    assert client.calls == ["connect", "enable_metadata_push"]


async def test_magnetar_power_off_push_clears_media_and_keeps_push_state(clock: Clock) -> None:
    """A power-off push sets OFF, drops the media fields and the album art, and the state stays confirmed."""
    del clock
    entity, writes = make_magnetar()
    artwork = FakeArtwork()
    entity._artwork = artwork  # pyright: ignore[reportAttributeAccessIssue]
    entity._handle_push_event(play_state("00:00:10"))
    assert entity.state == MediaPlayerState.PLAYING
    assert entity.media_title == "Song"
    resets = artwork.resets
    entity._handle_push_event(MagnetarPowerOff())
    assert entity.state == MediaPlayerState.OFF
    assert entity._push_active
    assert not entity.assumed_state
    assert entity.media_title is None
    assert entity.media_content_type is None
    assert entity.media_position is None
    assert entity.media_position_updated_at is None
    assert entity.media_duration is None
    assert entity.extra_state_attributes is None
    assert artwork.resets == resets + 1
    assert writes[0] == 2


_PLAY_STATE_TIMES = st.one_of(
    st.text(max_size=10), st.sampled_from(["", "00:00:10", "01:02:03", "999:59:59", "1000:00:00", "0:0:0"])
)
_PLAY_STATE_OPTIONAL_FIELDS = [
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
_PLAY_STATES = st.builds(
    MagnetarPlayState,
    media_type=st.one_of(st.text(max_size=8), st.sampled_from(["cd", "sacd", "audio", "bd", "vcd", "dvd", "video"])),
    state=st.one_of(st.text(max_size=10), st.sampled_from(["playing", "pause", "stop", " Playing "])),
    curr_idx=st.text(max_size=4),
    total_count=st.text(max_size=4),
    curr_time=_PLAY_STATE_TIMES,
    total_time=_PLAY_STATE_TIMES,
    repeat_mode=st.text(max_size=6),
    **dict.fromkeys(_PLAY_STATE_OPTIONAL_FIELDS, st.none() | st.text(max_size=10)),
)
_MAX_SECONDS = 999 * 3600 + 59 * 60 + 59


@given(st.lists(_PLAY_STATES, min_size=1, max_size=4))
def test_magnetar_any_play_state_keeps_valid_state(events: list[MagnetarPlayState]) -> None:
    """Play states with any text are applied without an error and leave a state that Home Assistant can show.

    The first play state is a change. The same play state again, at the same time, is not.
    """
    entity, _ = make_magnetar()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(media_player.dt_util, "utcnow", Clock())
        assert entity._apply_play_state(events[0])
        for event in events[1:]:
            entity._apply_play_state(event)
        assert not entity._apply_play_state(events[-1])
    assert entity._power_state == PowerState.ON
    assert entity._play_state is events[-1]
    assert entity.state in (MediaPlayerState.PLAYING, MediaPlayerState.PAUSED, MediaPlayerState.IDLE)
    assert entity.media_content_type in (None, MediaType.MUSIC, MediaType.VIDEO)
    assert entity.media_position is None or 0 <= entity.media_position <= _MAX_SECONDS
    assert entity.media_duration is None or 0 <= entity.media_duration <= _MAX_SECONDS
    assert (entity.media_position is None) == (entity.media_position_updated_at is None)
    attributes = entity.extra_state_attributes
    assert attributes is not None
    assert attributes["media_type"] == events[-1].media_type
    assert all(isinstance(value, str) for value in attributes.values())

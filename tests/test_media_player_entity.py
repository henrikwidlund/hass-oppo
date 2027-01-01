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
from custom_components.oppo_udp.const import MODEL_MAGNETAR, MODEL_UDP203
from custom_components.oppo_udp.magnetar_client import MagnetarPlayState, MagnetarVolumeUpdate
from custom_components.oppo_udp.media_player import (
    MagnetarMediaPlayer,
    OppoUDPMediaPlayer,
    _ArtworkFetcher,
    _parse_hhmmss,
    _ReconnectScheduler,
)
from custom_components.oppo_udp.oppo_client import PlaybackStatus, PowerState, RepeatMode, SetReply
from hypothesis import given, settings, strategies as st
import pytest

from homeassistant import const as ha_const
from homeassistant.components.media_player import (
    ATTR_MEDIA_VOLUME_LEVEL,
    ATTR_MEDIA_VOLUME_MUTED,
    RepeatMode as HARepeatMode,
    const as mp_const,
)
from homeassistant.core import State

from .test_pre20x_fallbacks import FakeClient, FakeHass, make_entity, spin, stop

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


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
        """Start with a client that accepts nothing."""
        self.disconnected = False

    async def next_track(self) -> bool:
        """Do not accept the command."""
        return False

    async def mute_toggle(self) -> bool:
        """Do not accept the command."""
        return False

    async def disconnect(self) -> None:
        """Close the connection."""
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


# --- Time parser ---


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("01:02:03", 3723),
        ("00:00:00", 0),
        ("100:00:00", 360000),
        ("999:59:59", 3599999),
        ("00:60:00", None),
        ("00:00:60", None),
        ("1:2:3", 3723),
        ("1000:00:00", None),
        ("00:100:00", None),
        ("00:00:100", None),
        ("1" * 5000 + ":00:00", None),
        ("\u00b2:00:00", None),
        ("00:\u0661\u0661:00", None),
        ("-5", None),
        ("+1", None),
        (" 5", None),
        ("00:-1:00", None),
        ("00:+1:00", None),
        ("00: 1:00", None),
        ("1_0:00:00", None),
        ("\u0661:00:00", None),
        ("1:2", None),
        ("", None),
        ("a:b:c", None),
    ],
)
def test_parse_hhmmss(value: str, expected: int | None) -> None:
    """Only ASCII digits in three parts give a position."""
    assert _parse_hhmmss(value) == expected


PLAYER_TEXT = (
    st.text(alphabet=st.sampled_from("0123456789:+- _\u0661\u00b2a"), max_size=12)
    | st.text(max_size=12)
    # Long digit runs: int() raises above 4300 digits.
    | st.text(alphabet=st.sampled_from("0123456789:"), min_size=4000, max_size=5000)
)


@given(PLAYER_TEXT)
def test_parse_hhmmss_never_negative(value: str) -> None:
    """The parser never raises and never gives a negative position."""
    result = _parse_hhmmss(value)
    assert result is None or result >= 0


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

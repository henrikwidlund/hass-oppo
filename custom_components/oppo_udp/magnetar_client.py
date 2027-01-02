"""TCP client for communicating with Magnetar players.

Most Magnetar commands are fire-and-forget: they are answered with the
literal string ``ack`` and carry no state. However, sending the ``APP``
command right after connecting (undocumented) switches the player
into pushing unsolicited ``<message>...</message>`` XML blocks with real
playback and volume state on the same connection. This client sends that
identify command and parses those pushes; every other command is still the
plain fire-and-forget ``#CODE`` the official manual documents.

Commands are framed as ``#<CODE>`` terminated with CR+LF (``\\r\\n``) and sent
to the player's fixed listening port (8102).
"""

from __future__ import annotations

import asyncio
import codecs
from dataclasses import dataclass
import html
import logging
import re
from typing import TYPE_CHECKING, override

import defusedxml.ElementTree as DefusedET

from .const import COMMAND_INTERVAL, DEFAULT_TIMEOUT, MAGNETAR_PORT
from .oppo_client import PowerState, set_socket_options
from .parse_util import parse_ascii_int
from .streaming_client import ConnectResult, StreamingTcpClient

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element

_LOGGER = logging.getLogger(__name__)

# Wake-on-LAN magic packets are broadcast to the discard port.
_WOL_PORT = 9
_MAC_RE = re.compile(r"^([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}$")

# Sent right after connecting; this is what makes the player start pushing
# <message> updates on this connection (see module docstring).
_IDENTIFY_COMMAND = "APP"

_MESSAGE_OPEN = "<message>"
_MESSAGE_CLOSE = "</message>"
_READ_CHUNK_SIZE = 4096
# Maximum characters kept for a message that is not complete yet.
# The reference app has no such cap and just keeps appending until a
# self-contained chunk resets the buffer; this guards against an unbounded
# growth if the player ever sends something that never closes.
_MAX_PUSH_BUFFER_SIZE = 65536
# Highest volume in a push message.
_MAX_VOLUME = 100
# Mute value of a push message, in lower case, to the mute state.
_MUTE_TEXT_TO_STATE: dict[str, bool] = {"true": True, "false": False}
# Finds the command name of a push message for the debug log.
_CMD_RE = re.compile(r"<cmd>([^<]{0,64})</cmd>")


def parse_mac(mac: str) -> bytes | None:
    """Return the 6 raw bytes of a MAC address, or None if malformed."""
    mac = mac.strip()
    if not _MAC_RE.match(mac):
        return None
    hex_only = mac.replace(":", "").replace("-", "")
    return bytes.fromhex(hex_only)


def _build_magic_packet(mac_bytes: bytes) -> bytes:
    """Build a Wake-on-LAN magic packet: 6x 0xFF followed by 16x the MAC."""
    return b"\xff" * 6 + mac_bytes * 16


@dataclass(frozen=True)
class MagnetarPlayState:
    """Now-playing state pushed by the player (``UpdatePlayState``).

    Field presence depends on ``media_type``:
    cd -> track_title/channel/frequency; sacd -> + disc_artist
    /disc_title; bd/vcd/dvd/video -> file_name/hdr/four_k/color_space/
    deep_color/frame_rate; audio -> file_name/channel/frequency/artist/title.

    Confirmed against a real capture: these are all nested inside
    ``<media type="...">...</media>``, not flat siblings of ``<media>``
    under ``<data>``.
    """

    media_type: str
    state: str
    curr_idx: str
    total_count: str
    curr_time: str
    total_time: str
    repeat_mode: str
    track_title: str | None = None
    channel: str | None = None
    frequency: str | None = None
    disc_artist: str | None = None
    disc_title: str | None = None
    file_name: str | None = None
    hdr: str | None = None
    four_k: str | None = None
    color_space: str | None = None
    deep_color: str | None = None
    frame_rate: str | None = None
    artist: str | None = None
    title: str | None = None


@dataclass(frozen=True)
class MagnetarVolumeUpdate:
    """Volume/mute state pushed by the player (``UpdateVolume``).

    ``muted`` is None when the message has no mute value or one that is
    neither "true" nor "false".
    """

    muted: bool | None
    volume: int | None = None


@dataclass(frozen=True)
class MagnetarPowerOff:
    """Synthetic power-off marker.

    Not something the real player ever sends - Magnetar has no power-off push
    at all, it just stops sending anything, and the proxy (oppo-multiplexer)
    keeps a client's own connection alive regardless of the player's real
    state. When run through that proxy, it synthesizes this ``SyntheticPowerOff``
    cmd on backend disconnect so a client can tell "player is off" apart from
    "proxy is still here, player just isn't talking" - something a direct
    (non-proxied) connection doesn't need, since its own socket actually drops
    in that case.
    """


MagnetarPushEvent = MagnetarPlayState | MagnetarVolumeUpdate | MagnetarPowerOff


def _text(data: Element, tag: str) -> str | None:
    """Return a child element's text, or None if missing/empty.

    The player's own XML serializer double-escapes entities (confirmed
    against a real capture: literal ``&amp;amp;`` on the wire, which decodes
    to ``&amp;`` after normal XML parsing instead of ``&``). A second
    ``html.unescape`` pass resolves that. The pass also changes text that
    was escaped only once when the decoded text looks like an entity: a
    literal ``&lt;`` becomes ``<``, and ``&not`` without a semicolon
    becomes ``¬``.
    """
    value = data.findtext(tag)
    if not value:
        return None
    return html.unescape(value)


def _parse_play_state(data: Element) -> MagnetarPlayState | None:
    """Build a MagnetarPlayState from an ``UpdatePlayState`` message's ``<data>`` element."""
    media = data.find("media")
    media_type = media.get("type") if media is not None else None
    if not media_type or media is None:
        return None
    return MagnetarPlayState(
        media_type=media_type,
        state=_text(data, "state") or "",
        curr_idx=_text(data, "curr_idx") or "",
        total_count=_text(data, "total_count") or "",
        curr_time=_text(data, "curr_time") or "",
        total_time=_text(data, "total_time") or "",
        repeat_mode=_text(data, "repeat_mode") or "",
        track_title=_text(media, "track_title"),
        channel=_text(media, "channel"),
        frequency=_text(media, "frequency"),
        disc_artist=_text(media, "disc_artist"),
        disc_title=_text(media, "disc_title"),
        file_name=_text(media, "file_name"),
        hdr=_text(media, "hdr"),
        four_k=_text(media, "four_k"),
        color_space=_text(media, "color_space"),
        deep_color=_text(media, "deep_color"),
        frame_rate=_text(media, "frame_rate"),
        artist=_text(media, "artist"),
        title=_text(media, "title"),
    )


def _parse_volume_update(data: Element) -> MagnetarVolumeUpdate:
    """Build a MagnetarVolumeUpdate from an ``UpdateVolume`` message's ``<data>`` element.

    A volume above ``_MAX_VOLUME`` is dropped (None), because the volume
    level is ``volume / 100`` and must be in 0..1. A mute value other than
    "true" or "false" gives None.
    """
    mute_text = (_text(data, "mute") or "").strip().lower()
    volume_text = (_text(data, "volume") or "").strip()
    volume = parse_ascii_int(volume_text, _MAX_VOLUME)
    return MagnetarVolumeUpdate(muted=_MUTE_TEXT_TO_STATE.get(mute_text), volume=volume)


def _parse_push_message(xml_text: str) -> MagnetarPushEvent | None:
    """Parse one ``<message>...</message>`` block.

    Confirmed against a real player capture: pushes are wrapped the same way
    as outgoing commands - ``<message><from>...</from><to>...</to>
    <operation><cmd>X</cmd><data>...</data></operation></message>`` - not
    flat under ``<message>``.

    Returns None for message types with no media_player equivalent (the
    player's file-browser/setup-menu commands) or when the block fails to
    parse - never raises, so one bad or uninteresting message can't take
    down the reader loop.
    """
    try:
        root = DefusedET.fromstring(xml_text)
    except Exception:
        # The message can hold media titles, so log only its size and command.
        cmd_match = _CMD_RE.search(xml_text)
        _LOGGER.debug(
            "Failed to parse Magnetar push message (%d characters, cmd %r)",
            len(xml_text),
            cmd_match.group(1) if cmd_match else None,
            exc_info=True,
        )
        return None

    operation = root.find("operation")
    if operation is None:
        return None

    cmd = operation.findtext("cmd")
    if cmd == "SyntheticPowerOff":
        # No <data> element on this one - it's not a real player message.
        return MagnetarPowerOff()

    data = operation.find("data")
    if data is None:
        return None

    if cmd == "UpdatePlayState":
        return _parse_play_state(data)
    if cmd == "UpdateVolume":
        return _parse_volume_update(data)
    return None


def _extract_message(buffer: str) -> tuple[str | None, str]:
    """Pull the first complete ``<message>...</message>`` span out of ``buffer``.

    Returns ``(message_xml, remaining_buffer)``. Text before the span's
    ``<message>`` tag is dropped, so the stream gets back in sync after
    garbage or a cut message. When there is no complete message,
    ``message_xml`` is None and ``remaining_buffer`` starts at the first
    ``<message>`` tag; with no such tag it keeps only the last characters,
    which may be the start of a tag split across reads.
    """
    start = buffer.find(_MESSAGE_OPEN)
    if start == -1:
        keep = len(_MESSAGE_OPEN) - 1
        return None, buffer[-keep:] if len(buffer) > keep else buffer
    end = buffer.find(_MESSAGE_CLOSE, start + len(_MESSAGE_OPEN))
    if end == -1:
        return None, buffer[start:] if start else buffer
    # A message cut short is followed by a new start tag; use the last one.
    start = buffer.rfind(_MESSAGE_OPEN, start, end)
    end += len(_MESSAGE_CLOSE)
    return buffer[start:end], buffer[end:]


class MagnetarClient(StreamingTcpClient[MagnetarPushEvent]):
    """TCP client for Magnetar players."""

    def __init__(self, host: str, mac: str, port: int = MAGNETAR_PORT) -> None:
        """Initialize the client."""
        super().__init__(host, port)
        self._mac = mac
        self._last_command_time: float = 0.0
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    @override
    async def _open_connection(self) -> bool:
        """Open the control connection to the player."""
        try:
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(self._host, self._port),
                timeout=DEFAULT_TIMEOUT,
            )
            raw_sock = self._writer.get_extra_info("socket")
            if raw_sock is not None:
                set_socket_options(raw_sock)
            self._connected = True
            _LOGGER.debug("Connected to Magnetar player at %s:%s", self._host, self._port)
        except OSError:
            _LOGGER.debug("Failed to connect to Magnetar player at %s:%s", self._host, self._port, exc_info=True)
            await self._teardown_connection()
            return False
        else:
            return True

    async def send_wake_on_lan(self) -> bool:
        """Broadcast a Wake-on-LAN magic packet to the configured MAC.

        Returns False on a malformed MAC or send error -
        the caller still attempts the power command regardless.
        """
        mac_bytes = parse_mac(self._mac)
        if mac_bytes is None:
            _LOGGER.warning("Cannot send Wake-on-LAN: malformed MAC address %r", self._mac)
            return False
        packet = _build_magic_packet(mac_bytes)
        try:
            loop = asyncio.get_running_loop()
            transport, _ = await loop.create_datagram_endpoint(
                asyncio.DatagramProtocol,
                remote_addr=("255.255.255.255", _WOL_PORT),
                allow_broadcast=True,
            )
            try:
                transport.sendto(packet)
            finally:
                transport.close()
        except OSError:
            _LOGGER.debug("Failed to send Wake-on-LAN packet", exc_info=True)
            return False
        else:
            return True

    async def _send_command(self, command: str) -> bool:
        """Send a command and confirm the write succeeded.

        The player replies with ``ack``. This method does not read the reply:
        only the streaming reader reads the socket, and it skips text outside
        ``<message>`` blocks. A dropped connection shows as a write error here
        or as the end of the stream in the reader.
        """
        async with self._lock:
            if await self._connect_locked() is ConnectResult.FAILED:
                return False

            now = asyncio.get_running_loop().time()
            elapsed = now - self._last_command_time
            if elapsed < COMMAND_INTERVAL:
                await asyncio.sleep(COMMAND_INTERVAL - elapsed)

            if self._writer is None:
                self._connected = False
                return False

            try:
                self._writer.write(f"#{command}\r\n".encode("ascii"))
                await self._writer.drain()
                self._last_command_time = asyncio.get_running_loop().time()
            except OSError:
                _LOGGER.debug("Error sending Magnetar command %s", command, exc_info=True)
                await self._drop_connection()
                return False
            return True

    # --- Metadata push ---

    async def enable_metadata_push(self) -> bool:
        """Identify as an app so the player starts pushing state updates.

        Sends ``#APP`` - see the module docstring. Only enables the push;
        the caller is responsible for starting the reader via ``start_streaming``.
        """
        return await self._send_command(_IDENTIFY_COMMAND)

    # start_streaming/stop_streaming/_enqueue_streaming_event/
    # _dispatch_streaming_events are inherited from StreamingTcpClient; only
    # the reader loop below (parsing this protocol's own <message> format) is
    # specific to Magnetar.

    def _process_chunk(self, buffer: str, chunk: bytes) -> str:
        """Fold one read chunk into the message buffer, dispatching complete messages.

        Returns the (possibly still partial) remaining buffer.
        """
        # The incremental decoder keeps a multi-byte character that is split
        # across reads until its last byte comes.
        buffer += self._decoder.decode(chunk)

        while True:
            message_xml, buffer = _extract_message(buffer)
            if message_xml is None:
                break
            try:
                event = _parse_push_message(message_xml)
            except Exception:
                _LOGGER.exception("Error parsing Magnetar push message")
                continue
            if event is not None:
                self._enqueue_streaming_event(event)

        if len(buffer) > _MAX_PUSH_BUFFER_SIZE:
            _LOGGER.warning(
                "Magnetar push buffer exceeded %d characters without a complete message, discarding",
                _MAX_PUSH_BUFFER_SIZE,
            )
            return ""
        return buffer

    @override
    async def _streaming_loop(self) -> None:
        """Background loop reading and parsing push messages from the player."""
        buffer = ""
        # Each run of the loop starts with an empty buffer, so the decoder starts empty too.
        self._decoder.reset()
        # The stream of the connection this reader started on.
        reader = self._reader
        try:
            while reader is not None and self._connected:
                try:
                    chunk = await reader.read(_READ_CHUNK_SIZE)
                except OSError:
                    _LOGGER.debug("Magnetar streaming connection lost")
                    self._mark_connection_lost()
                    break

                if not chunk:
                    _LOGGER.debug("Magnetar streaming connection closed by peer")
                    self._mark_connection_lost()
                    break
                if not self._is_current_reader():
                    break

                buffer = self._process_chunk(buffer, chunk)
        finally:
            await self._finalize_streaming_loop()

    # --- Power ---
    #
    # Power commands are fire-and-forget: Wake-on-LAN powers the player up, and
    # the follow-up command's result is ignored on purpose. A deep-sleeping
    # player takes ~30s before it accepts TCP (so the send may fail even though
    # WoL is waking it), and an already-on player returns nothing meaningful.
    # Either way the assumed resulting PowerState is returned.

    async def power_on(self) -> PowerState:
        """Wake the player (WoL) and turn it on. Returns the assumed state."""
        await self.send_wake_on_lan()
        await self._send_command("PON")
        return PowerState.ON

    async def power_off(self) -> PowerState:
        """Turn the player off. Returns the assumed state."""
        await self._send_command("POF")
        return PowerState.OFF

    # --- Playback ---

    async def play(self) -> bool:
        """Start playback."""
        return await self._send_command("PLA")

    async def pause(self) -> bool:
        """Pause playback."""
        return await self._send_command("PAU")

    async def stop(self) -> bool:
        """Stop playback."""
        return await self._send_command("STP")

    async def next_track(self) -> bool:
        """Skip to next track/chapter."""
        return await self._send_command("NXT")

    async def previous_track(self) -> bool:
        """Skip to previous track/chapter."""
        return await self._send_command("PRE")

    async def fast_forward(self) -> bool:
        """Fast forward."""
        return await self._send_command("FWD")

    async def fast_reverse(self) -> bool:
        """Fast reverse."""
        return await self._send_command("REV")

    # --- Volume ---

    async def volume_up(self) -> bool:
        """Raise volume."""
        return await self._send_command("VUP")

    async def volume_down(self) -> bool:
        """Lower volume."""
        return await self._send_command("VDN")

    async def mute_toggle(self) -> bool:
        """Toggle mute."""
        return await self._send_command("MUT")

    # --- Tray ---

    async def eject_toggle(self) -> bool:
        """Toggle tray open/close."""
        return await self._send_command("EJT")

    # --- Shared front-panel / OSD commands ---

    async def dimmer(self) -> bool:
        """Cycle front-panel display brightness."""
        return await self._send_command("DIM")

    async def pure_audio_toggle(self) -> bool:
        """Toggle Pure Audio mode, like the Pure tone key (disables video output)."""
        return await self._send_command("PUR")

    async def info_toggle(self) -> bool:
        """Show/hide the on-screen display."""
        return await self._send_command("OSD")

    async def audio_language_toggle(self) -> bool:
        """Change audio track / language."""
        return await self._send_command("AUD")

    async def subtitle_toggle(self) -> bool:
        """Change subtitle language."""
        return await self._send_command("SUB")

    async def zoom(self) -> bool:
        """Cycle zoom / aspect-ratio mode."""
        return await self._send_command("ZOM")

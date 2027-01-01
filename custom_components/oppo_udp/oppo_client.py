"""TCP client for communicating with the Oppo player."""

from __future__ import annotations

import asyncio
import contextlib
from enum import StrEnum
import logging
import socket
from typing import Literal, NamedTuple, override

from .const import COMMAND_INTERVAL, DEFAULT_PORT, DEFAULT_TIMEOUT
from .parse_util import parse_ascii_int
from .streaming_client import ConnectResult, StreamingTcpClient

_LOGGER = logging.getLogger(__name__)

# Highest volume in a reply or update, for example "OK 100" or "@UVL 095".
# The volume level is volume / 100 and must be in 0..1.
_MAX_VOLUME = 100
_FRAME_TOO_LONG_WARNING = "Frame from %s is longer than the buffer limit, dropping the connection"

# Commands, besides queries (Q...), that are sent once more after "@ER OVERTIME".
# The protocol says OVERTIME is normal from a mechanical delay, so the player
# may still do the command. These commands have a fixed result, so a second
# send does no harm. Toggles and keys whose result depends on the state (for
# example EJT, POW, MUT, PAU, STP, DIM, PUR, ZOM, OSD, AUD, SUB) are not sent
# again: a second send could undo the first one.
_RESEND_ON_OVERTIME = frozenset(
    {"PON", "POF", "PLA", "SVM", "SHD", "SZM", "SVL", "SRP", "SRH", "SSH", "SOP", "STC", "SHR", "SIS"}
)
# Shortest wait in seconds before a command is sent again after "@ER OVERTIME".
_OVERTIME_RETRY_DELAY = 0.05


class SetReply[T](NamedTuple):
    """Reply to a set command.

    ``answered`` is False when no reply came, when the client cannot
    connect or when the send failed. Some pre-20X firmware ignores set
    commands that take a parameter.
    """

    answered: bool
    value: T | None

    def __bool__(self) -> bool:
        """Raise, so a reply is not used as a success flag by mistake."""
        msg = "Check SetReply.answered and SetReply.value"
        raise TypeError(msg)


class PowerState(StrEnum):
    """Power state of the player."""

    ON = "on"
    OFF = "off"
    UNKNOWN = "unknown"


class PlaybackStatus(StrEnum):
    """Playback status of the player."""

    PLAY = "play"
    PAUSE = "pause"
    STOP = "stop"
    STEP = "step"
    FAST_REWIND = "fast_rewind"
    FAST_FORWARD = "fast_forward"
    SLOW_FORWARD = "slow_forward"
    SLOW_REWIND = "slow_rewind"
    SETUP = "setup"
    HOME_MENU = "home_menu"
    MEDIA_CENTER = "media_center"
    SCREEN_SAVER = "screen_saver"
    DISC_MENU = "disc_menu"
    NO_DISC = "no_disc"
    LOADING = "loading"
    OPEN = "open"
    CLOSE = "close"
    UNKNOWN = "unknown"


class DiscType(StrEnum):
    """Disc type."""

    BLURAY_MOVIE = "bd-mv"
    DVD_VIDEO = "dvd-video"
    DVD_AUDIO = "dvd-audio"
    SACD = "sacd"
    CD_AUDIO = "cdda"
    HDCD = "hdcd"
    DATA_DISC = "data-disc"
    ULTRA_HD_BLURAY = "uhbd"
    NO_DISC = "no-disc"
    UNKNOWN_DISC = "unknown-disc"
    UNKNOWN = "unknown"


class InputSource(StrEnum):
    """Input source."""

    BLURAY_PLAYER = "BD-PLAYER"
    HDMI_IN = "HDMI-IN"
    ARC_HDMI_OUT = "ARC-HDMI-OUT"
    OPTICAL = "OPTICAL-IN"
    COAXIAL = "COAXIAL-IN"
    USB_AUDIO = "USB-AUDIO-IN"
    UNKNOWN = "unknown"


class RepeatMode(StrEnum):
    """Repeat playback mode."""

    OFF = "off"
    CHAPTER = "chapter"
    TITLE = "title"
    ALL = "all"
    SHUFFLE = "shuffle"
    RANDOM = "random"
    UNKNOWN = "unknown"


_REPEAT_MODE_TO_SRP_ARG: dict[RepeatMode, str] = {
    RepeatMode.OFF: "OFF",
    RepeatMode.CHAPTER: "CH",
    RepeatMode.TITLE: "TT",
    RepeatMode.ALL: "ALL",
    RepeatMode.SHUFFLE: "SHF",
    RepeatMode.RANDOM: "RND",
}

_SRP_REPLY_TO_REPEAT_MODE: dict[str, RepeatMode] = {
    "OFF": RepeatMode.OFF,
    "CH": RepeatMode.CHAPTER,
    "TT": RepeatMode.TITLE,
    "ALL": RepeatMode.ALL,
    "SHF": RepeatMode.SHUFFLE,
    "RND": RepeatMode.RANDOM,
}

_QPL_REPLY_TO_STATUS: dict[str, PlaybackStatus] = {
    "PLAY": PlaybackStatus.PLAY,
    "PAUSE": PlaybackStatus.PAUSE,
    "STOP": PlaybackStatus.STOP,
    "STEP": PlaybackStatus.STEP,
    "FREV": PlaybackStatus.FAST_REWIND,
    "FFWD": PlaybackStatus.FAST_FORWARD,
    "SFWD": PlaybackStatus.SLOW_FORWARD,
    "SREV": PlaybackStatus.SLOW_REWIND,
    "SETUP": PlaybackStatus.SETUP,
    "HOME MENU": PlaybackStatus.HOME_MENU,
    "MEDIA CENTER": PlaybackStatus.MEDIA_CENTER,
    "SCREEN SAVER": PlaybackStatus.SCREEN_SAVER,
    "DISC MENU": PlaybackStatus.DISC_MENU,
    "NO DISC": PlaybackStatus.NO_DISC,
    "LOADING": PlaybackStatus.LOADING,
    "OPEN": PlaybackStatus.OPEN,
    "CLOSE": PlaybackStatus.CLOSE,
    "UNKNOW": PlaybackStatus.UNKNOWN,
    "UNKNOWN": PlaybackStatus.UNKNOWN,
}

_QDT_REPLY_TO_DISC_TYPE: dict[str, DiscType] = {
    "BD-MV": DiscType.BLURAY_MOVIE,
    "DVD-VIDEO": DiscType.DVD_VIDEO,
    "DVD-AUDIO": DiscType.DVD_AUDIO,
    "SACD": DiscType.SACD,
    "CDDA": DiscType.CD_AUDIO,
    "HDCD": DiscType.HDCD,
    "DATA-DISC": DiscType.DATA_DISC,
    "UHBD": DiscType.ULTRA_HD_BLURAY,
    "NO-DISC": DiscType.NO_DISC,
    "UNKNOW-DISC": DiscType.UNKNOWN_DISC,
}

_QIS_REPLY_TO_SOURCE: dict[str, InputSource] = {
    "0 BD-PLAYER": InputSource.BLURAY_PLAYER,
    "1 HDMI-IN": InputSource.HDMI_IN,
    "2 ARC-HDMI-OUT": InputSource.ARC_HDMI_OUT,
    "3 OPTICAL-IN": InputSource.OPTICAL,
    "4 COAXIAL-IN": InputSource.COAXIAL,
    "5 USB-AUDIO-IN": InputSource.USB_AUDIO,
}

_HDR_RESPONSE_TO_VALUE: dict[str, str] = {
    "HDR": "hdr10",
    "SDR": "sdr",
    "DOV": "dolby_vision",
}


_UPL_VALUE_TO_STATUS: dict[str, str] = {
    "DISC": "no_disc",
    "LOAD": "loading",
    "OPEN": "open",
    "CLOS": "close",
    "PLAY": "play",
    "PAUS": "pause",
    "STOP": "stop",
    "HOME": "home_menu",
    "MCTR": "media_center",
    "SCSV": "screen_saver",
    "MENU": "disc_menu",
}

_UDT_VALUE_TO_DISC_TYPE: dict[str, str] = {
    "UHBD": DiscType.ULTRA_HD_BLURAY.value,
    "BDMV": DiscType.BLURAY_MOVIE.value,
    "DVDV": DiscType.DVD_VIDEO.value,
    "DVDA": DiscType.DVD_AUDIO.value,
    "SACD": DiscType.SACD.value,
    "CDDA": DiscType.CD_AUDIO.value,
    "DATA": DiscType.DATA_DISC.value,
    "UNKW": DiscType.UNKNOWN_DISC.value,
}

# Status update code -> event name, for the updates whose value is passed on as it is.
_PLAIN_VALUE_EVENTS: dict[str, str] = {
    "UTC": "time_code",
    "UAT": "audio_type",
    "UST": "subtitle_type",
    "UIS": "input_source",
    "UVO": "video_resolution",
    "UAR": "aspect_ratio",
}


def enable_tcp_keepalive(raw_sock: socket.socket) -> None:
    """Enable TCP keepalive so a dead connection is detected without waiting for a write.

    Sets the idle time, interval and probe count only when the ``socket``
    module has ``TCP_KEEPIDLE``, ``TCP_KEEPINTVL`` and ``TCP_KEEPCNT``;
    otherwise the OS keepalive defaults apply. Errors from ``setsockopt`` are
    ignored, so the connection works without keepalive.
    """
    with contextlib.suppress(OSError):
        raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    keepidle = getattr(socket, "TCP_KEEPIDLE", None)
    keepintvl = getattr(socket, "TCP_KEEPINTVL", None)
    keepcnt = getattr(socket, "TCP_KEEPCNT", None)
    if isinstance(keepidle, int) and isinstance(keepintvl, int) and isinstance(keepcnt, int):
        with contextlib.suppress(OSError):
            raw_sock.setsockopt(socket.IPPROTO_TCP, keepidle, 30)
            raw_sock.setsockopt(socket.IPPROTO_TCP, keepintvl, 10)
            raw_sock.setsockopt(socket.IPPROTO_TCP, keepcnt, 3)


def set_socket_options(raw_sock: socket.socket) -> None:
    """Turn off Nagle's algorithm so commands go out at once, and enable TCP keepalive.

    Errors from ``setsockopt`` are ignored, so the connection works without
    these options.
    """
    with contextlib.suppress(OSError):
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    enable_tcp_keepalive(raw_sock)


def _can_resend_on_overtime(code: str) -> bool:
    """Return True when the command with ``code`` may be sent again after "@ER OVERTIME"."""
    return code.startswith("Q") or code in _RESEND_ON_OVERTIME


def _is_play_pause_alternate_ack(expected_code: str, actual_code: str, payload: str) -> bool:
    """Some players acknowledge PAU resume as PLA OK PLAY."""
    return expected_code == "PAU" and actual_code == "PLA" and payload == "OK PLAY"


def match_reply(frame: str, expected_code: str) -> str | Literal[False] | None:
    """Match one received frame against the command that waits for a reply.

    ``frame`` is one frame without the CR and without outer whitespace.
    ``expected_code`` is the upper-case 3-letter code of the sent command.

    Returns the reply as ``@OK ...`` or ``@ER ...`` when the frame answers the
    command. A reply without a command code (verbose mode 0) always matches,
    because nothing in it tells which command it answers. Returns False for a
    reply that carries another command code. Returns None when the frame is
    not a reply: a status update (``@U..``) or an unknown frame.
    """
    if frame.startswith(("@OK", "@ER")) and (len(frame) == 3 or frame[3] == " "):
        return frame
    if frame.startswith(("OK", "ER")) and (len(frame) == 2 or frame[2] == " "):
        return "@" + frame
    if len(frame) < 7 or frame[0] != "@" or frame[4] != " " or frame[1] in "Uu":
        return None
    payload = frame[5:]
    if not payload.startswith(("OK", "ER")) or (len(payload) > 2 and payload[2] != " "):
        return None
    actual_code = frame[1:4].upper()
    if actual_code == expected_code or _is_play_pause_alternate_ack(expected_code, actual_code, payload):
        return "@" + payload
    return False


_QRP_REPLY_TO_REPEAT_MODE: dict[str, RepeatMode] = {
    "00 Off": RepeatMode.OFF,
    "01 Repeat One": RepeatMode.CHAPTER,
    "02 Repeat Chapter": RepeatMode.CHAPTER,
    "03 Repeat All": RepeatMode.ALL,
    "04 Repeat Title": RepeatMode.TITLE,
    "05 Shuffle": RepeatMode.SHUFFLE,
    "06 Random": RepeatMode.RANDOM,
}


def _parse_repeat_set_response(response: str | None) -> RepeatMode:
    """Parse response payload from `SRP` set repeat-mode command."""
    if response is None:
        return RepeatMode.UNKNOWN
    return _SRP_REPLY_TO_REPEAT_MODE.get(response, RepeatMode.UNKNOWN)


def _parse_repeat_query_response(response: str | None) -> RepeatMode:
    """Parse response payload from `QRP` query repeat-mode command."""
    if response is None:
        return RepeatMode.UNKNOWN
    return _QRP_REPLY_TO_REPEAT_MODE.get(response, RepeatMode.UNKNOWN)


class OppoClient(StreamingTcpClient[tuple[str, str]]):
    """TCP client for Oppo players."""

    def __init__(self, host: str, port: int = DEFAULT_PORT, *, use_remote_framing: bool = False) -> None:
        """Initialize the client.

        Args:
            host: Player host / IP address.
            port: TCP control port.
            use_remote_framing: When True, frame outbound commands as
                ``REMOTE <CODE>`` (the pre-20X IP protocol used by BDP-83/9X/10X)
                instead of the UDP-20X ``#<CODE>\\r`` form. Command codes and all
                responses/status updates are identical between the two.
        """
        super().__init__(host, port)
        self._use_remote_framing = use_remote_framing
        self._last_command_time: float = 0.0
        self._pending_response: asyncio.Future[str | None] | None = None
        # Code of the command whose reply the streaming reader waits for.
        self._pending_code: str | None = None
        self._control_count = 0
        # True after a failed connect was logged as a warning; reset by a good connect.
        self._connect_failure_logged = False

    @override
    async def _open_connection(self) -> bool:
        """Connect to the Oppo player."""
        try:
            self._reader, self._writer = await self._do_connect()
            raw_sock = self._writer.get_extra_info("socket")
            if raw_sock is not None:
                set_socket_options(raw_sock)
            self._connected = True
            self._connect_failure_logged = False
            _LOGGER.debug("Connected to Oppo player at %s:%s", self._host, self._port)
        except OSError as err:
            # Warn once per outage; the retries until the next good connect log at debug.
            if self._connect_failure_logged:
                _LOGGER.debug("Failed to connect to Oppo player at %s:%s", self._host, self._port, exc_info=True)
            else:
                self._connect_failure_logged = True
                _LOGGER.warning(
                    "Failed to connect to Oppo player at %s:%s: %s: %s",
                    self._host,
                    self._port,
                    type(err).__name__,
                    # A bare TimeoutError has no text.
                    str(err) or "no details",
                )
            # Clear the connection state. A writer that is still set is
            # closed, so no transport leaks.
            await self._teardown_connection()
            return False
        else:
            return True

    async def _do_connect(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Attempt a TCP connection, with one retry after any OSError, a timeout included."""
        try:
            return await asyncio.wait_for(
                asyncio.open_connection(self._host, self._port),
                timeout=DEFAULT_TIMEOUT,
            )
        except OSError:
            # Network stack might not be ready - retry once after a short delay
            _LOGGER.debug("Connection failed, retrying in 500ms")
            await asyncio.sleep(0.5)
            return await asyncio.wait_for(
                asyncio.open_connection(self._host, self._port),
                timeout=DEFAULT_TIMEOUT,
            )

    @override
    async def disconnect(self) -> None:
        """Disconnect from the Oppo player."""
        # Clear pending command/response state on explicit disconnect.
        self._end_pending_response()
        await super().disconnect()

    @property
    def control_count(self) -> int:
        """Return the number of non-query commands requested so far, also ones that failed."""
        return self._control_count

    async def _send_command(self, command: str) -> str | None:
        """Send a command and wait for the response."""
        if command[0] != "Q":
            self._control_count += 1
        async with self._lock:
            if await self._connect_locked() is ConnectResult.FAILED:
                return None

            # Rate limiting
            now = asyncio.get_running_loop().time()
            elapsed = now - self._last_command_time
            if elapsed < COMMAND_INTERVAL:
                await asyncio.sleep(COMMAND_INTERVAL - elapsed)

            try:
                response = await self._send_command_core(command)

                # Retry once on OVERTIME error (player was busy), only for
                # commands that are safe to send twice.
                if response == "@ER OVERTIME" and _can_resend_on_overtime(self._command_code(command)):
                    elapsed = asyncio.get_running_loop().time() - self._last_command_time
                    await asyncio.sleep(max(_OVERTIME_RETRY_DELAY, COMMAND_INTERVAL - elapsed))
                    response = await self._send_command_core(command)

            except OSError as err:
                # Debug only: the caller warns about the failed command.
                _LOGGER.debug(
                    "Error sending command %s to Oppo player at %s: %s: %s",
                    command,
                    self._host,
                    type(err).__name__,
                    str(err) or "no details",
                )
                await self._drop_connection()
                return None

            return response

    async def _send_command_core(self, command: str) -> str | None:
        """Send a single command attempt and read the response."""
        if self._writer is None:
            self._connected = False
            return None

        code = self._command_code(command)
        # Register pending command response before writing to avoid races with
        # fast replies being consumed by the streaming loop.
        use_streaming_response = self.streaming
        pending_response: asyncio.Future[str | None] | None = None
        if use_streaming_response:
            loop = asyncio.get_running_loop()
            pending_response = loop.create_future()
            self._pending_response = pending_response
            self._pending_code = code

        cmd_bytes = self._frame_command(command)
        try:
            self._writer.write(cmd_bytes)
            await self._writer.drain()
            self._last_command_time = asyncio.get_running_loop().time()
        except BaseException as err:
            if self._pending_response is pending_response:
                self._pending_response = None
                self._pending_code = None
            if not use_streaming_response and isinstance(err, asyncio.CancelledError):
                # The command may be sent; its reply would be read as the reply to the next command.
                self._close_connection_now()
            raise

        # If streaming loop is active, use a future that it will complete
        if pending_response is not None:
            return await self._wait_pending_response(pending_response, command)

        # No streaming loop - read directly
        try:
            return await asyncio.wait_for(self._read_response(code), timeout=DEFAULT_TIMEOUT)
        except TimeoutError:
            _LOGGER.debug("Command %s timed out waiting for response", command)
            # A late reply would stay in the buffer and be read as the reply to the next command.
            await self._drop_connection()
            return None
        except asyncio.CancelledError:
            # Same reason as for a timeout; closes without waiting, so the cancel is not delayed.
            self._close_connection_now()
            raise

    async def _wait_pending_response(self, pending_response: asyncio.Future[str | None], command: str) -> str | None:
        """Wait for the streaming loop to complete the reply to ``command``, or return None on a timeout."""
        try:
            return await asyncio.wait_for(pending_response, timeout=DEFAULT_TIMEOUT)
        except TimeoutError:
            # A late reply with a command code is dropped by the code check
            # only while another command waits; with no command waiting it
            # becomes an "unknown" event. A late reply with the same code
            # answers the next command with that code. A late reply
            # without a code (verbose mode 0) can still answer the next
            # command; see match_reply.
            _LOGGER.debug("Command %s timed out waiting for response", command)
            return None
        finally:
            if self._pending_response is pending_response:
                self._pending_response = None
                self._pending_code = None

    async def _read_response(self, expected_code: str) -> str | None:
        """Read frames until the reply to the command with ``expected_code`` comes.

        Skips status updates, replies to other commands and unknown frames.
        Tears down the connection and returns None when the stream ends or
        fails, or when a frame is longer than the stream buffer limit.
        """
        reader = self._reader
        if reader is None:
            return None

        try:
            while True:
                data = await reader.readuntil(b"\r")
                frame = data.decode("latin-1").strip()
                reply = match_reply(frame, expected_code)
                if isinstance(reply, str):
                    _LOGGER.debug("Received response: %s", frame)
                    return reply
                if frame:
                    _LOGGER.debug("Skipping frame while waiting for %s: %s", expected_code, frame)
        except asyncio.LimitOverrunError:
            _LOGGER.warning(_FRAME_TOO_LONG_WARNING, self._host)
        except asyncio.IncompleteReadError, OSError:
            _LOGGER.debug("Connection lost while waiting for %s", expected_code, exc_info=True)
        await self._teardown_connection()
        return None

    @staticmethod
    def _parse_ok_response(response: str | None) -> str | None:
        """Parse an OK response and return the value after @OK."""
        if response is None:
            return None
        if response.startswith("@OK"):
            return response[4:] if len(response) > 4 else ""
        return None

    # --- Power commands ---

    async def power_on(self) -> bool:
        """Turn the player on."""
        response = self._parse_ok_response(await self._send_command("PON"))
        return response == "ON"

    async def power_off(self) -> bool:
        """Turn the player off."""
        response = self._parse_ok_response(await self._send_command("POF"))
        return response == "OFF"

    async def power_toggle(self) -> PowerState:
        """Toggle power."""
        response = self._parse_ok_response(await self._send_command("POW"))
        if response == "ON":
            return PowerState.ON
        if response == "OFF":
            return PowerState.OFF
        return PowerState.UNKNOWN

    # --- Playback commands ---

    async def play_pause_toggle(self, *, playing: bool) -> bool:
        """Toggle Play/Pause playback."""
        response = await self._send_command("PAU" if playing else "PLA")
        return response is not None and "@OK" in response

    async def stop(self) -> bool:
        """Stop playback."""
        response = await self._send_command("STP")
        return response is not None and "@OK" in response

    async def next_track(self) -> bool:
        """Skip to next track/chapter."""
        response = await self._send_command("NXT")
        return response is not None and "@OK" in response

    async def previous_track(self) -> bool:
        """Skip to previous track/chapter."""
        response = await self._send_command("PRE")
        return response is not None and "@OK" in response

    async def fast_forward(self) -> bool:
        """Fast forward."""
        response = await self._send_command("FWD")
        return response is not None and "@OK" in response

    async def fast_reverse(self) -> bool:
        """Fast reverse."""
        response = await self._send_command("REV")
        return response is not None and "@OK" in response

    # --- Volume commands ---

    async def volume_up(self) -> int | None:
        """Increase volume."""
        response = self._parse_ok_response(await self._send_command("VUP"))
        return None if response is None else parse_ascii_int(response, _MAX_VOLUME)

    async def volume_down(self) -> int | None:
        """Decrease volume."""
        response = self._parse_ok_response(await self._send_command("VDN"))
        return None if response is None else parse_ascii_int(response, _MAX_VOLUME)

    async def set_volume(self, volume: int) -> SetReply[int]:
        """Set volume (0-100). The value is the new level, or None on an error reply or a reply without a number."""
        volume = max(0, min(_MAX_VOLUME, volume))
        raw = await self._send_command(f"SVL {volume}")
        if raw is None:
            return SetReply(answered=False, value=None)
        response = self._parse_ok_response(raw)
        value = None if response is None else parse_ascii_int(response, _MAX_VOLUME)
        return SetReply(answered=True, value=value)

    async def mute_toggle(self) -> bool | None:
        """Toggle mute. Returns True if muted, False if unmuted, None on error."""
        response = self._parse_ok_response(await self._send_command("MUT"))
        if response == "MUTE":
            return True
        if response == "UNMUTE":
            return False
        return None

    # --- Navigation commands ---

    async def home(self) -> bool:
        """Go to home menu."""
        response = await self._send_command("HOM")
        return response is not None and "@OK" in response

    async def navigate_up(self) -> bool:
        """Navigate up."""
        response = await self._send_command("NUP")
        return response is not None and "@OK" in response

    async def navigate_down(self) -> bool:
        """Navigate down."""
        response = await self._send_command("NDN")
        return response is not None and "@OK" in response

    async def navigate_left(self) -> bool:
        """Navigate left."""
        response = await self._send_command("NLT")
        return response is not None and "@OK" in response

    async def navigate_right(self) -> bool:
        """Navigate right."""
        response = await self._send_command("NRT")
        return response is not None and "@OK" in response

    async def select(self) -> bool:
        """Select / Enter."""
        response = await self._send_command("SEL")
        return response is not None and "@OK" in response

    async def return_back(self) -> bool:
        """Return / Back."""
        response = await self._send_command("RET")
        return response is not None and "@OK" in response

    async def top_menu(self) -> bool:
        """Show top menu."""
        response = await self._send_command("TTL")
        return response is not None and "@OK" in response

    async def popup_menu(self) -> bool:
        """Show popup menu."""
        response = await self._send_command("MNU")
        return response is not None and "@OK" in response

    # --- Tray ---

    async def eject_toggle(self) -> str | None:
        """Toggle tray open/close. Returns 'OPEN' or 'CLOSE'."""
        return self._parse_ok_response(await self._send_command("EJT"))

    # --- Input source ---

    async def set_input_source(self, source_id: int) -> SetReply[str]:
        """Set input source by numeric id. The value is the raw source reply, or None on an error reply."""
        raw = await self._send_command(f"SIS {source_id}")
        if raw is None:
            return SetReply(answered=False, value=None)
        return SetReply(answered=True, value=self._parse_ok_response(raw))

    async def input_menu(self) -> bool:
        """Press the INPUT key, which opens the input source menu (pre-20X)."""
        response = await self._send_command("SRC")
        return response is not None and "@OK" in response

    # --- Toggles / extras ---

    async def dimmer(self) -> str | None:
        """Cycle front-panel dimmer. Returns 'ON', 'DIM' or 'OFF'."""
        return self._parse_ok_response(await self._send_command("DIM"))

    async def pure_audio_toggle(self) -> str | None:
        """Toggle Pure Audio mode. Returns 'ON' or 'OFF'."""
        return self._parse_ok_response(await self._send_command("PUR"))

    async def info_toggle(self) -> bool:
        """Show/hide on-screen display."""
        response = await self._send_command("OSD")
        return response is not None and "@OK" in response

    async def audio_language_toggle(self) -> bool:
        """Change audio language or channel."""
        response = await self._send_command("AUD")
        return response is not None and "@OK" in response

    async def subtitle_toggle(self) -> bool:
        """Change subtitle language."""
        response = await self._send_command("SUB")
        return response is not None and "@OK" in response

    async def zoom(self) -> str | None:
        """Cycle zoom / aspect ratio. Returns the current zoom value."""
        return self._parse_ok_response(await self._send_command("ZOM"))

    # --- Repeat mode ---

    async def set_repeat_mode(self, mode: RepeatMode) -> RepeatMode:
        """Set repeat mode. Returns the resulting mode reported by the player."""
        arg = _REPEAT_MODE_TO_SRP_ARG.get(mode)
        if arg is None:
            return RepeatMode.UNKNOWN
        response = self._parse_ok_response(await self._send_command(f"SRP {arg}"))
        return _parse_repeat_set_response(response)

    async def query_repeat_mode(self) -> RepeatMode:
        """Query current repeat mode."""
        response = self._parse_ok_response(await self._send_command("QRP"))
        return _parse_repeat_query_response(response)

    # --- Query commands ---

    async def query_power_status(self) -> PowerState:
        """Query power status."""
        response = self._parse_ok_response(await self._send_command("QPW"))
        if response == "ON":
            return PowerState.ON
        if response == "OFF":
            return PowerState.OFF
        return PowerState.UNKNOWN

    async def query_playback_status(self) -> PlaybackStatus:
        """Query current playback status."""
        response = self._parse_ok_response(await self._send_command("QPL"))
        if response is None:
            return PlaybackStatus.UNKNOWN
        return _QPL_REPLY_TO_STATUS.get(response, PlaybackStatus.UNKNOWN)

    async def query_volume(self) -> tuple[int | None, bool]:
        """Query volume. Returns (volume_level, is_muted)."""
        response = self._parse_ok_response(await self._send_command("QVL"))
        if response is None:
            return None, False
        if response == "MUTE":
            return None, True
        return parse_ascii_int(response, _MAX_VOLUME), False

    async def query_disc_type(self) -> DiscType:
        """Query disc type."""
        response = self._parse_ok_response(await self._send_command("QDT"))
        if response is None:
            return DiscType.UNKNOWN
        return _QDT_REPLY_TO_DISC_TYPE.get(response, DiscType.UNKNOWN)

    async def query_input_source(self) -> tuple[InputSource, str | None]:
        """Query current input source. Returns (source_enum, raw_response)."""
        response = self._parse_ok_response(await self._send_command("QIS"))
        if response is None:
            return InputSource.UNKNOWN, None
        return _QIS_REPLY_TO_SOURCE.get(response, InputSource.UNKNOWN), response

    async def query_track_elapsed_time(self) -> int | None:
        """Query track/title elapsed time in seconds."""
        response = self._parse_ok_response(await self._send_command("QTE"))
        return self._parse_time(response)

    async def query_track_remaining_time(self) -> int | None:
        """Query track/title remaining time in seconds."""
        response = self._parse_ok_response(await self._send_command("QTR"))
        return self._parse_time(response)

    async def query_chapter_elapsed_time(self) -> int | None:
        """Query chapter elapsed time in seconds."""
        response = self._parse_ok_response(await self._send_command("QCE"))
        return self._parse_time(response)

    async def query_chapter_remaining_time(self) -> int | None:
        """Query chapter remaining time in seconds."""
        response = self._parse_ok_response(await self._send_command("QCR"))
        return self._parse_time(response)

    async def query_total_elapsed_time(self) -> int | None:
        """Query total elapsed time in seconds."""
        response = self._parse_ok_response(await self._send_command("QEL"))
        return self._parse_time(response)

    async def query_total_remaining_time(self) -> int | None:
        """Query total remaining time in seconds."""
        response = self._parse_ok_response(await self._send_command("QRE"))
        return self._parse_time(response)

    async def query_track_name(self) -> str | None:
        """Query track name."""
        return self._parse_ok_response(await self._send_command("QTN"))

    async def query_track_album(self) -> str | None:
        """Query track album."""
        return self._parse_ok_response(await self._send_command("QTA"))

    async def query_track_performer(self) -> str | None:
        """Query track performer."""
        return self._parse_ok_response(await self._send_command("QTP"))

    async def query_audio_type(self) -> str | None:
        """Query audio type."""
        return self._parse_ok_response(await self._send_command("QAT"))

    async def query_subtitle_type(self) -> str | None:
        """Query subtitle type."""
        return self._parse_ok_response(await self._send_command("QST"))

    async def query_aspect_ratio(self) -> str | None:
        """Query aspect ratio. Returns lowercase code matching streaming UAR."""
        response = self._parse_ok_response(await self._send_command("QAR"))
        return response.lower() if response else response

    async def query_three_d_status(self) -> str | None:
        """Query 3D status. Returns ``'3d'`` or ``'2d'``."""
        response = self._parse_ok_response(await self._send_command("Q3D"))
        if response is None:
            return None
        return "3d" if response.upper() == "3D" else "2d"

    async def query_hdmi_resolution(self) -> str | None:
        """Query the current HDMI output resolution."""
        return self._parse_ok_response(await self._send_command("QHD"))

    async def query_hdr_status(self) -> str | None:
        """Query HDR status. Returns ``'hdr10'``, ``'sdr'``, ``'dolby_vision'`` or ``None``."""
        response = self._parse_ok_response(await self._send_command("QHS"))
        if response is None:
            return None
        return _HDR_RESPONSE_TO_VALUE.get(response.upper())

    # --- Verbose mode ---

    async def set_verbose_mode(self, mode: int) -> bool:
        """Set verbose mode (0=off, 2=unsolicited updates, 3=detailed).

        Caller is responsible for only invoking this while the player is on:
        ``SVM`` produces no response from a powered-off player, and ``QVM``
        cannot be trusted to report the current mode either (it returns 0 even
        when the player has retained 3 across the power cycle).
        """
        response = self._parse_ok_response(await self._send_command(f"SVM {mode}"))
        return response is not None

    # --- Streaming updates ---
    #
    # start_streaming/stop_streaming/_enqueue_streaming_event/
    # _dispatch_streaming_events are inherited from StreamingTcpClient; only
    # the reader loop below (parsing this protocol's own frame format) and the
    # pending-reply hooks after it are specific to Oppo.
    #
    # The caller is responsible for enabling verbose mode (``SVM 3``)
    # separately when the player is known to be on - sending it to a powered
    # off player gets no response and the player's verbose mode query is
    # unreliable across power cycles.

    @override
    async def _streaming_loop(self) -> None:
        """Background loop reading streaming events from the player."""
        # The stream of the connection this reader started on.
        reader = self._reader
        try:
            while reader is not None and self._connected:
                data = await self._read_streaming_frame(reader)
                if data is None or not self._is_current_reader():
                    break

                # Per-frame parse errors must not tear down the socket - they
                # affect a single message at most. Log and keep reading.
                try:
                    self._handle_streaming_frame(data)
                except Exception:
                    _LOGGER.exception("Error parsing streaming frame")
        finally:
            # A pending command of a newer reader is left alone.
            if self._is_current_reader():
                self._end_pending_response()
            await self._finalize_streaming_loop()

    async def _read_streaming_frame(self, reader: asyncio.StreamReader) -> bytes | None:
        """Read one frame, or mark the connection as lost and return None when the read fails."""
        try:
            return await reader.readuntil(b"\r")
        except asyncio.LimitOverrunError:
            _LOGGER.warning(_FRAME_TOO_LONG_WARNING, self._host)
        except asyncio.IncompleteReadError, OSError:
            _LOGGER.debug("Streaming connection lost")
        self._mark_connection_lost()
        return None

    def _handle_streaming_frame(self, data: bytes) -> None:
        """Complete the pending command with the frame, or queue it as a streaming event."""
        frame = data.decode("latin-1").strip()
        if not frame:
            return
        _LOGGER.debug("Received frame: %s", frame)

        # Check if this is a command response (for pending commands)
        if self._try_complete_pending_response(frame):
            return

        event = self._parse_streaming_frame(frame)
        if event:
            self._enqueue_streaming_event(event)

    def _end_pending_response(self) -> None:
        """Clear the pending command reply and complete it with None, so the command ends at once."""
        pending = self._pending_response
        self._pending_response = None
        self._pending_code = None
        if pending is not None and not pending.done():
            with contextlib.suppress(asyncio.InvalidStateError):
                pending.set_result(None)

    @override
    def _clear_unstarted_reader_state(self) -> None:
        """End a command that waits for a reply from the reader that never ran."""
        self._end_pending_response()

    def _try_complete_pending_response(self, frame: str) -> bool:
        """Handle a frame through command-response dispatch.

        Returns True when the frame is consumed by command-response handling
        (including accepted responses and ignored mismatched command responses).
        Returns False when the frame is not a command response for this handler
        and should be processed by streaming-event parsing.
        """
        pending = self._pending_response
        # _pending_code is set and cleared together with _pending_response.
        expected_code = self._pending_code
        if pending is None or pending.done() or expected_code is None:
            return False

        reply = match_reply(frame, expected_code)
        if reply is None:
            return False
        if reply is False:
            _LOGGER.debug("Skipping frame while waiting for %s: %s", expected_code, frame)
            return True
        with contextlib.suppress(asyncio.InvalidStateError):
            pending.set_result(reply)
        return True

    def _parse_streaming_frame(self, frame: str) -> tuple[str, str] | None:
        """Parse a streaming frame into an event tuple.

        Returns a tuple like ('power', 'on'), ('playback', 'play'), etc.
        Returns None if the frame is not a recognized streaming event.
        """
        if len(frame) < 6 or frame[0] != "@" or frame[4] != " ":
            return None

        code = frame[1:4]
        value = frame[5:]

        if (name := _PLAIN_VALUE_EVENTS.get(code)) is not None:
            return name, value

        if code == "UPW":
            state = "on" if value == "1" else "off"
            return "power", state

        if code == "UPL":
            status = self._parse_streaming_playback(value)
            return "playback", status

        if code == "UVL":
            return self._parse_streaming_volume(value)

        if code == "UDT":
            disc_type = self._parse_streaming_disc_type(value)
            return "disc_type", disc_type

        if code == "U3D":
            return "three_d", "3d" if value == "3D" else "2d"

        return "unknown", f"{code} {value}"

    @staticmethod
    def _parse_streaming_volume(value: str) -> tuple[str, str]:
        """Parse a streaming volume update value."""
        if value == "MUT":
            return "volume", "mute"
        # "095" gives "95". Text that is not a volume in 0..100 is an
        # unknown event, so it is never read as a volume level.
        level = parse_ascii_int(value, _MAX_VOLUME)
        if level is None:
            return "unknown", f"UVL {value}"
        return "volume", str(level)

    @staticmethod
    def _parse_streaming_playback(value: str) -> str:
        """Parse a streaming playback status update value."""
        status = _UPL_VALUE_TO_STATUS.get(value)
        if status is not None:
            return status
        if value.startswith("FFW"):
            return "fast_forward"
        if value.startswith(("FRV", "FRE")):
            return "fast_rewind"
        if value.startswith("SFW"):
            return "slow_forward"
        if value.startswith(("SRV", "SRE")):
            return "slow_rewind"
        if value in ("STPF", "STPR"):
            return "step"
        return "unknown"

    @staticmethod
    def _parse_streaming_disc_type(value: str) -> str:
        """Parse a streaming disc type update value (4-char codes)."""
        return _UDT_VALUE_TO_DISC_TYPE.get(value, DiscType.UNKNOWN.value)

    @staticmethod
    def _parse_time(response: str | None) -> int | None:
        """Parse a time response (HH:MM:SS) into total seconds."""
        if response is None:
            return None
        parts = response.split(":")
        if len(parts) != 3:
            return None
        hours = parse_ascii_int(parts[0], 99)
        minutes = parse_ascii_int(parts[1], 59)
        seconds = parse_ascii_int(parts[2], 59)
        if hours is None or minutes is None or seconds is None:
            return None
        return hours * 3600 + minutes * 60 + seconds

    def _frame_command(self, command: str) -> bytes:
        """Frame a bare command code for the wire.

        UDP-20X players use ``#<CODE>\\r``; pre-20X players (BDP-83/9X/10X) use
        the IP ``REMOTE <CODE>`` form (no ``#``, no trailing CR).
        """
        if self._use_remote_framing:
            return f"REMOTE {command}".encode("ascii")
        return f"#{command}\r".encode("ascii")

    @staticmethod
    def _command_code(command: str) -> str:
        """Extract command code from 'CMD' or 'CMD args'."""
        return command.split(" ", 1)[0].strip().upper()

"""Client for the pre-20X players' proprietary HTTP JSON control API.

Reverse-engineered from the decompiled OPPO "BDP-10x MediaControl" Android
app: a small HTTP JSON API on TCP port 436, entirely separate from the
RS-232-over-IP text protocol already spoken by ``OppoClient``. Confirmed on
BDP-103/105; expected on BDP-83/93/95, not tested there.
``GET /getmusicplayinfo`` is the one endpoint used here - it
returns an ``id3info`` object (title/album/artist/genre/year) for whatever is
currently playing, which fills the same hole UDP-20X already covers via its
own telnet ``QTN``/``QTA``/``QTP`` queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from typing import TYPE_CHECKING

import aiohttp
from yarl import URL

from homeassistant.helpers.aiohttp_client import async_get_clientsession

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)

_HTTP_METADATA_PORT = 436
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=3)


@dataclass(frozen=True)
class OppoHttpMusicInfo:
    """Track metadata parsed from a ``/getmusicplayinfo`` response."""

    title: str | None
    album: str | None
    artist: str | None


class HttpQueryError(Enum):
    """Result of a query that got no HTTP reply."""

    NO_REPLY = "no_reply"


async def query_music_play_info(hass: HomeAssistant, host: str) -> OppoHttpMusicInfo | HttpQueryError | None:
    """Query the player's HTTP-436 JSON API for the currently playing track.

    Does not raise for a network error, a timeout or a body that is not
    JSON - firmware support for this endpoint is only confirmed on
    BDP-103/105, so a player that doesn't implement it must fail silently
    rather than break the snapshot rebuild. Other errors are not caught.

    Returns ``HttpQueryError.NO_REPLY`` when no HTTP reply came (timeout,
    connection refused or another network error), so the caller can stop
    asking a player without this API. Returns None when a reply came that
    holds no track metadata (malformed JSON, unexpected JSON shape), and for
    a host that is not valid in a URL, where no request is sent.
    """
    session = async_get_clientsession(hass)
    try:
        # URL.build puts an IPv6 host in brackets.
        url = URL.build(scheme="http", host=host, port=_HTTP_METADATA_PORT, path="/getmusicplayinfo")
    except ValueError:
        _LOGGER.debug("Invalid host for the HTTP API: %r", host, exc_info=True)
        return None
    try:
        async with session.get(url, timeout=_REQUEST_TIMEOUT) as response:
            payload = await response.json(content_type=None)
    except aiohttp.ClientError, TimeoutError:
        _LOGGER.debug("Failed to query %s", url, exc_info=True)
        return HttpQueryError.NO_REPLY
    except ValueError:
        _LOGGER.debug("Reply from %s is not JSON", url, exc_info=True)
        return None
    return parse_music_play_info(payload)


def _str_or_none(value: object) -> str | None:
    """Return ``value`` when it is a non-empty string, else None."""
    return value if isinstance(value, str) and value else None


def parse_music_play_info(payload: object) -> OppoHttpMusicInfo | None:
    """Parse a decoded ``/getmusicplayinfo`` JSON body.

    Returns None when the body is not an object or has no ``id3info``
    object. Values that are not strings are treated as missing.
    """
    if not isinstance(payload, dict):
        return None
    id3info = payload.get("id3info")
    if not isinstance(id3info, dict):
        return None

    playinfo = payload.get("playinfo")
    dlna_filename: str | None = None
    file_path: str | None = None
    if isinstance(playinfo, dict):
        dlna_filename = _str_or_none(playinfo.get("dlna_filename"))
        file_path = _str_or_none(playinfo.get("file_path"))

    return OppoHttpMusicInfo(
        title=_str_or_none(id3info.get("title")) or dlna_filename or _filename_from_path(file_path),
        album=_str_or_none(id3info.get("album")),
        artist=_str_or_none(id3info.get("artist")),
    )


def _filename_from_path(path: str | None) -> str | None:
    """Return the filename component of a player-side file path, or None.

    Untagged local files have no ``id3info.title`` - the official app falls
    back to the filename in that case (``getFileNameFromPath``: everything
    after the last ``/``), so we do the same rather than showing nothing.
    """
    if not path:
        return None
    return path.rsplit("/", 1)[-1] or None

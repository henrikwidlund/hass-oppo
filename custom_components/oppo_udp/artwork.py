"""Album artwork fetching via MusicBrainz and Cover Art Archive."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import re
import time
from typing import TYPE_CHECKING
import urllib.parse

import aiohttp

from homeassistant.core import callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.loader import IntegrationNotLoaded, async_get_loaded_integration
from homeassistant.util.hass_dict import HassKey

from .const import DOMAIN
from .parse_util import parse_ascii_int

if TYPE_CHECKING:
    from collections.abc import Iterable

    from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)

# The service names in log messages.
_MUSICBRAINZ = "MusicBrainz"
_COVER_ART_ARCHIVE = "Cover Art Archive"
# Log message of a request that raised: service, URL, error text.
_REQUEST_FAILED = "%s request failed: %s: %s"
_MB_BASE = "https://musicbrainz.org/ws/2"
_CAA_BASE = "https://coverartarchive.org/release"
# A found cover or a real "no match" (HTTP 200 with no usable release).
_CACHE_TTL = 10800.0  # 3 hours
# A network error, a timeout or an HTTP error. Short, so a lookup that failed
# is tried again soon, but a track that repeats does not send a request to a
# failing server each time.
_ERROR_CACHE_TTL = 300.0  # 5 minutes
# Lookups kept in the cache. When it is full, expired entries are removed
# first, then the oldest ones.
_CACHE_MAX_ENTRIES = 256
# Releases checked for a cover per lookup. Each check is one request to the
# Cover Art Archive.
_MAX_RELEASES_CHECKED = 5
_MB_RATE_LIMIT = 1.0  # MusicBrainz requires ≤ 1 req/sec
_SCORE_THRESHOLD = 80
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=10)
# MusicBrainz ids are UUIDs. Only these go into a Cover Art Archive URL path.
_RELEASE_ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.ASCII | re.IGNORECASE)

DATA_ARTWORK: HassKey[_SharedArtwork] = HassKey(f"{DOMAIN}_artwork")


_LUCENE_SPECIALS = str.maketrans({c: f"\\{c}" for c in r'+-&|!(){}[]^"~*?:\/'})


def _lucene_clause(element: str, value: str) -> str | None:
    """Build a Lucene field clause, handling the Oppo player's trailing * truncation.

    Returns None when the value has no letter or digit, for example "*", "-"
    or "!!!", so no request is sent for it. "1989" gives a clause.

    Values are lowercased throughout: Lucene matching is case-insensitive for
    analyzed fields, and lowercase keeps a truncated AND/OR/NOT from being read
    as a boolean operator in a bare-term query. Every * in the text is escaped;
    only the truncation marker becomes a wildcard.

    The player appends * when a field is truncated at a fixed buffer boundary:
      - " *" (space before *): truncation fell on a word boundary; all captured
        words are whole tokens → exact phrase query.
      - "word*" (no space): the last captured word is partial. Quote the whole
        leading words and match the partial word with a wildcard, grouped so the
        field applies to both: release:("northern" AND lig*). This keeps the
        leading words field-scoped and required (bare trailing terms leak to the
        default field and let unrelated releases outrank the real one).
        Lucene does not split a wildcard term into tokens, so the wildcard is
        only the last run of letters and digits in the partial word: "rock'n*"
        gives release:("rock'" AND n*), and "lights-*" gives release:lights*.
        The text before that run goes into the phrase. A partial word with no
        letter or digit, as in "lights -*", is dropped.
    """
    value = value.strip().lower()
    truncated = value.endswith("*")
    core = value[:-1] if truncated else value
    whole_words = not truncated or core.endswith(" ")
    core = core.strip()
    if not any(c.isalnum() for c in core):
        return None
    if whole_words:
        return f'{element}:"{core.translate(_LUCENE_SPECIALS)}"'
    prefix, _, tail = core.rpartition(" ")
    end = len(tail)
    while end and not tail[end - 1].isalnum():
        end -= 1
    if not end:
        # The core has a letter or digit, so the prefix has one.
        return f'{element}:"{prefix.rstrip().translate(_LUCENE_SPECIALS)}"'
    start = end
    while start and tail[start - 1].isalnum():
        start -= 1
    # Letters and digits need no escape.
    wildcard = f"{tail[start:end]}*"
    head = f"{prefix} {tail[:start]}".strip()
    if any(c.isalnum() for c in head):
        return f'{element}:("{head.translate(_LUCENE_SPECIALS)}" AND {wildcard})'
    return f"{element}:{wildcard}"


def _strip_artist_prefix(artist: str, album: str) -> str:
    """Remove a leading "ARTIST   " from the album field.

    The Oppo player sometimes packs artist and album into the album field,
    separated by three spaces. The artist is compared with casefold, so the
    text of each side is compared, not its length.
    """
    head, sep, rest = album.partition("   ")
    if sep and head.casefold() == artist.casefold():
        return rest
    return album


def _error_text(err: Exception) -> str:
    """Return the type and the text of an error for a log message."""
    # A bare TimeoutError has no text.
    return f"{type(err).__name__}: {str(err) or 'no details'}"


def _user_agent(hass: HomeAssistant) -> str:
    """Return the User-Agent that MusicBrainz asks for: app/version and a contact URL.

    Reads the manifest that Home Assistant has already loaded, so this does no I/O.
    """
    try:
        integration = async_get_loaded_integration(hass, DOMAIN)
    except IntegrationNotLoaded:
        return "hass-oppo"
    agent = f"hass-oppo/{integration.version}" if integration.version else "hass-oppo"
    if integration.documentation:
        agent = f"{agent} ( {integration.documentation} )"
    return agent


class AlbumArtworkService:
    """Fetch album cover URLs from MusicBrainz + Cover Art Archive.

    One instance serves all players of a Home Assistant instance (see
    ``async_acquire_artwork_service``), so the MusicBrainz rate limit holds
    across players.
    """

    def __init__(self, hass: HomeAssistant, user_agent: str) -> None:
        self._hass = hass
        self._headers = {"User-Agent": user_agent}
        # Insertion order is the age of an entry: the first entry is the oldest.
        self._cache: dict[tuple[str | None, ...], tuple[str | None, float]] = {}
        self._lock = asyncio.Lock()
        self._last_mb_request: float = 0.0
        # The services whose failed request was logged as a warning. A good
        # request to a service removes it.
        self._failed_services: set[str] = set()

    async def get_cover_url(
        self,
        artist: str,
        album: str | None,
        track: str | None,
    ) -> str | None:
        """Return a cover art URL, or None if not found/available."""
        if not artist or (not album and not track):
            return None

        if album:
            album = _strip_artist_prefix(artist, album)

        if not album and not track:
            return None

        cache_key: tuple[str | None, ...] = (artist, album) if album else (artist, None, track)
        if (cached := self._cached(cache_key)) is not None:
            return cached[0]

        async with self._lock:
            if (cached := self._cached(cache_key)) is not None:
                return cached[0]

            result, definitive = await self._fetch(artist, album, track)
            self._store(cache_key, result, _CACHE_TTL if definitive else _ERROR_CACHE_TTL)
            return result

    def _cached(self, key: tuple[str | None, ...]) -> tuple[str | None, float] | None:
        """Return the ``(url, expires)`` entry for a key that has not expired, else None."""
        entry = self._cache.get(key)
        if entry is None or time.monotonic() >= entry[1]:
            return None
        return entry

    def _store(self, key: tuple[str | None, ...], url: str | None, ttl: float) -> None:
        """Store a result; when the cache is full, remove expired entries, then the oldest."""
        cache = self._cache
        cache.pop(key, None)
        if len(cache) >= _CACHE_MAX_ENTRIES:
            now = time.monotonic()
            for expired in [k for k, (_, expires) in cache.items() if expires <= now]:
                del cache[expired]
            while len(cache) >= _CACHE_MAX_ENTRIES:
                del cache[next(iter(cache))]
        cache[key] = (url, time.monotonic() + ttl)

    async def _rate_limit_mb(self) -> None:
        elapsed = time.monotonic() - self._last_mb_request
        if elapsed < _MB_RATE_LIMIT:
            await asyncio.sleep(_MB_RATE_LIMIT - elapsed)
        self._last_mb_request = time.monotonic()

    async def _fetch(
        self,
        artist: str,
        album: str | None,
        track: str | None,
    ) -> tuple[str | None, bool]:
        """Return the cover URL and whether the result is definitive.

        The result is not definitive when a request failed and no cover was found.
        """
        session = async_get_clientsession(self._hass)
        release_ids = await self._get_release_ids(session, artist, album, track)
        if release_ids is None:
            return None, False
        _LOGGER.debug(
            "Artwork lookup: artist=%r album=%r track=%r → %d release(s): %s",
            artist,
            album,
            track,
            len(release_ids),
            release_ids,
        )
        definitive = True
        for release_id in release_ids:
            found = await self._check_cover_art(session, release_id)
            _LOGGER.debug("Artwork check release %s → %s", release_id, found)
            if found:
                return f"{_CAA_BASE}/{release_id}/front-500", True
            if found is None:
                definitive = False
        _LOGGER.debug("No cover found for artist=%r album=%r track=%r", artist, album, track)
        return None, definitive

    async def _get_release_ids(
        self,
        session: aiohttp.ClientSession,
        artist: str,
        album: str | None,
        track: str | None,
    ) -> list[str] | None:
        """Return up to ``_MAX_RELEASES_CHECKED`` release ids, best match first.

        Returns None on an error, also for a reply that does not have the
        expected shape.
        """
        artist_clause = _lucene_clause("artist", artist)
        if album:
            album_clause = _lucene_clause("release", album)
            if artist_clause is None or album_clause is None:
                return []
            releases = await self._search(session, "release", f"{artist_clause} AND {album_clause}")
            return None if releases is None else _best_release_ids(releases)

        if track is None:
            return []
        track_clause = _lucene_clause("recording", track)
        if artist_clause is None or track_clause is None:
            return []
        recordings = await self._search(session, "recording", f"{artist_clause} AND {track_clause}")
        return None if recordings is None else _best_release_ids(recordings)

    async def _search(self, session: aiohttp.ClientSession, entity: str, query: str) -> list[_SearchItem] | None:
        """Search MusicBrainz for ``entity`` items ("release" or "recording").

        Returns the items, or None on an error or a reply that does not have
        the expected shape.
        """
        url = f"{_MB_BASE}/{entity}/?query={urllib.parse.quote(query)}&fmt=json"
        body = await self._mb_get(session, url)
        if body is None:
            return None
        items = _search_items(body, f"{entity}s")
        if items is None:
            _LOGGER.warning("MusicBrainz returned a reply of an unexpected shape for %s", url)
        return items

    async def _mb_get(self, session: aiohttp.ClientSession, url: str) -> object:
        """Return the JSON body of an HTTP 200 reply, or None on any error."""
        await self._rate_limit_mb()
        try:
            async with session.get(url, headers=self._headers, timeout=_REQUEST_TIMEOUT) as resp:
                if resp.status == 200:
                    result: object = await resp.json()
                    self._failed_services.discard(_MUSICBRAINZ)
                    return result
                _LOGGER.warning("MusicBrainz returned %s for %s", resp.status, url)
                return None
        except Exception as err:
            level = self._failure_log_level(_MUSICBRAINZ)
            _LOGGER.log(level, _REQUEST_FAILED, _MUSICBRAINZ, url, _error_text(err), exc_info=level == logging.DEBUG)
            return None

    def _failure_log_level(self, service: str) -> int:
        """Return the log level for a request to ``service`` that raised.

        The first failure of an outage is a warning. The later ones log at
        debug, where the caller adds the traceback. Each service has its own
        outage. It ends with the next good request: a MusicBrainz reply with
        HTTP 200 and a JSON body, or any reply of the Cover Art Archive.
        """
        if service in self._failed_services:
            return logging.DEBUG
        self._failed_services.add(service)
        return logging.WARNING

    async def _check_cover_art(self, session: aiohttp.ClientSession, release_id: str) -> bool | None:
        """Return True when the release has a front cover, False on HTTP 404, None on an error.

        Sends HEAD, so no image is downloaded.
        """
        url = f"{_CAA_BASE}/{release_id}/front-500"
        try:
            async with session.head(
                url,
                headers=self._headers,
                timeout=_REQUEST_TIMEOUT,
                allow_redirects=True,
            ) as resp:
                self._failed_services.discard(_COVER_ART_ARCHIVE)
                if resp.ok:
                    return True
                if resp.status == 404:
                    return False
                _LOGGER.debug("Cover Art Archive returned %s for release %s", resp.status, release_id)
                return None
        except Exception as err:
            level = self._failure_log_level(_COVER_ART_ARCHIVE)
            _LOGGER.log(
                level, _REQUEST_FAILED, _COVER_ART_ARCHIVE, url, _error_text(err), exc_info=level == logging.DEBUG
            )
            return None


@dataclass(slots=True, frozen=True)
class _SearchItem:
    """A checked item of a search reply: its score and the ids of its releases."""

    score: int
    release_ids: tuple[str, ...]


def _search_items(body: object, key: str) -> list[_SearchItem] | None:
    """Return the checked items under ``key`` of a search reply, or None when the reply has an unexpected shape.

    This is the only place that reads the JSON of a search reply. ``key`` is
    "releases" or "recordings". Each item must be an object with a ``score``
    from 0 to 100: an integer (not a bool), or a string of ASCII digits, as
    in the examples of the MusicBrainz search docs. A release must have a
    string ``id``, which becomes its one release id. A recording may have
    ``releases``; when present, it must be a list of objects with a string
    ``id``.
    """
    fields = _as_object(body)
    if fields is None:
        return None
    items = fields.get(key)
    if not isinstance(items, list):
        return None
    is_release = key == "releases"
    result: list[_SearchItem] = []
    for item in items:
        if (checked := _search_item(item, is_release=is_release)) is None:
            return None
        result.append(checked)
    return result


def _as_object(value: object) -> dict[str, object] | None:
    """Return ``value`` as a JSON object, or None when it is not one."""
    return value if isinstance(value, dict) else None


def _search_item(item: object, *, is_release: bool) -> _SearchItem | None:
    """Return one checked item of a search reply, or None when it has an unexpected shape."""
    fields = _as_object(item)
    if fields is None or (score := _search_score(fields.get("score"))) is None:
        return None
    if is_release:
        release_id = fields.get("id")
        return _SearchItem(score, (release_id,)) if isinstance(release_id, str) else None
    if "releases" not in fields:
        return _SearchItem(score, ())
    release_ids = _release_ids(fields["releases"])
    return None if release_ids is None else _SearchItem(score, release_ids)


def _search_score(score: object) -> int | None:
    """Return the score of a search item, or None when it is not a score from 0 to 100."""
    if isinstance(score, str):
        return parse_ascii_int(score, 100)
    if type(score) is int and 0 <= score <= 100:
        return score
    return None


def _release_ids(releases: object) -> tuple[str, ...] | None:
    """Return the ids of the releases of a recording, or None when the list has an unexpected shape."""
    if not isinstance(releases, list):
        return None
    release_ids: list[str] = []
    for rel in releases:
        fields = _as_object(rel)
        if fields is None or not isinstance(rel_id := fields.get("id"), str):
            return None
        release_ids.append(rel_id)
    return tuple(release_ids)


def _best_release_ids(items: list[_SearchItem]) -> list[str]:
    """Return the release ids of the items above the score threshold, best score first."""
    return _top_release_ids(
        release_id
        for item in sorted(items, key=lambda item: item.score, reverse=True)
        if item.score > _SCORE_THRESHOLD
        for release_id in item.release_ids
    )


def _top_release_ids(ids: Iterable[str]) -> list[str]:
    """Return the first ``_MAX_RELEASES_CHECKED`` distinct, UUID-shaped ids, in order.

    The ids are given in lower case, so an id in another case is the same id
    and the Cover Art Archive path uses one form.
    """
    result: list[str] = []
    for release_id in ids:
        if _RELEASE_ID_RE.fullmatch(release_id) and (lower := release_id.lower()) not in result:
            result.append(lower)
            if len(result) == _MAX_RELEASES_CHECKED:
                break
    return result


@dataclass(slots=True)
class _SharedArtwork:
    """The shared service and the config entries that use it."""

    service: AlbumArtworkService
    entry_ids: set[str] = field(default_factory=set[str])


@callback
def async_acquire_artwork_service(hass: HomeAssistant, entry_id: str) -> AlbumArtworkService:
    """Return the service shared by all config entries, and record that ``entry_id`` uses it."""
    shared = hass.data.get(DATA_ARTWORK)
    if shared is None:
        shared = hass.data[DATA_ARTWORK] = _SharedArtwork(AlbumArtworkService(hass, _user_agent(hass)))
    shared.entry_ids.add(entry_id)
    return shared.service


@callback
def async_release_artwork_service(hass: HomeAssistant, entry_id: str) -> None:
    """Record that ``entry_id`` no longer uses the service; drop it after the last entry."""
    shared = hass.data.get(DATA_ARTWORK)
    if shared is None:
        return
    shared.entry_ids.discard(entry_id)
    if not shared.entry_ids:
        del hass.data[DATA_ARTWORK]


@callback
def async_get_artwork_service(hass: HomeAssistant) -> AlbumArtworkService | None:
    """Return the shared service, or None when no config entry has acquired it."""
    shared = hass.data.get(DATA_ARTWORK)
    return shared.service if shared is not None else None

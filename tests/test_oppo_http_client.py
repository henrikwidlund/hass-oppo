"""Tests for the HTTP-436 music info client."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, cast

import aiohttp
from custom_components.oppo_udp import oppo_http_client
from custom_components.oppo_udp.oppo_http_client import (
    HttpQueryError,
    OppoHttpMusicInfo,
    parse_music_play_info,
    query_music_play_info,
)
from hypothesis import given, strategies as st
import pytest

if TYPE_CHECKING:
    from yarl import URL

    from homeassistant.core import HomeAssistant

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=10),
    lambda children: st.lists(children, max_size=3) | st.dictionaries(st.text(max_size=10), children, max_size=3),
    max_leaves=10,
)
KEYS = st.sampled_from(["title", "album", "artist", "dlna_filename", "file_path", "id3info", "playinfo"])
# JSON objects that use the known keys, so the parser goes past the first checks.
PAYLOADS = st.dictionaries(
    st.sampled_from(["id3info", "playinfo"]),
    st.dictionaries(KEYS, JSON, max_size=5) | JSON,
    max_size=2,
)


@given(st.one_of(JSON, PAYLOADS))
def test_parse_never_raises(payload: object) -> None:
    """Any JSON value gives None or info with string fields."""
    info = parse_music_play_info(payload)
    if info is not None:
        for value in (info.title, info.album, info.artist):
            assert value is None or (isinstance(value, str) and value)


@pytest.mark.parametrize(
    ("payload", "info"),
    [
        ([], None),
        ("x", None),
        (3, None),
        ({}, None),
        ({"id3info": []}, None),
        (
            {"id3info": {"title": "T", "album": "A", "artist": "R"}},
            OppoHttpMusicInfo(title="T", album="A", artist="R"),
        ),
        (
            {"id3info": {"title": 5, "album": ["A"], "artist": None}},
            OppoHttpMusicInfo(title=None, album=None, artist=None),
        ),
        (
            {"id3info": {}, "playinfo": {"dlna_filename": "song.flac"}},
            OppoHttpMusicInfo(title="song.flac", album=None, artist=None),
        ),
        (
            {"id3info": {}, "playinfo": {"file_path": "/mnt/usb/song.flac"}},
            OppoHttpMusicInfo(title="song.flac", album=None, artist=None),
        ),
        (
            {"id3info": {}, "playinfo": {"file_path": 7}},
            OppoHttpMusicInfo(title=None, album=None, artist=None),
        ),
    ],
)
def test_parse_cases(payload: object, info: OppoHttpMusicInfo | None) -> None:
    """Known bodies parse; values that are not strings are missing."""
    assert parse_music_play_info(payload) == info


class FakeResponse:
    """Response that returns a fixed JSON body."""

    def __init__(self, payload: object) -> None:
        """Keep the body."""
        self._payload = payload

    async def __aenter__(self) -> Self:
        """Return the response."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Do nothing."""

    async def json(self, content_type: str | None = None) -> object:
        """Return the body, or raise it when it is an error."""
        del content_type
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Session that records the requested URLs."""

    def __init__(self, payload: object, get_error: Exception | None = None) -> None:
        """Keep the body to return and the error for ``get`` to raise."""
        self.payload = payload
        self.get_error = get_error
        self.urls: list[URL] = []

    def get(self, url: URL, **kwargs: Any) -> FakeResponse:
        """Record the URL and return the response, or raise ``get_error``."""
        del kwargs
        self.urls.append(url)
        if self.get_error is not None:
            raise self.get_error
        return FakeResponse(self.payload)


def use_session(monkeypatch: pytest.MonkeyPatch, session: FakeSession) -> None:
    """Make the client use the fake session."""

    def get_session(hass: HomeAssistant) -> FakeSession:
        del hass
        return session

    monkeypatch.setattr(oppo_http_client, "async_get_clientsession", get_session)


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("192.0.2.1", "http://192.0.2.1:436/getmusicplayinfo"),
        ("2001:db8::1", "http://[2001:db8::1]:436/getmusicplayinfo"),
    ],
)
async def test_query_url(monkeypatch: pytest.MonkeyPatch, host: str, url: str) -> None:
    """The request URL puts an IPv6 host in brackets."""
    session = FakeSession(["not", "an", "object"])
    use_session(monkeypatch, session)
    assert await query_music_play_info(cast("HomeAssistant", object()), host) is None
    assert [str(u) for u in session.urls] == [url]


async def test_query_invalid_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host that is not valid in a URL gives None without a request."""
    session = FakeSession({})
    use_session(monkeypatch, session)
    assert await query_music_play_info(cast("HomeAssistant", object()), "a/b") is None
    assert session.urls == []


GOOD_PAYLOAD = {"id3info": {"title": "T", "album": "A", "artist": "R"}}


async def test_query_returns_info(monkeypatch: pytest.MonkeyPatch) -> None:
    """A good body gives the music info."""
    use_session(monkeypatch, FakeSession(GOOD_PAYLOAD))
    info = await query_music_play_info(cast("HomeAssistant", object()), "192.0.2.1")
    assert info == OppoHttpMusicInfo(title="T", album="A", artist="R")


@pytest.mark.parametrize(
    "session",
    [
        FakeSession(GOOD_PAYLOAD, get_error=aiohttp.ClientError()),
        FakeSession(GOOD_PAYLOAD, get_error=TimeoutError()),
    ],
    ids=["client_error", "timeout"],
)
async def test_query_without_reply_gives_no_reply(monkeypatch: pytest.MonkeyPatch, session: FakeSession) -> None:
    """A request that gets no HTTP reply gives the NO_REPLY result."""
    use_session(monkeypatch, session)
    assert await query_music_play_info(cast("HomeAssistant", object()), "192.0.2.1") is HttpQueryError.NO_REPLY
    assert len(session.urls) == 1


async def test_query_bad_json_gives_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reply whose body is not JSON gives None: the player answered, so it is not NO_REPLY."""
    session = FakeSession(ValueError("not JSON"))
    use_session(monkeypatch, session)
    assert await query_music_play_info(cast("HomeAssistant", object()), "192.0.2.1") is None
    assert len(session.urls) == 1

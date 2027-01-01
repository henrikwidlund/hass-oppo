"""Tests for the album artwork lookup."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
from types import SimpleNamespace, TracebackType
from typing import TYPE_CHECKING, Any, Self, override
import urllib.parse

import custom_components.oppo_udp as integration
from custom_components.oppo_udp import artwork
from custom_components.oppo_udp.artwork import (
    AlbumArtworkService,
    _best_release_ids,
    _lucene_clause,
    _search_items,
    _strip_artist_prefix,
    async_acquire_artwork_service,
    async_get_artwork_service,
    async_release_artwork_service,
)
from custom_components.oppo_udp.const import MODEL_BDP10X, MODEL_MAGNETAR
from custom_components.oppo_udp.magnetar_client import MagnetarPlayState
from custom_components.oppo_udp.media_player import MagnetarMediaPlayer, OppoUDPMediaPlayer, _ArtworkFetcher, _Snapshot
from custom_components.oppo_udp.oppo_client import DiscType, PlaybackStatus, PowerState
from hypothesis import example, given, settings, strategies as st
import pytest

from homeassistant.loader import IntegrationNotLoaded

if TYPE_CHECKING:
    from collections.abc import Coroutine

RELEASE_IDS = [f"{n:08x}-0000-4000-8000-000000000000" for n in range(10)]


class FakeResponse:
    """HTTP response used as an async context manager."""

    def __init__(self, status: int, body: object = None) -> None:
        """Store the status and the JSON body."""
        self.status = status
        self.ok = 200 <= status < 400
        self._body = {} if body is None else body

    async def json(self) -> object:
        """Return the JSON body."""
        return self._body

    async def __aenter__(self) -> Self:
        """Enter the context."""
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Leave the context."""


class FakeSession:
    """Answers GET with ``mb_reply`` and HEAD with ``cover_reply`` and records each request."""

    def __init__(self) -> None:
        """Start with an empty MusicBrainz reply and no covers."""
        self.mb_reply: FakeResponse | Exception = FakeResponse(200, {})
        self.cover_reply: dict[str, FakeResponse | Exception] = {}
        self.requests: list[tuple[str, str]] = []
        # The keyword arguments of each request, in the order of ``requests``.
        self.options: list[dict[str, Any]] = []

    @staticmethod
    def _answer(reply: FakeResponse | Exception) -> FakeResponse:
        if isinstance(reply, Exception):
            raise reply
        return reply

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        """Answer a GET request."""
        self.requests.append(("GET", url))
        self.options.append(kwargs)
        return self._answer(self.mb_reply)

    def head(self, url: str, **kwargs: Any) -> FakeResponse:
        """Answer a HEAD request."""
        self.requests.append(("HEAD", url))
        self.options.append(kwargs)
        release_id = url.rsplit("/", 2)[1]
        return self._answer(self.cover_reply.get(release_id, FakeResponse(404)))


class FakeHass:
    """Only ``data``, as the shared service uses it."""

    def __init__(self) -> None:
        """Start with no data."""
        self.data: dict[str, Any] = {}


class Clock:
    """Monotonic clock that a test moves by hand."""

    def __init__(self) -> None:
        """Start at 1000 s."""
        self.now = 1000.0

    def monotonic(self) -> float:
        """Return the current time."""
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Replace the clock of the artwork module and remove the rate limit wait."""
    fake = Clock()
    monkeypatch.setattr(artwork, "time", fake)
    monkeypatch.setattr(artwork, "_MB_RATE_LIMIT", 0.0)
    return fake


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> FakeSession:
    """Use a fake HTTP session."""
    fake = FakeSession()

    def get_session(_hass: object) -> FakeSession:
        return fake

    monkeypatch.setattr(artwork, "async_get_clientsession", get_session)
    return fake


def make_service() -> AlbumArtworkService:
    """Create a service with a fake Home Assistant."""
    return AlbumArtworkService(FakeHass(), "test-agent")  # pyright: ignore[reportArgumentType]


def releases(*ids: str, score: int = 100) -> dict[str, Any]:
    """Return a release search reply."""
    return {"releases": [{"id": i, "score": score} for i in ids]}


def unescaped(text: str, target: str) -> list[int]:
    """Return the positions of each ``target`` character that no backslash escapes."""
    positions: list[int] = []
    escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == target:
            positions.append(index)
    return positions


# --- Lucene clause ---


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Northern Lights", 'release:"northern lights"'),
        ("Northern Lig*", 'release:("northern" AND lig*)'),
        ("Northern Lights *", 'release:"northern lights"'),
        ("Lig*", "release:lig*"),
        ("Northern Lights -*", 'release:"northern lights"'),
        ("Album !*", 'release:"album"'),
        ("Album  !?*", 'release:"album"'),
        ("Lights-*", "release:lights*"),
        ("Rock'n*", 'release:("rock\'" AND n*)'),
        ("Northern Lig!*", 'release:("northern" AND lig*)'),
        ("Ab -a*", 'release:("ab \\-" AND a*)'),
        ("-a*", "release:a*"),
        ("a*b", 'release:"a\\*b"'),
        ("AC/DC", 'release:"ac\\/dc"'),
        ("1989", 'release:"1989"'),
        ("Ab-", 'release:"ab\\-"'),
        ("*", None),
        (" *", None),
        ("   ", None),
        ("**", None),
        ("!!!", None),
        ("-", None),
        ("- *", None),
    ],
)
def test_lucene_clause(value: str, expected: str | None) -> None:
    """Truncation, escaping, and no clause for a value without a letter or digit."""
    assert _lucene_clause("release", value) == expected


@given(st.text())
@example("Northern Lights -*")
@example("rock'n*")
def test_lucene_clause_has_no_match_all(value: str) -> None:
    """A clause never matches all: only the truncation marker is a wildcard, and it follows text."""
    clause = _lucene_clause("release", value)
    if clause is None:
        text = value.strip().lower()
        assert not any(c.isalnum() for c in text.removesuffix("*"))
        return
    assert clause.startswith("release:")
    # A phrase has one opening and one closing quote; the text cannot add one.
    assert len(unescaped(clause, '"')) in {0, 2}
    stars = unescaped(clause, "*")
    assert len(stars) <= 1
    if stars:
        assert value.strip().endswith("*")
        assert clause[stars[0] - 1] not in {":", "(", " "}
        # Lucene does not split a wildcard term, so it has only letters and digits.
        term = clause[: stars[0]].rsplit(" ", 1)[-1].removeprefix("release:")
        assert term.isalnum()


# --- Artist prefix ---


@pytest.mark.parametrize(
    ("artist", "album", "expected"),
    [
        ("Artist", "ARTIST   Album", "Album"),
        ("Straße", "STRASSE   Album", "Album"),
        ("Straße", "Straße   Album", "Album"),
        ("Artist", "Other   Album", "Other   Album"),
        ("Artist", "Artist Album", "Artist Album"),
    ],
)
def test_strip_artist_prefix(artist: str, album: str, expected: str) -> None:
    """The prefix is compared with casefold, also when upper() changes the length."""
    assert _strip_artist_prefix(artist, album) == expected


@given(st.text(), st.text())
def test_strip_artist_prefix_returns_a_suffix(artist: str, album: str) -> None:
    """The result is the album or its end part."""
    assert album.endswith(_strip_artist_prefix(artist, album))


# --- Lookups and cache ---


async def test_cover_found_is_cached(clock: Clock, session: FakeSession) -> None:
    """A found cover is cached for the long time, and covers are checked with HEAD."""
    service = make_service()
    session.mb_reply = FakeResponse(200, releases(RELEASE_IDS[0]))
    session.cover_reply[RELEASE_IDS[0]] = FakeResponse(200)
    url = await service.get_cover_url("Artist", "Album", None)
    assert url == f"https://coverartarchive.org/release/{RELEASE_IDS[0]}/front-500"
    assert [method for method, _ in session.requests] == ["GET", "HEAD"]
    get_options, head_options = session.options
    assert get_options == {"headers": {"User-Agent": "test-agent"}, "timeout": artwork._REQUEST_TIMEOUT}
    assert head_options == {
        "headers": {"User-Agent": "test-agent"},
        "timeout": artwork._REQUEST_TIMEOUT,
        "allow_redirects": True,
    }
    clock.now += artwork._CACHE_TTL - 1
    assert await service.get_cover_url("Artist", "Album", None) == url
    assert len(session.requests) == 2


@pytest.mark.usefixtures("clock")
@pytest.mark.parametrize("found", [True, False])
async def test_release_id_case_is_one_id(session: FakeSession, found: bool) -> None:
    """The same release id in upper and lower case is checked once, with the lower-case id in the path."""
    lower = "abcdef01-0000-4000-8000-00000000000a"
    service = make_service()
    session.mb_reply = FakeResponse(200, releases(lower.upper(), lower))
    if found:
        session.cover_reply[lower] = FakeResponse(200)
    url = await service.get_cover_url("Artist", "Album", None)
    path = f"https://coverartarchive.org/release/{lower}/front-500"
    assert url == (path if found else None)
    assert session.requests[1:] == [("HEAD", path)]


@pytest.mark.usefixtures("clock")
async def test_search_url_keeps_whole_query(session: FakeSession) -> None:
    """URL characters in a title, such as "&", "#" and "+", stay in the query and do not end it."""
    service = make_service()
    await service.get_cover_url("Artist", None, "A&B #1+")
    (method, url), *_ = session.requests
    assert method == "GET"
    expected = f"{_lucene_clause('artist', 'Artist')} AND {_lucene_clause('recording', 'A&B #1+')}"
    parts = urllib.parse.urlsplit(url)
    assert parts.fragment == ""
    assert urllib.parse.parse_qs(parts.query) == {"query": [expected], "fmt": ["json"]}
    assert f"query={urllib.parse.quote(expected)}&" in url


async def test_no_match_is_cached_long(clock: Clock, session: FakeSession) -> None:
    """HTTP 200 with no usable release caches None for the long time."""
    service = make_service()
    session.mb_reply = FakeResponse(200, releases(RELEASE_IDS[0], score=10))
    assert await service.get_cover_url("Artist", "Album", None) is None
    clock.now += artwork._ERROR_CACHE_TTL + 1
    assert await service.get_cover_url("Artist", "Album", None) is None
    assert len(session.requests) == 1


@pytest.mark.parametrize("reply", [FakeResponse(503), TimeoutError(), OSError("network")])
async def test_musicbrainz_error_is_cached_short(
    clock: Clock, session: FakeSession, reply: FakeResponse | Exception
) -> None:
    """A MusicBrainz error, timeout or network error caches None only for the short time."""
    service = make_service()
    session.mb_reply = reply
    assert await service.get_cover_url("Artist", "Album", None) is None
    assert await service.get_cover_url("Artist", "Album", None) is None
    assert len(session.requests) == 1
    clock.now += artwork._ERROR_CACHE_TTL
    session.mb_reply = FakeResponse(200, releases(RELEASE_IDS[0]))
    session.cover_reply[RELEASE_IDS[0]] = FakeResponse(200)
    assert await service.get_cover_url("Artist", "Album", None) is not None


@pytest.mark.parametrize(
    ("cover", "retried"), [(FakeResponse(503), True), (OSError(), True), (FakeResponse(404), False)]
)
async def test_cover_check_error_is_cached_short(
    clock: Clock, session: FakeSession, cover: FakeResponse | Exception, retried: bool
) -> None:
    """A Cover Art Archive error caches None for the short time, a 404 for the long time."""
    service = make_service()
    session.mb_reply = FakeResponse(200, releases(RELEASE_IDS[0]))
    session.cover_reply[RELEASE_IDS[0]] = cover
    assert await service.get_cover_url("Artist", "Album", None) is None
    clock.now += artwork._ERROR_CACHE_TTL
    await service.get_cover_url("Artist", "Album", None)
    assert (len(session.requests) > 2) == retried


async def test_recording_path_dedups_and_caps(clock: Clock, session: FakeSession) -> None:
    """Release ids of all recordings are deduplicated, ids that are not UUIDs are skipped, at most five are checked."""
    del clock
    service = make_service()
    session.mb_reply = FakeResponse(
        200,
        {
            "recordings": [
                {"score": 100, "releases": [{"id": RELEASE_IDS[0]}, {"id": RELEASE_IDS[1]}]},
                {"score": 90, "releases": [{"id": RELEASE_IDS[0]}, {"id": "../../evil"}]},
                {"score": 95, "releases": [{"id": i} for i in RELEASE_IDS[1:]]},
            ]
        },
    )
    assert await service.get_cover_url("Artist", None, "Track") is None
    checked = [u.rsplit("/", 2)[1] for method, u in session.requests if method == "HEAD"]
    assert checked == RELEASE_IDS[:5]


@pytest.mark.parametrize("artist", ["*", "!!!", "-"])
async def test_value_without_text_sends_no_request(clock: Clock, session: FakeSession, artist: str) -> None:
    """A value without a letter or digit sends no query."""
    del clock
    service = make_service()
    assert await service.get_cover_url(artist, "Album", None) is None
    assert await service.get_cover_url(artist, None, "Track") is None
    assert session.requests == []


@pytest.mark.parametrize(("score", "found"), [("100", True), ("95", True), ("10", False)])
async def test_string_score_is_read(session: FakeSession, score: str, found: bool) -> None:
    """A score given as a string of digits counts like the same integer."""
    service = make_service()
    session.mb_reply = FakeResponse(200, {"releases": [{"id": RELEASE_IDS[0], "score": score}]})
    session.cover_reply[RELEASE_IDS[0]] = FakeResponse(200)
    url = await service.get_cover_url("Artist", "Album", None)
    assert (url is not None) == found


@pytest.mark.parametrize(
    ("album", "body"),
    [
        ("Album", []),
        ("Album", {}),
        ("Album", {"releases": {}}),
        ("Album", {"releases": [1]}),
        ("Album", {"releases": [{"id": RELEASE_IDS[0], "score": "high"}]}),
        ("Album", {"releases": [{"id": RELEASE_IDS[0], "score": "101"}]}),
        ("Album", {"releases": [{"id": RELEASE_IDS[0], "score": " 100"}]}),
        ("Album", {"releases": [{"id": RELEASE_IDS[0], "score": True}]}),
        ("Album", {"releases": [{"id": RELEASE_IDS[0], "score": 99.5}]}),
        ("Album", {"releases": [{"id": RELEASE_IDS[0], "score": -1}]}),
        ("Album", {"releases": [{"id": RELEASE_IDS[0], "score": 101}]}),
        ("Album", {"releases": [{"id": 5, "score": 100}]}),
        ("Album", {"releases": [{"score": 100}]}),
        (None, {"recordings": [{"id": "r", "score": 100, "releases": "x"}]}),
        (None, {"recordings": [{"id": "r", "score": 100, "releases": None}]}),
        (None, {"recordings": [{"id": "r", "score": 100, "releases": [{"id": 5}]}]}),
        (None, {"recordings": [{"id": "r", "score": 100, "releases": [None]}]}),
        (None, {"releases": []}),
    ],
)
async def test_bad_reply_shape_is_cached_short(
    clock: Clock, session: FakeSession, album: str | None, body: object
) -> None:
    """A reply with an unexpected JSON shape is an error: no exception, None cached for the short time."""
    service = make_service()
    session.mb_reply = FakeResponse(200, body)
    assert await service.get_cover_url("Artist", album, "Track") is None
    assert await service.get_cover_url("Artist", album, "Track") is None
    assert len(session.requests) == 1
    clock.now += artwork._ERROR_CACHE_TTL
    assert await service.get_cover_url("Artist", album, "Track") is None
    assert len(session.requests) == 2


async def test_recording_without_releases_is_a_match(clock: Clock, session: FakeSession) -> None:
    """A recording with no ``releases`` key is a valid reply with no release to check."""
    del clock
    service = make_service()
    session.mb_reply = FakeResponse(
        200,
        {
            "recordings": [
                {"id": "r1", "score": 100},
                {"id": "r2", "score": 90, "releases": [{"id": RELEASE_IDS[0]}]},
            ]
        },
    )
    session.cover_reply[RELEASE_IDS[0]] = FakeResponse(200)
    assert await service.get_cover_url("Artist", None, "Track") is not None


async def test_cache_is_bounded(clock: Clock, session: FakeSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """A full cache drops expired entries first, then the oldest one."""
    del session
    monkeypatch.setattr(artwork, "_CACHE_MAX_ENTRIES", 3)
    service = make_service()
    service._store(("a", "1"), None, 10)
    service._store(("b", "1"), None, 1000)
    service._store(("c", "1"), None, 1000)
    clock.now += 20
    service._store(("d", "1"), None, 1000)
    assert list(service._cache) == [("b", "1"), ("c", "1"), ("d", "1")]
    service._store(("e", "1"), None, 1000)
    assert list(service._cache) == [("c", "1"), ("d", "1"), ("e", "1")]


_JSON_KEYS = st.sampled_from(["releases", "recordings", "score", "id"]) | st.text(max_size=3)
_JSON_LEAVES = (
    st.none()
    | st.booleans()
    | st.integers(-5, 200)
    | st.floats(allow_nan=False)
    | st.text(alphabet="0123456789 x-", max_size=4)
)
_JSON = st.recursive(
    _JSON_LEAVES,
    lambda children: st.lists(children, max_size=4) | st.dictionaries(_JSON_KEYS, children, max_size=4),
    max_leaves=30,
)
# Random JSON seldom has the shape of a search reply, so items are also built
# with the keys that ``_search_items`` checks.
_ID = st.text(max_size=3) | _JSON_LEAVES
_RELEASE_REFS = st.lists(st.fixed_dictionaries({"id": _ID}) | _JSON_LEAVES, max_size=3)
_ITEM = st.fixed_dictionaries(
    {"score": st.integers(-5, 200) | _JSON_LEAVES}, optional={"id": _ID, "releases": _RELEASE_REFS}
) | st.dictionaries(_JSON_KEYS, _JSON_LEAVES, max_size=3)
_ITEMS = st.lists(_ITEM, max_size=3) | st.lists(_ITEM | _JSON_LEAVES, max_size=4) | _JSON_LEAVES
_REPLY = st.fixed_dictionaries({}, optional={"releases": _ITEMS, "recordings": _ITEMS}) | _JSON


@given(_REPLY)
@example({"releases": [{"id": "a", "score": "100"}]})
@example({"recordings": [{"score": 90, "releases": [{"id": "a"}]}]})
@example({"releases": [{"id": "a", "score": 101}]})
@example({"recordings": [{"score": -1}]})
@example({"recordings": [{"score": 90, "releases": None}]})
@settings(deadline=None)
def test_search_items_gives_valid_items(body: object) -> None:
    """Any JSON value gives None or items with an int score from 0 to 100 and string IDs; it never raises.

    The items are then used like the lookup uses them.
    """
    for key in ("releases", "recordings"):
        items = _search_items(body, key)
        if items is None:
            continue
        for item in items:
            assert type(item.score) is int
            assert 0 <= item.score <= 100
            assert all(type(release_id) is str for release_id in item.release_ids)
            if key == "releases":
                assert len(item.release_ids) == 1
        ids = _best_release_ids(items)
        assert len(ids) <= artwork._MAX_RELEASES_CHECKED
        assert len(set(ids)) == len(ids)


@given(st.lists(st.tuples(st.integers(0, 400), st.integers(1, 50), st.integers(0, 30)), max_size=600))
# Long lists take more than the default 200 ms on a busy machine.
@settings(deadline=None)
def test_cache_never_exceeds_bound(ops: list[tuple[int, int, int]]) -> None:
    """The cache never holds more than the bound, and the newest store is always kept."""
    service = make_service()
    clock = Clock()
    # The monkeypatch fixture lives for the whole test, not for one example.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(artwork, "time", clock)
        for key, ttl, step in ops:
            clock.now += step
            service._store((str(key),), None, ttl)
            assert len(service._cache) <= artwork._CACHE_MAX_ENTRIES
            assert next(reversed(service._cache)) == (str(key),)


# --- User agent and shared service ---


def test_user_agent_uses_loaded_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """The User-Agent has the integration version and the documentation URL."""
    integration = SimpleNamespace(version="1.2.3", documentation="https://example.org/repo")

    def loaded(_hass: object, _domain: str) -> SimpleNamespace:
        return integration

    monkeypatch.setattr(artwork, "async_get_loaded_integration", loaded)
    hass: Any = FakeHass()
    assert artwork._user_agent(hass) == "hass-oppo/1.2.3 ( https://example.org/repo )"


def test_user_agent_without_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a loaded integration the User-Agent is the app name only."""

    def not_loaded(_hass: object, domain: str) -> None:
        raise IntegrationNotLoaded(domain)

    monkeypatch.setattr(artwork, "async_get_loaded_integration", not_loaded)
    hass: Any = FakeHass()
    assert artwork._user_agent(hass) == "hass-oppo"


def test_shared_service_lives_until_last_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """All entries share one service; it is dropped when the last entry releases it."""

    def user_agent(_hass: object) -> str:
        return "test-agent"

    monkeypatch.setattr(artwork, "_user_agent", user_agent)
    hass: Any = FakeHass()
    first = async_acquire_artwork_service(hass, "one")
    assert async_acquire_artwork_service(hass, "two") is first
    assert async_acquire_artwork_service(hass, "two") is first
    async_release_artwork_service(hass, "one")
    assert async_get_artwork_service(hass) is first
    async_release_artwork_service(hass, "two")
    assert async_get_artwork_service(hass) is None
    assert hass.data == {}
    async_release_artwork_service(hass, "two")


class FakeConfigEntries:
    """Records platform setups; the unload result is set by the test."""

    def __init__(self, hass: Any) -> None:
        """Start with a setup and an unload that succeed."""
        self.hass = hass
        self.unload_result = True
        self.setup_error: BaseException | None = None
        self.setups = 0

    async def async_forward_entry_setups(self, _entry: object, _platforms: object) -> None:
        """Check that the service exists for the platforms, then set up nothing or raise ``setup_error``."""
        assert async_get_artwork_service(self.hass) is not None
        self.setups += 1
        if self.setup_error is not None:
            raise self.setup_error

    async def async_unload_platforms(self, _entry: object, _platforms: object) -> bool:
        """Return the unload result."""
        return self.unload_result


async def test_setup_and_unload_share_the_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each entry acquires the service at setup and releases it after a successful unload."""

    def user_agent(_hass: object) -> str:
        return "test-agent"

    monkeypatch.setattr(artwork, "_user_agent", user_agent)
    hass: Any = FakeHass()
    hass.config_entries = FakeConfigEntries(hass)
    one = SimpleNamespace(entry_id="one")
    two = SimpleNamespace(entry_id="two")
    assert await integration.async_setup_entry(hass, one)  # pyright: ignore[reportArgumentType]
    assert await integration.async_setup_entry(hass, two)  # pyright: ignore[reportArgumentType]
    assert hass.config_entries.setups == 2
    service = async_get_artwork_service(hass)
    assert service is not None
    hass.config_entries.unload_result = False
    assert not await integration.async_unload_entry(hass, one)  # pyright: ignore[reportArgumentType]
    hass.config_entries.unload_result = True
    assert await integration.async_unload_entry(hass, two)  # pyright: ignore[reportArgumentType]
    # The failed unload kept the entry, so it still holds the service.
    assert async_get_artwork_service(hass) is service
    assert await integration.async_unload_entry(hass, one)  # pyright: ignore[reportArgumentType]
    assert async_get_artwork_service(hass) is None


@pytest.mark.parametrize("error", [RuntimeError("platform failed"), asyncio.CancelledError("platform failed")])
async def test_failed_setup_releases_the_service(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    """A setup that raises, also one that is cancelled, releases the service of its entry and raises the error."""

    def user_agent(_hass: object) -> str:
        return "test-agent"

    monkeypatch.setattr(artwork, "_user_agent", user_agent)
    hass: Any = FakeHass()
    hass.config_entries = FakeConfigEntries(hass)
    hass.config_entries.setup_error = error
    with pytest.raises(type(error), match="platform failed"):
        await integration.async_setup_entry(hass, SimpleNamespace(entry_id="one"))  # pyright: ignore[reportArgumentType]
    assert async_get_artwork_service(hass) is None
    assert hass.data == {}


# --- Fetch coordination of the entities ---


class TaskHass:
    """Starts background tasks eagerly, like Home Assistant."""

    def async_create_background_task(
        self, coro: Coroutine[Any, Any, None], name: str, *, eager_start: bool = True
    ) -> asyncio.Task[None]:
        """Start a task."""
        return asyncio.Task(coro, name=name, eager_start=eager_start)


class FakeService:
    """Returns ``url`` at once, or waits for ``gate`` first when it is set."""

    def __init__(self) -> None:
        """Start with no cover and no wait."""
        self.url: str | None = None
        self.gate: asyncio.Event | None = None
        self.error: Exception | None = None
        self.calls = 0

    async def get_cover_url(self, artist: str, album: str | None, track: str | None) -> str | None:
        """Return the cover URL, or raise ``error`` when it is set."""
        del artist, album, track
        self.calls += 1
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return self.url


def make_fetcher(service: FakeService) -> tuple[_ArtworkFetcher, list[str | None]]:
    """Create a fetcher and a list that records the image URL at each update call."""
    updates: list[str | None] = []
    fetcher: _ArtworkFetcher

    def on_update() -> None:
        updates.append(fetcher.image_url)

    fetcher = _ArtworkFetcher(TaskHass(), service, "192.0.2.1", on_update)  # pyright: ignore[reportArgumentType]
    return fetcher, updates


async def test_fetcher_updates_only_when_the_image_changes() -> None:
    """A finished fetch calls ``on_update`` only when it gives another image URL."""
    service = FakeService()
    fetcher, updates = make_fetcher(service)
    service.url = "https://example.org/a"
    fetcher.schedule("Artist", "Album A", None, clear_without_key=True)
    assert updates == ["https://example.org/a"]
    fetcher.schedule("Artist", "Album B", None, clear_without_key=True)
    assert updates == ["https://example.org/a"]
    service.url = None
    fetcher.schedule("Artist", "Album C", None, clear_without_key=True)
    assert updates == ["https://example.org/a", None]


@pytest.mark.parametrize("failure", ["no_cover", "error"])
async def test_fetcher_asks_again_after_no_cover(failure: str) -> None:
    """After a fetch without a cover, the same album asks the service again; after a cover it does not."""
    service = FakeService()
    if failure == "error":
        service.error = RuntimeError("lookup failed")
    fetcher, _ = make_fetcher(service)
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    assert service.calls == 2
    service.error = None
    service.url = "https://example.org/a"
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    assert service.calls == 3
    assert fetcher.image_url == "https://example.org/a"


@pytest.mark.parametrize("clear", [True, False])
@pytest.mark.parametrize(("artist", "album", "track"), [(None, "Album", "Song"), ("Artist", None, None), ("", "", "")])
async def test_fetcher_without_key(artist: str | None, album: str | None, track: str | None, clear: bool) -> None:
    """Without a usable key, the image is cleared once when asked, or kept; a second call writes nothing."""
    service = FakeService()
    service.url = "https://example.org/a"
    fetcher, updates = make_fetcher(service)
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    assert updates == ["https://example.org/a"]
    fetcher.schedule(artist, album, track, clear_without_key=clear)
    fetcher.schedule(artist, album, track, clear_without_key=clear)
    assert updates == (["https://example.org/a", None] if clear else ["https://example.org/a"])
    assert fetcher.image_url == (None if clear else "https://example.org/a")
    # A cleared key asks again for the same album; a kept key does not.
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    assert service.calls == (2 if clear else 1)


def magnetar_push(media_type: str, title: str | None, artist: str | None = "Artist") -> MagnetarPlayState:
    """Return a Magnetar play state push."""
    return MagnetarPlayState(
        media_type=media_type,
        state="playing",
        curr_idx="1",
        total_count="10",
        curr_time="00:00:01",
        total_time="00:05:00",
        repeat_mode="",
        track_title=title,
        disc_artist=artist,
    )


@pytest.mark.parametrize(
    "push", [magnetar_push("bd", "Movie", None), magnetar_push("cd", None, None)], ids=["bd", "no_metadata"]
)
async def test_magnetar_clears_cover(push: MagnetarPlayState) -> None:
    """A Magnetar CD with a cover, then a Blu-ray or a track without metadata, clears the cover."""
    service = FakeService()
    service.url = "https://example.org/a"
    entity = MagnetarMediaPlayer(SimpleNamespace(host="192.0.2.2"), "Test", MODEL_MAGNETAR, "entry")  # pyright: ignore[reportArgumentType]
    writes: list[str | None] = []
    entity.async_write_ha_state = lambda: writes.append(entity.media_image_url)  # pyright: ignore[reportAttributeAccessIssue]
    entity._artwork = _ArtworkFetcher(TaskHass(), service, "192.0.2.2", entity.async_write_ha_state)  # pyright: ignore[reportArgumentType]
    entity._apply_play_state(magnetar_push("cd", "Song"))
    assert entity.media_image_url == "https://example.org/a"
    entity._apply_play_state(push)
    assert entity.media_image_url is None
    assert writes[-1] is None


async def test_oppo_initial_state_schedules_fetch() -> None:
    """The read after a connect schedules a cover fetch, also for a polled pre-20X player."""
    service = FakeService()
    service.url = "https://example.org/a"
    entity = OppoUDPMediaPlayer(SimpleNamespace(host="192.0.2.1"), "Test", MODEL_BDP10X, "entry")  # pyright: ignore[reportArgumentType]
    entity.async_write_ha_state = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    entity._artwork = _ArtworkFetcher(TaskHass(), service, "192.0.2.1", entity.async_write_ha_state)  # pyright: ignore[reportArgumentType]

    async def build() -> _Snapshot:
        snapshot = _Snapshot(power_state=PowerState.ON, disc_type=DiscType.CD_AUDIO.value)
        snapshot.media_artist = "Artist"
        snapshot.media_title = "Song"
        return snapshot

    entity._build_snapshot = build
    await entity._fetch_initial_state()
    assert service.calls == 1
    assert entity.media_image_url == "https://example.org/a"


@pytest.mark.parametrize(
    ("disc_type", "artist", "kept"),
    [
        (DiscType.CD_AUDIO.value, None, True),
        (None, "Artist", True),
        (DiscType.UNKNOWN.value, "Artist", True),
        (DiscType.UNKNOWN_DISC.value, "Artist", True),
        (DiscType.BLURAY_MOVIE.value, "Artist", False),
        (DiscType.NO_DISC.value, None, False),
    ],
)
async def test_oppo_cover_after_track_change(disc_type: str | None, artist: str | None, kept: bool) -> None:
    """An Oppo CD cover stays for a track without metadata or an unknown disc type; a known non-audio disc clears it."""
    service = FakeService()
    service.url = "https://example.org/a"
    entity = OppoUDPMediaPlayer(SimpleNamespace(host="192.0.2.1"), "Test", MODEL_BDP10X, "entry")  # pyright: ignore[reportArgumentType]
    writes: list[str | None] = []
    entity.async_write_ha_state = lambda: writes.append(entity.media_image_url)  # pyright: ignore[reportAttributeAccessIssue]
    entity._artwork = _ArtworkFetcher(TaskHass(), service, "192.0.2.1", entity.async_write_ha_state)  # pyright: ignore[reportArgumentType]
    entity._snapshot = _Snapshot(disc_type=DiscType.CD_AUDIO.value, media_artist="Artist", media_title="Song")
    entity._schedule_artwork_fetch()
    assert entity.media_image_url == "https://example.org/a"
    entity._snapshot = _Snapshot(disc_type=disc_type, media_artist=artist, media_title="Next")
    entity._schedule_artwork_fetch()
    assert entity.media_image_url == ("https://example.org/a" if kept else None)
    assert writes == (["https://example.org/a"] if kept else ["https://example.org/a", None])


@pytest.mark.parametrize(
    "event", [("disc_type", "bd-mv"), ("input_source", "HDMI-IN"), ("playback", "stop")], ids=["disc", "source", "stop"]
)
async def test_oppo_status_update_clears_cover(event: tuple[str, str]) -> None:
    """A disc change, a source change or a stop from a status update clears the Oppo cover."""
    service = FakeService()
    service.url = "https://example.org/a"
    entity = OppoUDPMediaPlayer(SimpleNamespace(host="192.0.2.1"), "Test", MODEL_BDP10X, "entry")  # pyright: ignore[reportArgumentType]
    entity.async_write_ha_state = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    entity._schedule_rebuild_snapshot = lambda: None
    entity._artwork = _ArtworkFetcher(TaskHass(), service, "192.0.2.1", entity.async_write_ha_state)  # pyright: ignore[reportArgumentType]
    entity._snapshot = _Snapshot(
        power_state=PowerState.ON,
        playback_status=PlaybackStatus.PLAY,
        disc_type=DiscType.CD_AUDIO.value,
        media_artist="Artist",
        media_title="Song",
    )
    entity._schedule_artwork_fetch()
    assert entity.media_image_url == "https://example.org/a"
    entity._handle_streaming_event(event)
    assert entity.media_image_url is None


async def test_fetcher_new_key_cancels_running_fetch() -> None:
    """A new key cancels the running fetch of the old key, so only the new image is written."""

    class AlbumService(FakeService):
        @override
        async def get_cover_url(self, artist: str, album: str | None, track: str | None) -> str | None:
            del artist, track
            self.calls += 1
            assert self.gate is not None
            await self.gate.wait()
            return f"https://example.org/{album}"

    service = AlbumService()
    service.gate = asyncio.Event()
    fetcher, updates = make_fetcher(service)
    fetcher.schedule("Artist", "A", None, clear_without_key=True)
    first = fetcher._task
    fetcher.schedule("Artist", "B", None, clear_without_key=True)
    second = fetcher._task
    assert second is not None
    service.gate.set()
    async with asyncio.timeout(5):
        await second
    assert first is not None
    assert first.cancelled()
    assert service.calls == 2
    assert updates == ["https://example.org/B"]
    assert fetcher.image_url == "https://example.org/B"


async def test_fetcher_close_during_fetch() -> None:
    """``close`` cancels a running fetch and waits for it; no image and no update follow."""
    service = FakeService()
    service.url = "https://example.org/a"
    service.gate = asyncio.Event()
    fetcher, updates = make_fetcher(service)
    fetcher.schedule("Artist", "Album", None, clear_without_key=True)
    task = fetcher._task
    assert task is not None
    assert not task.done()
    await fetcher.close()
    assert task.cancelled()
    assert fetcher.image_url is None
    assert updates == []
    service.gate.set()
    await asyncio.sleep(0)
    assert updates == []

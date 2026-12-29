"""Live-data fetchers, tested against canned API answers (no network, no keys)."""
import pytest

import bangla_ott.live.tmdb as tmdb
import bangla_ott.live.youtube as yt
from bangla_ott.data.catalog import load_seed


class Resp:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status
        self.ok, self.content, self.reason, self.text = status < 400, b"x", "", str(payload)

    def json(self):
        return self.payload

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(self.status_code)


@pytest.fixture
def seed():
    return load_seed()


def test_tmdb_picks_bengali_match_and_skips_missing(seed, monkeypatch):
    def fake_get(self, url, headers, timeout, params):
        if params["query"] == "Mohanagar":
            return Resp({"results": [
                {"id": 1, "name": "Mohanagar (Hindi)", "original_language": "hi", "vote_average": 9, "vote_count": 999},
                {"id": 2, "name": "Mohanagar", "original_language": "bn", "origin_country": ["BD"],
                 "first_air_date": "2021-06-24", "vote_average": 8.4, "vote_count": 120, "popularity": 12.5,
                 "overview": "A night in a Dhaka police station."}]})
        return Resp({"results": []})

    monkeypatch.setattr(tmdb.requests.Session, "get", fake_get)
    df = tmdb.fetch_tmdb(seed, api_key="k")
    assert list(df["title"]) == ["Mohanagar"]
    row = df.iloc[0]
    assert row.tmdb_id == 2 and row.year == 2021 and row.rating == 8.4 and "tv/2" in row.tmdb_url


def test_tmdb_v4_token_goes_in_header():
    headers, params = tmdb._auth("eyJhbGciOi...")
    assert headers["Authorization"].startswith("Bearer ") and params == {}
    assert tmdb._auth("abc123") == ({}, {"api_key": "abc123"})


def test_tmdb_needs_key(seed, monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        tmdb.fetch_tmdb(seed)


def test_youtube_matches_trailers_and_aggregates(seed, monkeypatch):
    uploads = [
        ("v1", "Mohanagar | Official Trailer | hoichoi"), ("v2", "Mohanagar 2 | Teaser"),
        ("v3", "Mohanagar | Behind the scenes"),  # not a trailer
        ("v4", "Karagar | Official Trailer"), ("v5", "Some music video"),
    ]

    def fake_get(self, url, params, timeout):
        if url.endswith("/channels"):
            return Resp({"items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU" + params["id"][2:]}}}]})
        if url.endswith("/playlistItems"):
            return Resp({"items": [{"snippet": {"resourceId": {"videoId": v}, "title": t,
                                                "publishedAt": "2023-01-01T00:00:00Z"}} for v, t in uploads]})
        if url.endswith("/videos"):
            views = {"v1": 5_000_000, "v2": 1_000_000, "v4": 2_000_000}
            return Resp({"items": [{"id": v, "statistics": {"viewCount": str(views[v]), "likeCount": "10",
                                                            "commentCount": "2"}} for v in params["id"].split(",")]})
        raise AssertionError(url)

    monkeypatch.setattr(yt.requests.Session, "get", fake_get)
    df = yt.fetch_youtube(seed, api_key="k", channels=["UCabc"])
    assert list(df["title"]) == ["Mohanagar", "Karagar"]
    m = df.iloc[0]
    assert m.video_id == "v1" and m.views == 5_000_000 and m.n_trailers == 2 and m.total_trailer_views == 6_000_000


def test_youtube_api_error_is_readable(seed, monkeypatch):
    monkeypatch.setattr(yt.requests.Session, "get",
                        lambda self, url, params, timeout: Resp({"error": {"message": "API key not valid"}}, 400))
    with pytest.raises(RuntimeError, match="API key not valid"):
        yt.fetch_youtube(seed, api_key="bad", channels=["UCabc"])

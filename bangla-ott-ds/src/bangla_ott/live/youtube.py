"""Live YouTube trailer statistics for the real hoichoi titles.

Reads the uploads of hoichoi's official channels (India and Bangladesh), finds
the trailers whose title names one of our seed titles, and returns views,
likes and comments. Needs ``YOUTUBE_API_KEY`` (Google Cloud project with the
YouTube Data API v3 enabled). Quota use is tiny: about 1 unit per 50 uploads
listed plus 1 unit per 50 trailers.

Channel ids can be overridden with ``YOUTUBE_CHANNEL_IDS`` (comma separated).
"""
from __future__ import annotations

import os
import re
import unicodedata

import pandas as pd
import requests

API = os.getenv("YOUTUBE_API_BASE", "https://www.googleapis.com/youtube/v3")  # override only for tests
# hoichoi (India) and Hoichoi Bangladesh; checked against the channels' public pages
DEFAULT_CHANNELS = ["UCr0_xzS43ijsp0ab4XUGjkQ", "UCI8c79TQmBzbERe027jaZFw"]
TRAILER_WORDS = ("trailer", "teaser", "ট্রেলার", "টিজার")


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _get(session: requests.Session, path: str, key: str, timeout: int, **params) -> dict:
    r = session.get(f"{API}/{path}", params={**params, "key": key}, timeout=timeout)
    if r.status_code in (400, 403):
        msg = r.json().get("error", {}).get("message", r.text[:200]) if r.content else r.reason
        raise RuntimeError(f"YouTube API HTTP {r.status_code}: {msg}")
    r.raise_for_status()
    return r.json()


def _uploads(session, key, channel_id, timeout, max_pages) -> list[dict]:
    ch = _get(session, "channels", key, timeout, part="contentDetails", id=channel_id)
    if not ch.get("items"):
        return []
    playlist = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
    videos, token = [], None
    for _ in range(max_pages):
        page = _get(session, "playlistItems", key, timeout, part="snippet", playlistId=playlist,
                    maxResults=50, **({"pageToken": token} if token else {}))
        for it in page.get("items", []):
            sn = it["snippet"]
            videos.append({"video_id": sn["resourceId"]["videoId"], "video_title": sn["title"],
                           "published_at": sn.get("publishedAt", "")[:10], "channel_id": channel_id})
        token = page.get("nextPageToken")
        if not token:
            break
    return videos


def match_trailers(videos: pd.DataFrame, seed: pd.DataFrame) -> pd.DataFrame:
    """Pair each upload that looks like a trailer with the seed title it names (longest name wins)."""
    names = sorted(((r.title, _fold(r.title)) for r in seed.itertuples()), key=lambda x: -len(x[1]))
    rows = []
    for v in videos.itertuples():
        low = v.video_title.lower()
        if not any(w in low for w in TRAILER_WORDS):
            continue
        folded = f" {_fold(v.video_title)} "
        hit = next((t for t, f in names if f and f" {f} " in folded), None)
        if hit:
            rows.append({**v._asdict(), "title": hit})
    return pd.DataFrame(rows)


def fetch_youtube(seed: pd.DataFrame, api_key: str | None = None, channels: list[str] | None = None,
                  timeout: int = 15, max_pages: int = 100) -> pd.DataFrame:
    """One row per seed title with a trailer: the most-viewed trailer plus totals over all its trailers."""
    key = api_key or os.getenv("YOUTUBE_API_KEY")
    if not key:
        raise RuntimeError("YOUTUBE_API_KEY not set")
    env = os.getenv("YOUTUBE_CHANNEL_IDS")
    channels = channels or ([c.strip() for c in env.split(",") if c.strip()] if env else DEFAULT_CHANNELS)
    cols = ["title", "video_id", "video_title", "published_at", "views", "likes", "comments",
            "n_trailers", "total_trailer_views", "url"]
    with requests.Session() as s:
        uploads = pd.DataFrame([v for c in channels for v in _uploads(s, key, c, timeout, max_pages)])
        if uploads.empty:
            return pd.DataFrame(columns=cols)
        tr = match_trailers(uploads, seed)
        if tr.empty:
            return pd.DataFrame(columns=cols)
        stats = []
        ids = tr["video_id"].tolist()
        for i in range(0, len(ids), 50):
            data = _get(s, "videos", key, timeout, part="statistics", id=",".join(ids[i:i + 50]))
            for it in data.get("items", []):
                st = it.get("statistics", {})
                stats.append({"video_id": it["id"], "views": int(st.get("viewCount", 0)),
                              "likes": int(st.get("likeCount", 0)), "comments": int(st.get("commentCount", 0))})
    tr = tr.merge(pd.DataFrame(stats), on="video_id")
    totals = tr.groupby("title").agg(n_trailers=("video_id", "size"), total_trailer_views=("views", "sum"))
    best = tr.sort_values("views", ascending=False).drop_duplicates("title").set_index("title")
    out = best.join(totals).reset_index()
    out["url"] = "https://www.youtube.com/watch?v=" + out["video_id"]
    return out[cols].sort_values("views", ascending=False).reset_index(drop=True)

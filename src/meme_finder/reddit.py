"""Lectura de memes de Reddit con la API oficial (praw)."""

from __future__ import annotations

from urllib.parse import urlparse

import praw

from .config import Settings
from .sources import _with_pop

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
IMAGE_HOSTS = ("i.redd.it", "i.imgur.com")


def client(s: Settings) -> praw.Reddit:
    if not (s.reddit_client_id and s.reddit_client_secret):
        raise SystemExit(
            "Faltan REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET en .env "
            "(creá una app tipo 'script' en https://www.reddit.com/prefs/apps)."
        )
    return praw.Reddit(
        client_id=s.reddit_client_id,
        client_secret=s.reddit_client_secret,
        user_agent=s.reddit_user_agent,
        check_for_async=False,
    )


def is_static_image(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.netloc in IMAGE_HOSTS and parsed.path.lower().endswith(IMAGE_EXTS)


def fetch_subreddit(reddit: praw.Reddit, name: str, limit: int) -> list[dict]:
    posts = []
    for sub in reddit.subreddit(name).top(time_filter="day", limit=limit):
        if sub.stickied or sub.over_18 or getattr(sub, "is_video", False):
            continue
        if not is_static_image(sub.url):
            continue
        posts.append(
            {
                "source": f"r/{name}",
                "post_id": f"reddit:{sub.id}",
                "url": sub.url,
                "permalink": f"https://www.reddit.com{sub.permalink}",
                "title": sub.title,
                "score": int(sub.score),
                "created_utc": float(sub.created_utc),
            }
        )
    return _with_pop(posts)

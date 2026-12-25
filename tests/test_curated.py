"""Cuentas de Mastodon, historietas por RSS y preferencia por cuenta."""

import sqlite3
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx

from meme_finder import config, db, rank, sources

NOW = datetime.now(timezone.utc)


def mock(monkeypatch, handler):
    monkeypatch.setattr(sources, "_client", lambda s: httpx.Client(transport=httpx.MockTransport(handler)))


def test_mastodon_account(monkeypatch):
    def status(i, **kw):
        return {"uri": f"u{i}", "url": f"https://x.social/@Ana/{i}", "created_at": NOW.isoformat(), "language": "de",
                "account": {"acct": "Ana"}, "content": "<p>hola</p>",
                "media_attachments": [{"type": "image", "url": f"https://x/{i}.png"}], **kw}

    def handler(req):
        assert req.url.host == "x.social"
        if req.url.path.endswith("/lookup"):
            return httpx.Response(200, json={"id": "9"})
        assert req.url.path == "/api/v1/accounts/9/statuses"
        return httpx.Response(200, json=[status(1), status(2, sensitive=True), status(3, media_attachments=[])])

    mock(monkeypatch, handler)
    posts = sources.fetch_mastodon_account(config.Settings(), "Ana@x.social")
    assert [p["post_id"] for p in posts] == ["masto:u1"]
    assert posts[0]["source"] == "mastodon:@Ana@x.social"
    assert posts[0]["author"] == "@ana@x.social"
    assert posts[0]["pop"] == 1.0


def test_rss(monkeypatch):
    def item(i, body, days=0):
        date = format_datetime(NOW - timedelta(days=days))
        return (f"<item><title>T{i}</title><link>https://c/{i}</link><guid>g{i}</guid>"
                f"<pubDate>{date}</pubDate><description><![CDATA[{body}]]></description></item>")

    xml = "<rss><channel>" + "".join([
        item(1, '<p>x</p><img src="https://c/1.png?a=1&amp;b=2" title="It&#39;s" />'),
        item(2, "sin imagen"),
        item(3, '<img src="https://c/3.gif">'),
        item(4, '<img src="https://c/4.png">', days=30),
    ]) + "</channel></rss>"
    mock(monkeypatch, lambda req: httpx.Response(200, text=xml))
    posts = sources.fetch_rss(config.Settings(rss_feeds={"c": "https://c/feed"}), "c")
    assert [p["post_id"] for p in posts] == ["rss:c:g1"]
    assert posts[0]["url"] == "https://c/1.png?a=1&b=2"
    assert posts[0]["title"] == "T1\nIt's"


def test_author_preference_beats_source():
    voted = [rank.Item(i, "m:#meme", 0.5, author="@buena", vote=1) for i in range(4)]
    voted += [rank.Item(10 + i, "m:#meme", 0.5, author=f"@otra{i}", vote=-1) for i in range(12)]
    model = rank.Model.from_votes(voted)
    good, unknown = rank.Item(1, "m:#meme", 0.5, author="@buena"), rank.Item(2, "m:#meme", 0.5, author="@nueva")
    assert model.origin_pref(good) > 0 > model.origin_pref(unknown)
    assert model.origin_pref(unknown) == model.source_pref["m:#meme"]


def test_author_migration(tmp_path):
    path = tmp_path / "m.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA.replace("    author        TEXT, ", "    -- "))
    links = {
        "mastodon:#a": "https://techhub.social/@FakeScrumStats/11",
        "mastodon:#b": "https://lemmy.world/post/5",
        "tumblr:#a": "https://www.tumblr.com/blog/view/Uno/83",
        "tumblr:#b": "https://dos.tumblr.com/post/84/x",
    }
    for source, link in links.items():
        old.execute("INSERT INTO memes (source, post_id, url, permalink) VALUES (?, ?, ?, ?)", (source, link, link, link))
    old.commit()
    got = {r["source"]: r["author"] for r in db.connect(path).execute("SELECT * FROM memes")}
    assert got == {"mastodon:#a": "@fakescrumstats@techhub.social", "mastodon:#b": None,
                   "tumblr:#a": "tumblr:uno", "tumblr:#b": "tumblr:dos"}

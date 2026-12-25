"""Fuentes de memes: Lemmy, Mastodon y RSS (públicas, sin credenciales), Imgur, Tumblr y Reddit (opcionales)."""

from __future__ import annotations

import contextlib
import html
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import httpx

from .config import Settings

log = logging.getLogger(__name__)

STATIC_TYPES = ("image/jpeg", "image/png", "image/webp")
STATIC_EXTS = (".jpg", ".jpeg", ".png", ".webp")

# Las cuentas y los feeds elegidos a mano publican poco y (los feeds) sin puntaje: un percentil
# no diría nada y los dejaría siempre afuera del primer filtro, que es por popularidad.
CURATED_POP = 1.0


def popularity(scores: list[int]) -> list[float]:
    """Percentil de log(score) dentro de la misma fuente, 0..1 (rango medio en empates)."""
    if not scores:
        return []
    logs = [math.log1p(max(sc, 0)) for sc in scores]
    order = sorted(logs)
    n = len(order)
    if n == 1:
        return [1.0]
    bounds: dict[float, tuple[int, int]] = {}
    for idx, val in enumerate(order):
        if val not in bounds:
            bounds[val] = (idx, idx)
        else:
            bounds[val] = (bounds[val][0], idx)
    return [((bounds[v][0] + bounds[v][1]) / 2) / (n - 1) for v in logs]


def _with_pop(posts: list[dict]) -> list[dict]:
    for post, pop in zip(posts, popularity([p["score"] for p in posts])):
        post["pop"] = pop
    return posts


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _client(s: Settings) -> httpx.Client:
    return httpx.Client(headers={"User-Agent": s.user_agent}, timeout=30, follow_redirects=True)


@contextlib.contextmanager
def _use_client(s: Settings, client: httpx.Client | None):
    if client is not None:
        yield client
    else:
        with _client(s) as c:
            yield c


def _get(c: httpx.Client, url: str, **kwargs) -> httpx.Response:
    """GET con un reintento ante errores de red o 429/5xx."""
    last_exc = None
    for attempt in range(2):
        try:
            r = c.get(url, **kwargs)
            if r.status_code in (429, 502, 503, 504) and attempt == 0:
                time.sleep(1.5)
                continue
            r.raise_for_status()
            return r
        except httpx.TransportError as e:
            last_exc = e
            if attempt == 0:
                time.sleep(1.0)
                continue
            raise
    raise last_exc  # pragma: no cover


# ---------- Lemmy ----------

def _lemmy_author(item: dict) -> str | None:
    creator = item.get("creator") or {}
    name = creator.get("name") or ""
    actor_id = creator.get("actor_id") or ""
    host = urlparse(actor_id).netloc
    if name and host:
        return f"{name}@{host}".lower()
    return name.lower() or None


def fetch_lemmy(s: Settings, community: str, client: httpx.Client | None = None) -> list[dict]:
    """Top del día de una comunidad (`nombre@instancia`), leída desde s.lemmy_instance."""
    with _use_client(s, client) as c:
        r = _get(
            c,
            f"{s.lemmy_instance}/api/v3/post/list",
            params={"community_name": community, "sort": "TopDay", "limit": s.posts_per_source},
        )
    posts = []
    for item in r.json().get("posts", []):
        p = item["post"]
        url = p.get("url") or ""
        ctype = p.get("url_content_type") or ""
        if p.get("nsfw") or p.get("removed") or p.get("deleted") or not url:
            continue
        if ctype not in STATIC_TYPES and not urlparse(url).path.lower().endswith(STATIC_EXTS):
            continue
        posts.append({
            "source": f"lemmy:{community}",
            "author": _lemmy_author(item),
            "post_id": f"lemmy:{p['ap_id']}",
            "url": url,
            "permalink": p["ap_id"],
            "title": p.get("name") or "",
            "score": int(item["counts"]["score"]),
            "created_utc": _ts(p["published"]),
        })
    return _with_pop(posts)


# ---------- Mastodon ----------

_TAG_RE = re.compile(r"<[^>]+>")


def _plain(content: str) -> str:
    text = _TAG_RE.sub(" ", content.replace("<br>", "\n").replace("</p>", "\n"))
    return re.sub(r"[ \t]+", " ", html.unescape(text)).strip()


def _mastodon_posts(
    s: Settings, statuses: list[dict], source: str, host: str, languages: list[str] | None
) -> list[dict]:
    """Los posts recientes con imagen; `host` es la instancia de donde se leyeron."""
    cutoff = time.time() - s.mastodon_max_age_days * 86400
    posts = []
    for st in statuses:
        st = st.get("reblog") or st
        lang = st.get("language")
        if st.get("sensitive") or (languages and lang and lang not in languages):
            continue
        created = _ts(st["created_at"])
        if created < cutoff:
            continue
        images = [m for m in st.get("media_attachments", []) if m.get("type") == "image"]
        if not images:
            continue
        acct = (st.get("account") or {}).get("acct") or ""
        if acct and "@" not in acct:  # las cuentas locales vienen sin instancia
            acct = f"{acct}@{host}"
        posts.append({
            "source": source,
            "author": f"@{acct}".lower() if acct else None,
            "post_id": f"masto:{st['uri']}",
            "url": images[0]["url"],
            "permalink": st.get("url") or st["uri"],
            "title": _plain(st.get("content", ""))[:300],
            "score": int(st.get("favourites_count", 0)) + 2 * int(st.get("reblogs_count", 0)),
            "created_utc": created,
        })
    return posts


def fetch_mastodon_account(s: Settings, account: str, client: httpx.Client | None = None) -> list[dict]:
    """Posts recientes con imagen de una cuenta (`usuario@instancia`), leídos en su instancia."""
    user, host = account.lstrip("@").split("@")
    with _use_client(s, client) as c:
        r = _get(c, f"https://{host}/api/v1/accounts/lookup", params={"acct": user})
        r = _get(
            c,
            f"https://{host}/api/v1/accounts/{r.json()['id']}/statuses",
            params={"limit": 40, "only_media": "true", "exclude_replies": "true", "exclude_reblogs": "true"},
        )
    posts = _mastodon_posts(s, r.json(), f"mastodon:@{user}@{host}", host, None)
    return [{**p, "pop": CURATED_POP} for p in posts]


def fetch_mastodon(s: Settings, hashtag: str, client: httpx.Client | None = None) -> list[dict]:
    """Posts recientes con imagen de un hashtag, en los idiomas de s.mastodon_languages."""
    with _use_client(s, client) as c:
        r = _get(
            c,
            f"{s.mastodon_instance}/api/v1/timelines/tag/{hashtag}",
            params={"limit": 40, "only_media": "true"},
        )
    host = urlparse(s.mastodon_instance).netloc
    return _with_pop(_mastodon_posts(s, r.json(), f"mastodon:#{hashtag}", host, s.mastodon_languages))


# ---------- RSS (historietas) ----------

_CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"
_IMG_TAG_RE = re.compile(r"<img\b[^>]*>")
_ATTR_RE = re.compile(r'\b(src|title)="([^"]*)"')


def fetch_rss(s: Settings, name: str, client: httpx.Client | None = None) -> list[dict]:
    """Entradas recientes de un feed RSS: la primera imagen estática de cada una."""
    with _use_client(s, client) as c:
        r = _get(c, s.rss_feeds[name])
    cutoff = time.time() - s.rss_max_age_days * 86400
    posts = []
    for item in ET.fromstring(r.content).iter("item"):
        pub_date = item.findtext("pubDate")
        if not pub_date:
            continue
        try:
            created = parsedate_to_datetime(pub_date).timestamp()
        except (TypeError, ValueError):
            continue
        tag = _IMG_TAG_RE.search(item.findtext(_CONTENT) or item.findtext("description") or "")
        if created < cutoff or not tag:
            continue
        attrs = {k: html.unescape(v) for k, v in _ATTR_RE.findall(tag[0])}
        url = attrs.get("src", "")
        if not urlparse(url).path.lower().endswith(STATIC_EXTS):
            continue
        link = (item.findtext("link") or "").strip()
        # El title de la imagen suele ser parte del chiste (xkcd).
        title = "\n".join(filter(None, [(item.findtext("title") or "").strip(), attrs.get("title")]))
        posts.append({
            "source": f"rss:{name}",
            "post_id": f"rss:{name}:{item.findtext('guid') or link}",
            "url": url,
            "permalink": link,
            "title": title[:300],
            "score": 0,
            "created_utc": created,
            "pop": CURATED_POP,
        })
    return posts[: s.posts_per_source]


# ---------- Imgur (necesita Client-ID de una app) ----------

def _imgur_image(item: dict) -> dict | None:
    """La única imagen estática de un post de Imgur; None si es animado, video o tiene varias."""
    if item.get("is_album"):
        imgs = item.get("images") or []
        if len(imgs) != 1 or item.get("images_count", 1) != 1:
            return None
        img = imgs[0]
    else:
        img = item
    if img.get("animated") or img.get("nsfw") or img.get("type") not in STATIC_TYPES:
        return None
    return img


def fetch_imgur(s: Settings, tag: str, client: httpx.Client | None = None) -> list[dict]:
    """Top de la ventana s.imgur_window de un tag de la galería de Imgur."""
    with _use_client(s, client) as c:
        r = _get(
            c,
            f"https://api.imgur.com/3/gallery/t/{tag}/top/{s.imgur_window}/0",
            headers={"Authorization": f"Client-ID {s.imgur_client_id}"},
        )
    data = r.json().get("data") or {}
    items = data.get("items", []) if isinstance(data, dict) else data
    posts = []
    for item in items[: s.posts_per_source]:
        if item.get("nsfw"):
            continue
        img = _imgur_image(item)
        if not img:
            continue
        title = item.get("title") or ""
        if img.get("description"):
            title = f"{title}\n{img['description']}".strip()
        posts.append({
            "source": f"imgur:#{tag}",
            "post_id": f"imgur:{item['id']}",
            "url": img["link"],
            "permalink": item.get("link") or f"https://imgur.com/gallery/{item['id']}",
            "title": title[:300],
            "score": int(item.get("points") or item.get("score") or 0),
            "created_utc": float(item.get("datetime") or img.get("datetime") or 0),
        })
    return _with_pop(posts)


# ---------- Tumblr (necesita la consumer key de una app) ----------

_IMG_RE = re.compile(r'<img[^>]+src="([^"]+)"')


def _tumblr_image(post: dict) -> str | None:
    """URL de la única imagen estática de un post de Tumblr; None si no hay o hay varias."""
    if post.get("type") == "photo":
        urls = [ph["original_size"]["url"] for ph in post.get("photos", [])]
    else:
        urls = _IMG_RE.findall(post.get("body") or "")
    if len(urls) != 1:
        return None
    url = html.unescape(urls[0])
    return url if urlparse(url).path.lower().endswith(STATIC_EXTS) else None


def fetch_tumblr(s: Settings, tag: str, client: httpx.Client | None = None) -> list[dict]:
    """Posts recientes con una imagen de un tag; Tumblr los da del más nuevo al más viejo."""
    cutoff = time.time() - s.tumblr_max_age_days * 86400
    posts, before = [], None
    with _use_client(s, client) as c:
        for _ in range(s.tumblr_max_pages):
            params = {"tag": tag, "api_key": s.tumblr_consumer_key}
            if before:
                params["before"] = before
            r = _get(c, "https://api.tumblr.com/v2/tagged", params=params)
            page = r.json().get("response") or []
            for p in page:
                url = _tumblr_image(p)
                if not url or p["timestamp"] < cutoff:
                    continue
                text = _plain(p.get("body") or p.get("caption") or "")
                posts.append({
                    "source": f"tumblr:#{tag}",
                    "author": f"tumblr:{p['blog_name']}".lower() if p.get("blog_name") else None,
                    "post_id": f"tumblr:{p['id_string']}",
                    "url": url,
                    "permalink": p["post_url"],
                    "title": " ".join(filter(None, [p.get("title"), text]))[:300],
                    "score": int(p.get("note_count") or 0),
                    "created_utc": float(p["timestamp"]),
                })
            if not page or len(posts) >= s.posts_per_source or page[-1]["timestamp"] < cutoff:
                break
            before = page[-1]["timestamp"]
    return _with_pop(posts[: s.posts_per_source])


# ---------- Reddit (opcional, necesita app) ----------

def fetch_reddit(s: Settings, subreddit: str) -> list[dict]:
    from . import reddit

    return reddit.fetch_subreddit(reddit.client(s), subreddit, s.posts_per_source)


def all_sources(s: Settings) -> list[tuple[str, callable, str]]:
    # Lo elegido a mano va primero: si un post también sale por un hashtag, queda con su cuenta.
    out = [("mastodon", fetch_mastodon_account, a) for a in s.mastodon_accounts]
    out += [("rss", fetch_rss, f) for f in s.rss_feeds]
    out += [("lemmy", fetch_lemmy, c) for c in s.lemmy_communities]
    out += [("mastodon", fetch_mastodon, h) for h in s.mastodon_hashtags]
    if s.imgur_client_id:
        out += [("imgur", fetch_imgur, t) for t in s.imgur_tags]
    if s.tumblr_consumer_key:
        out += [("tumblr", fetch_tumblr, t) for t in s.tumblr_tags]
    if s.reddit_client_id and s.reddit_client_secret:
        out += [("reddit", fetch_reddit, sub) for sub in s.subreddits]
    return out


def fetch_telegram(s: Settings) -> list[dict]:
    from . import tg_channels

    try:
        return tg_channels.fetch_all(s)
    except Exception as e:
        log.warning("Error leyendo canales de Telegram: %s", e)
        return []


def fetch_all(s: Settings) -> list[dict]:
    posts = []
    with _client(s) as c:
        for kind, fn, name in all_sources(s):
            try:
                got = fn(s, name) if kind == "reddit" else fn(s, name, client=c)
            except Exception as e:
                log.warning("Error leyendo %s %s: %s", kind, name, e)
                continue
            log.info("%s %s: %d imágenes", kind, name, len(got))
            posts += got
    return posts + fetch_telegram(s)

"""Lectura de Imgur con la API simulada."""

import httpx

from meme_finder import config, sources

ITEMS = [
    # imagen suelta
    {"id": "a1", "is_album": False, "title": "gato", "type": "image/png", "animated": False,
     "link": "https://i.imgur.com/a1.png", "points": 120, "datetime": 1700000000},
    # álbum de una imagen
    {"id": "b2", "is_album": True, "title": "perro", "images_count": 1, "points": 30,
     "link": "https://imgur.com/a/b2", "datetime": 1700000100,
     "images": [{"id": "x", "type": "image/jpeg", "animated": False,
                 "link": "https://i.imgur.com/x.jpg", "description": "texto"}]},
    # se descartan: gif, nsfw, álbum de varias
    {"id": "c3", "is_album": False, "type": "image/gif", "animated": True,
     "link": "https://i.imgur.com/c3.gif", "points": 999},
    {"id": "d4", "is_album": False, "nsfw": True, "type": "image/png",
     "link": "https://i.imgur.com/d4.png", "points": 999},
    {"id": "e5", "is_album": True, "images_count": 3, "points": 999,
     "images": [{"type": "image/png", "link": "https://i.imgur.com/e.png"}] * 3},
]


def test_fetch_imgur(monkeypatch):
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("Authorization")
        return httpx.Response(200, json={"data": {"name": "memes", "items": ITEMS}})

    monkeypatch.setattr(sources, "_client", lambda s: httpx.Client(transport=httpx.MockTransport(handler)))
    s = config.Settings(imgur_client_id="abc", imgur_tags=["memes"])

    posts = sources.fetch_imgur(s, "memes")

    assert seen == {"url": "https://api.imgur.com/3/gallery/t/memes/top/day/0", "auth": "Client-ID abc"}
    assert [p["post_id"] for p in posts] == ["imgur:a1", "imgur:b2"]
    assert posts[1]["url"] == "https://i.imgur.com/x.jpg"
    assert posts[1]["title"] == "perro\ntexto"
    assert posts[0]["pop"] == 1.0 and posts[1]["pop"] == 0.0
    assert ("imgur", sources.fetch_imgur, "memes") in sources.all_sources(s)
    assert not any(k == "imgur" for k, _, _ in sources.all_sources(config.Settings(imgur_tags=["memes"])))

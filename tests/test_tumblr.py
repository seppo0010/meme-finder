"""Lectura de Tumblr con la API simulada."""

import time

import httpx

from meme_finder import config, sources


def post(i, body=None, ts=None, **kw):
    return {"id_string": str(i), "type": "text", "post_url": f"https://t.tumblr.com/post/{i}",
            "blog_name": "b", "note_count": i, "timestamp": ts or int(time.time()) - i * 60,
            "body": body if body is not None else f'<p>chiste {i}</p><img src="https://64.media.tumblr.com/{i}.png">',
            **kw}


def test_fetch_tumblr(monkeypatch):
    old = int(time.time()) - 3 * 86400
    pages = [
        [post(1), post(2, body='<img src="https://x/a.gif">'),
         post(3, body='<img src="https://x/a.png"><img src="https://x/b.png">'), post(4, body="<p>sólo texto</p>")],
        [{"id_string": "5", "type": "photo", "post_url": "u5", "note_count": 7, "timestamp": int(time.time()) - 600,
          "caption": "<p>foto</p>", "photos": [{"original_size": {"url": "https://x/5.jpg"}}]},
         post(6, ts=old)],
        [post(7)],  # no se pide: la página anterior ya llegó al corte
    ]
    calls = []

    def handler(req):
        calls.append(dict(req.url.params))
        return httpx.Response(200, json={"response": pages[len(calls) - 1]})

    monkeypatch.setattr(sources, "_client", lambda s: httpx.Client(transport=httpx.MockTransport(handler)))
    s = config.Settings(tumblr_consumer_key="k", tumblr_tags=["memes"])

    posts = sources.fetch_tumblr(s, "memes")

    assert len(calls) == 2
    assert calls[0] == {"tag": "memes", "api_key": "k"}
    assert calls[1]["before"] == str(pages[0][-1]["timestamp"])
    assert [p["post_id"] for p in posts] == ["tumblr:1", "tumblr:5"]
    assert posts[0]["title"] == "chiste 1" and posts[1]["url"] == "https://x/5.jpg"
    assert posts[1]["pop"] == 1.0
    assert ("tumblr", sources.fetch_tumblr, "memes") in sources.all_sources(s)

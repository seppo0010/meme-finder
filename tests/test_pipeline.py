"""Una tanda completa con Reddit, ollama y claude simulados."""

import random

from PIL import Image

from meme_finder import config, db, describe, images, pipeline


def fake_desc(topic):
    return {
        "is_meme": True, "text": "t", "description": f"meme de {topic}",
        "language": "es", "topics": [topic], "humor": "ironía", "template": "",
        "summary": f"resumen de {topic}", "format": "otro",
    }


def test_batch_flow(tmp_path, monkeypatch):
    s = config.Settings(root=tmp_path, use_claude=True)
    conn = db.connect(s.db_path)

    topics = ["gatos", "programación", "fútbol", "política", "trabajo"]
    for i in range(12):
        db.insert_post(conn, {
            "source": f"r/{'ab'[i % 2]}", "post_id": f"reddit:{i}", "url": f"https://i.redd.it/{i}.jpg",
            "permalink": f"https://reddit.com/{i}", "title": f"meme {i}", "score": i,
            "created_utc": 0.0, "pop": i / 11,
        })
    conn.commit()

    def fake_download(url, dest, meme_id, ua):
        dest.mkdir(parents=True, exist_ok=True)
        rng = random.Random(meme_id)
        img = Image.new("RGB", (64, 64))
        img.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(64 * 64)])
        path = dest / f"{meme_id}.png"
        img.save(path)
        return path

    claude_calls = []
    monkeypatch.setattr(images, "download", fake_download)
    monkeypatch.setattr(describe, "describe_local", lambda s, p, t: fake_desc(topics[int(p.stem) % 5]))
    monkeypatch.setattr(
        describe, "describe_claude",
        lambda s, p, t: claude_calls.append(p) or fake_desc(topics[int(p.stem) % 5]),
    )
    monkeypatch.setattr(describe, "embed", lambda s, text: [float(len(text)), 1.0, 0.5])

    model = pipeline.load_model(conn)
    rng = random.Random(1)
    assert pipeline.describe_new(s, conn, model) == 12
    pipeline.refine_finalists(s, conn, model, rng)
    assert len(claude_calls) == s.finalists_per_batch  # incluye uno de exploración
    ready = conn.execute("SELECT explore FROM memes WHERE status = 'ready'").fetchall()
    assert len(ready) == s.finalists_per_batch and sum(r[0] for r in ready) == 1

    rows = pipeline.choose(s, conn, 4, 1, rng)
    assert len(rows) == 4
    assert sum(r["explore"] for r in rows) == 1

    # Marcar como enviados y comprobar el tope diario.
    import time
    for r in rows:
        db.update(conn, r["id"], status="sent", sent_at=time.time())
    conn.commit()
    assert pipeline.remaining_today(s, conn) == s.daily_cap - 4

    # Lo pedido con /mas no cuenta para el tope, y si no hay listos usa los descriptos.
    extra = pipeline.choose_on_demand(s, conn, 5, rng)
    assert len(extra) == 5
    for r in extra:
        db.update(conn, r["id"], status="sent", sent_at=time.time(), requested=1)
    conn.commit()
    assert pipeline.remaining_today(s, conn) == s.daily_cap - 4
    assert db.sent_today(conn, include_requested=True) == 9

    db.record_vote(conn, rows[0]["id"], 2)
    assert len(db.voted_memes(conn)) == 1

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


def test_merged_describe_and_judge_and_unquarantine(tmp_path, monkeypatch):
    s = config.Settings(root=tmp_path, use_claude=True, use_judge=True, cold_start_votes=2, finalists_per_batch=3)
    conn = db.connect(s.db_path)

    for i in range(2):
        mid = db.insert_post(conn, {
            "source": "r/a", "post_id": f"v{i}", "url": f"uv{i}", "permalink": f"lv{i}",
            "title": f"v{i}", "score": 1, "created_utc": 0.0, "pop": 0.5,
        })
        db.update(conn, mid, status="sent", sent_at=float(i), summary=f"sum {i}", format="otro")
        db.record_vote(conn, mid, 2 if i == 0 else -1)

    for i in range(4):
        p = tmp_path / f"{i}.png"
        p.write_bytes(b"x")
        mid = db.insert_post(conn, {
            "source": f"r/{i}", "post_id": f"d{i}", "url": f"ud{i}", "permalink": f"ld{i}",
            "title": f"d{i}", "score": i, "created_utc": 0.0, "pop": 0.5 + i * 0.1, "local_path": str(p),
        })
        db.update(conn, mid, status="described")
    conn.commit()

    combined_calls = []
    monkeypatch.setattr(describe, "embed", lambda s, text: [1.0, 0.5])
    monkeypatch.setattr(
        describe, "describe_and_judge",
        lambda s, p, t, ex: combined_calls.append((t, ex)) or {
            **fake_desc("gatos"), "prob": 0.85 if t == "d3" else 0.2, "reason": f"razón {t}",
        },
    )
    monkeypatch.setattr(describe, "describe_claude", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no debe llamarse")))
    monkeypatch.setattr(describe, "judge", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no debe llamarse")))

    model = pipeline.load_model(conn)
    assert pipeline.refine_finalists(s, conn, model, random.Random(0)) == 3
    assert len(combined_calls) == 3
    assert {v for v, _, _ in combined_calls[0][1]} == {2, -1}

    # Incluso un candidato marcado explore=1 entra al cupo normal si judge_prob >= 0.7.
    high = conn.execute("SELECT id FROM memes WHERE title = 'd3'").fetchone()[0]
    db.update(conn, high, explore=1, judge_prob=0.95)
    conn.commit()
    picked = pipeline.choose(s, conn, 2, 0, random.Random(0))
    assert picked[0]["id"] == high


def test_describe_retries_before_error(tmp_path, monkeypatch):
    s = config.Settings(root=tmp_path, max_attempts=2)
    conn = db.connect(s.db_path)
    p = tmp_path / "img.png"
    p.write_bytes(b"x")
    mid = db.insert_post(conn, {
        "source": "r/a", "post_id": "p1", "url": "u1", "permalink": "l1",
        "title": "t1", "score": 1, "created_utc": 0.0, "pop": 1.0, "local_path": str(p),
    })
    conn.commit()
    monkeypatch.setattr(images, "phash", lambda path: "0000000000000000")
    monkeypatch.setattr(images, "is_duplicate", lambda c, i, h: False)
    monkeypatch.setattr(describe, "describe_local", lambda *a: (_ for _ in ()).throw(RuntimeError("ollama timeout")))

    model = pipeline.load_model(conn)
    pipeline.describe_new(s, conn, model)
    row = conn.execute("SELECT status, attempts, last_error FROM memes WHERE id = ?", (mid,)).fetchone()
    assert row["status"] == "new" and row["attempts"] == 1 and "ollama timeout" in row["last_error"]

    pipeline.describe_new(s, conn, model)
    row = conn.execute("SELECT status, attempts FROM memes WHERE id = ?", (mid,)).fetchone()
    assert row["status"] == "error" and row["attempts"] == 2


def test_cleanup_is_conservative(tmp_path):
    import time

    s = config.Settings(root=tmp_path, expired_image_days=14, sent_image_days=30)
    conn = db.connect(s.db_path)
    now = time.time()

    def make(name, status, age_days, voted=False):
        p = tmp_path / f"{name}.jpg"
        p.write_bytes(b"abcd")
        mid = db.insert_post(conn, {
            "source": "r/a", "post_id": name, "url": name, "permalink": name,
            "title": name, "score": 0, "created_utc": now - age_days * 86400, "pop": 0.5,
            "local_path": str(p),
        })
        db.update(conn, mid, status=status, fetched_at=now - age_days * 86400,
                  sent_at=(now - age_days * 86400) if status == "sent" else None)
        if voted:
            db.record_vote(conn, mid, 1)
        return mid, p

    _, p_dup = make("dup", "dup", 1)
    _, p_rej = make("rej", "rejected", 1)
    _, p_err = make("err", "error", 1)
    _, p_old_new = make("old_new", "new", 20)
    _, p_fresh_new = make("fresh_new", "new", 5)
    _, p_recent_sent = make("recent_sent", "sent", 10)
    _, p_old_sent = make("old_sent", "sent", 40)
    _, p_old_voted = make("old_voted", "sent", 90, voted=True)
    conn.commit()

    count, freed = pipeline.cleanup(s, conn, dry_run=True)
    assert count == 5 and freed == 20 and p_dup.exists()

    count, freed = pipeline.cleanup(s, conn)
    assert count == 5 and freed == 20
    for gone in (p_dup, p_rej, p_err, p_old_new, p_old_sent):
        assert not gone.exists()
    for kept in (p_fresh_new, p_recent_sent, p_old_voted):
        assert kept.exists()


def test_batch_lock_skips_when_held(tmp_path):
    import fcntl

    s = config.Settings(root=tmp_path)
    lock_path = tmp_path / "data" / "batch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert pipeline.run_batch(s, dry_run=True, skip_fetch=True) == []

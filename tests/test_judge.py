"""El juez: resúmenes atrasados, predicciones guardadas y orden por lo que estimó."""

import random

from meme_finder import config, db, describe, pipeline


def add(conn, tmp_path, i, **fields):
    path = tmp_path / f"{i}.png"
    path.write_bytes(b"x")
    meme_id = db.insert_post(conn, {
        "source": f"r/{i}", "post_id": f"p{i}", "url": f"u{i}", "permalink": f"l{i}", "title": str(i),
        "score": 0, "created_utc": 0.0, "pop": 0.5, "local_path": str(path)})
    db.update(conn, meme_id, **fields)
    return meme_id


def test_judge_orders_ready(tmp_path, monkeypatch):
    s = config.Settings(root=tmp_path, cold_start_votes=2)
    conn = db.connect(s.db_path)
    voted = [add(conn, tmp_path, i, status="sent", sent_at=float(i),
                 **({"summary": f"s{i}", "format": "otro"} if i else {})) for i in range(3)]
    for i, m in enumerate(voted):
        db.record_vote(conn, m, 1 if i == 1 else -1)
    ready = [add(conn, tmp_path, 10 + i, status="ready", summary="r", format="otro") for i in range(4)]
    conn.commit()

    described, seen = [], []
    monkeypatch.setattr(describe, "describe_claude", lambda s, p, t: described.append(t) or {"summary": "nuevo", "format": "otro"})

    def judge(s, path, title, examples):
        seen.append(examples)
        if title == "12":
            raise RuntimeError("falló")
        return {"prob": {"10": 0.1, "11": 0.9, "13": 0.5}[title], "reason": "x"}

    monkeypatch.setattr(describe, "judge", judge)
    model = pipeline.load_model(conn)
    assert pipeline.judge_ready(s, conn, model) == 3
    assert described == ["0"]  # sólo el votado que no tenía resumen
    assert seen[0] == [(-1, "otro", "nuevo"), (1, "otro", "s1"), (-1, "otro", "s2")]

    row = conn.execute("SELECT * FROM memes WHERE id = ?", (ready[1],)).fetchone()
    assert row["judge_prob"] == 0.9 and row["model_score"] is not None
    picked = [r["id"] for r in pipeline.choose(s, conn, 3, 0, random.Random(0))]
    assert picked[0] == ready[1] and ready[0] not in picked  # el que falló va con la mediana

    # No se vuelve a evaluar lo ya evaluado; sólo se reintenta el que falló.
    seen.clear()
    assert pipeline.judge_ready(s, conn, model) == 0
    assert len(seen) == 1

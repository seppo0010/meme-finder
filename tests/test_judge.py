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


def test_format_votes_binary():
    txt = describe._format_votes([(2, "historieta", "genial"), (1, "otro", "bien"), (-1, "otro", "mal")])
    assert txt == "👍 [historieta] genial\n👍 [otro] bien\n👎 [otro] mal"


def test_judge_ready_respects_cap(tmp_path, monkeypatch):
    s = config.Settings(root=tmp_path, cold_start_votes=2, judge_max_per_batch=2)
    conn = db.connect(s.db_path)
    for i in range(2):
        m = add(conn, tmp_path, i, status="sent", sent_at=float(i), summary=f"s{i}", format="otro")
        db.record_vote(conn, m, 2 if i == 0 else -1)
    for i in range(5):
        add(conn, tmp_path, 10 + i, status="ready", summary="r", format="otro")
    conn.commit()

    calls = []
    monkeypatch.setattr(describe, "judge", lambda s, p, t, ex: calls.append(t) or {"prob": 0.5, "reason": "ok"})
    assert pipeline.judge_ready(s, conn, pipeline.load_model(conn)) == 2
    assert len(calls) == 2


def test_gemini_backend_request_and_response(tmp_path, monkeypatch):
    import httpx
    from PIL import Image

    img_path = tmp_path / "m.png"
    Image.new("RGB", (16, 16), (120, 80, 40)).save(img_path)
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        seen["headers"] = headers
        seen["payload"] = json
        body = {
            "candidates": [{
                "content": {
                    "parts": [{"text": '{"prob": 73, "reason": "buen remate"}'}]
                }
            }]
        }
        return httpx.Response(200, json=body)

    monkeypatch.setattr(describe.httpx, "post", fake_post)
    s = config.Settings(
        judge_backend="gemini",
        gemini_api_key="test-key",
        gemini_model="models/gemini-3.5-flash-lite",
    )
    out = describe.judge(s, img_path, "titulo", [(2, "historieta", "muy bueno")])
    assert out == {"prob": 0.73, "reason": "buen remate"}
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    assert seen["headers"]["x-goog-api-key"] == "test-key"
    gen = seen["payload"]["generationConfig"]
    assert gen["response_mime_type"] == "application/json"
    assert gen["response_schema"] == describe.JUDGE_SCHEMA
    assert seen["payload"]["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/jpeg"
    assert "🤣" not in seen["payload"]["contents"][0]["parts"][0]["text"]
    assert "👍" in seen["payload"]["contents"][0]["parts"][0]["text"]

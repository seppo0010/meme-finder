"""Tests de métricas de evaluación."""

import json

from meme_finder import db, eval as eval_mod


def test_metrics_basic():
    labels = [0, 0, 1, 1]
    probs = [0.1, 0.4, 0.6, 0.9]
    assert eval_mod.roc_auc(labels, probs) == 1.0
    assert eval_mod.roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert eval_mod.roc_auc([1, 1], [0.2, 0.8]) is None
    assert eval_mod.brier_score(labels, probs) < 0.1
    assert eval_mod.log_loss(labels, probs) < 0.4
    buckets = eval_mod.calibration_buckets(labels, probs, n_bins=5)
    assert sum(b["n"] for b in buckets) == 4


def test_evaluate_file_handles_0_100_scale(tmp_path):
    conn = db.connect(tmp_path / "m.db")
    ids = []
    for i in range(4):
        mid = db.insert_post(conn, {
            "source": "r/a", "post_id": f"p{i}", "url": f"u{i}", "permalink": f"l{i}",
            "title": f"t{i}", "score": 0, "created_utc": 0.0, "pop": 0.5,
        })
        db.record_vote(conn, mid, 1 if i >= 2 else -1)
        ids.append(mid)
    conn.commit()
    f = tmp_path / "juez.json"
    f.write_text(json.dumps({str(ids[0]): {"prob": 10}, str(ids[1]): {"prob": 30},
                             str(ids[2]): {"prob": 70}, str(ids[3]): {"prob": 90}}))
    res = eval_mod.evaluate_file(conn, f)
    assert res["n"] == 4 and res["pos"] == 2 and res["auc"] == 1.0
    assert "AUC=1.000" in eval_mod.format_report([res])
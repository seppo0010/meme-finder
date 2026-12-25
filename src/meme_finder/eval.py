"""Evaluación de predicciones del juez y del ranking contra votos reales."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from . import db


def roc_auc(labels: list[int], scores: list[float]) -> float | None:
    """ROC-AUC por Mann-Whitney U con manejo de empates (0..1)."""
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def brier_score(labels: list[int], probs: list[float]) -> float | None:
    if not labels:
        return None
    return sum((p - y) ** 2 for y, p in zip(labels, probs)) / len(labels)


def log_loss(labels: list[int], probs: list[float]) -> float | None:
    if not labels:
        return None
    eps = 1e-6
    total = 0.0
    for y, p in zip(labels, probs):
        p = min(1.0 - eps, max(eps, p))
        total -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return total / len(labels)


def calibration_buckets(labels: list[int], probs: list[float], n_bins: int = 5) -> list[dict]:
    bins = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        idxs = [
            j for j, p in enumerate(probs)
            if (lo <= p < hi) or (i == n_bins - 1 and p == 1.0)
        ]
        if not idxs:
            continue
        bins.append({
            "range": f"{int(lo * 100):>2}-{int(hi * 100):>3}%",
            "n": len(idxs),
            "pred": sum(probs[j] for j in idxs) / len(idxs),
            "actual": sum(labels[j] for j in idxs) / len(idxs),
        })
    return bins


def _metrics(name: str, labels: list[int], scores: list[float], is_prob: bool = True) -> dict:
    return {
        "name": name,
        "n": len(labels),
        "pos": sum(labels),
        "auc": roc_auc(labels, scores),
        "brier": brier_score(labels, scores) if is_prob else None,
        "logloss": log_loss(labels, scores) if is_prob else None,
        "buckets": calibration_buckets(labels, scores) if is_prob else [],
    }


def _loo_rates(rows: list[sqlite3.Row], key_fn, prior: float = 2.0, base: float = 0.2) -> list[float]:
    """Leave-one-out smoothed positive rate para usar como baseline sin fuga."""
    pos_counts: dict[str, int] = {}
    tot_counts: dict[str, int] = {}
    for r in rows:
        k = key_fn(r)
        if not k:
            continue
        tot_counts[k] = tot_counts.get(k, 0) + 1
        pos_counts[k] = pos_counts.get(k, 0) + (1 if r["vote"] > 0 else 0)
    out = []
    for r in rows:
        k = key_fn(r)
        if not k:
            out.append(base)
            continue
        t = tot_counts[k] - 1
        p = pos_counts[k] - (1 if r["vote"] > 0 else 0)
        out.append((p + prior * base) / (t + prior))
    return out


def evaluate_db(conn: sqlite3.Connection) -> list[dict]:
    voted = db.voted_memes(conn)
    out = []
    judged = [r for r in voted if r["judge_prob"] is not None]
    if judged:
        labels = [1 if r["vote"] > 0 else 0 for r in judged]
        probs = [float(r["judge_prob"]) for r in judged]
        out.append(_metrics("juez (en vivo)", labels, probs, is_prob=True))
    scored = [r for r in voted if r["model_score"] is not None]
    if scored:
        labels = [1 if r["vote"] > 0 else 0 for r in scored]
        scores = [float(r["model_score"]) for r in scored]
        out.append(_metrics("model_score (en vivo)", labels, scores, is_prob=False))
    if voted:
        labels = [1 if r["vote"] > 0 else 0 for r in voted]
        base = sum(labels) / len(labels)
        out.append(_metrics("baseline fuente (LOO)", labels, _loo_rates(voted, lambda r: r["source"], base=base)))
        out.append(_metrics("baseline formato (LOO)", labels, _loo_rates(voted, lambda r: r["format"], base=base)))
    return out


def evaluate_file(conn: sqlite3.Connection, path: Path) -> dict:
    """Evalúa un JSON de predicciones {meme_id: {prob: 0..100|0..1} | float} contra la base."""
    data = json.loads(path.read_text())
    votes = {r["id"]: 1 if r["vote"] > 0 else 0 for r in db.voted_memes(conn)}
    labels, probs = [], []
    for k, v in data.items():
        try:
            meme_id = int(k)
        except ValueError:
            continue
        if meme_id not in votes:
            continue
        raw = v.get("prob") if isinstance(v, dict) else v
        if raw is None:
            continue
        p = float(raw)
        if p > 1.0:
            p /= 100.0
        labels.append(votes[meme_id])
        probs.append(min(1.0, max(0.0, p)))
    return _metrics(path.name, labels, probs, is_prob=True)


def format_report(results: list[dict]) -> str:
    if not results:
        return "Sin datos suficientes para evaluar."
    lines = []
    for r in results:
        auc = f"{r['auc']:.3f}" if r["auc"] is not None else "n/a"
        parts = [f"{r['name']}: n={r['n']} (👍 {r['pos']})", f"AUC={auc}"]
        if r["brier"] is not None:
            parts.append(f"Brier={r['brier']:.3f}")
        if r["logloss"] is not None:
            parts.append(f"LogLoss={r['logloss']:.3f}")
        lines.append("  ".join(parts))
        for b in r["buckets"]:
            lines.append(
                f"    {b['range']}: n={b['n']:3}  pred={b['pred']:.0%}  real={b['actual']:.0%}"
            )
    return "\n".join(lines)

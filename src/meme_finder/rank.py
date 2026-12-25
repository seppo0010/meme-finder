"""Ranking: afinidad con lo votado + popularidad, con variedad y exploración."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

NEIGHBORS = 10
SOURCE_PRIOR = 3.0  # votos "virtuales" neutros por fuente
AUTHOR_PRIOR = 2.0  # votos "virtuales" por cuenta, con el valor de su fuente
MAX_PER_SOURCE = 2  # por tanda


@dataclass
class Item:
    id: int
    source: str
    pop: float
    topics: list[str] = field(default_factory=list)
    embedding: np.ndarray | None = None
    author: str | None = None
    vote: int | None = None  # sólo para memes ya votados
    score: float = 0.0
    novelty: float = 0.0


@dataclass
class Model:
    """Lo aprendido de los votos."""

    embeddings: np.ndarray  # (n, d) normalizados
    weights: np.ndarray  # (n,) voto: -1, 1, 2
    source_pref: dict[str, float]
    seen_topics: set[str]
    n_votes: int
    author_votes: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def from_votes(cls, voted: list[Item]) -> "Model":
        with_emb = [v for v in voted if v.embedding is not None]
        if with_emb:
            emb = np.stack([_unit(v.embedding) for v in with_emb])
            w = np.array([v.vote for v in with_emb], dtype=np.float32)
        else:
            emb, w = np.zeros((0, 1), dtype=np.float32), np.zeros(0, dtype=np.float32)
        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for v in voted:
            sums[v.source] += v.vote
            counts[v.source] += 1
        source_pref = {s: sums[s] / (counts[s] + SOURCE_PRIOR) for s in sums}
        authors: dict[str, list[int]] = defaultdict(list)
        for v in voted:
            if v.author:
                authors[v.author].append(v.vote)
        topics = {t for v in voted for t in v.topics}
        return cls(emb, w, source_pref, topics, len(voted), dict(authors))

    def origin_pref(self, item: Item) -> float:
        """Preferencia (-1..2) por la cuenta; con pocos votos se acerca a la de su fuente."""
        src = self.source_pref.get(item.source, 0.0)
        votes = self.author_votes.get(item.author, []) if item.author else []
        return (sum(votes) + AUTHOR_PRIOR * src) / (len(votes) + AUTHOR_PRIOR)

    def affinity(self, emb: np.ndarray | None) -> float:
        """Promedio de votos de los vecinos más parecidos, escalado a 0..1."""
        if emb is None or len(self.weights) == 0:
            return 0.5
        sims = self.embeddings @ _unit(emb)
        k = min(NEIGHBORS, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        s = np.clip(sims[idx], 0.0, None) ** 3  # que los muy parecidos pesen más
        if s.sum() <= 1e-9:
            return 0.5
        avg = float((s * self.weights[idx]).sum() / s.sum())  # -1..2
        return (avg + 1) / 3

    def novelty(self, item: Item) -> float:
        """1 = nada parecido a lo ya votado."""
        parts = []
        if item.embedding is not None and len(self.weights):
            parts.append(1 - float(np.max(self.embeddings @ _unit(item.embedding))))
        if item.topics:
            parts.append(sum(t not in self.seen_topics for t in item.topics) / len(item.topics))
        return float(np.mean(parts)) if parts else 1.0


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n else v


def score(items: list[Item], model: Model, cold_start_votes: int) -> list[Item]:
    warm = model.n_votes >= cold_start_votes
    for it in items:
        src = (model.origin_pref(it) + 1) / 3  # -1..2 → 0..1
        if warm:
            it.score = 0.6 * model.affinity(it.embedding) + 0.15 * src + 0.25 * it.pop
        else:
            # Arranque en frío: popularidad, con un empujón leve por fuente.
            it.score = 0.85 * it.pop + 0.15 * src
        it.novelty = model.novelty(it)
    return sorted(items, key=lambda i: i.score, reverse=True)


def pick(
    ranked: list[Item],
    n: int,
    n_explore: int,
    rng: random.Random | None = None,
    taken_sources: list[str] | None = None,
) -> tuple[list[Item], list[Item]]:
    """Elige n: los mejores con variedad de fuente/tema, y n_explore de exploración.

    Devuelve (elegidos por puntaje, elegidos por exploración)."""
    rng = rng or random.Random()
    n_explore = min(n_explore, n)
    per_source: dict[str, int] = defaultdict(int)
    for s in taken_sources or []:
        per_source[s] += 1
    chosen: list[Item] = []
    used_topics: set[str] = set()

    pool = list(ranked)
    while len(chosen) < n - n_explore and pool:
        # Penaliza repetir temas dentro de la misma tanda.
        best = max(
            pool,
            key=lambda i: i.score
            - 0.1 * len(used_topics.intersection(i.topics))
            - (1.0 if per_source[i.source] >= MAX_PER_SOURCE else 0.0),
        )
        pool.remove(best)
        chosen.append(best)
        per_source[best.source] += 1
        used_topics.update(best.topics)

    explored: list[Item] = []
    if n_explore and pool:
        # Entre los medianamente populares, los más novedosos; al azar entre los 5 primeros.
        decent = [i for i in pool if i.pop >= 0.4] or pool
        decent.sort(key=lambda i: i.novelty, reverse=True)
        top = decent[:5]
        explored = rng.sample(top, min(n_explore, len(top)))
    return chosen, explored

"""Estado en SQLite: memes vistos, sus descripciones, envíos y votos."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS memes (
    id            INTEGER PRIMARY KEY,
    source        TEXT NOT NULL,
    author        TEXT,           -- cuenta que lo publicó: @usuario@instancia o tumblr:blog
    post_id       TEXT NOT NULL UNIQUE,
    url           TEXT NOT NULL,
    permalink     TEXT,
    title         TEXT,
    score         INTEGER DEFAULT 0,
    created_utc   REAL,
    fetched_at    REAL,
    pop           REAL,           -- popularidad normalizada 0..1 dentro de su fuente
    local_path    TEXT,
    phash         TEXT,
    status        TEXT NOT NULL DEFAULT 'new',
        -- new → described → ready → sent ; o dup / rejected / error
    desc_local    TEXT,
    desc_claude   TEXT,
    lang          TEXT,
    topics        TEXT,           -- JSON: lista de temas
    humor         TEXT,
    template      TEXT,
    embedding     BLOB,
    summary       TEXT,           -- una línea de Claude, ejemplo para el juez
    format        TEXT,
    judge_prob    REAL,           -- 0..1, lo que predijo el juez antes de tu voto
    judge_reason  TEXT,
    model_score   REAL,           -- puntaje del ranking sin juez en ese momento, para comparar
    sent_at       REAL,
    tg_message_id INTEGER,
    explore       INTEGER DEFAULT 0,
    requested     INTEGER DEFAULT 0,  -- 1 si lo pediste con /mas (no cuenta para el tope diario)
    attempts      INTEGER DEFAULT 0,
    last_error    TEXT
);
CREATE INDEX IF NOT EXISTS memes_status ON memes(status);
CREATE INDEX IF NOT EXISTS memes_url ON memes(url);

CREATE TABLE IF NOT EXISTS votes (
    meme_id INTEGER PRIMARY KEY REFERENCES memes(id),
    vote    INTEGER NOT NULL,   -- -1 👎, 1 👍, 2 🤣
    at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS source_stats (
    source       TEXT PRIMARY KEY,
    posts_per_day REAL,
    checked_at   REAL
);
"""

VOTE_VALUES = {"down": -1, "up": 1, "lol": 2}


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(memes)")}
    if "requested" not in cols:  # bases creadas antes de esta columna
        conn.execute("ALTER TABLE memes ADD COLUMN requested INTEGER DEFAULT 0")
    if "author" not in cols:
        conn.execute("ALTER TABLE memes ADD COLUMN author TEXT")
        rows = conn.execute("SELECT id, source, permalink FROM memes").fetchall()
        conn.executemany(
            "UPDATE memes SET author = ? WHERE id = ?",
            [(a, r["id"]) for r in rows if (a := author_from_permalink(r["source"], r["permalink"]))],
        )
        conn.commit()
    for col, kind in (("summary", "TEXT"), ("format", "TEXT"), ("judge_prob", "REAL"),
                      ("judge_reason", "TEXT"), ("model_score", "REAL"),
                      ("attempts", "INTEGER DEFAULT 0"), ("last_error", "TEXT")):
        if col not in cols:
            conn.execute(f"ALTER TABLE memes ADD COLUMN {col} {kind}")
    return conn


def author_from_permalink(source: str, link: str | None) -> str | None:
    """La cuenta según el link, para memes guardados antes de que existiera la columna author."""
    link = link or ""
    if source.startswith("mastodon:"):
        m = re.match(r"https://([^/]+)/@([^/@]+)/\d+$", link)
        return f"@{m[2]}@{m[1]}".lower() if m else None
    if source.startswith("tumblr:"):
        m = re.match(r"https://(?:www\.tumblr\.com/blog/view/([^/]+)|([^/.]+)\.tumblr\.com)/", link)
        return f"tumblr:{m[1] or m[2]}".lower() if m else None
    return None


def to_blob(vec: np.ndarray | list[float] | None) -> bytes | None:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes | None) -> np.ndarray | None:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def known(conn: sqlite3.Connection, post_id: str, url: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM memes WHERE post_id = ? OR url = ? LIMIT 1", (post_id, url)
    ).fetchone()
    return row is not None


def insert_post(conn: sqlite3.Connection, post: dict) -> int | None:
    if known(conn, post["post_id"], post["url"]):
        return None
    cur = conn.execute(
        """INSERT INTO memes (source, author, post_id, url, permalink, title, score,
                              created_utc, fetched_at, pop, local_path)
           VALUES (:source, :author, :post_id, :url, :permalink, :title, :score,
                   :created_utc, :fetched_at, :pop, :local_path)""",
        {"local_path": None, "author": None, **post, "fetched_at": time.time()},
    )
    return cur.lastrowid


def update(conn: sqlite3.Connection, meme_id: int, **fields) -> None:
    if "topics" in fields and not isinstance(fields["topics"], (str, type(None))):
        fields["topics"] = json.dumps(fields["topics"], ensure_ascii=False)
    if "embedding" in fields and not isinstance(fields["embedding"], (bytes, type(None))):
        fields["embedding"] = to_blob(fields["embedding"])
    cols = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE memes SET {cols} WHERE id = ?", (*fields.values(), meme_id))


def start_of_today() -> float:
    now = datetime.now()
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def sent_today(conn: sqlite3.Connection, include_requested: bool = False) -> int:
    """Memes enviados hoy. Por defecto sólo los automáticos, que son los que cuentan para el tope."""
    extra = "" if include_requested else " AND NOT requested"
    return conn.execute(
        f"SELECT COUNT(*) FROM memes WHERE status = 'sent' AND sent_at >= ?{extra}",
        (start_of_today(),),
    ).fetchone()[0]


def record_vote(conn: sqlite3.Connection, meme_id: int, vote: int) -> None:
    conn.execute(
        """INSERT INTO votes (meme_id, vote, at) VALUES (?, ?, ?)
           ON CONFLICT(meme_id) DO UPDATE SET vote = excluded.vote, at = excluded.at""",
        (meme_id, vote, time.time()),
    )
    conn.commit()


def voted_memes(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT m.*, v.vote FROM votes v JOIN memes m ON m.id = v.meme_id"""
    ).fetchall()


def voted_ids(conn: sqlite3.Connection) -> set[int]:
    return {r[0] for r in conn.execute("SELECT meme_id FROM votes").fetchall()}


def topics_of(row: sqlite3.Row) -> list[str]:
    try:
        return json.loads(row["topics"] or "[]")
    except json.JSONDecodeError:
        return []

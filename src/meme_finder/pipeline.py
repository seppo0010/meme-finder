"""Una tanda: buscar → describir → rankear → `claude -p` a finalistas → enviar."""

from __future__ import annotations

import asyncio
import logging
import random
import sqlite3
import time
from pathlib import Path

from . import db, describe, images, rank, sources
from .config import Settings

log = logging.getLogger(__name__)

CANDIDATE_MAX_AGE = 3 * 86400  # no mandar cosas buscadas hace más de 3 días


# ---------- fuentes ----------

def fetch(s: Settings, conn: sqlite3.Connection) -> int:
    new = 0
    for p in sources.fetch_all(s):
        if db.insert_post(conn, p) is not None:
            new += 1
    conn.commit()
    log.info("%d posts nuevos", new)
    return new


# ---------- modelo de gustos ----------

def _item(row) -> rank.Item:
    keys = row.keys()
    return rank.Item(
        id=row["id"],
        source=row["source"],
        author=row["author"],
        pop=row["pop"] or 0.0,
        topics=db.topics_of(row),
        embedding=db.from_blob(row["embedding"]),
        vote=row["vote"] if "vote" in keys else None,
    )


def load_model(conn: sqlite3.Connection) -> rank.Model:
    return rank.Model.from_votes([_item(r) for r in db.voted_memes(conn)])


def _candidates(conn: sqlite3.Connection, statuses: tuple[str, ...]) -> list[sqlite3.Row]:
    marks = ",".join("?" * len(statuses))
    return conn.execute(
        f"SELECT * FROM memes WHERE status IN ({marks}) AND fetched_at >= ?",
        (*statuses, time.time() - CANDIDATE_MAX_AGE),
    ).fetchall()


# ---------- descripción ----------

def describe_new(s: Settings, conn: sqlite3.Connection, model: rank.Model) -> int:
    """Descarga y describe con el modelo local a los mejores posts nuevos."""
    rows = {r["id"]: r for r in _candidates(conn, ("new",))}
    ranked = rank.score([_item(r) for r in rows.values()], model, s.cold_start_votes)
    done = 0
    for it in ranked:
        if done >= s.candidates_per_batch:
            break
        row = rows[it.id]
        try:
            if row["local_path"]:  # ya descargada por la fuente (Telegram)
                path = Path(row["local_path"])
            else:
                path = images.download(row["url"], s.images_dir, row["id"], s.user_agent)
            h = images.phash(path)
            db.update(conn, row["id"], local_path=str(path), phash=h)
            if images.is_duplicate(conn, row["id"], h):
                db.update(conn, row["id"], status="dup")
                path.unlink(missing_ok=True)
                conn.commit()
                continue
            # Commit antes del modelo local: si no, la base queda bloqueada para
            # escritura durante toda la inferencia y el bot no puede guardar votos.
            conn.commit()
            d = describe.describe_local(s, path, row["title"])
            if not d["is_meme"]:
                db.update(conn, row["id"], status="rejected", desc_local=d["description"])
                conn.commit()
                continue
            emb = describe.embed(s, describe.embedding_text(row["title"], d))
            db.update(
                conn, row["id"], status="described", desc_local=d["description"],
                lang=d["language"], topics=d["topics"], humor=d["humor"],
                template=d["template"], embedding=emb,
            )
            done += 1
        except Exception as e:
            log.warning("Falló meme %s (%s): %s", row["id"], row["url"], e)
            db.update(conn, row["id"], status="error")
        conn.commit()
    log.info("%d memes descriptos localmente", done)
    return done


def refine_finalists(s: Settings, conn: sqlite3.Connection, model: rank.Model, rng: random.Random) -> int:
    """Pasa por `claude -p` a los mejores descriptos (y a uno de exploración)."""
    rows = {r["id"]: r for r in _candidates(conn, ("described",))}
    ranked = rank.score([_item(r) for r in rows.values()], model, s.cold_start_votes)
    best, explore = rank.pick(ranked, s.finalists_per_batch, 1 if s.explore_per_batch else 0, rng)
    done = 0
    for it in best + explore:
        row = rows[it.id]
        is_explore = int(it in explore)
        if not s.use_claude:
            db.update(conn, it.id, status="ready", explore=is_explore)
            conn.commit()
            continue
        try:
            d = describe.describe_claude(s, Path(row["local_path"]), row["title"])
        except Exception as e:
            log.warning("claude -p falló para %s, uso la descripción local: %s", it.id, e)
            db.update(conn, it.id, status="ready", explore=is_explore)
            conn.commit()
            continue
        if not d["is_meme"]:
            db.update(conn, it.id, status="rejected", desc_claude=d["description"])
        else:
            emb = describe.embed(s, describe.embedding_text(row["title"], d))
            db.update(
                conn, it.id, status="ready", explore=is_explore, desc_claude=d["description"],
                lang=d["language"], topics=d["topics"], humor=d["humor"],
                template=d["template"], embedding=emb,
            )
            done += 1
        conn.commit()
    log.info("%d finalistas refinados con claude", done)
    return done


# ---------- selección y envío ----------

def choose(
    s: Settings, conn: sqlite3.Connection, n: int, n_explore: int, rng: random.Random,
    statuses: tuple[str, ...] = ("ready",),
) -> list[sqlite3.Row]:
    model = load_model(conn)
    rows = {r["id"]: r for r in _candidates(conn, statuses)}
    ranked = rank.score([_item(r) for r in rows.values()], model, s.cold_start_votes)
    # Los marcados para explorar sólo entran por el cupo de exploración.
    explore_ids = {i for i, r in rows.items() if r["explore"]}
    normal = [it for it in ranked if it.id not in explore_ids]
    explorable = [it for it in ranked if it.id in explore_ids] or normal
    best, _ = rank.pick(normal, n - n_explore, 0, rng)
    rest = [it for it in explorable if it not in best]
    _, explore = rank.pick(rest, n_explore, n_explore, rng)
    picked = best + explore
    if len(picked) < n:  # si no alcanzó la exploración, completo con los mejores
        extra = [it for it in normal if it not in picked]
        picked += extra[: n - len(picked)]
    out = []
    for it in picked:
        db.update(conn, it.id, explore=int(it in explore))
        out.append(conn.execute("SELECT * FROM memes WHERE id = ?", (it.id,)).fetchone())
    conn.commit()
    return out


async def send(s: Settings, conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> int:
    from telegram import Bot

    if not (s.telegram_token and s.telegram_chat_id):
        raise SystemExit("Faltan TELEGRAM_TOKEN / TELEGRAM_CHAT_ID en .env")
    from .telegram_send import send_meme

    sent = 0
    async with Bot(s.telegram_token) as bot:
        for row in rows:
            msg_id = await send_meme(bot, s.telegram_chat_id, row)
            db.update(conn, row["id"], status="sent", sent_at=time.time(), tg_message_id=msg_id)
            conn.commit()
            sent += 1
    return sent


def remaining_today(s: Settings, conn: sqlite3.Connection) -> int:
    """Cupo que queda hoy para las tandas automáticas (lo pedido con /mas no cuenta)."""
    return max(0, s.daily_cap - db.sent_today(conn))


def choose_on_demand(s: Settings, conn: sqlite3.Connection, n: int, rng: random.Random) -> list[sqlite3.Row]:
    """Para /mas: primero los listos; si no alcanzan, completa con los descriptos localmente."""
    rows = choose(s, conn, n, 0, rng)
    if len(rows) < n:
        rows += choose(s, conn, n - len(rows), 0, rng, statuses=("described",))
    return rows


def run_batch(s: Settings, dry_run: bool = False, skip_fetch: bool = False) -> list[sqlite3.Row]:
    conn = db.connect(s.db_path)
    rng = random.Random()
    n = min(s.batch_size, remaining_today(s, conn))
    if n == 0:
        log.info("Ya se mandaron %d memes hoy; nada que hacer.", s.daily_cap)
        return []
    if not skip_fetch:
        fetch(s, conn)
    model = load_model(conn)
    describe_new(s, conn, model)
    refine_finalists(s, conn, model, rng)
    rows = choose(s, conn, n, min(s.explore_per_batch, n), rng)
    if dry_run:
        for r in rows:
            log.info("[dry-run] %s %s — %s", "🎲" if r["explore"] else "  ", r["source"], r["title"])
        return rows
    asyncio.run(send(s, conn, rows))
    log.info("Enviados %d memes", len(rows))
    return rows


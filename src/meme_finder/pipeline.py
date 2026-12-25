"""Una tanda: buscar → describir → rankear → `claude -p` a finalistas → enviar."""

from __future__ import annotations

import asyncio
import fcntl
import logging
import random
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from . import db, describe, images, rank, sources
from .config import Settings

log = logging.getLogger(__name__)

CANDIDATE_MAX_AGE = 3 * 86400  # no mandar cosas buscadas hace más de 3 días
EXPLORE_PROMOTE_PROB = 0.7  # si el juez le da >= 70%, puede entrar también al cupo normal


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
        format=row["format"] if "format" in keys else None,
        lang=row["lang"] if "lang" in keys else None,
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
            attempts = (row["attempts"] or 0) + 1
            err = str(e)[:500]
            log.warning("Falló meme %s (%s, intento %d/%d): %s", row["id"], row["url"], attempts, s.max_attempts, err)
            fields = {"attempts": attempts, "last_error": err}
            if attempts >= s.max_attempts:
                fields["status"] = "error"
            db.update(conn, row["id"], **fields)
        conn.commit()
    log.info("%d memes descriptos localmente", done)
    return done


def _claude_map(s: Settings, fn, rows: list[sqlite3.Row]) -> dict[int, dict | None]:
    """Corre fn(row) en paralelo; None donde falló. La base sólo se toca desde el hilo principal."""
    def one(row):
        try:
            return fn(row)
        except Exception as e:
            log.warning("%s falló para %s: %s", s.judge_backend, row["id"], e)
            return None

    with ThreadPoolExecutor(s.claude_workers) as ex:
        return dict(zip([r["id"] for r in rows], ex.map(one, rows)))


def _judge_examples(s: Settings, conn: sqlite3.Connection, model: rank.Model) -> list[tuple[int, str, str]]:
    if not (s.use_claude and s.use_judge) or model.n_votes < s.cold_start_votes:
        return []
    fill_summaries(s, conn)
    voted = sorted((r for r in db.voted_memes(conn) if r["summary"]), key=lambda r: r["sent_at"] or 0)
    examples = [(r["vote"], r["format"], r["summary"]) for r in voted[-s.judge_max_examples:]]
    return examples if len(examples) >= s.cold_start_votes else []


def refine_finalists(
    s: Settings, conn: sqlite3.Connection, model: rank.Model, rng: random.Random,
    examples: list[tuple[int, str, str]] | None = None,
) -> int:
    """Pasa por `claude -p` a los mejores descriptos (y a uno de exploración).

    Si el juez está activo y hay ejemplos suficientes, describe y juzga en una sola llamada."""
    rows = {r["id"]: r for r in _candidates(conn, ("described",))}
    ranked = rank.score([_item(r) for r in rows.values()], model, s.cold_start_votes)
    best, explore = rank.pick(ranked, s.finalists_per_batch, 1 if s.explore_per_batch else 0, rng)
    chosen = best + explore
    score_by_id = {it.id: it.score for it in chosen}
    use_combined = False
    if s.use_claude and s.use_judge and model.n_votes >= s.cold_start_votes:
        if examples is None:
            examples = _judge_examples(s, conn, model)
        use_combined = len(examples) >= s.cold_start_votes
    done = 0
    results = {}
    if s.use_claude:
        fn = (
            (lambda r: describe.describe_and_judge(s, Path(r["local_path"]), r["title"], examples))
            if use_combined
            else (lambda r: describe.describe_claude(s, Path(r["local_path"]), r["title"]))
        )
        results = _claude_map(s, fn, [rows[it.id] for it in chosen])
    for it in chosen:
        row = rows[it.id]
        is_explore = int(it in explore)
        if not s.use_claude:
            db.update(conn, it.id, status="ready", explore=is_explore)
            conn.commit()
            continue
        d = results[it.id]
        if d is None:  # falló: queda la descripción local
            db.update(conn, it.id, status="ready", explore=is_explore)
            conn.commit()
            continue
        if not d["is_meme"]:
            db.update(conn, it.id, status="rejected", desc_claude=d["description"])
        else:
            emb = describe.embed(s, describe.embedding_text(row["title"], d))
            fields = dict(
                status="ready", explore=is_explore, desc_claude=d["description"],
                lang=d["language"], topics=d["topics"], humor=d["humor"],
                template=d["template"], embedding=emb, summary=d["summary"], format=d["format"],
            )
            if use_combined and "prob" in d:
                fields["judge_prob"] = d["prob"]
                fields["judge_reason"] = d["reason"]
                fields["model_score"] = score_by_id[it.id]
            db.update(conn, it.id, **fields)
            done += 1
        conn.commit()
    log.info("%d finalistas refinados con %s%s", done, s.judge_backend, " (describe+juez)" if use_combined else "")
    return done


# ---------- juez de gusto ----------

def fill_summaries(s: Settings, conn: sqlite3.Connection) -> int:
    """Resume lo votado que no pasó por Claude (p. ej. pedido con /mas): son los ejemplos del juez."""
    voted = sorted(db.voted_memes(conn), key=lambda r: r["sent_at"] or 0, reverse=True)
    pending = [r for r in voted if not r["summary"] and (r["attempts"] or 0) < s.max_attempts]
    pending = [r for r in pending if r["local_path"] and Path(r["local_path"]).exists()]
    batch = pending[: s.summaries_per_batch]
    results = _claude_map(s, lambda r: describe.describe_claude(s, Path(r["local_path"]), r["title"]), batch)
    done = 0
    for row in batch:
        d = results[row["id"]]
        if d and d.get("summary"):
            db.update(conn, row["id"], summary=d["summary"], format=d["format"])
            done += 1
        else:
            attempts = (row["attempts"] or 0) + 1
            db.update(conn, row["id"], attempts=attempts, last_error="summary vacío o error de claude")
    conn.commit()
    return done


def judge_ready(
    s: Settings, conn: sqlite3.Connection, model: rank.Model,
    examples: list[tuple[int, str, str]] | None = None,
) -> int:
    """El juez estima cuánto te va a gustar cada meme listo que todavía no evaluó (con tope)."""
    if not (s.use_claude and s.use_judge) or model.n_votes < s.cold_start_votes:
        return 0
    if examples is None:
        examples = _judge_examples(s, conn, model)
    if len(examples) < s.cold_start_votes:
        return 0
    rows = [r for r in _candidates(conn, ("ready",)) if r["judge_prob"] is None and r["local_path"]]
    if not rows:
        return 0
    ranked = rank.score([_item(r) for r in rows], model, s.cold_start_votes)
    scores = {i.id: i.score for i in ranked}
    by_id = {r["id"]: r for r in rows}
    cap = s.judge_max_per_batch if s.judge_max_per_batch is not None else s.finalists_per_batch
    # Prioriza los de mayor puntaje y los candidatos de exploración; limita el backlog.
    ordered = sorted(ranked, key=lambda i: (bool(by_id[i.id]["explore"]), i.score), reverse=True)
    target = [by_id[i.id] for i in ordered[: max(0, cap)]]
    if not target:
        return 0
    results = _claude_map(s, lambda r: describe.judge(s, Path(r["local_path"]), r["title"], examples), target)
    done = 0
    for meme_id, d in results.items():
        if d:
            db.update(conn, meme_id, judge_prob=d["prob"], judge_reason=d["reason"], model_score=scores[meme_id])
            done += 1
    conn.commit()
    log.info("%d/%d memes evaluados por el juez (pendientes totales: %d)", done, len(target), len(rows))
    return done


def _apply_judge(ranked: list[rank.Item], rows: dict[int, sqlite3.Row]) -> list[rank.Item]:
    """Ordena por lo que estimó el juez. Lo que no pudo evaluar va con la mediana."""
    probs = [r["judge_prob"] for r in rows.values() if r["judge_prob"] is not None]
    if not probs:
        return ranked
    mid = median(probs)
    for it in ranked:
        prob = rows[it.id]["judge_prob"]
        it.score = mid if prob is None else prob
    return sorted(ranked, key=lambda i: i.score, reverse=True)  # estable: empata el puntaje anterior


# ---------- selección y envío ----------

def choose(
    s: Settings, conn: sqlite3.Connection, n: int, n_explore: int, rng: random.Random,
    statuses: tuple[str, ...] = ("ready",),
) -> list[sqlite3.Row]:
    model = load_model(conn)
    rows = {r["id"]: r for r in _candidates(conn, statuses)}
    ranked = rank.score([_item(r) for r in rows.values()], model, s.cold_start_votes)
    if s.use_judge:
        ranked = _apply_judge(ranked, rows)
    # Los marcados para explorar sólo entran por exploración, salvo que el juez los estime muy altos.
    explore_ids = {
        i for i, r in rows.items()
        if r["explore"] and (r["judge_prob"] is None or r["judge_prob"] < EXPLORE_PROMOTE_PROB)
    }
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
    def existing(rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
        return [r for r in rows if r["local_path"] and Path(r["local_path"]).exists()]

    rows = existing(choose(s, conn, n, 0, rng))
    if len(rows) < n:
        extra = existing(choose(s, conn, n - len(rows), 0, rng, statuses=("described",)))
        seen = {r["id"] for r in rows}
        rows += [r for r in extra if r["id"] not in seen]
    return rows


# ---------- limpieza conservadora de disco ----------

def cleanup(s: Settings, conn: sqlite3.Connection, dry_run: bool = False) -> tuple[int, int]:
    """Borra imágenes que ya no hacen falta, conservando siempre las de memes votados.

    - dup / rejected / error terminal: se borran enseguida.
    - new / described / ready vencidos: después de s.expired_image_days (14 d por defecto).
    - sent sin voto: después de s.sent_image_days (30 d por defecto).
    Devuelve (archivos_borrados, bytes_liberados)."""
    now = time.time()
    expired_cutoff = now - s.expired_image_days * 86400
    sent_cutoff = now - s.sent_image_days * 86400
    voted = db.voted_ids(conn)
    rows = conn.execute("SELECT id, status, fetched_at, sent_at, local_path FROM memes WHERE local_path IS NOT NULL").fetchall()
    removed = 0
    freed = 0
    for r in rows:
        if r["id"] in voted:
            continue
        st = r["status"]
        drop = (
            st in ("dup", "rejected", "error")
            or (st in ("new", "described", "ready") and (r["fetched_at"] or 0) < expired_cutoff)
            or (st == "sent" and (r["sent_at"] or r["fetched_at"] or 0) < sent_cutoff)
        )
        if not drop:
            continue
        path = Path(r["local_path"])
        size = path.stat().st_size if path.exists() else 0
        if not dry_run:
            path.unlink(missing_ok=True)
            db.update(conn, r["id"], local_path=None)
        removed += 1
        freed += size
    if not dry_run and removed:
        conn.commit()
    log.info("Limpieza%s: %d archivos (%.1f MB)", " [dry-run]" if dry_run else "", removed, freed / (1024 * 1024))
    return removed, freed


def run_batch(s: Settings, dry_run: bool = False, skip_fetch: bool = False) -> list[sqlite3.Row]:
    lock_path = s.root / "data" / "batch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("Otra tanda ya está corriendo; salteo.")
            return []
        return _run_batch_locked(s, dry_run=dry_run, skip_fetch=skip_fetch)


def _run_batch_locked(s: Settings, dry_run: bool = False, skip_fetch: bool = False) -> list[sqlite3.Row]:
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
    examples = _judge_examples(s, conn, model)
    refine_finalists(s, conn, model, rng, examples=examples)
    judge_ready(s, conn, model, examples=examples)
    rows = choose(s, conn, n, min(s.explore_per_batch, n), rng)
    if dry_run:
        for r in rows:
            log.info("[dry-run] %s %s — %s", "🎲" if r["explore"] else "  ", r["source"], r["title"])
        return rows
    asyncio.run(send(s, conn, rows))
    log.info("Enviados %d memes", len(rows))
    if s.cleanup_enabled:
        cleanup(s, conn)
    return rows


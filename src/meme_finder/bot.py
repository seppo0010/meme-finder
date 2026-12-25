"""Bot de Telegram siempre corriendo: registra votos y responde /stats y /mas."""

from __future__ import annotations

import logging
import random
import sqlite3
import time
from collections import defaultdict

from telegram import Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
)

from . import db, eval as eval_mod, pipeline
from .config import Settings
from .telegram_send import keyboard, send_meme

log = logging.getLogger(__name__)
VOTE_EMOJI = {-1: "👎", 1: "👍", 2: "🤣"}
MAS_MAX = 10  # por pedido, para no inundar el chat


def _allowed(s: Settings, update: Update) -> bool:
    return s.telegram_chat_id is not None and update.effective_chat.id == s.telegram_chat_id


def build(s: Settings) -> Application:
    if not s.telegram_token:
        raise SystemExit("Falta TELEGRAM_TOKEN en .env (creá el bot con @BotFather).")
    conn = db.connect(s.db_path)
    async def post_init(app: Application) -> None:
        # El menú de comandos que muestra Telegram al escribir "/".
        await app.bot.set_my_commands([
            ("stats", "Qué aprendí de tus votos"),
            ("mas", "Más memes ya (ej. /mas 3)"),
            ("start", "Ayuda"),
        ])

    app = Application.builder().token(s.telegram_token).post_init(post_init).build()

    async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id
        if s.telegram_chat_id is None:
            await update.message.reply_text(
                f"Tu chat id es {chat_id}. Ponelo en .env como TELEGRAM_CHAT_ID y reiniciá el bot."
            )
        elif _allowed(s, update):
            await update.message.reply_text(
                f"Hola. Te mando solo hasta {s.daily_cap} memes por día en tandas de {s.batch_size}.\n"
                "Votá con 👎 👍 🤣. /stats para ver qué aprendí, /mas (o /mas 3) si querés más."
            )

    async def on_vote(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        q = update.callback_query
        if not _allowed(s, update):
            await q.answer()
            return
        try:
            _, meme_id, key = q.data.split(":")
            meme_id, value = int(meme_id), db.VOTE_VALUES[key]
        except (ValueError, KeyError):
            await q.answer("Voto inválido")
            return
        try:
            db.record_vote(conn, meme_id, value)
        except sqlite3.OperationalError as e:  # p. ej. la tanda tiene la base bloqueada
            conn.rollback()
            log.warning("No pude guardar el voto de %s: %s", meme_id, e)
            await q.answer("La base está ocupada, probá de nuevo en un rato", show_alert=True)
            return
        await q.answer(f"Anotado {VOTE_EMOJI[value]}")
        try:
            await q.edit_message_reply_markup(keyboard(meme_id, selected=key))
        except Exception:  # el teclado ya estaba igual
            pass

    async def stats(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if _allowed(s, update):
            await update.message.reply_text(stats_text(s, conn))

    async def mas(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not _allowed(s, update):
            return
        try:
            n = int(ctx.args[0]) if ctx.args else 1
        except ValueError:
            n = 1
        n = max(1, min(n, MAS_MAX))
        rows = pipeline.choose_on_demand(s, conn, n, random.Random())
        if not rows:
            await update.message.reply_text("No me quedan candidatos; esperá a la próxima tanda.")
            return
        for row in rows:
            try:
                msg_id = await send_meme(ctx.bot, s.telegram_chat_id, row)
            except Exception as e:
                log.warning("Falló envío /mas para %s: %s", row["id"], e)
                continue
            try:
                db.update(conn, row["id"], status="sent", sent_at=time.time(),
                          tg_message_id=msg_id, requested=1)
                conn.commit()
            except sqlite3.OperationalError as e:
                conn.rollback()
                log.warning("No pude actualizar estado de %s tras /mas: %s", row["id"], e)
                await update.message.reply_text("La base está ocupada, probá de nuevo en un rato.")
                return
        if len(rows) < n:
            await update.message.reply_text(f"Sólo tenía {len(rows)}; esperá a la próxima tanda para más.")

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CommandHandler("mas", mas))
    app.add_handler(CallbackQueryHandler(on_vote, pattern=r"^v:"))
    return app


def stats_text(s: Settings, conn) -> str:
    voted = db.voted_memes(conn)
    if not voted:
        return "Todavía no votaste nada."
    counts = defaultdict(int)
    by_topic: dict[str, list[int]] = defaultdict(list)
    by_source: dict[str, list[int]] = defaultdict(list)
    by_author: dict[str, list[int]] = defaultdict(list)
    by_lang: dict[str, list[int]] = defaultdict(list)
    by_format: dict[str, list[int]] = defaultdict(list)
    by_explore: dict[str, list[int]] = defaultdict(list)
    for r in voted:
        v = r["vote"]
        counts[v] += 1
        by_source[r["source"]].append(v)
        if r["author"]:
            by_author[r["author"]].append(v)
        by_lang[r["lang"] or "?"].append(v)
        by_format[r["format"] or "?"].append(v)
        by_explore["exploración" if r["explore"] else "normal"].append(v)
        for t in db.topics_of(r):
            by_topic[t].append(v)

    def top(d: dict[str, list[int]], n: int, best: bool, min_n: int = 2) -> str:
        items = [
            (k, sum(vs) / len(vs), sum(v > 0 for v in vs) / len(vs), len(vs))
            for k, vs in d.items() if len(vs) >= min_n
        ]
        items.sort(key=lambda x: (x[1], x[2]), reverse=best)
        return "\n".join(f"  {k}: {avg:+.1f} · {rate:.0%} ({c})" for k, avg, rate, c in items[:n]) or "  (pocos datos)"

    warm = len(voted) >= s.cold_start_votes
    judged_rows = [r for r in voted if r["judge_prob"] is not None]
    judged: dict[bool, list[float]] = {True: [], False: []}
    for r in judged_rows:
        judged[r["vote"] > 0].append(r["judge_prob"])

    def mean(xs: list[float]) -> str:
        return f"{sum(xs) / len(xs):.0%} ({len(xs)})" if xs else "sin datos"

    judge_line = f"Juez, promedio que estimó: 👍 {mean(judged[True])}, 👎 {mean(judged[False])}"
    if len(judged_rows) >= 10:
        auc = eval_mod.roc_auc(
            [1 if r["vote"] > 0 else 0 for r in judged_rows],
            [float(r["judge_prob"]) for r in judged_rows],
        )
        if auc is not None:
            judge_line += f" · AUC {auc:.2f}"

    q = {r["status"]: r["n"] for r in conn.execute("SELECT status, COUNT(*) n FROM memes GROUP BY status")}
    fresh_cut = time.time() - pipeline.CANDIDATE_MAX_AGE
    unjudged_ready = conn.execute(
        "SELECT COUNT(*) FROM memes WHERE status = 'ready' AND judge_prob IS NULL AND fetched_at >= ?",
        (fresh_cut,),
    ).fetchone()[0]

    curated = {a.lstrip("@").lower() for a in s.mastodon_accounts}
    promote = [
        (a, sum(v > 0 for v in vs) / len(vs), len(vs))
        for a, vs in by_author.items()
        if len(vs) >= 2 and sum(v > 0 for v in vs) / len(vs) >= 0.5 and a.lstrip("@").lower() not in curated
    ]
    promote.sort(key=lambda x: (x[1], x[2]), reverse=True)
    prune = [
        (src, len(vs))
        for src, vs in by_source.items()
        if len(vs) >= 5 and sum(v > 0 for v in vs) == 0
    ]
    prune.sort(key=lambda x: -x[1])

    hit_rate = (counts[1] + counts[2]) / len(voted)
    lines = [
        f"Votos: {len(voted)} ({hit_rate:.0%} 👍)  🤣 {counts[2]}  👍 {counts[1]}  👎 {counts[-1]}",
        f"Enviados hoy: {db.sent_today(conn)}/{s.daily_cap} automáticos"
        f" + {db.sent_today(conn, include_requested=True) - db.sent_today(conn)} pedidos",
        f"Cola: new={q.get('new', 0)} described={q.get('described', 0)} ready={q.get('ready', 0)} "
        f"(sin juez {unjudged_ready}) err={q.get('error', 0)}",
        "Modo: " + ("aprendiendo de tus votos" if warm else f"arranque en frío (faltan {s.cold_start_votes - len(voted)} votos)"),
        judge_line,
        "",
        "Temas que más te gustan:", top(by_topic, 6, True),
        "Temas que menos:", top(by_topic, 4, False),
        "Formatos:", top(by_format, 6, True, 1),
        "Origen:", top(by_explore, 2, True, 1),
        "Fuentes:", top(by_source, 12, True, 1),
        "Cuentas:", top(by_author, 6, True),
        "Idioma:", top(by_lang, 4, True, 1),
    ]
    if promote:
        lines += ["", "Cuentas para seguir:", "  " + ", ".join(f"{a} ({r:.0%}, {n})" for a, r, n in promote[:5])]
    if prune:
        lines += ["", "Fuentes con 0% 👍 (≥5 votos):", "  " + ", ".join(f"{src} ({n})" for src, n in prune[:5])]
    return "\n".join(lines)


def run(s: Settings) -> None:
    build(s).run_polling(allowed_updates=["message", "callback_query"])

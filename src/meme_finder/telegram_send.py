"""Envío de memes por Telegram con botones de voto."""

from __future__ import annotations

import html
from pathlib import Path

from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup

BUTTONS = [("👎", "down"), ("👍", "up"), ("🤣", "lol")]


def keyboard(meme_id: int, selected: str | None = None) -> InlineKeyboardMarkup:
    row = [
        InlineKeyboardButton(
            f"[{emoji}]" if key == selected else emoji, callback_data=f"v:{meme_id}:{key}"
        )
        for emoji, key in BUTTONS
    ]
    return InlineKeyboardMarkup([row])


def caption(row) -> str:
    title = html.escape(row["title"] or "")
    link = html.escape(row["permalink"] or row["url"])
    explore = "🎲 " if row["explore"] else ""
    header = f"{explore}<b>{title}</b>" if title else f"{explore}<b>Meme</b>"
    footer = f"<a href=\"{link}\">{html.escape(row['source'])}</a>"
    keys = row.keys()
    prob = row["judge_prob"] if "judge_prob" in keys else None
    reason = (row["judge_reason"] or "").strip() if "judge_reason" in keys else ""
    reason_line = ""
    if prob is not None and reason:
        reason_line = f"<i>{round(prob * 100)}% · {html.escape(reason)}</i>"
    elif prob is not None:
        reason_line = f"<i>{round(prob * 100)}%</i>"
    tail = "\n".join(filter(None, [reason_line, footer]))
    budget = 1024 - len(tail) - 1
    if len(header) > budget:
        raw_title = (row["title"] or "").strip()
        keep = max(0, budget - len(explore) - 10)
        header = f"{explore}<b>{html.escape(raw_title[:keep])}…</b>"
    return f"{header}\n{tail}"[:1024]


async def send_meme(bot: Bot, chat_id: int, row) -> int:
    path = Path(row["local_path"])
    with path.open("rb") as f:
        msg = await bot.send_photo(
            chat_id=chat_id,
            photo=f,
            caption=caption(row),
            parse_mode="HTML",
            reply_markup=keyboard(row["id"]),
        )
    return msg.message_id

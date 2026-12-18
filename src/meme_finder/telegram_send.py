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
    return f"{explore}<b>{title}</b>\n<a href=\"{link}\">{html.escape(row['source'])}</a>"[:1024]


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

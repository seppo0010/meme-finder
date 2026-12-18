"""Canales públicos de Telegram como fuente, leídos con tu cuenta (Telethon)."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from .config import Settings
from .sources import _with_pop

log = logging.getLogger(__name__)


def _client(s: Settings):
    from telethon import TelegramClient

    if not (s.tg_api_id and s.tg_api_hash):
        raise SystemExit(
            "Faltan TG_API_ID / TG_API_HASH en .env (pedilos en https://my.telegram.org → API development tools)."
        )
    s.session_path.parent.mkdir(parents=True, exist_ok=True)
    return TelegramClient(str(s.session_path), s.tg_api_id, s.tg_api_hash)


def login(s: Settings, phone: str | None, code: str | None, password: str | None) -> None:
    """Login en pasos, sin entrada interactiva:
    1) --phone +54911...  → Telegram manda un código
    2) --code 12345       → completa el login (o pide --password si tenés verificación en dos pasos)
    """
    import json

    from telethon.errors import SessionPasswordNeededError

    pending = s.session_path.with_name("tg_login_pending.json")

    async def go():
        client = _client(s)
        await client.connect()
        try:
            if await client.is_user_authorized():
                me = await client.get_me()
                print(f"Sesión ya iniciada como {me.first_name} (@{me.username}).")
                pending.unlink(missing_ok=True)
                return
            if phone and not code:
                sent = await client.send_code_request(phone)
                pending.write_text(json.dumps({"phone": phone, "hash": sent.phone_code_hash}))
                print("Te mandé un código por Telegram. Seguí con: meme-finder tg-login --code CÓDIGO")
                return
            if code or password:
                if not pending.exists():
                    raise SystemExit("Primero: meme-finder tg-login --phone +54911...")
                data = json.loads(pending.read_text())
                try:
                    if code:
                        await client.sign_in(data["phone"], code, phone_code_hash=data["hash"])
                    else:
                        await client.sign_in(password=password)
                except SessionPasswordNeededError:
                    print("Tenés verificación en dos pasos. Seguí con: meme-finder tg-login --password TU_CLAVE")
                    return
                me = await client.get_me()
                pending.unlink(missing_ok=True)
                print(f"Sesión lista como {me.first_name} (@{me.username}).")
                return
            raise SystemExit("Usá: meme-finder tg-login --phone +54911...")
        finally:
            await client.disconnect()

    asyncio.run(go())


def search(s: Settings, query: str, limit: int = 30) -> list[dict]:
    """Busca canales públicos y muestra suscriptores y una muestra de texto."""
    from telethon.tl.functions.contacts import SearchRequest
    from telethon.tl.types import Channel

    async def go():
        out = []
        async with _client(s) as client:
            await _ensure_authorized(client)
            res = await client(SearchRequest(q=query, limit=limit))
            for ch in res.chats:
                if not isinstance(ch, Channel) or not ch.broadcast or not ch.username:
                    continue
                photos, sample, last = 0, "", None
                async for m in client.iter_messages(ch, limit=30):
                    last = last or m.date
                    photos += bool(m.photo)
                    if not sample and m.message:
                        sample = m.message.replace("\n", " ")[:60]
                out.append({
                    "username": ch.username, "title": ch.title,
                    "members": getattr(ch, "participants_count", None) or 0,
                    "photos_of_30": photos, "last": last, "sample": sample,
                })
        return sorted(out, key=lambda x: -x["members"])

    return asyncio.run(go())


async def _ensure_authorized(client) -> None:
    if not await client.is_user_authorized():
        raise SystemExit("La sesión de Telegram no está iniciada: corré `uv run meme-finder tg-login`.")


def fetch_all(s: Settings) -> list[dict]:
    """Fotos recientes de los canales configurados. Descarga las que no tenga ya."""
    if not s.telegram_channels:
        return []
    if not (s.tg_api_id and s.tg_api_hash and s.session_path.exists()):
        log.info("Canales de Telegram configurados pero sin sesión; los salteo.")
        return []

    async def go():
        posts = []
        cutoff = time.time() - s.telegram_max_age_days * 86400
        async with _client(s) as client:
            await _ensure_authorized(client)
            for name in s.telegram_channels:
                try:
                    got = await _fetch_channel(s, client, name, cutoff)
                except Exception as e:
                    log.warning("Error leyendo canal %s: %s", name, e)
                    continue
                log.info("telegram %s: %d imágenes", name, len(got))
                posts += _with_pop(got)
        return posts

    return asyncio.run(go())


async def _fetch_channel(s: Settings, client, name: str, cutoff: float) -> list[dict]:
    posts, seen_groups = [], set()
    dest_dir: Path = s.images_dir / "tg"
    dest_dir.mkdir(parents=True, exist_ok=True)
    async for m in client.iter_messages(name, limit=s.posts_per_source):
        if m.date.timestamp() < cutoff:
            break
        if not m.photo or m.reply_markup:  # sin foto, o con botones (suele ser publicidad)
            continue
        if m.grouped_id:  # de un álbum, sólo la primera foto
            if m.grouped_id in seen_groups:
                continue
            seen_groups.add(m.grouped_id)
        path = dest_dir / f"{name}_{m.id}.jpg"
        if not path.exists():
            await client.download_media(m, file=str(path))
        reactions = 0
        if m.reactions:
            reactions = sum(r.count for r in m.reactions.results)
        posts.append({
            "source": f"telegram:{name}",
            "post_id": f"tg:{name}:{m.id}",
            "url": f"https://t.me/{name}/{m.id}",
            "permalink": f"https://t.me/{name}/{m.id}",
            "title": (m.message or "")[:300],
            "score": int(m.views or 0) // 10 + 5 * reactions,
            "created_utc": m.date.timestamp(),
            "local_path": str(path),
        })
    return posts

"""Descarga de imágenes y deduplicación por hash perceptual."""

from __future__ import annotations

import base64
import io
import sqlite3
import time
from pathlib import Path

import httpx
import imagehash
from PIL import Image

MAX_BYTES = 15 * 1024 * 1024
DUP_DISTANCE = 6  # distancia de Hamming máxima para considerar repost
DUP_WINDOW_DAYS = 60


def download(url: str, dest_dir: Path, meme_id: int, user_agent: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with httpx.stream(
        "GET", url, headers={"User-Agent": user_agent}, timeout=30, follow_redirects=True
    ) as r:
        r.raise_for_status()
        data = bytearray()
        for chunk in r.iter_bytes():
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise ValueError("imagen demasiado grande")
    img = Image.open(io.BytesIO(data))
    img.verify()
    ext = (img.format or "jpg").lower().replace("jpeg", "jpg")
    path = dest_dir / f"{meme_id}.{ext}"
    path.write_bytes(data)
    return path


def phash(path: Path) -> str:
    with Image.open(path) as img:
        return str(imagehash.phash(img.convert("RGB")))


def is_duplicate(conn: sqlite3.Connection, meme_id: int, h: str) -> bool:
    target = imagehash.hex_to_hash(h)
    since = time.time() - DUP_WINDOW_DAYS * 86400
    rows = conn.execute(
        "SELECT phash FROM memes WHERE phash IS NOT NULL AND id != ? AND fetched_at >= ?",
        (meme_id, since),
    )
    return any(target - imagehash.hex_to_hash(r[0]) <= DUP_DISTANCE for r in rows)


def to_base64_jpeg(path: Path, max_side: int = 1024) -> str:
    """Imagen reducida en JPEG base64, para mandar al modelo local."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()

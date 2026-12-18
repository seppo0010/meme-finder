"""Entender memes: modelo local (ollama) para todos, `claude -p` para los finalistas."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx

from .config import Settings
from .images import to_base64_jpeg

SCHEMA = {
    "type": "object",
    "properties": {
        "is_meme": {"type": "boolean", "description": "true si es un meme o imagen humorística"},
        "text": {"type": "string", "description": "texto visible en la imagen, transcripto"},
        "description": {"type": "string", "description": "qué muestra y cuál es el chiste, en 1-3 oraciones"},
        "language": {"type": "string", "enum": ["es", "en", "otro", "sin texto"]},
        "topics": {
            "type": "array",
            "items": {"type": "string"},
            "description": "2 a 5 temas cortos en español, en minúscula (ej.: programación, fútbol, política argentina, gatos, trabajo)",
        },
        "humor": {
            "type": "string",
            "description": "tipo de humor en pocas palabras (ej.: absurdo, ironía, identificación, juego de palabras, humor negro, nerd)",
        },
        "template": {"type": "string", "description": "nombre corto de la plantilla conocida (ej.: Drake, Distracted Boyfriend, Gru's Plan), o vacío si no hay"},
    },
    "required": ["is_meme", "text", "description", "language", "topics", "humor", "template"],
}

PROMPT = (
    "Analizá este meme. Transcribí el texto visible, explicá qué muestra y cuál es el chiste, "
    "indicá el idioma, de 2 a 5 temas cortos en español, el tipo de humor y la plantilla si la "
    "reconocés. Si no es un meme ni una imagen humorística, poné is_meme en false."
)


def describe_local(s: Settings, path: Path, title: str) -> dict:
    payload = {
        "model": s.vision_model,
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0.2},
        "messages": [
            {
                "role": "user",
                "content": f"{PROMPT}\nTítulo del post: {title!r}. Respondé sólo con JSON.",
                "images": [to_base64_jpeg(path)],
            }
        ],
    }
    r = httpx.post(f"{s.ollama_url}/api/chat", json=payload, timeout=300)
    r.raise_for_status()
    return _clean(json.loads(r.json()["message"]["content"]))


def describe_claude(s: Settings, path: Path, title: str) -> dict:
    prompt = (
        f"Leé la imagen {path.resolve()} con la herramienta Read. {PROMPT}\n"
        f"Título del post: {title!r}."
    )
    cmd = [
        "claude", "-p", prompt,
        "--model", s.claude_model,
        "--output-format", "json",
        "--json-schema", json.dumps(SCHEMA),
        "--tools", "Read",
        "--allowedTools", "Read",
        "--add-dir", str(path.parent.resolve()),
        "--no-session-persistence",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=path.parent)
    if proc.returncode != 0:
        raise RuntimeError(f"claude -p falló: {proc.stderr.strip() or proc.stdout.strip()}")
    out = json.loads(proc.stdout)
    if out.get("is_error"):
        raise RuntimeError(f"claude -p devolvió error: {out.get('result')}")
    data = out.get("structured_output")
    if data is None:
        data = json.loads(out["result"])
    return _clean(data)


def _clean(d: dict) -> dict:
    topics = d.get("topics") or []
    return {
        "is_meme": bool(d.get("is_meme", True)),
        "text": (d.get("text") or "").strip(),
        "description": (d.get("description") or "").strip(),
        "language": d.get("language") or "otro",
        "topics": [t.strip().lower() for t in topics if t and t.strip()][:5],
        "humor": (d.get("humor") or "").strip().lower(),
        "template": (d.get("template") or "").strip(),
    }


def embedding_text(title: str, d: dict) -> str:
    parts = [
        f"Título: {title}",
        f"Texto: {d['text']}",
        f"Descripción: {d['description']}",
        f"Temas: {', '.join(d['topics'])}",
        f"Humor: {d['humor']}",
    ]
    if d["template"]:
        parts.append(f"Plantilla: {d['template']}")
    return "\n".join(parts)


def embed(s: Settings, text: str) -> list[float]:
    r = httpx.post(
        f"{s.ollama_url}/api/embed",
        # En CPU, para dejarle toda la GPU al modelo de visión.
        json={"model": s.embed_model, "input": f"clustering: {text}", "options": {"num_gpu": 0}},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["embeddings"][0]

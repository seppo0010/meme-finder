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

# Lo que lee el juez de cada meme votado. Lo escribe Claude: el modelo local a veces entiende mal el chiste.
FORMATS = [
    "captura de tuit o post", "solo texto", "historieta o ilustración",
    "plantilla o foto con texto", "foto sin texto", "otro",
]
CLAUDE_SCHEMA = {
    **SCHEMA,
    "properties": {
        **SCHEMA["properties"],
        "summary": {
            "type": "string",
            "description": "una línea en español, máx. 45 palabras: qué muestra, texto clave, cuál es el "
            "remate y cómo funciona. Neutral, sin juzgar si es bueno",
        },
        "format": {"type": "string", "enum": FORMATS},
    },
    "required": [*SCHEMA["required"], "summary", "format"],
}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "una oración"},
        "prob": {"type": "integer", "minimum": 0, "maximum": 100, "description": "probabilidad de que le guste (👍 o 🤣)"},
    },
    "required": ["reason", "prob"],
}
DESCRIBE_AND_JUDGE_SCHEMA = {
    **CLAUDE_SCHEMA,
    "properties": {
        **CLAUDE_SCHEMA["properties"],
        **JUDGE_SCHEMA["properties"],
    },
    "required": [*CLAUDE_SCHEMA["required"], *JUDGE_SCHEMA["required"]],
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
    d = _remote(s, path, CLAUDE_SCHEMA, f"{PROMPT}\nTítulo del post: {title!r}.")
    return {**_clean(d), "summary": (d.get("summary") or "").strip(), "format": d.get("format") or "otro"}


def _format_votes(examples: list[tuple[int, str, str]]) -> str:
    def icon(v: int) -> str:
        if v >= 2:
            return "🤣"
        return "👍" if v > 0 else "👎"

    return "\n".join(f"{icon(v)} [{fmt}] {summary}" for v, fmt, summary in examples)


def _judge_instructions(examples: list[tuple[int, str, str]]) -> str:
    votes = _format_votes(examples)
    return (
        f"Una persona votó estos memes (🤣 = le encantó, 👍 = le gustó, 👎 = no le gustó):\n\n{votes}\n\n"
        "Según el gusto que muestran esos votos, estimá la probabilidad (0-100) de que le ponga 👍 o 🤣 "
        "a este meme. Mirá si el chiste funciona y no sólo el tema. Usá toda la escala, con valores finos, "
        "para poder ordenar memes entre sí."
    )


def judge(s: Settings, path: Path, title: str, examples: list[tuple[int, str, str]]) -> dict:
    """Estima si el meme te va a gustar a partir de lo votado: [(voto, formato, resumen)]."""
    d = _remote(s, path, JUDGE_SCHEMA, (
        f"{_judge_instructions(examples)}\n\n"
        f"Título del post: {title!r}."
    ))
    return {"prob": min(100, max(0, int(d["prob"]))) / 100, "reason": (d.get("reason") or "").strip()}


def describe_and_judge(
    s: Settings, path: Path, title: str, examples: list[tuple[int, str, str]]
) -> dict:
    """Una sola llamada al backend remoto: describe, resume y estima si te va a gustar."""
    d = _remote(s, path, DESCRIBE_AND_JUDGE_SCHEMA, (
        f"{PROMPT}\nTítulo del post: {title!r}.\n\n"
        f"{_judge_instructions(examples)}"
    ))
    return {
        **_clean(d),
        "summary": (d.get("summary") or "").strip(),
        "format": d.get("format") or "otro",
        "prob": min(100, max(0, int(d["prob"]))) / 100,
        "reason": (d.get("reason") or "").strip(),
    }


def _remote(s: Settings, path: Path, schema: dict, prompt: str) -> dict:
    if s.judge_backend == "gemini":
        return _gemini(s, path, schema, prompt)
    if s.judge_backend == "claude":
        return _claude(s, path, schema, f"Leé la imagen {path.resolve()} con la herramienta Read. {prompt}")
    raise ValueError(f"JUDGE_BACKEND desconocido: {s.judge_backend!r}")


def _gemini(s: Settings, path: Path, schema: dict, prompt: str) -> dict:
    if not s.gemini_api_key:
        raise RuntimeError("Falta GEMINI_API_KEY en .env (JUDGE_BACKEND=gemini)")
    model = s.gemini_model.removeprefix("models/")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": to_base64_jpeg(path)}},
            ],
        }],
        "generationConfig": {
            "temperature": 0.2,
            "response_mime_type": "application/json",
            "response_schema": schema,
        },
    }
    r = httpx.post(
        url,
        headers={"x-goog-api-key": s.gemini_api_key, "Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )
    if r.is_error:
        raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Respuesta inesperada de Gemini: {str(data)[:400]}") from e
    return json.loads(text)


def _claude(s: Settings, path: Path, schema: dict, prompt: str) -> dict:
    cmd = [
        "claude", "-p",
        "--model", s.claude_model,
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
        "--tools", "Read",
        "--allowedTools", "Read",
        "--add-dir", str(path.parent.resolve()),
        "--no-session-persistence",
    ]
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300, cwd=path.parent)
    if proc.returncode != 0:
        raise RuntimeError(f"claude -p falló: {proc.stderr.strip() or proc.stdout.strip()}")
    out = json.loads(proc.stdout)
    if out.get("is_error"):
        raise RuntimeError(f"claude -p devolvió error: {out.get('result')}")
    data = out.get("structured_output")
    if data is None:
        data = json.loads(out["result"])
    return data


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

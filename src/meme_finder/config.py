"""Configuración: secretos en .env, fuentes y ajustes en sources.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(os.environ.get("MEME_FINDER_HOME", Path.cwd()))


@dataclass
class Settings:
    # Secretos (.env)
    telegram_token: str = ""
    telegram_chat_id: int | None = None
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "meme-finder/0.1"
    tg_api_id: int = 0  # API de usuario de Telegram, para leer canales
    tg_api_hash: str = ""
    imgur_client_id: str = ""
    tumblr_consumer_key: str = ""
    gemini_api_key: str = ""
    judge_backend: str = "claude"  # "claude" | "gemini" (env JUDGE_BACKEND)

    # Fuentes
    user_agent: str = "meme-finder/0.1 (lector personal de memes)"
    posts_per_source: int = 40
    lemmy_instance: str = "https://lemmy.world"
    lemmy_communities: list[str] = field(default_factory=list)
    mastodon_instance: str = "https://mastodon.social"
    mastodon_hashtags: list[str] = field(default_factory=list)
    mastodon_accounts: list[str] = field(default_factory=list)  # usuario@instancia
    mastodon_languages: list[str] = field(default_factory=lambda: ["es", "en"])
    mastodon_max_age_days: float = 3.0
    rss_feeds: dict[str, str] = field(default_factory=dict)  # nombre → URL
    rss_max_age_days: float = 7.0
    telegram_channels: list[str] = field(default_factory=list)
    telegram_max_age_days: float = 2.0
    imgur_tags: list[str] = field(default_factory=list)  # sólo si hay IMGUR_CLIENT_ID
    imgur_window: str = "day"  # day | week | month | year | all
    tumblr_tags: list[str] = field(default_factory=list)  # sólo si hay TUMBLR_OAUTH_CONSUMER_KEY
    tumblr_max_age_days: float = 1.0
    tumblr_max_pages: int = 5  # 20 posts por página
    subreddits: list[str] = field(default_factory=list)  # sólo si hay app de Reddit

    # Envío
    daily_cap: int = 16
    batch_size: int = 4
    explore_per_batch: int = 1

    # Clasificación
    ollama_url: str = "http://localhost:11434"
    vision_model: str = "gemma3:4b"
    embed_model: str = "nomic-embed-text"
    candidates_per_batch: int = 25  # cuántos describe el modelo local por tanda
    finalists_per_batch: int = 7  # cuántos pasan por claude -p (no cuenta la llamada del juez)
    use_claude: bool = True
    claude_model: str = "sonnet"
    gemini_model: str = "gemini-3.5-flash-lite"

    # Juez de gusto (claude -p con tus votos como ejemplos)
    use_judge: bool = True
    judge_max_examples: int = 300  # los votos más recientes
    judge_max_per_batch: int | None = None  # None → usa finalists_per_batch
    summaries_per_batch: int = 20  # resúmenes atrasados (p. ej. de lo pedido con /mas) por tanda
    claude_workers: int = 4  # llamadas a claude -p en paralelo

    # Reintentos y limpieza conservadora de disco
    max_attempts: int = 2
    cleanup_enabled: bool = True
    expired_image_days: float = 14.0  # candidatos sin elegir (new/described/ready)
    sent_image_days: float = 30.0  # enviados sin voto; los votados se conservan siempre

    # Ranking
    cold_start_votes: int = 15

    # Rutas
    root: Path = ROOT

    @property
    def db_path(self) -> Path:
        return self.root / "data" / "memes.db"

    @property
    def images_dir(self) -> Path:
        return self.root / "data" / "images"

    @property
    def session_path(self) -> Path:
        return self.root / "data" / "telegram.session"


def load(root: Path | None = None) -> Settings:
    root = root or ROOT
    load_dotenv(root / ".env")
    s = Settings(root=root)
    s.telegram_token = os.environ.get("TELEGRAM_TOKEN", "")
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    s.telegram_chat_id = int(chat) if chat else None
    s.reddit_client_id = os.environ.get("REDDIT_CLIENT_ID", "")
    s.reddit_client_secret = os.environ.get("REDDIT_CLIENT_SECRET", "")
    s.reddit_user_agent = os.environ.get("REDDIT_USER_AGENT", s.reddit_user_agent)
    api_id = os.environ.get("TG_API_ID", "").strip()
    s.tg_api_id = int(api_id) if api_id else 0
    s.tg_api_hash = os.environ.get("TG_API_HASH", "")
    s.imgur_client_id = os.environ.get("IMGUR_CLIENT_ID", "")
    s.tumblr_consumer_key = os.environ.get("TUMBLR_OAUTH_CONSUMER_KEY", "")
    s.gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    env_backend = os.environ.get("JUDGE_BACKEND", "").strip().lower()

    toml_path = root / "sources.toml"
    if toml_path.exists():
        data = tomllib.loads(toml_path.read_text())
        for key, value in data.get("general", {}).items():
            _set(s, key, value)
        for prefix in ("lemmy", "mastodon", "rss", "telegram", "imgur", "tumblr"):
            for key, value in data.get(prefix, {}).items():
                _set(s, f"{prefix}_{key}", value)
        for key, value in data.get("reddit", {}).items():
            _set(s, key, value)
        for section in ("envio", "clasificacion", "ranking"):
            for key, value in data.get(section, {}).items():
                _set(s, key, value)
    if env_backend:
        s.judge_backend = env_backend
    if s.judge_backend not in ("claude", "gemini"):
        raise SystemExit(f"JUDGE_BACKEND inválido: {s.judge_backend!r} (usá 'claude' o 'gemini')")
    return s


def _set(s: Settings, key: str, value) -> None:
    if not hasattr(s, key):
        raise SystemExit(f"sources.toml: ajuste desconocido {key!r}")
    setattr(s, key, value)

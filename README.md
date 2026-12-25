# meme-finder

Busca memes nuevos en Lemmy, Mastodon, historietas por RSS, Imgur, Tumblr y canales de Telegram (en español e inglés), te los manda por Telegram en cuatro tandas de 4 por día y aprende de tus votos (👎 👍 🤣) para mandarte más de los que te gustan.

## Cómo funciona

Cada tanda (`meme-finder run`):

1. Lee las fuentes de `sources.toml`, sólo imágenes estáticas y sin NSFW:
   - Lemmy: el top del día de cada comunidad, por la API pública.
   - Mastodon: posts recientes de hashtags y de cuentas puntuales, por la API pública.
   - RSS: historietas de la última semana.
   - Imgur: el top del día de tags de la galería, si hay `IMGUR_CLIENT_ID` en `.env` (sin animados ni álbumes de varias imágenes).
   - Tumblr: posts recientes de tags, si hay `TUMBLR_OAUTH_CONSUMER_KEY` en `.env` (sólo los de una imagen estática).
   - Telegram: canales públicos, leídos con tu cuenta. Es la fuente principal en español.
   - Reddit: sólo si hay credenciales en `.env`. Hoy Reddit no deja crear apps.
2. Descarga los mejores candidatos y descarta reposts por hash perceptual.
3. `gemma3:4b` (ollama) describe cada imagen: texto, chiste, idioma, temas, tipo de humor, plantilla. Con eso se calcula un embedding (`nomic-embed-text`).
4. Rankea con lo que votaste: vecinos parecidos que te gustaron, preferencia por cuenta y por fuente, y popularidad. Con menos de 15 votos usa sólo la popularidad.
5. Los 15 mejores (uno elegido para explorar) pasan por `claude -p`, que los describe mejor. Después un juez, también `claude -p`, mira cada uno junto con un resumen de tus votos y estima si te va a gustar (`use_judge`).
6. Manda 4 por Telegram: 3 por lo que estimó el juez y 1 de exploración (🎲) con temas que todavía no votaste. Las tandas automáticas no pasan de 16 por día; con `/mas` (o `/mas 3`) pedís más cuando quieras, sin tope.

El bot (`meme-finder bot`) queda corriendo y guarda los votos. Comandos: `/stats` muestra lo aprendido y `/mas` manda uno más ya (`/mas 3`, hasta 10 por pedido); lo que pedís no cuenta para el tope de las tandas automáticas.

## Puesta en marcha

1. Creá un bot con @BotFather y pedí la API de usuario en https://my.telegram.org ("API development tools").
2. `cp .env.example .env` y completá el token del bot, `TG_API_ID` y `TG_API_HASH`. Para Imgur, registrá una app en https://api.imgur.com/oauth2/addclient y poné su `IMGUR_CLIENT_ID`; para Tumblr, una app en https://www.tumblr.com/oauth/apps y su `TUMBLR_OAUTH_CONSUMER_KEY`.
3. `uv run meme-finder bot`, mandale `/start` al bot y poné el chat id que te responde en `.env`.
4. `uv run meme-finder tg-login --phone +549...` y después `--code CÓDIGO` (y `--password` si tenés verificación en dos pasos) inician sesión con tu cuenta.
5. `uv run meme-finder tg-search memes humor` busca canales; agregá los que te sirvan en `[telegram] channels` de `sources.toml`.
6. `uv run meme-finder sources` para ver cuántas imágenes trae cada fuente.
7. `uv run meme-finder run --dry-run` para probar una tanda sin enviar nada.
8. Instalá los servicios:

```sh
mkdir -p ~/.config/systemd/user
cp deploy/* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now meme-finder-bot.service meme-finder-batch.timer
loginctl enable-linger "$USER"   # para que corra sin sesión abierta
```

## Otros comandos

- `uv run meme-finder describe imagen.png [--claude]` prueba los modelos con una imagen.
- `uv run meme-finder stats` muestra lo mismo que `/stats`.
- `uv run pytest` corre los tests.

Los ajustes (fuentes, tope diario, tamaño de tanda, modelos, cuántos van a `claude -p`) están en `sources.toml`. La base queda en `data/memes.db` y las imágenes en `data/images/`.

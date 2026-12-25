"""Línea de comandos: meme-finder run | bot | sources | stats | eval | cleanup | describe."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from . import config, db


def main() -> None:
    p = argparse.ArgumentParser(prog="meme-finder")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="ejecuta una tanda: busca, clasifica, rankea y envía")
    r.add_argument("--dry-run", action="store_true", help="no envía nada, sólo muestra la elección")
    r.add_argument("--skip-fetch", action="store_true", help="no busca posts nuevos")

    sub.add_parser("bot", help="bot de Telegram (votos, /stats, /mas)")

    sub.add_parser("sources", help="muestra cuántas imágenes trae hoy cada fuente")

    sub.add_parser("stats", help="muestra lo aprendido")

    ev = sub.add_parser("eval", help="evalúa calibración y AUC del juez y baselines")
    ev.add_argument("--eval-file", type=Path, help="JSON de predicciones para evaluar (ej. data/eval-gusto/juez.json)")

    cl = sub.add_parser("cleanup", help="borra imágenes viejas o descartadas (conserva las votadas)")
    cl.add_argument("--dry-run", action="store_true", help="muestra qué se borraría sin tocar nada")

    tl = sub.add_parser("tg-login", help="inicia sesión con tu cuenta de Telegram (para leer canales)")
    tl.add_argument("--phone", help="tu teléfono con código de país, ej. +5491112345678")
    tl.add_argument("--code", help="el código que te manda Telegram")
    tl.add_argument("--password", help="clave de verificación en dos pasos, si tenés")
    ts = sub.add_parser("tg-search", help="busca canales públicos de Telegram")
    ts.add_argument("query", nargs="+")

    d = sub.add_parser("describe", help="describe una imagen (prueba de los modelos)")
    d.add_argument("image", type=Path)
    d.add_argument("--claude", action="store_true", help="usar claude -p en vez de ollama")

    args = p.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("telethon").setLevel(logging.WARNING)
    s = config.load()

    if args.cmd == "run":
        from . import pipeline

        pipeline.run_batch(s, dry_run=args.dry_run, skip_fetch=args.skip_fetch)
    elif args.cmd == "bot":
        from . import bot

        bot.run(s)
    elif args.cmd == "sources":
        import time

        from . import sources

        day = time.time() - 86400
        for kind, fn, name in sources.all_sources(s):
            try:
                posts = fn(s, name)
            except Exception as e:
                print(f"ERR {kind}:{name}  {e}")
                continue
            recent = sum(p["created_utc"] >= day for p in posts)
            print(f"{kind + ':' + name:40} {len(posts):3} imágenes, {recent:3} de las últimas 24 h")
        from collections import Counter

        tg = Counter(p["source"] for p in sources.fetch_telegram(s))
        for name in s.telegram_channels:
            print(f"{'telegram:' + name:40} {tg.get('telegram:' + name, 0):3} imágenes recientes")
    elif args.cmd == "tg-login":
        from . import tg_channels

        tg_channels.login(s, args.phone, args.code, args.password)
    elif args.cmd == "tg-search":
        from . import tg_channels

        for q in args.query:
            print(f"== {q}")
            for c in tg_channels.search(s, q):
                last = c["last"].strftime("%Y-%m-%d") if c["last"] else "-"
                print(f"  {c['username']:28} {c['members']:>8} miembros  fotos {c['photos_of_30']:2}/30  "
                      f"último {last}  {c['title'][:30]!r}  {c['sample']!r}")
    elif args.cmd == "stats":
        from .bot import stats_text

        print(stats_text(s, db.connect(s.db_path)))
    elif args.cmd == "eval":
        from . import eval as eval_mod

        conn = db.connect(s.db_path)
        results = eval_mod.evaluate_db(conn)
        if args.eval_file:
            results.insert(0, eval_mod.evaluate_file(conn, args.eval_file))
        print(eval_mod.format_report(results))
    elif args.cmd == "cleanup":
        from . import pipeline

        removed, freed = pipeline.cleanup(s, db.connect(s.db_path), dry_run=args.dry_run)
        prefix = "[dry-run] " if args.dry_run else ""
        print(f"{prefix}Limpieza: {removed} archivos ({freed / (1024 * 1024):.1f} MB)")
    elif args.cmd == "describe":
        from . import describe

        fn = describe.describe_claude if args.claude else describe.describe_local
        print(json.dumps(fn(s, args.image, args.image.stem), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

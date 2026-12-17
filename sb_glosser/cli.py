"""Командная строка: sb-glosser serve | train | gloss."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _serve(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="sb-glosser serve", description="Запустить сервер")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="перезапуск при правке кода")
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(
        "sb_glosser.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        # Следить только за кодом: правки датасета и весов в data/ не перезапускают сервер.
        reload_dirs=[str(Path(__file__).parent)] if args.reload else None,
    )


def _gloss(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="sb-glosser gloss", description="Глоссировать текст (аргумент или stdin)"
    )
    parser.add_argument("text", nargs="*", help="текст; без аргументов читается stdin")
    parser.add_argument("--json", action="store_true", help="полный ответ в JSON")
    args = parser.parse_args(argv)
    text = " ".join(args.text) if args.text else sys.stdin.read()

    from .compose import gloss_text
    from .model import ModelNotTrainedError

    try:
        sentences = gloss_text(text)
    except ModelNotTrainedError as exc:
        sys.exit(str(exc))
    if args.json:
        import json

        print(json.dumps(sentences, ensure_ascii=False, indent=2))
        return
    for s in sentences:
        print(f"{s['text']}\n  → {s['gloss']}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"serve": _serve, "gloss": _gloss}
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in (*commands, "train"):
        print(
            "sb-glosser — казахский текст → жестовые глоссы\n\n"
            "  sb-glosser serve [--port 8000]   сервер API (и собранный фронт)\n"
            "  sb-glosser train [--epochs 12]   обучить модель на data/dataset.jsonl\n"
            "  sb-glosser gloss <текст>         глоссировать текст в терминале"
        )
        sys.exit(0 if argv and argv[0] in ("-h", "--help") else 2)
    if argv[0] == "train":
        from .train import main as train_main

        train_main(argv[1:])
        return
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main()

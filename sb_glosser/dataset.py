"""Датасет разметки: JSONL, одна строка — одно предложение.

    {"tokens": ["Мен", "мектепке", "бармаймын"],
     "labels": ["МЕН", "МЕКТЕП", "БАРУ"],
     "morph":  [null, null, {"neg": true}]}

tokens — слова предложения, labels — глосс на каждое слово («O» — у слова нет
жеста, оно уйдёт в дактиль). morph — необязательные признаки слова: neg
(отрицание, к глоссу допишется «емес») и adam (профессия, допишется «АДАМ»).

Рабочая копия лежит в data/dataset.jsonl. При первом запуске её нет — она
создаётся из seed/dataset.jsonl, так что правки в редакторе не трогают
исходный набор в репозитории.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from . import config


TAGS = ("neg", "adam")
O_LABEL = "O"
# Метка-категория, а не жест: «служебный_иф» (имя), «служебный_страна_город».
# Пишется как есть, регистр не меняется.
CATEGORY_PREFIX = "служебн"

_lock = threading.RLock()


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalize_label(label: Any) -> str:
    """Глосс пишется ПРОПИСНЫМИ; «O» и категории «служебный_*» — как есть."""
    s = nfc(str(label)).strip()
    if not s:
        return O_LABEL
    if s == O_LABEL or s.casefold().startswith(CATEGORY_PREFIX):
        return s
    return s.upper()


def _normalize_morph(morph: Any, size: int) -> list[dict[str, bool] | None] | None:
    if not isinstance(morph, list):
        return None
    if len(morph) != size:
        raise ValueError(f"Длина morph ({len(morph)}) не совпадает с числом слов ({size})")
    out: list[dict[str, bool] | None] = []
    for m in morph:
        tags = {t: True for t in TAGS if isinstance(m, dict) and m.get(t)}
        out.append(tags or None)
    return out if any(out) else None


def validate_example(example: Any) -> dict[str, Any]:
    """Проверить и нормализовать один пример. Бросает ValueError."""
    if not isinstance(example, dict):
        raise ValueError("Пример должен быть объектом {tokens, labels}")
    tokens, labels = example.get("tokens"), example.get("labels")
    if not isinstance(tokens, list) or not isinstance(labels, list):
        raise ValueError("tokens и labels должны быть списками")
    if len(tokens) != len(labels):
        raise ValueError(f"Число слов ({len(tokens)}) и глоссов ({len(labels)}) не совпадает")
    clean_tokens = [nfc(str(t)).strip() for t in tokens]
    if not clean_tokens or any(not t or " " in t for t in clean_tokens):
        raise ValueError("Слова не должны быть пустыми и не должны содержать пробелов")
    row: dict[str, Any] = {
        "tokens": clean_tokens,
        "labels": [normalize_label(lbl) for lbl in labels],
    }
    morph = _normalize_morph(example.get("morph"), len(clean_tokens))
    if morph:
        row["morph"] = morph
    return row


def _key(row: dict[str, Any]) -> str:
    return json.dumps([row["tokens"], row["labels"], row.get("morph")], ensure_ascii=False)


# ── Хранилище ────────────────────────────────────────────────────────────


def ensure_dataset(path: Path | None = None) -> Path:
    """Рабочая копия датасета; при первом запуске — копия seed/dataset.jsonl."""
    target = path or config.DATASET_PATH
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        if config.SEED_DATASET.exists():
            shutil.copyfile(config.SEED_DATASET, target)
        else:
            target.write_text("", encoding="utf-8")
    return target


def load(path: Path | None = None) -> list[dict[str, Any]]:
    target = ensure_dataset(path)
    rows: list[dict[str, Any]] = []
    with _lock, target.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save(rows: list[dict[str, Any]], path: Path | None = None) -> None:
    """Записать датасет целиком: во временный файл и подменой — обрыв посреди
    записи не оставит половину файла."""
    target = path or config.DATASET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".jsonl.tmp")
    with _lock:
        with tmp.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(target)


def fingerprint(rows: list[dict[str, Any]]) -> str:
    """Отпечаток содержимого — понять, менялся ли датасет после обучения."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(_key(row).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


# ── Операции редактора ────────────────────────────────────────────────────


def add(example: Any) -> dict[str, Any]:
    """Добавить пример. Точный дубль не добавляется: возвращается его индекс."""
    row = validate_example(example)
    with _lock:
        rows = load()
        key = _key(row)
        for i, existing in enumerate(rows):
            if _key(existing) == key:
                return {"index": i, "duplicate": True, "total": len(rows)}
        rows.append(row)
        save(rows)
        return {"index": len(rows) - 1, "duplicate": False, "total": len(rows)}


def update(index: int, example: Any) -> dict[str, Any]:
    row = validate_example(example)
    with _lock:
        rows = load()
        if not 0 <= index < len(rows):
            raise IndexError(f"Нет примера с номером {index}")
        rows[index] = row
        save(rows)
        return {"index": index, "row": row}


def delete(index: int) -> dict[str, Any]:
    with _lock:
        rows = load()
        if not 0 <= index < len(rows):
            raise IndexError(f"Нет примера с номером {index}")
        removed = rows.pop(index)
        save(rows)
        return {"removed": removed, "total": len(rows)}


def search(query: str = "", gloss: str = "", offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """Поиск по словам и глоссам (подстрока без учёта регистра). gloss — точное
    совпадение глосса. Новые примеры — первыми."""
    q = nfc(query).casefold().strip()
    g = normalize_label(gloss) if gloss.strip() else ""
    rows = load()
    hits: list[dict[str, Any]] = []
    for i in range(len(rows) - 1, -1, -1):
        row = rows[i]
        if g and g not in row["labels"]:
            continue
        if q and not any(q in t.casefold() for t in (*row["tokens"], *row["labels"])):
            continue
        hits.append({"index": i, **row})
    limit = max(1, min(limit, 500))
    return {"total": len(hits), "items": hits[offset : offset + limit]}


def stats(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = load() if rows is None else rows
    labels: Counter[str] = Counter()
    tags: Counter[str] = Counter()
    words = 0
    for row in rows:
        words += len(row["tokens"])
        labels.update(row["labels"])
        for m in row.get("morph") or []:
            for tag in TAGS:
                if isinstance(m, dict) and m.get(tag):
                    tags[tag] += 1
    return {
        "examples": len(rows),
        "words": words,
        "glosses": len([lbl for lbl in labels if lbl != O_LABEL]),
        "o_words": labels.get(O_LABEL, 0),
        "neg_words": tags["neg"],
        "adam_words": tags["adam"],
        "fingerprint": fingerprint(rows),
    }


def glosses(prefix: str = "", limit: int = 30) -> list[dict[str, Any]]:
    """Глоссы датасета с частотой — для подсказок при разметке."""
    p = nfc(prefix).casefold().strip()
    counts: Counter[str] = Counter()
    for row in load():
        counts.update(lbl for lbl in row["labels"] if lbl != O_LABEL)
    items = [
        {"gloss": gloss, "count": n}
        for gloss, n in counts.most_common()
        if not p or gloss.casefold().startswith(p)
    ]
    return items[: max(1, min(limit, 200))]

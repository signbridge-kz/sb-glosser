"""Нарезка текста на предложения.

Модель обучена на отдельных предложениях: абзац целиком токенизатор обрезал
бы по MAX_LEN, и хвост слов потерялся бы. Поэтому текст режется заранее, а
предложения размечаются одним батчем.
"""

from __future__ import annotations

import re


# Предложение кончается на .!?… (возможно, несколько подряд) и закрывающие
# кавычки/скобки; следующее начинается после пробела.
_SENTENCE_RE = re.compile(r"[^.!?…]+(?:[.!?…]+[»\"')\]]*|$)", re.UNICODE)
# Сокращения, после которых точка не конец предложения.
_ABBREVIATIONS = ("т.б.", "т.с.с.", "ж.т.б.", "б.з.д.", "ж.", "г.")


def split_sentences(text: str) -> list[str]:
    """Текст → список предложений. Строки (\\n) всегда разделяют предложения."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        parts = [p.strip() for p in _SENTENCE_RE.findall(line) if p.strip()]
        merged: list[str] = []
        for part in parts:
            # «1990 ж. туған» — точка после сокращения не рвёт предложение.
            if merged and merged[-1].endswith(_ABBREVIATIONS) and part[:1].islower():
                merged[-1] = f"{merged[-1]} {part}"
            else:
                merged.append(part)
        sentences.extend(merged or [line])
    return sentences

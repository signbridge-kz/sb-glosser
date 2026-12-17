"""Сборка строки глоссов из разметки модели.

Правила:
  * слово с глоссом            → глосс; neg → дописывается «емес», adam → «АДАМ»;
  * «O» (жеста нет)            → слово как есть (уйдёт в дактиль);
  * «служебный_*» (имя, город) → слово как есть: это категория, а не жест;
  * «УДАЛИТЬ», «МЕН_И»          → слово выпадает (служебные слова без жеста);
  * число                      → чанки числовых жестов (numbers.py);
  * латиница, URL              → как есть;
  * одинаковые глоссы подряд   → один жест (многословные «_»-глоссы, повторы);
  * вопрос (в конце «?»)       → в конце строки жест «?».

Кроме строки собирается alignment — пары «жест ↔ слово оригинала» (руки ↔
губы аватара). Строка собирается из alignment, поэтому разойтись они не могут.
"""

from __future__ import annotations

import re
from typing import Any

from . import model as model_mod
from .dataset import CATEGORY_PREFIX, O_LABEL, nfc
from .numbers import normalize_with_sources, spell_chunk
from .segment import split_sentences


DROP_GLOSSES = {"удалить", "мен_и"}
NEG_GLOSS = "емес"
ADAM_GLOSS = "АДАМ"
QUESTION_GLOSS = "?"

_SCALE_TOKENS = {"млн", "млрд", "трлн"}
_EDGE_PUNCT = "\"'«»“”()[]{}.,;:!?…"
# Из слова вычищается всё, кроме букв, цифр и .?_%-; краевые .?- срезаются
# (внутренний дефис остаётся: «бір-бірімен»).
_DISALLOWED_RE = re.compile(r"[^\w\s.?_%-]", re.UNICODE)
_TRAILING_PUNCT_RE = re.compile(r"[^\w\s]+$", re.UNICODE)


def is_question(sentence: str) -> bool:
    tail = _TRAILING_PUNCT_RE.search(sentence.rstrip())
    return bool(tail and QUESTION_GLOSS in tail.group(0))


def has_cyrillic(text: str) -> bool:
    return any("Ѐ" <= ch <= "ӿ" for ch in text)


def clean_word(word: str) -> str:
    """Слово для разметки: без кавычек, тире и краевой пунктуации."""
    if any(ch.isdigit() for ch in word):
        return word
    return _DISALLOWED_RE.sub("", nfc(word)).strip(".?-").strip()


def normalize_case(word: str) -> str:
    """Рваный регистр («аДам») → строчные. Строчное, ПРОПИСНОЕ (аббревиатуры)
    и С заглавной (имена, города) не трогаем — регистр там несёт смысл."""
    letters = [ch for ch in word if ch.isalpha()]
    if not has_cyrillic(word) or not letters:
        return word
    if all(ch.islower() for ch in letters) or all(ch.isupper() for ch in letters):
        return word
    if letters[0].isupper() and all(ch.islower() for ch in letters[1:]):
        return word
    return word.lower()


def _build_tokens(
    pairs: list[tuple[str, str]], items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Слова предложения + ответ модели → токены для сборки и редактора."""
    tokens: list[dict[str, Any]] = []
    for i, (word, source) in enumerate(pairs):
        item = items[i] if i < len(items) else {}
        chunk = word.strip(_EDGE_PUNCT)
        if chunk[:1].isdigit() or chunk.lower() in _SCALE_TOKENS:
            tokens.append({"word": chunk, "source": source, "gloss": "", "kind": "number"})
            continue
        if any(ch.isalpha() for ch in word) and not has_cyrillic(word):
            tokens.append({"word": word, "gloss": "", "kind": "foreign"})
            continue
        clean = clean_word(word)
        if not clean:
            continue  # слово целиком из пунктуации
        token: dict[str, Any] = {
            "word": clean,
            "gloss": item.get("gloss") or O_LABEL,
            "kind": "word",
        }
        for key in ("score", "neg", "neg_score", "adam", "adam_score"):
            if key in item:
                token[key] = item[key]
        tokens.append(token)
    return tokens


def _same_sign(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Слова a и b показываются одним жестом: глосс одинаковый, и у a нет
    тега — «емес»/«АДАМ» после слова уже разделяют жесты."""
    if a.get("kind") != "word" or b.get("kind") != "word":
        return False
    if a.get("neg") or a.get("adam"):
        return False
    gloss = str(a.get("gloss") or "")
    return gloss not in ("", O_LABEL) and gloss == b.get("gloss")


def compose(tokens: list[dict[str, Any]], question: bool = False) -> tuple[str, list[dict]]:
    """Токены → (строка глоссов, alignment)."""
    alignment: list[dict[str, str]] = []
    for i, token in enumerate(tokens):
        word = token["word"]
        if token["kind"] == "number":
            # Руки — чанк цифрой, губы — его пропись («2025» → «екі мың…»).
            alignment.append({"gloss": word, "word": spell_chunk(word) or token["source"]})
            continue
        if token["kind"] != "word":
            alignment.append({"gloss": word, "word": word})
            continue
        gloss = str(token.get("gloss") or O_LABEL)
        low = gloss.casefold()
        if gloss == O_LABEL or low.startswith(CATEGORY_PREFIX):
            alignment.append({"gloss": word, "word": word})
            continue
        if low in DROP_GLOSSES:
            continue
        if i + 1 < len(tokens) and _same_sign(token, tokens[i + 1]):
            continue  # группа продолжается — жест на последнем слове
        j = i
        while j > 0 and _same_sign(tokens[j - 1], token):
            j -= 1
        group_word = " ".join(t["word"] for t in tokens[j : i + 1])
        # Метка может нести несколько жестов через пробел («АЙТУ ҚАЛАУ»).
        for part in gloss.split():
            alignment.append({"gloss": part, "word": group_word})
        if token.get("neg"):
            alignment.append({"gloss": NEG_GLOSS, "word": group_word})
        if token.get("adam"):
            alignment.append({"gloss": ADAM_GLOSS, "word": group_word})
    # Частица вопроса («ма», «бе») сама может быть размечена жестом «?» — тогда
    # второй в конце не нужен.
    if question and not (alignment and alignment[-1]["gloss"] == QUESTION_GLOSS):
        alignment.append({"gloss": QUESTION_GLOSS, "word": QUESTION_GLOSS})
    return " ".join(a["gloss"] for a in alignment), alignment


def prepare(sentence: str) -> list[tuple[str, str]]:
    """Предложение → [(слово для модели, исходный фрагмент)]: числа развёрнуты,
    рваный регистр исправлен."""
    return [(normalize_case(w), src) for w, src in normalize_with_sources(nfc(sentence))]


def model_words(pairs: list[tuple[str, str]]) -> list[str]:
    """Слова, которые видит модель. Числа и латиницу она не размечает, но они
    остаются в предложении — так контекст тот же, что при обучении."""
    return [clean_word(w) or w for w, _ in pairs]


def gloss_sentences(sentences: list[str]) -> list[dict[str, Any]]:
    """Предложения → [{text, gloss, alignment, tokens}] одним батчем модели."""
    prepared = [prepare(s) for s in sentences]
    predictions = model_mod.predict([model_words(p) for p in prepared])
    results = []
    for source, pairs, items in zip(sentences, prepared, predictions, strict=True):
        tokens = _build_tokens(pairs, items)
        gloss, alignment = compose(tokens, question=is_question(source))
        results.append({"text": source, "gloss": gloss, "alignment": alignment, "tokens": tokens})
    return results


def gloss_text(text: str) -> list[dict[str, Any]]:
    """Текст любой длины → список предложений с глоссами."""
    sentences = split_sentences(text)
    return gloss_sentences(sentences) if sentences else []

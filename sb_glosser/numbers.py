"""Числа и слова-числительные → чанки числовых жестов.

Инвентарь числовых жестов:

    0, 1..10, 11..19, 20 30 .. 90, 100 200 .. 900, 1000, млн млрд трлн (дактиль)

Цифры и слова-числительные разворачиваются в последовательность таких чанков
(315 → "300 15", 2 500 000 → "2 млн 500 1000", «жиырма бес» → "20 5").
Числа обрабатываются здесь, до модели: модель цифры не размечает.
"""

from __future__ import annotations

import re
from collections.abc import Iterable


# Выражения, где числительное — не число: «белгілі бір» = «определённый».
NON_NUMBER_PHRASES: tuple[str, ...] = ("белгілі бір",)

ORDINAL_DIGIT_SUFFIX = {
    "1": "ші",
    "2": "ші",
    "3": "ші",
    "4": "ші",
    "5": "ші",
    "6": "шы",
    "7": "ші",
    "8": "ші",
    "9": "шы",
}

_NUM_CARD_RE = re.compile(r"^\d+$")
_NUM_GROUP_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_NUM_ORD_RE = re.compile(r"^(\d[\d,]*)(?:-?(ші|шы))$")
_NUM_FRAC_RE = re.compile(r"^\d[\d,]*(?:/\d[\d,]*)+$")
# Числовой атом: запятая — только разделитель тысяч, висячая запятая («315,»)
# остаётся отдельным знаком.
_NUM_ATOM = r"\d+(?:,\d{3})*"
# Буквенный атом. «_» внутри слова его не рвёт: составные глоссы пишутся через
# «_» («беру_1жаққа», «ата_2») и должны оставаться одним токеном.
_LCLASS = r"A-Za-zА-Яа-яӘәӨөҰұҚқҒғІіҢңҮүҺһЁё"
_LETTER = rf"[{_LCLASS}]+"
_WORD_ATOM = rf"{_LETTER}(?:_[{_LCLASS}0-9]+)*"
_TOKEN_RE = re.compile(
    rf"{_NUM_ATOM}(?:-?(?:ші|шы))|{_NUM_ATOM}(?:/{_NUM_ATOM})+|{_NUM_ATOM}"
    rf"|{_WORD_ATOM}|[^\w\s]",
    re.UNICODE,
)

_NO_SPACE_BEFORE = set(".,!?;:%)]}»")
_NO_SPACE_AFTER = set("([{«")

# «бір-бірі» (друг друга) и его формы: обе половины на «бір», склеиваются в
# одно слово, иначе первая «бір» читалась бы как 1.
_HYPHENS = {"-", "‐", "‑", "‒", "–", "—"}

# Крупные масштабы дактилируются аббревиатурой; 1000 — отдельный жест.
_LARGE_SCALES: tuple[tuple[int, int | str], ...] = (
    (10**12, "трлн"),
    (10**9, "млрд"),
    (10**6, "млн"),
    (10**3, 1000),
)


def _decompose_number(value: int) -> list[int | str]:
    """Целое → чанки-жесты (см. инвентарь в начале модуля)."""
    if value <= 20:
        return [value]
    if value < 100:
        tens, rest = (value // 10) * 10, value % 10
        return [tens, rest] if rest else [tens]
    if value < 1000:
        hundreds, rest = (value // 100) * 100, value % 100
        return [hundreds, *(_decompose_number(rest) if rest else [])]
    for scale, token in _LARGE_SCALES:
        if value >= scale:
            factor, rest = value // scale, value % scale
            # Множитель 1 опускаем: 1000 → [1000], 1 000 000 → ["млн"].
            parts: list[int | str] = [] if factor == 1 else _decompose_number(factor)
            parts.append(token)
            if rest:
                parts.extend(_decompose_number(rest))
            return parts
    return [value]  # pragma: no cover — недостижимо


def _format_number_parts(text: str) -> str:
    try:
        number = int(text)
    except ValueError:
        return text
    return " ".join(str(part) for part in _decompose_number(number))


# Русские числительные в казахском тексте встречаются, поэтому они тоже в таблицах.
_UNITS = {
    "нөл": 0,
    "бір": 1,
    "екі": 2,
    "үш": 3,
    "төрт": 4,
    "бес": 5,
    "алты": 6,
    "жеті": 7,
    "сегіз": 8,
    "тоғыз": 9,
    "ноль": 0,
    "один": 1,
    "два": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
}
_TENS = {
    "он": 10,
    "жиырма": 20,
    "отыз": 30,
    "қырық": 40,
    "елу": 50,
    "алпыс": 60,
    "жетпіс": 70,
    "сексен": 80,
    "тоқсан": 90,
    "десять": 10,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
}
# жүз/сто множат текущее число, остальные масштабы закрывают группу.
_MULTIPLIER_SCALES = {"жүз": 100, "сто": 100}
_GROUP_SCALES = {
    "мың": 10**3,
    "тысяча": 10**3,
    "миллион": 10**6,
    "млн": 10**6,
    "миллиард": 10**9,
    "млрд": 10**9,
    "триллион": 10**12,
    "трлн": 10**12,
}
_NUM_WORDS = set(_UNITS) | set(_TENS) | set(_MULTIPLIER_SCALES) | set(_GROUP_SCALES)

# Слово-ординал → его количественное значение. Отдельный жест-ординал есть
# только у 1..10 («5ші»); остальное идёт количественным разложением.
_ORDINAL_WORD_TO_VALUE = {
    "бірінші": 1,
    "екінші": 2,
    "үшінші": 3,
    "төртінші": 4,
    "бесінші": 5,
    "алтыншы": 6,
    "жетінші": 7,
    "сегізінші": 8,
    "тоғызыншы": 9,
    "оныншы": 10,
    "жиырмасыншы": 20,
    "отызыншы": 30,
    "қырықтыңшы": 40,
    "елуінші": 50,
    "алпысыншы": 60,
    "жетпісінші": 70,
    "сексенінші": 80,
    "тоқсаныншы": 90,
}
_ORDINAL_GESTURE_MAX = 10
# По убыванию длины: startswith ловит склонённые формы («сегізіншіден»).
_ORDINAL_KEYS_BY_LEN = sorted(_ORDINAL_WORD_TO_VALUE, key=len, reverse=True)

# Падежные хвосты числительного: составное число склоняется целиком, хвост
# несёт последнее слово («он екіні» = «он екі» + «ні»). Длинные раньше коротких.
_NUM_CASE_SUFFIXES = (
    "ның", "нің", "дың", "дің", "тың", "тің",
    "нан", "нен", "дан", "ден", "тан", "тен",
    "нда", "нде",
    "мен", "бен", "пен",
    "ны", "ні", "ды", "ді", "ты", "ті",
    "ға", "ге", "қа", "ке",
    "да", "де", "та", "те",
    "на", "не",
)  # fmt: skip


def _match_ordinal_value(token: str) -> int | None:
    key = next((k for k in _ORDINAL_KEYS_BY_LEN if token.startswith(k)), None)
    return _ORDINAL_WORD_TO_VALUE[key] if key is not None else None


def _ordinal_suffix_for_number(text: str) -> str:
    for ch in reversed(text):
        if ch.isdigit():
            return ORDINAL_DIGIT_SUFFIX.get(ch, "шы")
    return "шы"


def _ordinal_output(value: int) -> str:
    if 1 <= value <= _ORDINAL_GESTURE_MAX:
        return f"{value}{_ordinal_suffix_for_number(str(value))}"
    return " ".join(str(p) for p in _decompose_number(value))


def _rank(value: int) -> int:
    return 10 if value >= 10 else 1


def _number_word_value(token: str) -> int | None:
    if token in _UNITS:
        return _UNITS[token]
    if token in _TENS:
        return _TENS[token]
    return None


def _number_word_value_inflected(token: str) -> int | None:
    """Значение числительного с падежным хвостом («екіні» → 2) или None."""
    direct = _number_word_value(token)
    if direct is not None:
        return direct
    for suffix in _NUM_CASE_SUFFIXES:
        if token.endswith(suffix):
            value = _number_word_value(token[: -len(suffix)])
            if value is not None:
                return value
    return None


def _try_parse_number_words(tokens: list[str], start: int) -> tuple[int, str | None]:
    """Пробег слов-числительных с позиции start → (сколько съели, чанки).

    Составное числительное идёт строго по убыванию разрядов: «үш жүз он бес» =
    315, а «бір екі үш» — три отдельных числа. Масштабы (жүз, мың, млн)
    прицепляются к множителю перед ними.
    """
    total = current = consumed = 0
    is_ordinal = False
    prev_rank: int | None = None
    i = start
    while i < len(tokens):
        token = tokens[i].lower()
        value = _number_word_value(token)
        # Падежную форму берём только как продолжение начатого числа, иначе
        # «онда» (тогда) и «оны» (его) стали бы числами.
        if value is None and prev_rank is not None:
            value = _number_word_value_inflected(token)
        if value is not None:
            rank = _rank(value)
            if prev_rank is not None and prev_rank <= rank:
                break
            current += value
            prev_rank = rank
        elif token in _MULTIPLIER_SCALES:
            current = (current or 1) * _MULTIPLIER_SCALES[token]
            prev_rank = _MULTIPLIER_SCALES[token]
        elif token in _GROUP_SCALES:
            total += (current or 1) * _GROUP_SCALES[token]
            current = 0
            prev_rank = _GROUP_SCALES[token]
        else:
            # Ординал закрывает выражение («он сегізінші», «жиырма бесінші»).
            ord_value = _match_ordinal_value(token)
            if ord_value is None or (prev_rank is not None and prev_rank <= _rank(ord_value)):
                break
            current += ord_value
            is_ordinal = True
            consumed += 1
            break
        consumed += 1
        i += 1
    if consumed == 0:
        return 0, None
    value = total + current
    if is_ordinal:
        return consumed, _ordinal_output(value)
    return consumed, " ".join(str(p) for p in _decompose_number(value))


def _strip_commas(text: str) -> str:
    if _NUM_GROUP_RE.match(text) or ("," in text and text.replace(",", "").isdigit()):
        return text.replace(",", "")
    return text


def _translate_digit_token(token: str) -> str | None:
    """Цифровой токен → чанки или None, если это не число."""
    m = _NUM_ORD_RE.match(token)
    if m:
        num_str, suffix = _strip_commas(m.group(1)), m.group(2)
        if num_str.isdigit() and 1 <= int(num_str) <= _ORDINAL_GESTURE_MAX:
            return f"{int(num_str)}{suffix}"
        # Жеста-ординала нет (>10) → количественное разложение («18ші» → «18»).
        return _format_number_parts(num_str)
    if _NUM_FRAC_RE.match(token):
        return " / ".join(_format_number_parts(_strip_commas(p)) for p in token.split("/"))
    if _NUM_CARD_RE.match(token) or _NUM_GROUP_RE.match(token):
        return _format_number_parts(_strip_commas(token))
    return None


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text or "")


def _phrase_token_indices(lower_tokens: list[str], phrases: Iterable[str]) -> set[int]:
    found: set[int] = set()
    for phrase in phrases:
        needle = _tokenize(phrase.lower())
        size = len(needle)
        for start in range(len(lower_tokens) - size + 1):
            if size and lower_tokens[start : start + size] == needle:
                found.update(range(start, start + size))
    return found


def normalize_with_sources(
    text: str, keep_phrases: Iterable[str] = NON_NUMBER_PHRASES
) -> list[tuple[str, str]]:
    """Текст → [(слово, исходный фрагмент)] с развёрнутыми числами.

    Чанки одного числа делят исходный фрагмент: «315» → («300», «315»),
    («15», «315»). Не-числа проходят как (tok, tok). Пунктуация клеится к
    соседнему слову: «.» — к предыдущему, «(» — к следующему.
    """
    tokens = _tokenize(text)
    if not tokens:
        return []
    lower = [t.lower() for t in tokens]
    kept = _phrase_token_indices(lower, keep_phrases)
    pieces: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        tok, low = tokens[i], lower[i]
        if i in kept:
            pieces.append((tok, tok))
            i += 1
            continue
        if (
            low.startswith("бір")
            and i + 2 < len(tokens)
            and tokens[i + 1] in _HYPHENS
            and lower[i + 2].startswith("бір")
        ):
            joined = tok + tokens[i + 1] + tokens[i + 2]
            pieces.append((joined, joined))
            i += 3
            continue
        if low in _NUM_WORDS or _match_ordinal_value(low) is not None:
            # Пробег числа не заходит в выражение-исключение.
            stop = min((k for k in kept if k > i), default=len(tokens))
            consumed, formatted = _try_parse_number_words(lower[:stop], i)
            if consumed and formatted:
                source = " ".join(tokens[i : i + consumed])
                pieces.extend((out, source) for out in formatted.split())
                i += consumed
                continue
        translated = _translate_digit_token(tok)
        if translated:
            pieces.extend((out, tok) for out in translated.split())
            i += 1
            continue
        pieces.append((tok, tok))
        i += 1

    groups: list[tuple[str, str]] = []
    prev = ""
    for tok, src in pieces:
        if groups and (tok in _NO_SPACE_BEFORE or prev in _NO_SPACE_AFTER):
            word, word_src = groups[-1]
            keep_src = word_src if any(ch.isalnum() for ch in word) else src
            groups[-1] = (word + tok, keep_src)
        else:
            groups.append((tok, src))
        prev = tok
    return groups


def normalize_text(text: str) -> str:
    """Текст с развёрнутыми числами одной строкой."""
    groups = normalize_with_sources(text)
    return " ".join(word for word, _ in groups) if groups else text


# ── Произношение чанков ────────────────────────────────────────────────────
# Руки показывают чанк цифрой («2025» → 2, 1000, 20, 5), а губам нужно слово:
# в пару «жест ↔ слово» идёт пропись чанка («екі», «мың», «жиырма», «бес»).

_KK_UNITS = ("нөл", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз")
_KK_TENS = {
    10: "он",
    20: "жиырма",
    30: "отыз",
    40: "қырық",
    50: "елу",
    60: "алпыс",
    70: "жетпіс",
    80: "сексен",
    90: "тоқсан",
}


def _cardinal_words() -> dict[int, str]:
    words: dict[int, str] = dict(enumerate(_KK_UNITS))
    words.update(_KK_TENS)
    words.update({10 + unit: f"он {_KK_UNITS[unit]}" for unit in range(1, 10)})
    words[100] = "жүз"
    words.update({unit * 100: f"{_KK_UNITS[unit]} жүз" for unit in range(2, 10)})
    words[1000] = "мың"
    return words


_CARDINAL_WORDS = _cardinal_words()
_ORDINAL_WORDS = {value: word for word, value in _ORDINAL_WORD_TO_VALUE.items() if value <= 10}
_SCALE_WORDS_SPOKEN = {"млн": "миллион", "млрд": "миллиард", "трлн": "триллион"}
_CHUNK_EDGE_PUNCT = ".,!?;:()[]{}«»\"'"


def spell_chunk(chunk: str) -> str:
    """Чанк-жест → пропись («300» → «үш жүз»); "" если произнести нечем."""
    token = str(chunk or "").strip().strip(_CHUNK_EDGE_PUNCT)
    if not token:
        return ""
    percent = token.endswith("%")
    if percent:
        token = token[:-1].strip()
    low = token.casefold()
    spoken = ""
    if low in _SCALE_WORDS_SPOKEN:
        spoken = _SCALE_WORDS_SPOKEN[low]
    else:
        ordinal = _NUM_ORD_RE.match(token)
        if ordinal:
            digits = _strip_commas(ordinal.group(1))
            spoken = _ORDINAL_WORDS.get(int(digits), "") if digits.isdigit() else ""
        elif token.isdigit():
            spoken = _CARDINAL_WORDS.get(int(token), "")
    if not spoken:
        return ""
    return f"{spoken} пайыз" if percent else spoken

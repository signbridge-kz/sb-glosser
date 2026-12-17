"""Модель: энкодер xlm-roberta + три головы на каждое слово.

    gloss — глосс слова (num_labels меток, «O» — жеста нет);
    neg   — отрицание на слове («бармайды» → БАРУ емес);
    adam  — профессия («ақын» → ТАҚПАҚ АДАМ).

Каталог весов (data/model):
    config.json + model.safetensors   энкодер
    tokenizer.json, tokenizer_config.json, special_tokens_map.json
    tagger.json                       {base_model, num_labels, id2label, label2id}
    heads.pt                          веса трёх голов
    metrics.json                      итоги обучения
"""

from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from . import config


# Отчёты загрузки весов и полосы прогресса transformers только засоряют журнал.
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


TAGGER_META = "tagger.json"
HEADS = "heads.pt"
METRICS = "metrics.json"
IGNORE = -100  # продолжения слов и спецтокены — loss их не считает


class ModelNotTrainedError(RuntimeError):
    """Весов ещё нет: модель нужно обучить (make train) или скачать (make model)."""


class TokenTagger(nn.Module):
    def __init__(self, encoder: nn.Module, num_labels: int, id2label: dict, label2id: dict) -> None:
        super().__init__()
        self.encoder = encoder
        hidden = int(encoder.config.hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.gloss_head = nn.Linear(hidden, num_labels)
        self.neg_head = nn.Linear(hidden, 2)
        self.adam_head = nn.Linear(hidden, 2)
        self.num_labels = num_labels
        self.id2label = {int(k): v for k, v in id2label.items()}
        self.label2id = dict(label2id)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        neg_labels: torch.Tensor | None = None,
        adam_labels: torch.Tensor | None = None,
        neg_weight: torch.Tensor | None = None,
        adam_weight: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        seq = self.dropout(seq)
        out = SimpleNamespace(
            gloss_logits=self.gloss_head(seq),
            neg_logits=self.neg_head(seq),
            adam_logits=self.adam_head(seq),
            loss=None,
        )
        if labels is not None:
            loss = F.cross_entropy(
                out.gloss_logits.reshape(-1, self.num_labels),
                labels.reshape(-1),
                ignore_index=IGNORE,
            )
            for logits, gold, weight in (
                (out.neg_logits, neg_labels, neg_weight),
                (out.adam_logits, adam_labels, adam_weight),
            ):
                if gold is not None:
                    loss = loss + F.cross_entropy(
                        logits.reshape(-1, 2), gold.reshape(-1), ignore_index=IGNORE, weight=weight
                    )
            out.loss = loss
        return out


def save(model: TokenTagger, tokenizer: Any, target: Path, metrics: dict[str, Any]) -> None:
    """Сохранить веса в target: пишем рядом и подменяем каталог целиком, чтобы
    разбор не прочитал смесь старых и новых файлов."""
    tmp = target.with_name(target.name + ".tmp")
    if tmp.exists():
        _rmtree(tmp)
    tmp.mkdir(parents=True)
    # Энкодер хранится в float16: архив весов вдвое меньше, а при загрузке
    # он снова поднимается до float32 — на точность разбора это не влияет.
    half = {k: v.detach().to(torch.float16) for k, v in model.encoder.state_dict().items()}
    model.encoder.save_pretrained(tmp, state_dict=half)
    tokenizer.save_pretrained(tmp)
    torch.save(
        {
            "gloss_head": model.gloss_head.state_dict(),
            "neg_head": model.neg_head.state_dict(),
            "adam_head": model.adam_head.state_dict(),
        },
        tmp / HEADS,
    )
    meta = {
        "base_model": config.BASE_MODEL,
        "num_labels": model.num_labels,
        "id2label": {str(k): v for k, v in model.id2label.items()},
        "label2id": model.label2id,
    }
    (tmp / TAGGER_META).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (tmp / METRICS).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    old = target.with_name(target.name + ".old")
    if old.exists():
        _rmtree(old)
    if target.exists():
        target.rename(old)
    tmp.rename(target)
    if old.exists():
        _rmtree(old)


def _rmtree(path: Path) -> None:
    import shutil

    shutil.rmtree(path, ignore_errors=True)


# ── Загрузка и разбор ──────────────────────────────────────────────────────

_cache: dict[str, SimpleNamespace] = {}
_cache_lock = threading.Lock()


def is_trained(path: Path | None = None) -> bool:
    return ((path or config.MODEL_DIR) / TAGGER_META).exists()


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def load(path: Path | None = None) -> SimpleNamespace:
    """Загруженная модель (кэш по пути). Бросает ModelNotTrainedError."""
    target = (path or config.MODEL_DIR).resolve()
    key = str(target)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
        if not is_trained(target):
            raise ModelNotTrainedError(
                "Модель ещё не обучена: запустите обучение (make train или кнопка "
                "«Обучить» на странице «Модель») или скачайте веса (make model)"
            )
        torch.set_num_threads(config.THREADS)
        device = torch.device(config.device_name())
        meta = json.loads((target / TAGGER_META).read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(target)
        encoder = AutoModel.from_pretrained(target, dtype=torch.float32)
        net = TokenTagger(encoder, meta["num_labels"], meta["id2label"], meta["label2id"])
        heads = torch.load(target / HEADS, map_location="cpu")
        net.gloss_head.load_state_dict(heads["gloss_head"])
        net.neg_head.load_state_dict(heads["neg_head"])
        net.adam_head.load_state_dict(heads["adam_head"])
        net = net.to(device).eval()
        loaded = SimpleNamespace(tokenizer=tokenizer, net=net, device=device, path=target)
        _cache[key] = loaded
        return loaded


def read_metrics(path: Path | None = None) -> dict[str, Any] | None:
    metrics_path = (path or config.MODEL_DIR) / METRICS
    if not metrics_path.exists():
        return None
    with contextlib.suppress(OSError, ValueError):
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return None


def info(path: Path | None = None) -> dict[str, Any]:
    """Справка о модели для UI. Веса не грузит."""
    target = path or config.MODEL_DIR
    data: dict[str, Any] = {
        "trained": is_trained(target),
        "device": config.device_name(),
        "base_model": config.BASE_MODEL,
    }
    if data["trained"]:
        meta = json.loads((target / TAGGER_META).read_text(encoding="utf-8"))
        data["base_model"] = meta.get("base_model") or data["base_model"]
        data["num_labels"] = meta.get("num_labels")
        data["metrics"] = read_metrics(target)
    return data


def _label_word(
    gloss_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    adam_logits: torch.Tensor,
    id2label: dict[int, str],
) -> dict[str, Any]:
    probs = torch.softmax(gloss_logits, -1)
    j = int(probs.argmax())
    neg = torch.softmax(neg_logits, -1)
    adam = torch.softmax(adam_logits, -1)
    return {
        "gloss": id2label[j],
        "score": round(float(probs[j]), 4),
        "neg": bool(neg.argmax() == 1),
        "neg_score": round(float(neg[1]), 4),
        "adam": bool(adam.argmax() == 1),
        "adam_score": round(float(adam[1]), 4),
    }


def predict(sentences: list[list[str]], path: Path | None = None) -> list[list[dict[str, Any]]]:
    """Разметить предложения (уже разбитые на слова) одним батчем.

    На каждое слово — глосс, уверенность и флаги neg/adam. Слово из нескольких
    сабтокенов размечается по первому. Если предложение длиннее MAX_LEN
    сабтокенов, у хвоста ответа нет — такие слова получают пустую запись.
    """
    loaded = load(path)
    results: list[list[dict[str, Any]]] = [[{} for _ in words] for words in sentences]
    nonempty = [i for i, words in enumerate(sentences) if words]
    if not nonempty:
        return results
    enc = loaded.tokenizer(
        [sentences[i] for i in nonempty],
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=config.MAX_LEN,
        padding=True,
    )
    with torch.no_grad():
        out = loaded.net(
            input_ids=enc["input_ids"].to(loaded.device),
            attention_mask=enc["attention_mask"].to(loaded.device),
        )
    gloss_logits, neg_logits, adam_logits = (
        out.gloss_logits.cpu(),
        out.neg_logits.cpu(),
        out.adam_logits.cpu(),
    )
    for b, sent_idx in enumerate(nonempty):
        seen: set[int] = set()
        for pos, wid in enumerate(enc.word_ids(b)):
            if wid is None or wid in seen:
                continue
            seen.add(wid)
            results[sent_idx][wid] = _label_word(
                gloss_logits[b, pos], neg_logits[b, pos], adam_logits[b, pos], loaded.net.id2label
            )
    return results

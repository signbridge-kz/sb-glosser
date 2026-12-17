"""Обучение модели на датасете.

Две фазы:
  1. Поиск: 85% примеров на обучение, 15% отложено. После каждой эпохи —
     точность глоссов на отложенных; обучение останавливается, когда она
     перестаёт расти. Так находится лучшее число эпох и честная оценка.
  2. Финал: модель с нуля учится на ВСЁМ датасете найденное число эпох —
     редкие глоссы, попавшие в отложенные, тоже не теряются.

Матрица словных эмбеддингов (большая часть параметров xlm-roberta) заморожена:
на CPU это ускоряет шаг в разы, а точность почти не меняется.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from . import config, dataset
from .model import IGNORE, TokenTagger, clear_cache, save


log = logging.getLogger("sb_glosser.train")

ProgressFn = Callable[[dict[str, Any]], None]

TAG_WEIGHT_CAP = 20.0
SEED = 13
PROGRESS_PREFIX = "PROGRESS "
HEAD_LR_FACTOR = 20
WARMUP_STEPS = 100
ATTEMPTS = 3
COLLAPSE_SHARE = 0.5
TRAINING_FAILED = (
    "Обучение не сошлось ни с одного из трёх зёрен; прежняя модель не тронута. "
    "Проверьте датасет или уменьшите lr (--lr)"
)


def augment_registers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Однословные словарные примеры хранятся в одном регистре, а на обучении
    разворачиваются во все три формы: строчную, с заглавной и ПРОПИСНУЮ.

    Если строчная и с заглавной заданы обе (имя «Берік» и слово «берік») — это
    осознанное различие, их не смешиваем. Прописная берёт метку строчной формы
    (значение слова, а не имени). Существующую форму не перезаписываем.
    """
    by_form: dict[str, dict[str, Any]] = {}
    groups: dict[str, set[str]] = {}
    for row in rows:
        toks = row["tokens"]
        if len(toks) == 1 and toks[0][:1].isalpha():
            by_form.setdefault(toks[0], row)
            groups.setdefault(toks[0].casefold(), set()).add(toks[0])

    def clone(src: dict[str, Any], form: str) -> dict[str, Any]:
        return {**src, "tokens": [form]}

    out = list(rows)
    for forms in groups.values():
        low = next(iter(forms)).lower()
        title, up = low[:1].upper() + low[1:], low.upper()
        low_row, title_row, up_row = by_form.get(low), by_form.get(title), by_form.get(up)
        if low_row is None and (src := title_row or up_row) is not None:
            low_row = clone(src, low)
            out.append(low_row)
        if title_row is None and low_row is not None and title != low:
            out.append(clone(low_row, title))
        if up_row is None and low_row is not None and up not in (low, title):
            out.append(clone(low_row, up))
    return out


def _label_list(rows: list[dict[str, Any]]) -> list[str]:
    labels = {lbl for row in rows for lbl in row["labels"]}
    labels.discard(dataset.O_LABEL)
    return [dataset.O_LABEL, *sorted(labels)]


def _tag_weight(rows: list[dict[str, Any]], tag: str, device: torch.device) -> torch.Tensor:
    """Вес класса «тег есть»: тег редок, без веса голова предсказывала бы нули."""
    n_tag = sum(
        1 for row in rows for m in (row.get("morph") or []) if isinstance(m, dict) and m.get(tag)
    )
    n_all = sum(len(row["tokens"]) for row in rows)
    w1 = min(TAG_WEIGHT_CAP, (n_all - n_tag) / n_tag) if n_tag else 1.0
    return torch.tensor([1.0, w1], device=device)


def _encode(row: dict[str, Any], tokenizer: Any, label2id: dict[str, int]) -> dict[str, list[int]]:
    enc = tokenizer(row["tokens"], is_split_into_words=True, truncation=True,
                    max_length=config.MAX_LEN)  # fmt: skip
    morph = row.get("morph") or [None] * len(row["tokens"])
    labels, neg, adam = [], [], []
    prev = None
    for wid in enc.word_ids():
        if wid is None or wid == prev:
            labels.append(IGNORE)
            neg.append(IGNORE)
            adam.append(IGNORE)
        else:
            m = morph[wid] if isinstance(morph[wid], dict) else {}
            labels.append(label2id.get(row["labels"][wid], 0))
            neg.append(1 if m.get("neg") else 0)
            adam.append(1 if m.get("adam") else 0)
        prev = wid
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
        "neg_labels": neg,
        "adam_labels": adam,
    }


def _collate(pad_id: int) -> Callable[[list[dict[str, list[int]]]], dict[str, torch.Tensor]]:
    """Добивка до самого длинного в пачке, а не до MAX_LEN: предложения
    короткие, и на CPU это главный выигрыш по времени."""

    def collate(items: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(it["input_ids"]) for it in items)
        fill = {"input_ids": pad_id, "attention_mask": 0}
        batch: dict[str, torch.Tensor] = {}
        for key in items[0]:
            value = fill.get(key, IGNORE)
            batch[key] = torch.tensor(
                [it[key] + [value] * (width - len(it[key])) for it in items], dtype=torch.long
            )
        return batch

    return collate


def _evaluate(net: TokenTagger, loader: DataLoader, device: torch.device, o_id: int) -> dict:
    """Точность глоссов (всех слов и слов с жестом) и F1 голов neg/adam."""
    net.eval()
    total = correct = total_g = correct_g = 0
    tp = {"neg": 0, "adam": 0}
    fp = {"neg": 0, "adam": 0}
    fn = {"neg": 0, "adam": 0}
    predicted: Counter[int] = Counter()
    with torch.no_grad():
        for batch in loader:
            out = net(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            gold = batch["labels"]
            mask = gold != IGNORE
            pred = out.gloss_logits.argmax(-1).cpu()
            total += int(mask.sum())
            correct += int(((pred == gold) & mask).sum())
            predicted.update(pred[mask].tolist())
            g_mask = mask & (gold != o_id)
            total_g += int(g_mask.sum())
            correct_g += int(((pred == gold) & g_mask).sum())
            for tag, logits in (("neg", out.neg_logits), ("adam", out.adam_logits)):
                t_gold = batch[f"{tag}_labels"]
                t_pred = logits.argmax(-1).cpu()
                known = t_gold != IGNORE
                tp[tag] += int(((t_pred == 1) & (t_gold == 1) & known).sum())
                fp[tag] += int(((t_pred == 1) & (t_gold == 0) & known).sum())
                fn[tag] += int(((t_pred == 0) & (t_gold == 1) & known).sum())

    def f1(tag: str) -> float | None:
        if tp[tag] + fn[tag] == 0:
            return None  # тега в отложенных нет — оценивать нечего
        p = tp[tag] / max(tp[tag] + fp[tag], 1)
        r = tp[tag] / max(tp[tag] + fn[tag], 1)
        return round(2 * p * r / max(p + r, 1e-9), 4)

    return {
        "acc": round(correct / max(total, 1), 4),
        "acc_glosses": round(correct_g / max(total_g, 1), 4),
        "neg_f1": f1("neg"),
        "adam_f1": f1("adam"),
        # Доля самого частого предсказанного глосса. У живой модели — как у самого
        # частого глосса датасета (~10%); у схлопнувшейся — почти все слова.
        "top_share": round(max(predicted.values(), default=0) / max(total, 1), 4),
    }


def _collapsed(metrics: dict[str, Any] | None) -> bool:
    return metrics is None or metrics["top_share"] > COLLAPSE_SHARE


def _new_model(labels: list[str], device: torch.device) -> TokenTagger:
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    encoder = AutoModel.from_pretrained(config.BASE_MODEL)
    encoder.get_input_embeddings().weight.requires_grad_(False)
    return TokenTagger(encoder, len(labels), id2label, label2id).to(device)


def _fit(
    labels: list[str],
    loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    *,
    seed: int,
    phase: str,
    progress: ProgressFn,
    val_loader: DataLoader | None = None,
    o_id: int = 0,
    patience: int = 2,
) -> tuple[TokenTagger, int, dict[str, Any] | None]:
    """Новая модель и её обучение. С val_loader — ранняя остановка, возвращает
    (модель, лучшая эпоха, её метрики); без него — ровно epochs эпох."""
    torch.manual_seed(seed)
    net = _new_model(labels, device)
    # Головы учатся с нуля и на тысячу с лишним классов — им нужен шаг крупнее,
    # чем дообучаемому энкодеру, иначе точность растёт по чайной ложке за эпоху.
    encoder = [p for p in net.encoder.parameters() if p.requires_grad]
    heads = [p for name, p in net.named_parameters() if not name.startswith("encoder.")]
    params = encoder + heads
    opt = torch.optim.AdamW(
        [{"params": encoder, "lr": lr}, {"params": heads, "lr": lr * HEAD_LR_FACTOR}]
    )
    steps = len(loader)
    # Разогрев: первые шаги с маленьким lr. Без него крупный шаг голов в начале
    # иногда «схлопывает» энкодер — все слова получают один и тот же глосс.
    warmup = max(1, min(WARMUP_STEPS, steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warmup))
    best_epoch, best, since = 0, None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        started = time.monotonic()
        for step, batch in enumerate(loader, 1):
            opt.zero_grad()
            out = net(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
                neg_labels=batch["neg_labels"].to(device),
                adam_labels=batch["adam_labels"].to(device),
                neg_weight=weights["neg"],
                adam_weight=weights["adam"],
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step % 10 == 0 or step == steps:
                progress({"phase": phase, "epoch": epoch, "epochs": epochs,
                          "step": step, "steps": steps})  # fmt: skip
        line = f"{phase}: эпоха {epoch}/{epochs}, {time.monotonic() - started:.0f} с"
        if val_loader is not None:
            metrics = _evaluate(net, val_loader, device, o_id)
            line += f", точность глоссов {metrics['acc_glosses']:.3f}"
            if best is None or metrics["acc_glosses"] > best["acc_glosses"] + 0.0005:
                best_epoch, best, since = epoch, metrics, 0
            else:
                since += 1
            progress({"phase": phase, "epoch": epoch, "epochs": epochs, "val": metrics})
        log.info(line)
        if val_loader is not None and since >= patience:
            break
    return net, (best_epoch or epochs), best


def train(
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 5e-5,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Обучить модель на текущем датасете и сохранить в data/model."""
    report: ProgressFn = progress or (lambda _state: None)
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(config.THREADS)
    device = torch.device(config.device_name())

    rows = dataset.load()
    if len(rows) < 20:
        raise ValueError("В датасете меньше 20 примеров — обучать не на чем")
    report({"phase": "prepare"})
    labels = _label_list(augment_registers(rows))
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    o_id = label2id[dataset.O_LABEL]
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    collate = _collate(tokenizer.pad_token_id)

    def loader(subset: list[dict[str, Any]], shuffle: bool) -> DataLoader:
        items = [_encode(r, tokenizer, label2id) for r in subset]
        return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    shuffled = list(rows)
    random.Random(SEED).shuffle(shuffled)
    split = int(len(shuffled) * 0.85)
    train_rows, val_rows = augment_registers(shuffled[:split]), shuffled[split:]
    log.info(
        "примеров %d (обучение %d, отложено %d), глоссов %d, устройство %s, потоков %d",
        len(rows), split, len(val_rows), len(labels) - 1, device, config.THREADS,
    )  # fmt: skip

    val_loader = loader(val_rows, False)
    weights = {tag: _tag_weight(train_rows, tag, device) for tag in dataset.TAGS}
    best_epoch, holdout = 0, None
    for attempt in range(ATTEMPTS):
        search_net, best_epoch, holdout = _fit(
            labels, loader(train_rows, True), epochs, lr, device, weights,
            seed=SEED + attempt, phase="search", progress=report,
            val_loader=val_loader, o_id=o_id,
        )  # fmt: skip
        del search_net
        if not _collapsed(holdout):
            break
        log.warning("обучение схлопнулось (все слова — один глосс), пробую другое зерно")
    else:
        raise RuntimeError(TRAINING_FAILED)

    full_rows = augment_registers(rows)
    weights = {tag: _tag_weight(full_rows, tag, device) for tag in dataset.TAGS}
    assert holdout is not None
    for attempt in range(ATTEMPTS):
        final_net, _, _ = _fit(
            labels, loader(full_rows, True), best_epoch, lr, device, weights,
            seed=SEED + attempt, phase="final", progress=report,
        )  # fmt: skip
        # Отложенные примеры финальная модель уже видела, поэтому на них она
        # должна быть не хуже, чем модель поиска. Сильно хуже — обучение сорвалось.
        check = _evaluate(final_net, val_loader, device, o_id)
        log.info("final: проверка на знакомых примерах, точность глоссов %.3f",
                 check["acc_glosses"])  # fmt: skip
        if not _collapsed(check) and check["acc_glosses"] >= holdout["acc_glosses"] - 0.05:
            break
        log.warning("финальная модель хуже ожидаемого, пробую другое зерно")
    else:
        raise RuntimeError(TRAINING_FAILED)

    report({"phase": "save"})
    metrics = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.monotonic() - started),
        "device": str(device),
        "base_model": config.BASE_MODEL,
        "examples": len(rows),
        "glosses": len(labels) - 1,
        "holdout_examples": len(val_rows),
        "epochs": best_epoch,
        "holdout": holdout,
        "dataset_fingerprint": dataset.fingerprint(rows),
    }
    save(final_net, tokenizer, config.MODEL_DIR, metrics)
    clear_cache()
    log.info("готово за %d с, модель в %s", metrics["duration_s"], config.MODEL_DIR)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sb-glosser train", description="Обучить модель")
    parser.add_argument("--epochs", type=int, default=12, help="потолок эпох (12)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument(
        "--progress-json",
        action="store_true",
        help="печатать ход обучения строками PROGRESS {json}",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout
    )
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    progress: ProgressFn | None = None
    if args.progress_json:

        def progress(state: dict[str, Any]) -> None:
            print(PROGRESS_PREFIX + json.dumps(state, ensure_ascii=False), flush=True)

    metrics = train(args.epochs, args.batch_size, args.lr, progress=progress)
    holdout = metrics.get("holdout") or {}
    print(
        f"Модель обучена: {metrics['examples']} примеров, {metrics['glosses']} глоссов, "
        f"эпох {metrics['epochs']}, точность глоссов на отложенных "
        f"{holdout.get('acc_glosses', 0):.1%}"
    )


if __name__ == "__main__":
    main()

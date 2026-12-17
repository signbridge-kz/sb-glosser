"""Пути и настройки. Всё переопределяется переменными окружения.

SB_DATA_DIR      рабочий каталог: датасет, веса, журнал обучения (./data)
SB_BASE_MODEL    базовый энкодер для обучения (xlm-roberta-base)
SB_DEVICE        cpu | cuda | auto (cpu)
SB_THREADS       потоков torch на CPU (4)
"""

from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.getenv("SB_DATA_DIR") or REPO_ROOT / "data").expanduser().resolve()
SEED_DATASET = REPO_ROOT / "seed" / "dataset.jsonl"
DATASET_PATH = DATA_DIR / "dataset.jsonl"
MODEL_DIR = DATA_DIR / "model"
TRAIN_LOG = DATA_DIR / "train.log"

BASE_MODEL = os.getenv("SB_BASE_MODEL") or "xlm-roberta-base"

# Столько сабтокенов модель видит за раз. Предложения короткие (в датасете
# 2–6 слов), длинный текст режется на предложения до модели.
MAX_LEN = 64

THREADS = int(os.getenv("SB_THREADS") or 4)


def device_name() -> str:
    """Устройство для обучения и разбора. По умолчанию CPU: модель небольшая,
    а CPU есть везде. cuda — только если явно попросили и она доступна."""
    wanted = (os.getenv("SB_DEVICE") or "cpu").strip().lower()
    if wanted in ("cuda", "auto"):
        import torch

        if torch.cuda.is_available():
            return "cuda"
    return "cpu"

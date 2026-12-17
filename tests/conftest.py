from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from sb_glosser import config


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Рабочий каталог во временной папке: тесты не трогают data/."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DATASET_PATH", tmp_path / "dataset.jsonl")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "model")
    monkeypatch.setattr(config, "TRAIN_LOG", tmp_path / "train.log")
    seed = tmp_path / "seed.jsonl"
    seed.write_text(
        '{"tokens": ["Мен", "мектепке", "бармаймын"], "labels": ["МЕН", "МЕКТЕП", "БАРУ"],'
        ' "morph": [null, null, {"neg": true}]}\n'
        '{"tokens": ["Ол", "ақын"], "labels": ["ОЛ", "ТАҚПАҚ"], "morph": [null, {"adam": true}]}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "SEED_DATASET", seed)
    yield tmp_path
    shutil.rmtree(tmp_path, ignore_errors=True)

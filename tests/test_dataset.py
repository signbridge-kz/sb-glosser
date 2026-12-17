import json

import pytest

from sb_glosser import config, dataset


def test_seed_copied_on_first_load(data_dir):
    rows = dataset.load()
    assert len(rows) == 2
    assert config.DATASET_PATH.exists()


def test_add_update_delete(data_dir):
    res = dataset.add({"tokens": ["Бала", "ойнайды"], "labels": ["бала", "ойнау"]})
    assert res == {"index": 2, "duplicate": False, "total": 3}
    assert dataset.load()[2]["labels"] == ["БАЛА", "ОЙНАУ"]
    again = dataset.add({"tokens": ["Бала", "ойнайды"], "labels": ["БАЛА", "ОЙНАУ"]})
    assert again["duplicate"] is True
    dataset.update(
        2,
        {
            "tokens": ["Бала", "ойнамайды"],
            "labels": ["БАЛА", "ОЙНАУ"],
            "morph": [None, {"neg": True, "pl": True}],
        },
    )
    assert dataset.load()[2]["morph"] == [None, {"neg": True}]
    dataset.delete(0)
    assert len(dataset.load()) == 2
    with pytest.raises(IndexError):
        dataset.delete(10)


@pytest.mark.parametrize(
    "bad",
    [
        {"tokens": ["a", "b"], "labels": ["A"]},
        {"tokens": ["екі сөз"], "labels": ["А"]},
        {"tokens": [], "labels": []},
        {"tokens": "a", "labels": "A"},
    ],
)
def test_invalid_examples_rejected(data_dir, bad):
    with pytest.raises(ValueError):
        dataset.add(bad)


def test_labels_normalized():
    row = dataset.validate_example({"tokens": ["Әділ", "зымыран"], "labels": ["служебный_иф", "o"]})
    assert row["labels"] == ["служебный_иф", "O"]


def test_search_and_stats(data_dir):
    assert dataset.search("мектеп")["total"] == 1
    assert dataset.search(gloss="тақпақ")["items"][0]["index"] == 1
    assert dataset.search()["items"][0]["index"] == 1  # новые первыми
    stats = dataset.stats()
    assert stats["examples"] == 2
    assert stats["neg_words"] == 1 and stats["adam_words"] == 1
    assert dataset.glosses("мек")[0] == {"gloss": "МЕКТЕП", "count": 1}


def test_seed_dataset_is_valid():
    """Набор в репозитории проходит ту же проверку, что и правки из редактора."""
    with config.SEED_DATASET.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert len(rows) >= 1000
    for row in rows:
        assert dataset.validate_example(row) == row

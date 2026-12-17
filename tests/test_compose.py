from sb_glosser import compose as compose_mod
from sb_glosser.compose import compose, is_question, normalize_case


def word(w, gloss, **tags):
    return {"word": w, "gloss": gloss, "kind": "word", **tags}


def test_tags_add_emes_and_adam():
    gloss, alignment = compose(
        [
            word("Ол", "ОЛ"),
            word("ақын", "ТАҚПАҚ", adam=True),
            word("емес", "УДАЛИТЬ"),
            word("бармайды", "БАРУ", neg=True),
        ]
    )
    assert gloss == "ОЛ ТАҚПАҚ АДАМ БАРУ емес"
    assert alignment[1] == {"gloss": "ТАҚПАҚ", "word": "ақын"}
    assert alignment[-1] == {"gloss": "емес", "word": "бармайды"}


def test_o_and_category_keep_word_drop_glosses_vanish():
    gloss, _ = compose(
        [
            word("Әділ", "служебный_иф"),
            word("мен", "МЕН_И"),
            word("Сәуле", "служебный_иф"),
            word("зымыраннан", "O"),
        ]
    )
    assert gloss == "Әділ Сәуле зымыраннан"


def test_same_gloss_in_a_row_is_one_sign():
    gloss, alignment = compose(
        [
            word("аяқ", "АЯҚ_КИІМ"),
            word("киім", "АЯҚ_КИІМ"),
            word("сатып", "САТЫП_АЛУ"),
            word("алдым", "САТЫП_АЛУ"),
        ]
    )
    assert gloss == "АЯҚ_КИІМ САТЫП_АЛУ"
    assert alignment[0]["word"] == "аяқ киім"


def test_tag_breaks_group():
    gloss, _ = compose([word("бармады", "БАРУ", neg=True), word("барды", "БАРУ")])
    assert gloss == "БАРУ емес БАРУ"


def test_label_with_several_signs():
    gloss, alignment = compose([word("отыз", "ОТЫЗ ЕКІ")])
    assert gloss == "ОТЫЗ ЕКІ"
    assert len(alignment) == 2


def test_numbers_hands_digits_lips_words():
    tokens = [
        {"word": "300", "source": "315", "gloss": "", "kind": "number"},
        {"word": "15", "source": "315", "gloss": "", "kind": "number"},
    ]
    gloss, alignment = compose(tokens)
    assert gloss == "300 15"
    assert [a["word"] for a in alignment] == ["үш жүз", "он бес"]


def test_question_sign():
    assert is_question("Сен келдің бе?")
    assert is_question("Неге?»")
    assert not is_question("Келдім.")
    gloss, _ = compose([word("Сен", "СЕН")], question=True)
    assert gloss == "СЕН ?"
    gloss, _ = compose([word("Сен", "СЕН"), word("бе", "?")], question=True)
    assert gloss == "СЕН ?"


def test_ragged_case():
    assert normalize_case("аДам") == "адам"
    assert normalize_case("Алматы") == "Алматы"
    assert normalize_case("ҚР") == "ҚР"


def test_gloss_text_end_to_end(monkeypatch):
    """Полный путь без весов: предсказание подменено словарём."""
    lexicon = {"Мен": "МЕН", "мектепке": "МЕКТЕП", "бармаймын": "БАРУ"}

    def fake_predict(sentences):
        return [
            [{"gloss": lexicon.get(w, "O"), "neg": w == "бармаймын", "adam": False} for w in words]
            for words in sentences
        ]

    monkeypatch.setattr(compose_mod.model_mod, "predict", fake_predict)
    result = compose_mod.gloss_text("Мен «мектепке» 3 рет бармаймын. Неге?")
    assert [s["gloss"] for s in result] == ["МЕН МЕКТЕП 3 рет БАРУ емес", "Неге ?"]
    assert result[0]["alignment"][2] == {"gloss": "3", "word": "үш"}

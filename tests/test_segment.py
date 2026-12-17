from sb_glosser.segment import split_sentences


def test_split_by_punctuation_and_lines():
    text = "Сен келдің бе? Иә, келдім.\nЖаңа жол"
    assert split_sentences(text) == ["Сен келдің бе?", "Иә, келдім.", "Жаңа жол"]


def test_abbreviation_does_not_break_sentence():
    assert split_sentences("Ол 1990 ж. туған. Ол келді!") == ["Ол 1990 ж. туған.", "Ол келді!"]


def test_empty_text():
    assert split_sentences("  \n\n ") == []

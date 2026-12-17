from sb_glosser.numbers import normalize_text, normalize_with_sources, spell_chunk


def test_number_split_into_sign_chunks():
    assert normalize_with_sources("315 бала") == [("300", "315"), ("15", "315"), ("бала", "бала")]
    assert normalize_text("2025 жылы") == "2 1000 20 5 жылы"


def test_spell_chunk_for_lips():
    assert spell_chunk("300") == "үш жүз"
    assert spell_chunk("15") == "он бес"
    assert spell_chunk("5%") == "бес пайыз"


def test_phrase_with_bir_is_not_a_number():
    words = [w for w, _ in normalize_with_sources("бір-бірімен сөйлесті")]
    assert words == ["бір-бірімен", "сөйлесті"]
    words = [w for w, _ in normalize_with_sources("белгілі бір уақытта")]
    assert words[:2] == ["белгілі", "бір"]

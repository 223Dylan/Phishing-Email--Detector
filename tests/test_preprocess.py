from phishing_detector.preprocess import normalize_text


def test_normalize_text_removes_url_and_symbols() -> None:
    text = "URGENT!!! Verify now at https://bad.site/login?id=1"
    normalized = normalize_text(text)
    assert "https" not in normalized
    assert "!" not in normalized
    assert normalized == "urgent verify now at"


def test_normalize_text_collapses_whitespace() -> None:
    text = "  hello   world \n from\tsecurity "
    assert normalize_text(text) == "hello world from security"

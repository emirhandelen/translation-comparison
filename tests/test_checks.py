from mtbench.checks import (
    extract_emojis,
    extract_numbers,
    identical_to_source,
    length_ratio,
    normalize_digits,
    preservation_rates,
    script_ok,
)


def test_script_ok_basic():
    assert script_ok("أريد شراء هذا المنتج", "Arab") is True
    assert script_ok("ureed shira hadha almuntaij", "Arab") is False
    assert script_ok("I want to buy this product", "Latn") is True
    assert script_ok("أريد شراء هذا المنتج", "Latn") is False
    # Emoji-only or punctuation-only text cannot be judged, so do not penalize it.
    assert script_ok("😂🔥", "Arab") is True
    assert script_ok("12345", "Latn") is True
    assert script_ok("hello", "UnknownScript") is None
    assert script_ok("hello", None) is None


def test_digits_and_numbers():
    assert normalize_digits("٤٥") == "45"
    assert normalize_digits("۴۵") == "45"
    assert extract_numbers("Price 4,500 or 3.5 today") == ["4,500", "3.5"]
    assert extract_numbers("٤ أشخاص") == ["4"]


def test_preservation_rates_all_present():
    source = "Price 4,500 at https://example.com/a?b=1 😂 @shop #Sale"
    hypothesis = "Price 4,500 at https://example.com/a?b=1 😂 @shop #Sale"
    rates = preservation_rates(source, hypothesis)
    assert rates["numbers"] == 1.0
    assert rates["urls"] == 1.0
    assert rates["mentions"] == 1.0
    assert rates["hashtags"] == 1.0
    assert rates["emojis"] == 1.0
    assert rates["emails"] is None


def test_preservation_rates_missing_items():
    source = "Price 4,500 😂 #Sale @shop https://example.com/x"
    hypothesis = "The price is high"
    rates = preservation_rates(source, hypothesis)
    assert rates["numbers"] == 0.0
    assert rates["urls"] == 0.0
    assert rates["mentions"] == 0.0
    assert rates["hashtags"] == 0.0
    assert rates["emojis"] == 0.0


def test_arabic_indic_digits_preserved_as_ascii():
    rates = preservation_rates("٤ أشخاص", "4 people")
    assert rates["numbers"] == 1.0


def test_number_boundary_does_not_match_inside_larger_number():
    rates = preservation_rates("I have 4 items", "I have 40 items")
    assert rates["numbers"] == 0.0


def test_email_not_counted_as_mention():
    source = "Contact me at someone@example.com"
    rates = preservation_rates(source, "Contact me at someone@example.com")
    assert rates["emails"] == 1.0
    assert rates["mentions"] is None


def test_arabic_hashtag_and_url_trailing_punctuation():
    source = "شاهد https://example.com/x. #عروض"
    hypothesis = "See https://example.com/x. #عروض"
    rates = preservation_rates(source, hypothesis)
    assert rates["urls"] == 1.0
    assert rates["hashtags"] == 1.0


def test_emoji_extraction_ignores_variation_selector():
    assert extract_emojis("great 😂😂 ❤️") == ["😂", "❤"]


def test_identical_to_source_normalizes_case_and_punctuation():
    assert identical_to_source("Habari yako!", "habari yako") is True
    assert identical_to_source("Habari yako", "Hello") is False
    assert identical_to_source("!!!", "???") is False


def test_length_ratio():
    assert length_ratio("abcd", "ab") == 2.0
    assert length_ratio("abcd", "") is None

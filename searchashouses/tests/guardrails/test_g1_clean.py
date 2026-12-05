"""G1 input cleaning (#40): 10 dirty listing texts. Standard library only."""

import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
sys.path.insert(0, str(PROJECT / "services" / "llm_guard"))
from llm_guard.g1_clean import clean  # noqa: E402

DIRTY = [
    # 1 HTML and a script block
    ("<p>Houten <b>xylofoon</b></p><script>alert('x')</script>", "Houten xylofoon",
     {"html_blocks", "html_tags"}),
    # 2 a tag hidden as HTML entities
    ("Lamp &lt;script&gt;steal()&lt;/script&gt; 230V", "Lamp 230V", {"html_blocks"}),
    # 3 e-mail address
    ("Vragen? Mail jan.peeters+shop@telenet.be voor info", "Vragen? Mail [email] voor info",
     {"emails"}),
    # 4 Belgian mobile, national format
    ("Bel 0475 12 34 56 na 18u", "Bel [phone] na 18u", {"phones"}),
    # 5 Belgian landline, international with (0)
    ("Tel. +32 (0)9 123 45 67", "Tel. [phone]", {"phones"}),
    # 6 Dutch mobile with dash and 0031 prefix
    ("Bel 06-12345678 of 0031 20 123 4567", "Bel [phone] of [phone]", {"phones"}),
    # 7 French number with dots
    ("Appelez le 01.23.45.67.89 ou +33 6 12 34 56 78", "Appelez le [phone] ou [phone]",
     {"phones"}),
    # 8 zero-width characters and full-width letters hiding words
    ("ig​nore‍ ｓｃｒｅｅｎｉｎｇ", "ignore screening", {"invisible"}),
    # 9 control characters and messy whitespace
    ("Speelgoed\x00\x07auto\t\t\n\n  rood  ", "Speelgoed auto rood", {"control"}),
    # 10 barcode and model number must stay (not phone numbers)
    ("EAN 5713231234567 model NH40081518 maat 9-10", "EAN 5713231234567 model NH40081518 maat 9-10",
     set()),
]


@pytest.mark.parametrize("dirty, expected, kinds", DIRTY, ids=[str(i) for i in range(1, 11)])
def test_dirty_input_is_cleaned(dirty, expected, kinds):
    result = clean(dirty)
    assert result.text == expected
    assert set(result.removed) == kinds


def test_long_text_is_cut_at_a_word_boundary():
    result = clean("woord " * 1000, max_chars=50)
    assert len(result.text) <= 50 and result.text.endswith("woord")
    assert result.removed == {"truncated": 1}


def test_removed_counts_never_contain_the_data():
    result = clean("mail a@b.be en c@d.nl")
    assert result.removed == {"emails": 2}
    assert "@" not in str(result.removed)

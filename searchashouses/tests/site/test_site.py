"""The public website (#226) must stay static, self-contained and free of secrets."""

import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[2] / "site"
TEXT = [p for p in SITE.rglob("*") if p.suffix in {".html", ".js", ".css"}]
SECRET = re.compile(
    r"subscriptions/[0-9a-f-]{36}|[?&]sig=|AccountKey=|api[_-]?key\s*[:=]\s*['\"]\w", re.I)


def test_site_files_hold_no_secrets():
    for path in TEXT:
        assert not SECRET.search(path.read_text(encoding="utf-8")), path.name


def test_every_local_link_and_chart_exists():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="([^"#:]+)"', html):
        assert (SITE / ref).exists(), ref
    data = (SITE / "data.js").read_text(encoding="utf-8")
    for key in re.findall(r'data-chart="(\w+)"', html):
        assert f"{key}: {{" in data, key


def test_no_external_scripts_or_inline_code():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert "script-src 'self'" in html
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)
    assert not re.search(r'<script[^>]+src="https?:', html)

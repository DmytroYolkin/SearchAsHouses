"""The root README is the landing page (#228): every relative link and image must exist."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_readme_relative_links_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)#\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    local = [link for link in links if not link.startswith(("http://", "https://"))]
    assert local, "expected relative links in the README"
    for link in local:
        assert (ROOT / link).exists(), link


def test_readme_has_the_mermaid_architecture():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in text and "flowchart" in text

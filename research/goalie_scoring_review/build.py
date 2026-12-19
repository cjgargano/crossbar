"""Build index.html for the goalie scoring review from template.html and data.json.

    python research/goalie_scoring_review/build.py

The page is self-contained (data and charts inline); it only reaches out for web
fonts and falls back to system fonts offline.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    data = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    template = (HERE / "template.html").read_text(encoding="utf-8")
    html = template.replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    (HERE / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote {HERE / 'index.html'} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()

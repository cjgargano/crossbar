"""Research page: one-off analyses written up as stand-alone HTML reports.

Each write-up lives in the repo under ``research/<name>/`` (analysis script, any
template/build step, and the finished ``index.html``; see ``research/README.md``).
The page shows the report inline and offers it as a download. A claude.ai copy, if
one was made for sharing, is an optional extra link.
To add one, append a :class:`Research` entry to :data:`RESEARCH` with:

* ``path`` - the report's HTML file, relative to the repo root,
* ``share_url`` - optional claude.ai (or other) link for sending it to someone,

* ``category`` - one broad bucket (see :data:`CATEGORIES`; add a new one if none fits),
* ``tags`` - a few short labels shown on the card and offered as filters,
* ``keywords`` - search-only terms: players, teams and stats the page mentions,
* ``published`` / ``updated`` - ``updated`` is only shown when it differs.

The page searches title, description, category, tags and keywords, filters by
category and tag, and sorts by date, title or category.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import streamlit as st

from src.ui.theme import page_header

ROOT = Path(__file__).resolve().parents[2]
REPORT_HEIGHT = 900  # px; the report scrolls inside this frame

CATEGORIES = ("League rules", "Player analysis", "Team analysis", "Draft & waivers", "Data & methods")


@dataclass(frozen=True)
class Research:
    title: str
    path: str
    description: str
    category: str
    published: date
    updated: date | None = None
    tags: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    share_url: str | None = None

    @property
    def file(self) -> Path:
        return ROOT / self.path

    @property
    def last_changed(self) -> date:
        return self.updated or self.published


RESEARCH: list[Research] = [
    Research(
        title="SNIPE notebook: predicting fantasy points in a single game",
        path="research/snipe_game_model/index.html",
        description="Working log for the per-game skater model behind start/sit and add/drop: scope, hypothesis, "
                    "data, how models are judged, dated findings and next steps. Per-stat models summed beat everything "
                    "tested (entry 2: close start/sit calls won 54.3% vs 52.3%; forward/defense splits added nothing). "
                    "Entry 3: lean features and smoother settings; game-day lineup info adds almost nothing. "
                    "Entry 4: training only on the top 300 fantasy players doesn't help, but among them the model "
                    "wins 54.1% of close calls vs 51.4% for the current projection. Entry 5: a rating-based "
                    "calibration halves the model's under-rating of the best players. Entry 6: the rating becomes "
                    "a model feature, and SNIPE pts now appear next to Proj pts on the Lineup page (refit weekly).",
        category="Data & methods",
        published=date(2026, 12, 20),
        tags=("SNIPE", "Modeling", "Skaters", "Methodology", "Living document", "Multi-season"),
        keywords=("prediction", "projection", "baseline", "70/20/10", "gradient boosting", "ridge", "noise",
                  "regression to the mean", "shooting %", "ice time", "power play", "age", "aging curve",
                  "draft pick", "experience", "rookies", "EDA", "features", "backtest", "start/sit", "add/drop",
                  "per-stat", "components", "top 300", "fantasy-relevant", "calibration", "forwards", "defensemen", "walk-forward", "linemates", "goalie", "injury",
                  "forecast", "SNIPE pts", "side by side", "weekly refit", "stars"),
    ),
    Research(
        title="Goalie scoring review",
        path="research/goalie_scoring_review/index.html",
        share_url="https://claude.ai/artifact/Btya88Za9Jy6UdAMrYMr7E",
        description="Recommends changing goals against from −1.2 to −1.0: with league save % falling every season, "
                    "that restores goalies to about their 2022-23 value. Five seasons of goalie starts scored with our "
                    "settings (points per start down 20%), this season's bad and big nights by goalie and team, and "
                    "what GA −1.0 / −0.8 / −0.6 or SV +0.3 would change for a 10-team league.",
        category="League rules",
        published=date(2026, 12, 19),
        tags=("Goalies", "Scoring settings", "Save %", "Multi-season", "Trends"),
        keywords=("goals against", "GA", "saves", "shots against", "high danger", "shutout", "negative points",
                  "Lankinen", "DeSmith", "Dostal", "Ersson", "Gibson", "Swayman", "DiPietro", "Oettinger", "Hofer",
                  "Fowler", "Wedgewood", "Jarry", "Markstrom", "VAN", "ANA", "DET", "CAR", "EDM", "NYI"),
    ),
    Research(
        title="Denver Barkey at center",
        path="research/barkey_at_center/index.html",
        share_url="https://claude.ai/artifact/Rg4Fzxf6yC3C31QkB9kazf",
        description="The case for C eligibility: faceoffs taken in every game this season show Barkey has centered "
                    "Philadelphia's third line since Nov 21 (10 of his last 13 games, 79% of his ice time).",
        category="Player analysis",
        published=date(2026, 12, 19),
        tags=("Skaters", "Position eligibility", "Faceoffs", "Linemates"),
        keywords=("Denver Barkey", "PHI", "Philadelphia", "Flyers", "center", "C", "Knuble", "Foerster",
                  "power play", "commissioner"),
    ),
]

SORTS = {
    "Newest first": (lambda r: r.published, True),
    "Oldest first": (lambda r: r.published, False),
    "Recently updated": (lambda r: r.last_changed, True),
    "Title (A–Z)": (lambda r: r.title.lower(), False),
    "Category": (lambda r: (r.category, r.title.lower()), False),
}


def _fold(text: str) -> str:
    """Lower case without accents, so 'stutzle' finds 'Stützle'."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def _matches(r: Research, query: str) -> bool:
    """Every word of the query appears somewhere in the entry."""
    haystack = _fold(" ".join([r.title, r.description, r.category, *r.tags, *r.keywords]))
    return all(word in haystack for word in _fold(query).split())


def _dates(r: Research) -> str:
    text = f"Published {r.published:%b %d, %Y}".replace(" 0", " ")
    if r.updated and r.updated != r.published:
        text += f" · Updated {r.updated:%b %d, %Y}".replace(" 0", " ")
    return text


_OPEN_BUTTON = """<!DOCTYPE html><html><head><style>
html,body{margin:0;background:transparent;overflow:hidden}
button{box-sizing:border-box;width:100%;height:40px;border-radius:8px;border:1px solid rgba(250,250,250,.2);
background:#121519;color:#e6e9ee;font:400 15px "Source Sans Pro",system-ui,sans-serif;cursor:pointer;white-space:nowrap}
button:hover{border-color:#338ced;color:#338ced}button:active{background:#338ced;color:#fff}
</style></head><body><button id="b" title="Open this report in a new browser tab">&#8599;&nbsp; Open in new tab</button>
<script id="d" type="application/json">__REPORT__</script>
<script>
document.getElementById("b").onclick = () => {
  const html = JSON.parse(document.getElementById("d").textContent);
  const url = URL.createObjectURL(new Blob([html], {type: "text/html"}));
  window.open(url, "_blank");
  setTimeout(() => URL.revokeObjectURL(url), 60000);
};
</script></body></html>"""


def _open_in_new_tab(r: Research) -> None:
    """A button that opens the report in its own browser tab.

    Streamlit can't serve a local HTML page directly, so the button carries the report
    and opens it as an in-browser copy. Our own report files only.
    """
    report = json.dumps(r.file.read_text(encoding="utf-8")).replace("</", "<\\/")
    st.iframe(_OPEN_BUTTON.replace("__REPORT__", report), height=42)


def _card(r: Research) -> None:
    exists = r.file.is_file()
    with st.container(border=True):
        st.markdown(f"#### {r.title}")
        st.write(r.description)
        st.caption(f"**{r.category}** · {_dates(r)}")
        st.pills("Tags", list(r.tags), key=f"tags_{r.path}", label_visibility="collapsed", disabled=True)
        read_col, open_col, dl_col, share_col, _ = st.columns([1.1, 1.5, 1.2, 1.2, 2], vertical_alignment="center")
        reading = read_col.toggle("Read here", key=f"read_{r.path}", disabled=not exists)
        if exists:
            with open_col:
                _open_in_new_tab(r)
            dl_col.download_button("Download", r.file.read_bytes(), file_name=f"{r.file.parent.name}.html",
                                   mime="text/html", icon=":material/download:", key=f"dl_{r.path}",
                                   width="stretch")
        if r.share_url:
            share_col.link_button("Share link", r.share_url, icon=":material/link:", width="stretch",
                                  help="Copy on claude.ai, private until shared from its Share menu.")
        if not exists:
            st.warning(f"Report file not found: `{r.path}`", icon=":material/error:")
        elif reading:
            st.iframe(r.file, height=REPORT_HEIGHT)  # our own report files, from the repo


def render() -> None:
    page_header("Research", "Research & reports",
                "Write-ups of one-off analyses, stored in the repo's research/ folder. "
                "Read one here, open it in a new tab, or download it.")

    all_tags = sorted({t for r in RESEARCH for t in r.tags})
    used_categories = [c for c in CATEGORIES if any(r.category == c for r in RESEARCH)]
    used_categories += sorted({r.category for r in RESEARCH} - set(CATEGORIES))

    search, sort = st.columns([3, 1], vertical_alignment="bottom")
    query = search.text_input("Search", placeholder="Search titles, descriptions, tags, players, teams...",
                              icon=":material/search:", key="research_query")
    order = sort.selectbox("Sort by", list(SORTS), key="research_sort")
    cats_col, tags_col = st.columns([1, 2])
    cats = cats_col.multiselect("Category", used_categories, placeholder="All categories", key="research_cats")
    tags = tags_col.multiselect("Tags", all_tags, placeholder="Any tag", key="research_tags",
                                help="Shows write-ups that have every tag selected.")

    shown = [r for r in RESEARCH
             if (not query or _matches(r, query))
             and (not cats or r.category in cats)
             and all(t in r.tags for t in tags)]
    key, reverse = SORTS[order]
    shown.sort(key=key, reverse=reverse)

    st.caption(f"Showing {len(shown)} of {len(RESEARCH)} write-ups")
    if not shown:
        st.info("Nothing matches. Try fewer words or clear a filter.", icon=":material/search_off:")
    for r in shown:
        _card(r)

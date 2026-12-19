"""Research page: one-off analyses written up as claude.ai pages, with links.

Each write-up lives at a private claude.ai link (shared from that page's Share menu).
To add one, append a :class:`Research` entry to :data:`RESEARCH` with:

* ``category`` - one broad bucket (see :data:`CATEGORIES`; add a new one if none fits),
* ``tags`` - a few short labels shown on the card and offered as filters,
* ``keywords`` - search-only terms: players, teams and stats the page mentions,
* ``published`` / ``updated`` - ``updated`` is only shown when it differs.

The page searches title, description, category, tags and keywords, filters by
category and tag, and sorts by date, title or category.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import date

import streamlit as st

from src.ui.theme import page_header

CATEGORIES = ("League rules", "Player analysis", "Team analysis", "Draft & waivers", "Data & methods")


@dataclass(frozen=True)
class Research:
    title: str
    url: str
    description: str
    category: str
    published: date
    updated: date | None = None
    tags: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()

    @property
    def last_changed(self) -> date:
        return self.updated or self.published


RESEARCH: list[Research] = [
    Research(
        title="Goalie scoring review",
        url="https://claude.ai/artifact/Btya88Za9Jy6UdAMrYMr7E",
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
        url="https://claude.ai/artifact/Rg4Fzxf6yC3C31QkB9kazf",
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


def _card(r: Research) -> None:
    with st.container(border=True):
        left, right = st.columns([5, 1], vertical_alignment="center")
        with left:
            st.markdown(f"#### [{r.title}]({r.url})")
            st.write(r.description)
            st.caption(f"**{r.category}** · {_dates(r)}")
            st.pills("Tags", list(r.tags), key=f"tags_{r.url}", label_visibility="collapsed", disabled=True)
        right.link_button("Open", r.url, icon=":material/open_in_new:", width="stretch")


def render() -> None:
    page_header("Research", "Research & reports",
                "Write-ups of one-off analyses. Each opens as its own page on claude.ai, where it can be shared.")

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
    st.caption("Links are private to the owner until shared from the page's Share menu on claude.ai.")

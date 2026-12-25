"""Visual language for the CROSSBAR app: dark grey surfaces, blue accent.

Hot/cold and better/worse-than-opponent use green (up) and red (down), always paired
with an arrow so they never rely on color alone. Slate tiers use green/yellow/red
dots next to the tier name. Flags (injury/absence) use the warning color with an
icon and a text label.
"""

from __future__ import annotations

import base64
import html
import math

import pandas as pd
import streamlit as st

# Surfaces & ink (mirrors .streamlit/config.toml)
BG = "#121519"
SURFACE = "#1c2128"
BORDER = "#2b323b"
TEXT = "#e6e9ee"
TEXT_MUTED = "#9aa4b2"

# Accent and semantic colors (dark-mode steps)
BLUE = "#338ced"          # primary accent
GREEN = "#53c556"         # up / hot / better than opponent
RED = "#eb6263"           # down / cold / worse than opponent
WARNING = "#fbb315"       # status: needs attention (always with an icon + label)

HOT_ARROW, COLD_ARROW = "▲", "▼"

# Slate tiers: light nights are good for streaming (green), heavy nights crowd lineups (red).
TIER_DOT = {"light": "🟢", "medium": "🟡", "heavy": "🔴", "none": "⚪"}


def tier_label(tier: str) -> str:
    """'🟢 light' etc. The word stays so color is never the only cue."""
    return f"{TIER_DOT.get(tier, '')} {tier}".strip()


# Ownership icons for player tables. Only "mine" is known until Yahoo is connected.
OWNER_ICONS = {"mine": "★", "opponent": "✖", "other": "●", "free_agent": "＋"}
OWNER_LEGEND = "★ your team · ✖ your opponent · ● another team · ＋ free agent"


def owner_icon(player_id: int, my_ids: set[int], ownership: dict[int, str] | None = None) -> str:
    """Icon for who owns a player. ``ownership`` (player_id -> owner key) comes from Yahoo later."""
    if player_id in my_ids:
        return OWNER_ICONS["mine"]
    if ownership is not None:
        return OWNER_ICONS.get(ownership.get(player_id, "free_agent"), "")
    return ""

def _rink_svg() -> str:
    """Stylised top-down hockey rink in the app palette, as a base64 data URI.

    Drawn wide and short to sit behind page headers; lines are faint so header text
    stays readable. Red lines/circles use the muted red, blue lines the accent blue.
    """
    red, blue = "#eb6263", BLUE
    line = f'stroke="{red}" stroke-opacity="0.35" stroke-width="2.5" fill="none" stroke-linecap="round"'
    faceoffs = [(190, 75), (190, 185), (810, 75), (810, 185)]
    neutral_dots = [(375, 75), (375, 185), (625, 75), (625, 185)]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 260" preserveAspectRatio="xMidYMid slice">',
        '<defs><linearGradient id="ice" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#1a2633"/><stop offset="1" stop-color="#121820"/></linearGradient>'
        '<radialGradient id="sheen" cx="0.5" cy="0.45" r="0.6">'
        '<stop offset="0" stop-color="#ffffff" stop-opacity="0.06"/>'
        '<stop offset="1" stop-color="#ffffff" stop-opacity="0"/></radialGradient></defs>',
        '<rect width="1000" height="260" fill="url(#ice)"/>',
        '<rect width="1000" height="260" fill="url(#sheen)"/>',
        # goal lines, blue lines, center red line
        f'<line x1="75" y1="30" x2="75" y2="230" stroke="{red}" stroke-opacity="0.35" stroke-width="3"/>',
        f'<line x1="925" y1="30" x2="925" y2="230" stroke="{red}" stroke-opacity="0.35" stroke-width="3"/>',
        f'<rect x="325" y="12" width="12" height="236" fill="{blue}" fill-opacity="0.32"/>',
        f'<rect x="663" y="12" width="12" height="236" fill="{blue}" fill-opacity="0.32"/>',
        f'<rect x="497" y="12" width="6" height="236" fill="{red}" fill-opacity="0.32"/>',
        # center circle (red, like the center line) and dot
        f'<circle cx="500" cy="130" r="55" fill="none" stroke="{red}" stroke-opacity="0.35" stroke-width="2.5"/>',
        f'<circle cx="500" cy="130" r="4" fill="{blue}" fill-opacity="0.6"/>',
        # goal creases
        f'<path d="M75 108 A22 22 0 0 1 75 152 Z" fill="{blue}" fill-opacity="0.18" '
        f'stroke="{red}" stroke-opacity="0.35" stroke-width="2"/>',
        f'<path d="M925 108 A22 22 0 0 0 925 152 Z" fill="{blue}" fill-opacity="0.18" '
        f'stroke="{red}" stroke-opacity="0.35" stroke-width="2"/>',
    ]
    for x, y in faceoffs:
        r = 40
        parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" {line}/>'
                     f'<circle cx="{x}" cy="{y}" r="4.5" fill="{red}" fill-opacity="0.45"/>')
        # hash marks: a pair on the outside of the circle, top and bottom
        for dx in (-9, 9):
            edge = (r * r - dx * dx) ** 0.5
            parts.append(f'<line x1="{x + dx}" y1="{y - edge:.1f}" x2="{x + dx}" y2="{y - edge - 10:.1f}" {line}/>'
                         f'<line x1="{x + dx}" y1="{y + edge:.1f}" x2="{x + dx}" y2="{y + edge + 10:.1f}" {line}/>')
        # L-shaped marks around the faceoff dot
        for sx in (-1, 1):
            for sy in (-1, 1):
                parts.append(f'<path d="M{x + sx * 20} {y + sy * 6} L{x + sx * 8} {y + sy * 6} '
                             f'L{x + sx * 8} {y + sy * 15}" {line}/>')
    for x, y in neutral_dots:
        parts.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{red}" fill-opacity="0.45"/>')
    parts.append("</svg>")
    encoded = base64.b64encode("".join(parts).encode()).decode()
    return f"data:image/svg+xml;base64,{encoded}"


RINK_URI = _rink_svg()

# Week at a glance boxes: container key used as a CSS hook, and the minimum box height
# (tall enough for a value plus a delta line, e.g. Projected Total Points' vs-projection).
WEEK_TILES_KEY = "week-tiles"
WEEK_TILE_MIN_HEIGHT = "8.4rem"

CSS = f"""
<style>
  .cb-hero {{
    position: relative;
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.4rem 1.75rem 1.25rem;
    margin: 0 0 1.25rem;
    background:
      linear-gradient(90deg, rgba(18,21,25,0.94) 0%, rgba(18,21,25,0.70) 40%, rgba(18,21,25,0.25) 100%),
      url("{RINK_URI}") center / cover no-repeat;
    overflow: hidden;
  }}
  .cb-hero .cb-eyebrow {{ margin-bottom: 0.1rem; }}
  .cb-hero h1 {{ margin: 0; padding: 0.1rem 0 0.3rem; font-size: 2.25rem; line-height: 1.15; }}
  .cb-hero [data-testid="stHeaderActionElements"] {{ display: none; }}
  .cb-hero .cb-muted {{ color: #b4bcc8; }}
  [data-testid="stMetric"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 14px 16px;
  }}
  [data-testid="stMetricLabel"] p {{ color: {TEXT_MUTED}; }}
  /* Week at a glance: every box as tall as one with a delta line, so both rows match. */
  .st-key-{WEEK_TILES_KEY} [data-testid="stMetric"] {{ min-height: {WEEK_TILE_MIN_HEIGHT}; }}
  [data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; }}
  .cb-eyebrow {{
    color: {BLUE}; font-size: 0.78rem; font-weight: 600;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: -0.4rem;
  }}
  .cb-muted {{ color: {TEXT_MUTED}; font-size: 0.9rem; }}
</style>
"""


def apply_theme() -> None:
    """Inject the app's CSS (call once per run, from app.py)."""
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str | None = None) -> None:
    """Page heading on a rink banner: small blue eyebrow, title, muted subtitle."""
    sub = f'<div class="cb-muted">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="cb-hero"><div class="cb-eyebrow">{html.escape(eyebrow)}</div>'
        f"<h1>{html.escape(title)}</h1>{sub}</div>",
        unsafe_allow_html=True,
    )


TREND_THRESHOLD = 0.05  # changes smaller than this show as flat


def _missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or bool(pd.isna(v))


def trend_format(delta: float | None) -> str:
    """Display text for a numeric trend: '+1.23 ▲' / '-0.87 ▼' / '+0.02 –' / '–' if missing.

    Trend columns stay numeric in the DataFrame and this is applied only as a display
    format, so clicking the column header sorts by the number, not the text.
    """
    if _missing(delta):
        return "–"
    if delta > TREND_THRESHOLD:
        return f"{delta:+.2f} {HOT_ARROW}"
    if delta < -TREND_THRESHOLD:
        return f"{delta:+.2f} {COLD_ARROW}"
    return f"{delta:+.2f} –"


def color_trend(delta: float | None) -> str:
    """Styler cell function for a numeric trend: green up, red down, muted flat."""
    if _missing(delta):
        return ""
    if delta > TREND_THRESHOLD:
        return f"color: {GREEN}; font-weight: 600;"
    if delta < -TREND_THRESHOLD:
        return f"color: {RED}; font-weight: 600;"
    return f"color: {TEXT_MUTED};"


def color_gain(value: float | None, vmax: float) -> str:
    """Styler cell function for a point gain: red if negative (why make the move?), and a green
    background that deepens with the size of a positive gain (relative to ``vmax``)."""
    if _missing(value):
        return ""
    if value < 0:
        return f"color: {RED}; background-color: rgba(235, 98, 99, 0.14);"
    if value == 0:
        return f"color: {TEXT_MUTED};"
    strength = min(1.0, value / vmax) if vmax > 0 else 1.0
    return f"background-color: rgba(83, 197, 86, {0.10 + 0.45 * strength:.2f}); color: {TEXT};"


def color_flag(value: str) -> str:
    """Styler cell function: warning color for flag text starting with ⚠."""
    return f"color: {WARNING};" if isinstance(value, str) and value.startswith("⚠") else ""


def fit_height(n_rows: int) -> int:
    """st.dataframe height that shows every row without an inner scrollbar."""
    return 38 + 35 * max(n_rows, 1)


# Yahoo's position order: clicking a position column sorts C, LW, RW, D, G.
POS_ORDER = ("C", "LW", "RW", "D", "G")


def position_codes(labels: list[str]) -> tuple[list[int], dict[int, str]]:
    """Turn position labels ('C', 'LW/RW', ...) into integers that sort in Yahoo order.

    Labels sort by their first position, then any further positions, so 'C/LW' comes
    after 'C' and before 'LW'. Returns the codes and a code -> label map for display.
    """
    def key(label: str) -> tuple[int, ...]:
        parts = [p for p in str(label).split("/") if p]
        return tuple(POS_ORDER.index(p) if p in POS_ORDER else len(POS_ORDER) for p in parts) or (99,)

    ordered = sorted(set(labels), key=key)
    code = {label: i for i, label in enumerate(ordered)}
    return [code[label] for label in labels], {i: label for label, i in code.items()}


def with_position_sort(df: pd.DataFrame, pos_cols: list[str]) -> tuple[pd.DataFrame, dict[str, dict[int, str]]]:
    """Replace position columns with sortable codes; returns the frame and display maps."""
    df = df.copy()
    maps: dict[str, dict[int, str]] = {}
    for c in pos_cols:
        if c in df.columns:
            df[c], maps[c] = position_codes(df[c].fillna("").astype(str).tolist())
    return df, maps


def format_positions(sty: "pd.io.formats.style.Styler", maps: dict[str, dict[int, str]]) -> "pd.io.formats.style.Styler":
    """Show position codes from :func:`with_position_sort` as their labels."""
    for c, m in maps.items():
        sty = sty.format(lambda v, m=m: m.get(v, ""), subset=[c])
    return sty


def styled(df: pd.DataFrame, trend_cols: list[str] = (), flag_cols: list[str] = (),
           pos_cols: list[str] = (), gain_cols: list[str] = ()) -> "pd.io.formats.style.Styler":
    """Two-decimal formatting plus trend/flag coloring for st.dataframe.

    ``trend_cols`` must hold numbers (deltas); they display as '+1.23 ▲' but sort numerically.
    ``pos_cols`` hold position labels; they display unchanged but sort C, LW, RW, D, G.
    ``gain_cols`` hold point gains: red when negative, a deepening green scale when positive
    (scaled to the largest gain across those columns).
    """
    df, maps = with_position_sort(df, list(pos_cols))
    sty = format_positions(df.style.format(precision=2, na_rep="–"), maps)
    for c in trend_cols:
        if c in df.columns:
            sty = sty.format(trend_format, subset=[c]).map(color_trend, subset=[c])
    for c in flag_cols:
        if c in df.columns:
            sty = sty.map(color_flag, subset=[c])
    gains = [c for c in gain_cols if c in df.columns]
    if gains:
        vmax = float(pd.concat([df[c] for c in gains]).max(skipna=True) or 0)
        sty = sty.map(lambda v: color_gain(v, vmax), subset=gains)
    return sty

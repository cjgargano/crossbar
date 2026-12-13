"""Visual language for the CROSSBAR app: dark grey surfaces, blue accent.

Hot/cold and better/worse-than-opponent use green (up) and red (down), always paired
with an arrow so they never rely on color alone. Slate tiers use green/yellow/red
dots next to the tier name. Flags (injury/absence) use the warning color with an
icon and a text label.
"""

from __future__ import annotations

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

CSS = f"""
<style>
  [data-testid="stMetric"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 14px 16px;
  }}
  [data-testid="stMetricLabel"] p {{ color: {TEXT_MUTED}; }}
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
    """Consistent page heading: small blue eyebrow, title, muted subtitle."""
    st.markdown(f'<div class="cb-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="cb-muted">{subtitle}</div>', unsafe_allow_html=True)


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


def color_flag(value: str) -> str:
    """Styler cell function: warning color for flag text starting with ⚠."""
    return f"color: {WARNING};" if isinstance(value, str) and value.startswith("⚠") else ""


def fit_height(n_rows: int) -> int:
    """st.dataframe height that shows every row without an inner scrollbar."""
    return 38 + 35 * max(n_rows, 1)


def styled(df: pd.DataFrame, trend_cols: list[str] = (), flag_cols: list[str] = ()) -> "pd.io.formats.style.Styler":
    """Two-decimal formatting plus trend/flag coloring for st.dataframe.

    ``trend_cols`` must hold numbers (deltas); they display as '+1.23 ▲' but sort numerically.
    """
    sty = df.style.format(precision=2, na_rep="–")
    for c in trend_cols:
        if c in df.columns:
            sty = sty.format(trend_format, subset=[c]).map(color_trend, subset=[c])
    for c in flag_cols:
        if c in df.columns:
            sty = sty.map(color_flag, subset=[c])
    return sty

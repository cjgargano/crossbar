"""CROSSBAR dashboard.

Run from the project root (with the virtual environment active):

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.ui import definitions_page, lineup_page, profile_page, trends_page
from src.ui.data import WEEK_OPTIONS
from src.ui.theme import apply_theme

st.set_page_config(page_title="CROSSBAR", page_icon=":material/sports_hockey:", layout="wide")
apply_theme()

pages = st.navigation(
    {
        "PUCK": [
            st.Page(profile_page.render, title="Team Profile", icon=":material/groups:",
                    url_path="profile", default=True),
            st.Page(lineup_page.render, title="Lineup", icon=":material/format_list_numbered:",
                    url_path="lineup"),
        ],
        "Trends": [st.Page(trends_page.render, title="NHL Trends Snapshot", icon=":material/trending_up:",
                           url_path="trends")],
        "Reference": [st.Page(definitions_page.render, title="Metric Definitions", icon=":material/menu_book:",
                              url_path="definitions")],
    }
)

with st.sidebar:
    st.markdown("### CROSSBAR")
    st.caption("CrissCross Analytics")
    st.radio("Fantasy week", list(WEEK_OPTIONS), key="week_choice", horizontal=True)
    if st.button("Refresh NHL data", icon=":material/refresh:", width="stretch",
                 help="Clear the app's in-memory cache. Stats are re-fetched once the on-disk cache "
                      "expires (up to 6 hours)."):
        st.cache_data.clear()
        st.rerun()
    st.caption("Yahoo connection: pending API approval. Rosters are entered by hand for now.")

pages.run()

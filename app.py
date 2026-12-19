"""CROSSBAR dashboard.

Run from the project root (with the virtual environment active):

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.ui import definitions_page, lineup_page, profile_page, research_page, trends_page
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
        "Research": [st.Page(research_page.render, title="Research", icon=":material/science:",
                             url_path="research")],
        "Reference": [st.Page(definitions_page.render, title="Metric Definitions", icon=":material/menu_book:",
                              url_path="definitions")],
    }
)

with st.sidebar:
    st.markdown("### CROSSBAR")
    st.caption("CrissCross Analytics")
    st.radio("Fantasy week", list(WEEK_OPTIONS), key="week_choice", horizontal=True)
    if st.button("Refresh NHL data", icon=":material/refresh:", width="stretch",
                 help="Check for newly finished games now and re-download the last few days' games "
                      "(to pick up stat corrections). The app also does this on its own: new games "
                      "whenever it loads, recent games every few hours."):
        st.session_state.force_sync = True
        st.cache_data.clear()
        st.rerun()
    st.caption("Yahoo connection: pending API approval. Rosters are entered by hand for now.")

pages.run()

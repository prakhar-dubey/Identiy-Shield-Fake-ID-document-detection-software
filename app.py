"""Main Streamlit entry point for IdentityShield."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="IdentityShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.sidebar import (
    get_current_user,
    inject_theme_css,
    render_auth_gate,
    render_sidebar_footer,
)
from config.settings import get_settings
from database.connection import get_db_session, init_db
from database.repository import get_persisted_settings

# Initialize schema & apply persisted runtime thresholds once per server process
_cfg = get_settings()


@st.cache_resource
def _init_app_schema_once(_db_url: str) -> bool:
    init_db()
    return True


_init_app_schema_once(_cfg.database_url)
try:
    with get_db_session() as _s:
        _persisted = get_persisted_settings(_s)
        if "face_similarity_threshold" in _persisted:
            _cfg.face_similarity_threshold = float(_persisted["face_similarity_threshold"])
        if "low_ocr_confidence_threshold" in _persisted:
            _cfg.low_ocr_confidence_threshold = float(_persisted["low_ocr_confidence_threshold"])
        if "document_retention_days" in _persisted:
            _cfg.document_retention_days = int(_persisted["document_retention_days"])
except Exception:
    pass

inject_theme_css()

with st.sidebar:
    st.markdown("## IdentityShield")
    st.caption("Border & Identity Document Screening")

if not render_auth_gate():
    st.stop()

current_user = get_current_user()
assert current_user is not None

pages = {
    "dashboard": st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:"),
    "new_analysis": st.Page("pages/new_analysis.py", title="New Document Analysis", icon=":material/upload_file:"),
    "analysis_results": st.Page("pages/analysis_results.py", title="Analysis Results", icon=":material/analytics:"),
    "case_history": st.Page("pages/case_history.py", title="Case History", icon=":material/history:"),
    "review_queue": st.Page("pages/review_queue.py", title="Review Queue", icon=":material/fact_check:"),
    "settings": st.Page("pages/settings.py", title="Settings", icon=":material/settings:"),
    "help": st.Page("pages/help.py", title="About and Help", icon=":material/help:"),
}
st.session_state["pages_map"] = pages

pg = st.navigation(list(pages.values()), position="sidebar")
render_sidebar_footer(current_user)
pg.run()

"""Clean, high-contrast dark theme styling for AVA."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    :root {
        --bg-main: #0B1120;
        --bg-card: #131C31;
        --bg-elevated: #1E293B;
        --border-subtle: rgba(148, 163, 184, 0.22);
        --text-primary: #F8FAFC;
        --text-secondary: #CBD5E1;
        --text-muted: #94A3B8;
        --accent-sky: #38BDF8;
        --accent-emerald: #34D399;
    }

    .stApp {
        background: linear-gradient(160deg, #0F172A 0%, #0B1120 60%, #090E1A 100%);
        color: var(--text-primary);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Hide noisy Streamlit chrome for a clean product look */
    header[data-testid="stHeader"] {
        background: transparent;
    }
    footer, #MainMenu {
        visibility: hidden;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1120px;
    }

    /* Ensure all Streamlit labels, captions, and markdown stay readable */
    .stApp p, .stApp label, .stApp span, .stApp div[data-testid="stCaptionContainer"] {
        color: var(--text-secondary);
    }
    div[data-testid="stCaptionContainer"] p {
        color: #CBD5E1 !important;
        font-size: 0.85rem !important;
    }

    /* Selectbox dark styling */
    div[data-baseweb="select"] > div {
        background-color: #131C31 !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        border-radius: 10px !important;
        color: #F8FAFC !important;
    }
    div[data-baseweb="select"] span, div[data-baseweb="select"] div {
        color: #F8FAFC !important;
    }

    /* Text input high contrast */
    .stTextInput > div > div > input {
        background-color: #131C31 !important;
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
        border: 1px solid rgba(148, 163, 184, 0.32) !important;
        border-radius: 10px !important;
        padding: 0.68rem 0.9rem !important;
        font-size: 0.95rem !important;
    }
    .stTextInput > div > div > input::placeholder {
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
        opacity: 1 !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #38BDF8 !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.22) !important;
    }

    /* Buttons: crisp, high-contrast for both secondary and primary */
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        min-height: 2.6rem !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background-color: #334155 !important;
        border-color: #38BDF8 !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284C7, #2563EB) !important;
        border: 1px solid rgba(56, 189, 248, 0.5) !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0369A1, #1D4ED8) !important;
        color: #FFFFFF !important;
    }

    /* Expander styling */
    div[data-testid="stExpander"] {
        background-color: #131C31 !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 12px !important;
    }
    div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
    }

    /* Progress bar */
    div[data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #38BDF8, #34D399) !important;
    }

    /* Clean header & profile cards (NO 4-space indentation in HTML strings) */
    .ava-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.45rem;
    }
    .ava-header-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .ava-header-sub {
        font-size: 0.88rem;
        color: #94A3B8;
        margin: 0.1rem 0 0 0;
    }
    .ava-progress-pill {
        font-size: 0.82rem;
        font-weight: 600;
        color: #7DD3FC;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.3rem 0.78rem;
        border-radius: 999px;
    }

    .profile-card {
        background: #131C31;
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 1rem 1.05rem;
        margin-bottom: 0.9rem;
    }
    .profile-card-title {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        font-weight: 700;
        margin-bottom: 0.7rem;
    }
    .detail-row {
        padding: 0.65rem 0.78rem;
        border-radius: 11px;
        background: rgba(30, 41, 59, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.15);
        margin-bottom: 0.5rem;
    }
    .detail-row.is-active {
        border-color: #38BDF8;
        background: rgba(14, 116, 144, 0.2);
    }
    .detail-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.25rem;
    }
    .detail-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #E2E8F0;
    }
    .detail-val {
        font-size: 0.88rem;
        color: #F8FAFC;
        word-break: break-word;
    }
    .detail-val.empty {
        color: #94A3B8;
        font-style: italic;
    }
    .detail-note {
        font-size: 0.75rem;
        color: #CBD5E1;
        margin-top: 0.2rem;
    }
    .pill {
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .pill-VALID { background: rgba(16, 185, 129, 0.2); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.45); }
    .pill-MISSING { background: rgba(244, 63, 94, 0.2); color: #FDA4AF; border: 1px solid rgba(244, 63, 94, 0.45); }
    .pill-INVALID { background: rgba(239, 68, 68, 0.2); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.45); }
    .pill-INCOMPLETE { background: rgba(245, 158, 11, 0.2); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.45); }
    .pill-NEEDS_CONFIRMATION { background: rgba(56, 189, 248, 0.2); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.45); }

    .heard-chip {
        display: inline-block;
        font-size: 0.84rem;
        color: #E2E8F0;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 10px;
        padding: 0.4rem 0.75rem;
        margin-bottom: 0.5rem;
    }

    .handoff-box {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(56, 189, 248, 0.14));
        border: 1px solid rgba(52, 211, 153, 0.5);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-top: 0.4rem;
        margin-bottom: 0.6rem;
    }
</style>
"""


def inject_global_styles() -> None:
    """Inject AVA's clean, high-contrast CSS theme."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

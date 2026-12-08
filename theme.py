"""
App theme shared by the NBA and NFL apps: "Clean" style in rust and cobalt.

Palette (text pairs checked at 4.5:1 or better on their backgrounds):
    canvas #F7F6F3 · surface #FFFFFF · border #E4E1DC · text #1C1917 · muted #57534E
    cobalt #1D4ED8 (primary: buttons, numbers, links) · cobalt dark #1E3A8A · cobalt tint #EEF2FF
    rust #B4471B (accent: active tab, header rule, highlights) · rust tint #FBEFE8
The same colors go in .streamlit/config.toml (base = "light"), so Streamlit's own widgets match and a phone in dark mode
doesn't turn info boxes dark under dark text.
"""
from __future__ import annotations

from typing import Any, Dict

PALETTE: Dict[str, str] = {
    "canvas": "#F7F6F3", "surface": "#FFFFFF", "border": "#E4E1DC", "text": "#1C1917", "muted": "#57534E",
    "cobalt": "#1D4ED8", "cobalt_dark": "#1E3A8A", "cobalt_tint": "#EEF2FF", "rust": "#B4471B", "rust_tint": "#FBEFE8",
    "green": "#15803D",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');
.stApp { background-color: #F7F6F3 !important; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }

/* Header */
.vision-header { background: #FFFFFF !important; border: 1px solid #E4E1DC !important; border-bottom: 3px solid #B4471B !important;
    border-radius: 14px !important; padding: 18px 22px !important; box-shadow: 0 1px 2px rgba(28, 25, 23, 0.04) !important; margin-bottom: 16px; }
.vision-title { color: #1E3A8A !important; font-size: 26px; font-weight: 800; letter-spacing: -0.02em; margin: 0; }
.vision-sub { color: #57534E !important; font-size: 13px; font-weight: 500; margin-top: 4px; }

/* Cards, bordered containers, expanders */
.vision-card, [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] {
    background: #FFFFFF !important; border: 1px solid #E4E1DC !important; border-radius: 14px !important;
    box-shadow: 0 1px 2px rgba(28, 25, 23, 0.04) !important; }
.vision-card { padding: 20px !important; margin-bottom: 20px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #1C1917 !important; font-weight: 700 !important; font-size: 15px !important; }

/* Metrics */
[data-testid="stMetric"], .metric-box { background: #FFFFFF !important; border: 1px solid #E4E1DC !important; border-radius: 12px !important;
    padding: 14px 18px !important; text-align: center; }
[data-testid="stMetricValue"], .metric-value { color: #1D4ED8 !important; font-size: 24px !important; font-weight: 800 !important;
    font-family: 'JetBrains Mono', ui-monospace, monospace !important; }
[data-testid="stMetricLabel"], .metric-label { color: #57534E !important; font-size: 11px !important; font-weight: 700 !important;
    text-transform: uppercase !important; letter-spacing: 0.06em !important; }
.metric-value-green { color: #15803D !important; font-size: 24px !important; font-weight: 800 !important; }

/* Text */
label, p, span, div[data-testid="stMarkdownContainer"] p { color: #1C1917 !important; font-weight: 500 !important; }
h1, h2, h3, h4 { color: #1E3A8A !important; letter-spacing: -0.01em; }
a { color: #1D4ED8 !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #57534E !important; font-weight: 400 !important; }

/* Inputs */
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"], .stMultiSelect div[data-baseweb="select"] {
    background-color: #FFFFFF !important; color: #1C1917 !important; border-radius: 10px !important; border: 1px solid #D6D3CE !important; font-weight: 500 !important; }
.stTextInput input:focus, .stNumberInput input:focus { border-color: #1D4ED8 !important; box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.15) !important; }
div[data-baseweb="select"] * { color: #1C1917 !important; }
span[data-baseweb="tag"] { background-color: #EEF2FF !important; border-radius: 999px !important; }
span[data-baseweb="tag"] * { color: #1E3A8A !important; }

/* Buttons */
.stButton>button, [data-testid="stFormSubmitButton"]>button, .stDownloadButton>button {
    background: #1D4ED8 !important; color: #FFFFFF !important; font-weight: 700 !important; border-radius: 10px !important; border: none !important;
    padding: 11px 20px !important; width: 100% !important; box-shadow: 0 1px 2px rgba(29, 78, 216, 0.25) !important; }
.stButton>button:hover, [data-testid="stFormSubmitButton"]>button:hover, .stDownloadButton>button:hover { background: #1E3A8A !important; }
.stButton>button *, [data-testid="stFormSubmitButton"]>button *, .stDownloadButton>button * { color: #FFFFFF !important; font-weight: 700 !important; }

/* Tabs: rust underline on the active tab */
button[data-baseweb="tab"] p { color: #57534E !important; font-weight: 600 !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #B4471B !important; font-weight: 700 !important; }
[data-baseweb="tab-highlight"] { background-color: #B4471B !important; }
[data-baseweb="tab-border"] { background-color: #E4E1DC !important; }

/* Radio / segmented choices */
[data-testid="stRadio"] label[data-baseweb="radio"] div:first-child { border-color: #1D4ED8 !important; }

/* Alerts: light fills with dark text, whatever the phone's dark mode says */
[data-testid="stAlert"] { border-radius: 12px !important; }
[data-testid="stAlert"] * { color: #1C1917 !important; }
[data-testid="stAlertContentInfo"] { background-color: #EEF2FF !important; }
[data-testid="stAlertContentSuccess"] { background-color: #ECFDF3 !important; }
[data-testid="stAlertContentWarning"] { background-color: #FBEFE8 !important; }
[data-testid="stAlertContentError"] { background-color: #FEF2F2 !important; }

/* Tables */
[data-testid="stDataFrame"] { background-color: #FFFFFF !important; border: 1px solid #E4E1DC !important; border-radius: 12px !important; }
[data-testid="stProgress"] div[role="progressbar"] > div > div { background-color: #1D4ED8 !important; }
</style>
"""

CONFIG_TOML = """[theme]
base = "light"
primaryColor = "#1D4ED8"
backgroundColor = "#F7F6F3"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#1C1917"
font = "sans serif"
"""


def apply(st: Any) -> None:
    """Inject the theme's CSS (call once, right after st.set_page_config)."""
    st.markdown(CSS, unsafe_allow_html=True)

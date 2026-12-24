import streamlit as st


# ============================================================
# NEUROGUARD AI — ELEGANT DARK THEME
# ============================================================

THEME_CSS = """
<style>

/* ---------- COLOUR PALETTE ----------
   Background:  #10151F
   Surface:     #192230
   Surface 2:   #202C3B
   Accent:      #78A9D1
   Secondary:   #78B7AE
   Text:        #E8EDF3
   Muted:       #A0ADBD
------------------------------------- */


/* Main application */
.stApp {
    background: #10151F;
    color: #E8EDF3;
    font-family: "Segoe UI", sans-serif;
}

.main .block-container {
    padding: 2rem 2.5rem 3rem 2.5rem;
    max-width: 1450px;
}


/* Sidebar */
[data-testid="stSidebar"] {
    background: #151D29;
    border-right: 1px solid #293648;
}

[data-testid="stSidebar"] * {
    color: #E8EDF3;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F1F5F9;
}


/* Headings */
h1, h2, h3, h4 {
    color: #F1F5F9 !important;
    font-weight: 650 !important;
    letter-spacing: -0.3px;
}

h1 {
    font-size: 2rem !important;
}

h2 {
    font-size: 1.55rem !important;
}

h3 {
    font-size: 1.2rem !important;
}


/* Normal text */
p, li, label, .stMarkdown {
    color: #C5CFDC;
}

small {
    color: #A0ADBD !important;
}


/* Metric cards */
[data-testid="stMetric"] {
    background: #192432;
    border: 1px solid #2B3A4D;
    border-radius: 12px;
    padding: 17px 19px;
}

[data-testid="stMetricLabel"] {
    color: #A0ADBD !important;
    font-size: 0.85rem;
}

[data-testid="stMetricValue"] {
    color: #EAF1F8 !important;
    font-weight: 650;
}

[data-testid="stMetricDelta"] {
    color: #78B7AE !important;
}


/* Cards */
.health-card,
.health-card-pale-blue,
.health-card-pale-green {
    background: #192432;
    border: 1px solid #2B3A4D;
    border-radius: 13px;
    padding: 20px;
    margin: 12px 0;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
}

.health-card-pale-blue {
    background: #1B2939;
    border-left: 3px solid #78A9D1;
}

.health-card-pale-green {
    background: #1B2D2D;
    border-left: 3px solid #78B7AE;
}

.health-badge-teal,
.health-badge-blue {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.3px;
}

.health-badge-teal {
    background: #263F40;
    color: #9AD0C5;
}

.health-badge-blue {
    background: #293D53;
    color: #A8C8E5;
}


/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #365875;
    color: #FFFFFF;
    border: 1px solid #496E8E;
    border-radius: 8px;
    padding: 0.55rem 1.15rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #456D8F;
    border-color: #78A9D1;
    color: #FFFFFF;
}

.stButton > button:focus {
    box-shadow: 0 0 0 2px #78A9D1;
}


/* Inputs */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    background: #202C3B !important;
    color: #E8EDF3 !important;
    border-color: #39495D !important;
    border-radius: 8px !important;
}

.stFileUploader {
    background: #192432;
    border: 1px dashed #52677D;
    border-radius: 10px;
    padding: 12px;
}


/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #192432;
    border-radius: 9px;
    gap: 5px;
    padding: 5px;
}

.stTabs [data-baseweb="tab"] {
    color: #A0ADBD;
    border-radius: 7px;
}

.stTabs [aria-selected="true"] {
    background: #2B4055 !important;
    color: #EAF1F8 !important;
}


/* Expanders */
.streamlit-expanderHeader {
    background: #192432;
    color: #E8EDF3;
    border-radius: 8px;
}

[data-testid="stExpander"] {
    border: 1px solid #2B3A4D;
    border-radius: 10px;
    background: #192432;
}


/* Dataframes and tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #2B3A4D;
    border-radius: 9px;
    overflow: hidden;
}


/* Alerts */
[data-testid="stAlert"] {
    background: #202C3B;
    border: 1px solid #39495D;
    border-radius: 9px;
    color: #E8EDF3;
}


/* Horizontal divider */
hr {
    border-color: #2B3A4D;
}


/* Links */
a {
    color: #8BB9DE !important;
}

a:hover {
    color: #B1D3EF !important;
}


/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #10151F;
}

::-webkit-scrollbar-thumb {
    background: #39495D;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #52677D;
}


/* Remove excessive Streamlit decoration */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}


/* Responsive layout */
@media (max-width: 768px) {
    .main .block-container {
        padding: 1rem;
    }

    h1 {
        font-size: 1.6rem !important;
    }
}

</style>
"""


def inject_custom_theme():
    """Apply the NeuroGuard AI elegant dark theme."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
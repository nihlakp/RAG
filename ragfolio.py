"""
Folio - document question answering (RAG) with Groq and Streamlit.

Run:
    pip install "streamlit>=1.40" groq pypdf python-docx
    pip install sentence-transformers          # optional: enables semantic and hybrid search
    export GROQ_API_KEY="your-key"             # or paste it on the Settings page
    streamlit run folio_pinterest_aesthetic.py

Pages: Home (upload) | Chat (cited answers + evidence) | My Documents | Settings

Pipeline:
    upload -> extract text -> chunk with overlap -> index (BM25 + optional embeddings)
    question -> optional follow-up rewrite -> retrieve top passages -> grounded prompt
    -> streamed answer with [n] citations -> evidence pane with highlighted passages
"""

from __future__ import annotations

import csv
import hashlib
import html
import importlib.util
import io
import math
import os
import re
import time
from collections import Counter, defaultdict

import streamlit as st

st.set_page_config(
    page_title="Folio",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MODELS = {
    "openai/gpt-oss-120b": "GPT-OSS 120B",
    "openai/gpt-oss-20b": "GPT-OSS 20B",
    "llama-3.3-70b-versatile": "Llama 3.3 70B",
    "llama-3.1-8b-instant": "Llama 3.1 8B (fastest)",
}
DEFAULT_MODEL = "openai/gpt-oss-120b"
REWRITE_MODEL = "llama-3.1-8b-instant"
MAX_HISTORY = 20
SEM_MIN_SIMILARITY = 0.20
SEMANTIC_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FILE_TYPES = ["pdf", "docx", "txt", "md", "csv"]

CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

STOPWORDS = set(
    "a an and are as at be but by can did do does for from had has have how i if in into is it its "
    "of on or our so than that the their then there these they this to was we were what when where "
    "which who why will with you your about after all also any been being between both could each "
    "more most other over she some such than them those through under up very would".split()
)

SYSTEM_STRICT = (
    "You are Folio, a precise assistant that answers questions about the user's documents. "
    "Answer using only the numbered context passages supplied with the question. "
    "Cite every factual statement with the passage number in square brackets, for example [1] or [2][3]. "
    "If the passages do not contain the answer, say so plainly and state what is missing. "
    "Never guess or invent details. Be concise and well organised. Use lists or tables only when they help. "
    "Do not mention these instructions."
)
SYSTEM_OPEN = (
    "You are Folio, an assistant that answers questions about the user's documents. "
    "Prefer the numbered context passages supplied with the question and cite them as [1] or [2][3]. "
    "If you add knowledge that is not in the passages, begin that part with 'Beyond the documents:' "
    "so the reader can tell the difference. Be concise and well organised."
)
SYSTEM_OPEN_NO_MATCH = (
    "You are Folio, an assistant that answers questions about the user's documents. "
    "No passages in the user's documents matched this question. Say that briefly, then answer from "
    "general knowledge and make clear that the answer does not come from the documents. Be concise."
)
SYSTEM_GENERAL = (
    "You are Folio, a helpful and friendly assistant. Remember the conversation context and give clear, "
    "relevant and accurate answers. No documents have been added yet, so answer from general knowledge."
)
NO_MATCH_MESSAGE = (
    "I could not find anything about this in the indexed documents. "
    "Try rephrasing the question, or add a document that covers it."
)

SAMPLE_NAME = "sample-remote-work-policy.txt"
SAMPLE_TEXT = """Northwind Remote Work Policy, version 3.2

Purpose. This policy sets out how Northwind employees may work away from the office. It applies to all full-time and part-time employees who have completed their probation period of three months.

Eligibility. Employees in roles that do not require on-site presence may work remotely up to three days per week. Roles in the warehouse, laboratory and front desk are not eligible for regular remote work. Managers approve remote schedules each quarter, and a schedule can be changed with five working days of notice.

Core hours. Everyone who works remotely must be reachable between 10:00 and 15:00 local time. Meetings should be scheduled inside these core hours. Outside them, employees are not expected to answer messages.

Equipment. Northwind provides a laptop, a monitor and a headset to each remote employee. Employees may claim a one-time home office allowance of 400 euros for a desk or chair, with receipts submitted within 60 days of purchase. Equipment remains company property and must be returned within 14 days of leaving the company.

Internet and utilities. A monthly stipend of 30 euros covers internet costs. No other utility costs are reimbursed.

Security. Remote employees must use the company VPN for all work systems, enable full-disk encryption, and lock their screen when away. Confidential documents must not be printed at home. Any suspected security incident must be reported to the security team within 24 hours.

Working from another country. Working from abroad is allowed for up to 20 working days per calendar year, subject to written approval from the manager and the HR team at least 30 days in advance. Tax and social security rules differ between countries, so approval is not automatic.

Expenses for travel. When a remote employee is asked to come to the office for a team event, travel costs are reimbursed. Daily commuting is not reimbursed.

Review. This policy is reviewed every year in January by the People team. Questions can be sent to people@northwind.example.
"""

STARTER_QUESTIONS = [
    "Summarize the main points of these documents",
    "List any dates, amounts or deadlines mentioned",
    "What rules or requirements should I be aware of?",
]

# --------------------------------------------------------------------------- #
# Illustrations (inline SVG, animated through the CSS below)
# --------------------------------------------------------------------------- #


def _compact(markup: str) -> str:
    """Collapse whitespace so Markdown never treats indented or blank-separated HTML as a code block."""
    return re.sub(r"\s*\n\s*", " ", markup).strip()


def _sparkle(cx: float, cy: float, s: float, fill: str = "none", stroke: str = "#EBAF62", sw: float = 2.2,
             cls: str = "twinkle") -> str:
    d = (f"M{cx} {cy - s} Q{cx} {cy} {cx + s} {cy} Q{cx} {cy} {cx} {cy + s} "
         f"Q{cx} {cy} {cx - s} {cy} Q{cx} {cy} {cx} {cy - s}Z")
    return (f'<path class="{cls}" d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round"/>')


INK = "#4A3A3C"

LOGO_SVG = _compact(f"""
<svg class="logo-svg" viewBox="0 0 180 120" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  {_sparkle(62, 26, 10, fill="#C26E7B", stroke="#C26E7B", sw=1, cls="twinkle tw1")}
  {_sparkle(96, 14, 6, fill="#C26E7B", stroke="#C26E7B", sw=1, cls="twinkle tw2")}
  {_sparkle(118, 30, 4, fill="#C26E7B", stroke="#C26E7B", sw=1, cls="twinkle tw3")}
  <path d="M22 54 Q56 38 88 56 L88 104 Q56 88 22 104Z" fill="#C26E7B"/>
  <path d="M92 56 Q124 38 158 54 L158 104 Q124 88 92 104Z" fill="#D88F9A"/>
  <path d="M32 62 Q56 52 82 66" stroke="#E9B6BD" stroke-width="3" fill="none" stroke-linecap="round"/>
  <path d="M98 66 Q124 52 148 62" stroke="#F1C9CE" stroke-width="3" fill="none" stroke-linecap="round"/>
  <path d="M16 102 Q56 84 90 108 Q124 84 164 102" stroke="#A85A67" stroke-width="4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
""")

SIDE_DECOR = _compact("""
<div class="side-decor">
  <svg class="leaf-branch" viewBox="0 0 140 150" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <path d="M30 148 Q36 96 76 30" stroke="#C98C94" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    <ellipse cx="64" cy="40" rx="9" ry="24" transform="rotate(24 64 40)" fill="#D79AA3"/>
    <ellipse cx="46" cy="76" rx="9" ry="22" transform="rotate(-34 46 76)" fill="#E3B1B8"/>
    <ellipse cx="76" cy="82" rx="9" ry="22" transform="rotate(46 76 82)" fill="#D99FA8"/>
    <ellipse cx="38" cy="112" rx="8" ry="19" transform="rotate(-30 38 112)" fill="#E8BCC2"/>
    <ellipse cx="62" cy="116" rx="8" ry="18" transform="rotate(40 62 116)" fill="#DDA6AE"/>
  </svg>
  <div class="side-motto">Ask. Explore. Discover.</div>
  <div class="side-heart"><span></span>
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M12 21s-7.5-4.6-9.6-9.2C.9 8.4 2.7 5 6 5c2.1 0 3.6 1.2 4.4 2.5.4.6.8.6 1.2 0C12.4 6.200 13.900 5 16 5c3.300 0 5.100 3.400 3.600 6.800C19.500 16.400 12 21 12 21z" fill="#C4727F"/></svg>
  <span></span></div>
</div>
""")

ROBOT_SVG = _compact(f"""
<svg class="robot-svg" viewBox="0 0 460 420" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A friendly robot holding a folder">
  <defs>
    <linearGradient id="fgFolder" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#F9C2C8"/><stop offset="1" stop-color="#EE97A3"/>
    </linearGradient>
  </defs>
  <path d="M58 232 C36 160 104 96 196 104 C276 112 330 70 384 140 C436 208 408 312 326 344 C244 376 118 372 70 312 C54 292 62 256 58 232Z" fill="#F9D5D8"/>
  <ellipse cx="226" cy="402" rx="190" ry="12" fill="#E8B6BC" opacity=".55"/>

  <g class="sway">
    <path d="M70 404 Q72 360 84 326" stroke="#78906A" stroke-width="3" fill="none" stroke-linecap="round"/>
    <ellipse cx="62" cy="350" rx="11" ry="26" transform="rotate(-28 62 350)" fill="#8CA07C"/>
    <ellipse cx="96" cy="338" rx="10" ry="25" transform="rotate(30 96 338)" fill="#A7B895"/>
    <ellipse cx="70" cy="318" rx="9" ry="22" transform="rotate(-10 70 318)" fill="#7E9470"/>
  </g>

  <g transform="translate(206 78) rotate(-14)"><g class="float-a">
    <path d="M-36 -48 H14 L38 -24 V48 a8 8 0 0 1 -8 8 H-28 a8 8 0 0 1 -8 -8Z" fill="#FFFFFF" stroke="{INK}" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M14 -48 V-28 a4 4 0 0 0 4 4 H38" fill="#F3E4E4" stroke="{INK}" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M-24 -28 H-2 M-24 -18 H-8" stroke="#D3BEBE" stroke-width="3" stroke-linecap="round"/>
    <g transform="rotate(-16 0 18)"><rect x="-30" y="6" width="60" height="26" rx="6" fill="#E8808C"/>
      <text x="0" y="25" text-anchor="middle" font-family="Nunito, Arial, sans-serif" font-weight="800" font-size="15" fill="#FFFFFF">PDF</text></g>
  </g></g>

  <g transform="translate(318 116) rotate(12)"><g class="float-b">
    <path d="M-34 -44 H12 L34 -22 V44 a8 8 0 0 1 -8 8 H-26 a8 8 0 0 1 -8 -8Z" fill="#FFFFFF" stroke="{INK}" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M12 -44 V-26 a4 4 0 0 0 4 4 H34" fill="#F3E4E4" stroke="{INK}" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M-22 -4 H18 M-22 8 H18 M-22 20 H4" stroke="#C9B4B4" stroke-width="3" stroke-linecap="round"/>
  </g></g>

  {_sparkle(150, 58, 13)}
  {_sparkle(80, 188, 10, cls="twinkle tw2")}
  {_sparkle(300, 244, 13, cls="twinkle tw3")}
  {_sparkle(402, 128, 7, fill="#EBAF62", sw=1, cls="twinkle tw1")}
  <path d="M112 118 l9 -13 M88 104 l8 -6" stroke="#EBAF62" stroke-width="3" stroke-linecap="round"/>
  <path d="M356 70 l12 -12" stroke="#E0A15C" stroke-width="3" stroke-linecap="round"/>

  <g class="float-robot">
    <path d="M122 184 Q190 118 258 184" fill="none" stroke="{INK}" stroke-width="4" stroke-linecap="round"/>
    <line x1="190" y1="154" x2="195" y2="130" stroke="{INK}" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="196" cy="125" r="6" fill="{INK}"/>
    <ellipse cx="112" cy="208" rx="17" ry="24" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
    <ellipse cx="112" cy="208" rx="8" ry="13" fill="#B9B1B3"/>
    <ellipse cx="268" cy="208" rx="17" ry="24" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
    <ellipse cx="268" cy="208" rx="8" ry="13" fill="#B9B1B3"/>
    <rect x="146" y="268" width="88" height="74" rx="30" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
    <ellipse cx="170" cy="346" rx="21" ry="10" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
    <ellipse cx="214" cy="350" rx="21" ry="10" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
    <rect x="176" y="260" width="28" height="14" rx="5" fill="#2C2427"/>
    <rect x="124" y="152" width="132" height="112" rx="48" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
    <rect x="138" y="166" width="104" height="82" rx="34" fill="#2C2427"/>
    <path d="M160 208 q10 -15 20 0" stroke="#FFFFFF" stroke-width="5" fill="none" stroke-linecap="round"/>
    <path d="M200 208 q10 -15 20 0" stroke="#FFFFFF" stroke-width="5" fill="none" stroke-linecap="round"/>
    <path d="M178 224 q12 12 24 0" stroke="#FFFFFF" stroke-width="4" fill="none" stroke-linecap="round"/>
    <circle cx="154" cy="224" r="6" fill="#E26F82" opacity=".85"/>
    <circle cx="226" cy="224" r="6" fill="#E26F82" opacity=".85"/>

    <g transform="rotate(-7 270 330)">
      <path d="M198 286 V274 a8 8 0 0 1 8 -8 H240 a8 8 0 0 1 8 8 V286" fill="#E58E9A" stroke="{INK}" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="190" y="282" width="160" height="104" rx="14" fill="url(#fgFolder)" stroke="{INK}" stroke-width="3.5"/>
      <path d="M270 368 V322 M270 322 l-17 19 M270 322 l17 19" stroke="#FFFFFF" stroke-width="8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <path d="M152 292 Q138 324 188 328" fill="none" stroke="{INK}" stroke-width="19" stroke-linecap="round"/>
    <path d="M152 292 Q138 324 188 328" fill="none" stroke="#FFFFFF" stroke-width="13" stroke-linecap="round"/>
    <path d="M232 292 Q300 288 340 318" fill="none" stroke="{INK}" stroke-width="19" stroke-linecap="round"/>
    <path d="M232 292 Q300 288 340 318" fill="none" stroke="#FFFFFF" stroke-width="13" stroke-linecap="round"/>
    <circle cx="190" cy="328" r="12" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
    <circle cx="342" cy="318" r="12" fill="#FFFFFF" stroke="{INK}" stroke-width="3.5"/>
  </g>
</svg>
""")

BOOKS_SVG = _compact("""
<svg class="decor-books" viewBox="0 0 200 120" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <ellipse cx="100" cy="112" rx="96" ry="7" fill="#E8B6BC" opacity=".5"/>
  <rect x="8" y="72" width="176" height="38" rx="6" fill="#8DA183"/>
  <rect x="26" y="78" width="154" height="26" rx="3" fill="#F6EEE3"/>
  <path d="M26 91 H180" stroke="#E4D6C4" stroke-width="2"/>
  <rect x="22" y="34" width="152" height="36" rx="6" fill="#C8707C"/>
  <rect x="40" y="40" width="130" height="24" rx="3" fill="#F6EEE3"/>
  <path d="M40 52 H170" stroke="#E4D6C4" stroke-width="2"/>
  <rect x="22" y="34" width="10" height="36" rx="4" fill="#AD5865"/>
</svg>
""")

CUP_SVG = _compact("""
<svg class="decor-cup" viewBox="0 0 170 160" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <ellipse cx="70" cy="150" rx="64" ry="7" fill="#E8B6BC" opacity=".5"/>
  <g transform="rotate(-10 56 60)"><rect x="50" y="20" width="9" height="56" rx="4" fill="#D98692"/><path d="M50 20 l4.500 -10 l4.500 10Z" fill="#6B5456"/></g>
  <g transform="rotate(12 76 60)"><rect x="72" y="14" width="9" height="62" rx="4" fill="#8C8386"/><path d="M72 14 l4.500 -10 l4.500 10Z" fill="#6B5456"/></g>
  <path d="M34 74 H112 L106 142 a10 10 0 0 1 -10 8 H50 a10 10 0 0 1 -10 -8Z" fill="#F4D3C4" stroke="#E5BBAA" stroke-width="2"/>
  <path d="M36 88 H110" stroke="#EBC3B2" stroke-width="3"/>
  <g class="sway"><path d="M140 150 Q138 110 150 78" stroke="#78906A" stroke-width="3" fill="none" stroke-linecap="round"/>
    <ellipse cx="132" cy="104" rx="9" ry="22" transform="rotate(-32 132 104)" fill="#8CA07C"/>
    <ellipse cx="158" cy="96" rx="9" ry="22" transform="rotate(28 158 96)" fill="#A7B895"/>
    <ellipse cx="146" cy="76" rx="8" ry="19" transform="rotate(-6 146 76)" fill="#7E9470"/></g>
</svg>
""")

TITLE_STROKES = _compact("""
<svg class="title-strokes" viewBox="0 0 70 56" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M8 22 L14 4" stroke="#B5646F" stroke-width="3" stroke-linecap="round"/>
  <path d="M26 24 L44 10" stroke="#B5646F" stroke-width="3" stroke-linecap="round"/>
  <path d="M30 42 L62 36" stroke="#B5646F" stroke-width="3" stroke-linecap="round"/>
</svg>
""")

DROP_ARROW = _compact("""
<svg class="drop-arrow" viewBox="0 0 130 60" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M120 44 Q80 -6 14 30" fill="none" stroke="#9D7B80" stroke-width="2.200" stroke-linecap="round"/>
  <path d="M14 30 l14 -8 M14 30 l15 5" fill="none" stroke="#9D7B80" stroke-width="2.200" stroke-linecap="round"/>
</svg>
""")

SHIELD_SVG = _compact("""
<svg viewBox="0 0 24 28" width="26" height="30" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M12 1 L22 5 V13 C22 20 17 24.500 12 27 C7 24.500 2 20 2 13 V5Z" fill="#6E8A62"/>
  <path d="M7.500 14 l3.200 3.400 l6 -7" fill="none" stroke="#FFFFFF" stroke-width="2.400" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
""")

SPARKLE_SMALL = _compact(f"""
<svg viewBox="0 0 28 28" width="26" height="26" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{_sparkle(14, 14, 11, sw=2, cls="twinkle")}</svg>
""")

HOME_HERO = (
    '<div class="welcome"><span class="home-marker"></span><div class="welcome-title">Welcome to Folio' + TITLE_STROKES + "</div>"
    '<div class="welcome-sub">Upload your documents and let AI do the magic \u2728</div></div>'
)

DROP_COPY = (
    DROP_ARROW
    + '<div class="drop-title">Drop your files here!</div><div class="drop-sub">or click to browse</div>'
)

DROP_FORMATS = '<div class="drop-formats">Supports: PDF, DOCX, TXT, MD, CSV</div>'

HOME_FOOT = _compact(f"""
<div class="home-foot">
  <svg class="wave" viewBox="0 0 1200 170" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 74 C200 12 380 22 560 62 C760 108 960 92 1200 30 V170 H0Z" fill="#F9DDDF"/>
    <path d="M0 116 C250 76 520 146 800 110 C980 86 1100 94 1200 104 V170 H0Z" fill="#F5CED2" opacity=".65"/>
  </svg>
  <div class="trust-pill">
    <span class="trust-item">{SHIELD_SVG}Your documents are secure and private</span>
    <span class="sep"></span>
    <span class="trust-item">{SPARKLE_SMALL}Turn your files into knowledge</span>
  </div>
  <div class="foot-books">{BOOKS_SVG}</div>
  <div class="foot-cup">{CUP_SVG}</div>
</div>
""")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,500;0,600;0,700;0,800;1,500&display=swap');

:root {
  --cream: #FFF8F4;
  --blush: #F9DCDE;
  --blush-2: #F4C9CD;
  --rose: #C4727F;
  --rose-strong: #A95664;
  --rose-soft: #FBE9EA;
  --ink: #3B1A1F;
  --text: #5A4146;
  --muted: #8A6F73;
  --line: #F0D6D9;
  --sage: #8A9F7C;
  --sage-soft: #EAF0E5;
  --gold: #EBAF62;
  --mark: #F7E5B5;
  --danger: #9A4545;
  --danger-soft: #F8E9E7;
  --sans: 'Nunito', 'Segoe UI', system-ui, sans-serif;
  --serif: 'Playfair Display', Georgia, 'Times New Roman', serif;
  color-scheme: light;
}

/* ---------- Base ---------- */
html, body, .stApp { background: var(--cream) !important; color: var(--text); font-family: var(--sans); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
[data-testid="stMarkdownContainer"] { font-family: var(--sans); }
#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
[data-testid="stMain"], section.main {
  background:
    radial-gradient(ellipse 430px 290px at 0% 0%, #F8D6D8 0%, rgba(248,214,216,0) 72%),
    radial-gradient(ellipse 360px 210px at 36% -34px, #FBE2E3 0%, rgba(251,226,227,0) 75%),
    radial-gradient(ellipse 720px 330px at 86% 104%, #FADFE0 0%, rgba(250,223,224,0) 70%),
    var(--cream);
}
.block-container { max-width: 1360px; padding: 2.2rem 2.4rem 6rem; }
:focus-visible { outline: 2px solid var(--rose) !important; outline-offset: 2px; }
a { color: var(--rose-strong); }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #FADFE0 0%, #F7D5D8 100%) !important;
  border-right: 1px solid rgba(196, 114, 127, .22);
}
[data-testid="stSidebar"][aria-expanded="true"] { min-width: 300px; max-width: 300px; }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.4rem; }
.side-brand { text-align: center; padding: .6rem .5rem 0; }
.logo-svg { width: 150px; height: auto; display: block; margin: 0 auto -.2rem; }
.side-name { font-family: var(--serif); font-weight: 700; font-size: 3rem; line-height: 1.05; color: #3B0F15; letter-spacing: -.01em; }
.side-tag { color: #5E4448; font-size: 1.02rem; line-height: 1.5; margin-top: .35rem; }
.side-rule { height: 1px; background: rgba(196, 114, 127, .35); margin: 1.4rem .4rem 1.1rem; }

.st-key-nav .stButton > button {
  justify-content: flex-start; gap: .55rem; background: transparent !important; border: 1px solid transparent !important;
  color: #4A2A2E !important; font-size: 1.05rem; font-weight: 600 !important; border-radius: 20px !important;
  padding: .75rem 1.1rem; box-shadow: none !important; transition: background .25s ease, transform .25s ease;
}
.st-key-nav .stButton > button:hover { background: rgba(255, 255, 255, .55) !important; transform: translateX(3px); color: #3B1A1F !important; }
.st-key-nav .stButton > button[kind="primary"], .st-key-nav [data-testid="stBaseButton-primary"] {
  background: #F1C5C9 !important; color: #3B1A1F !important; border-color: rgba(196, 114, 127, .25) !important;
  box-shadow: 0 6px 16px rgba(196, 114, 127, .16) !important;
}
.st-key-nav .stButton > button[kind="primary"]:hover, .st-key-nav [data-testid="stBaseButton-primary"]:hover { background: #EEB9BE !important; transform: none; }

.side-decor { margin-top: 2.2rem; padding: 0 .4rem 1rem; }
.leaf-branch { width: 120px; height: auto; display: block; margin: 0 0 -.4rem .3rem; transform-origin: 30px 148px; animation: sway 7s ease-in-out infinite; }
.side-motto { font-family: var(--serif); font-style: italic; font-size: 1.05rem; color: #4E3438; text-align: center; margin-top: .3rem; }
.side-heart { display: flex; align-items: center; justify-content: center; gap: .6rem; margin-top: .7rem; }
.side-heart span { flex: 1; height: 1px; background: rgba(196, 114, 127, .4); }
.side-heart svg { animation: beat 2.8s ease-in-out infinite; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
  background: var(--rose-soft) !important; color: var(--rose-strong) !important; border: 1px solid #F1C9CD !important;
  border-radius: 999px !important; font-weight: 700 !important; padding: .5rem 1.2rem;
  transition: transform .2s ease, box-shadow .2s ease, background .2s ease, color .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background: #F6D6D9 !important; color: #8E4250 !important; border-color: #E8B2B8 !important;
  transform: translateY(-1px); box-shadow: 0 8px 18px rgba(196, 114, 127, .18);
}
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(0); box-shadow: none; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #CE808C 0%, #B9626F 100%) !important; color: #FFFFFF !important; border-color: #B9626F !important;
  box-shadow: 0 8px 20px rgba(185, 98, 111, .28);
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: linear-gradient(135deg, #D58B96 0%, #C06A77 100%) !important; color: #FFFFFF !important;
  box-shadow: 0 12px 26px rgba(185, 98, 111, .34);
}
.stButton > button:disabled, .stDownloadButton > button:disabled {
  background: #F1E2E3 !important; color: #A58E91 !important; border-color: #F1E2E3 !important; box-shadow: none; transform: none;
}

/* ---------- Inputs and widgets ---------- */
input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"] {
  background: #FFFFFF !important; color: var(--ink) !important; border-color: var(--line) !important; border-radius: 14px !important;
}
[data-testid="stExpander"], [data-testid="stStatusWidget"], [data-testid="stStatus"] {
  border: 1px solid var(--line); border-radius: 18px; background: #FFFDFC;
}
[data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stChatInput"] { border: 1px solid #EBCFD2; border-radius: 20px; background: #FFFFFF; box-shadow: 0 6px 20px rgba(196, 114, 127, .10); }
[data-testid="stChatInput"]:focus-within { border-color: var(--rose); box-shadow: 0 0 0 1px var(--rose); }
[data-testid="stAlert"] { border-radius: 16px; }

/* ---------- Status pill and header row ---------- */
.status-row { display: flex; justify-content: flex-end; margin: -.5rem 0 -1.6rem; position: relative; z-index: 2; }
.status-pill { display: inline-flex; align-items: center; gap: .5rem; padding: .45rem 1.05rem; border-radius: 999px; background: #E9F1E4; color: #3F5B37; font-weight: 700; font-size: .92rem; }
.status-pill.off { background: #FBEBD6; color: #8A5A12; }
.dot { width: 9px; height: 9px; border-radius: 50%; background: #2E7D32; display: inline-block; }
.dot.off { background: #C4801A; }

/* ---------- Home ---------- */
.welcome { text-align: center; padding: 2.2rem 0 1.6rem; }
.welcome-title {
  position: relative; display: inline-block; font-family: var(--serif); font-weight: 700; color: #3B0F15;
  font-size: clamp(2.4rem, 5vw, 4.1rem); line-height: 1.1; letter-spacing: -.015em;
}
.title-strokes { position: absolute; top: -.7rem; right: -4.6rem; width: 3.6rem; height: auto; }
.welcome-sub { font-size: clamp(1.05rem, 2vw, 1.55rem); color: #7C5E62; margin-top: .7rem; font-weight: 500; }

.st-key-upload_card {
  position: relative; border: 2.5px dashed #E5A3AC; border-radius: 44px; padding: 1.4rem 2.2rem; gap: 0;
  background: linear-gradient(135deg, #FDEFEF 0%, #FBE5E6 100%);
  transition: border-color .3s ease, box-shadow .3s ease, background .3s ease;
}
.st-key-upload_card:hover, .st-key-upload_card:has([data-testid="stFileUploaderDropzone"]:hover) {
  border-color: var(--rose); box-shadow: 0 20px 48px rgba(196, 114, 127, .18); background: linear-gradient(135deg, #FEF2F2 0%, #FBE9EA 100%);
}
/* Keep the uploader's ancestors unpositioned so its drop target can stretch over the whole card */
.st-key-upload_card [data-testid="stHorizontalBlock"], .st-key-upload_card [data-testid="stColumn"], .st-key-upload_card [data-testid="column"],
.st-key-upload_card [data-testid="stVerticalBlock"], .st-key-upload_card [data-testid="stElementContainer"],
.st-key-upload_card [data-testid="stFileUploader"], .st-key-upload_card [data-testid="stFileUploaderDropzone"] {
  position: static !important; overflow: visible !important;
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"] {
  background: transparent !important; border: 0 !important; padding: .2rem 0 .6rem !important;
  display: flex; justify-content: center; align-items: center;
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"]::before { content: ""; position: absolute; inset: 0; z-index: 1; border-radius: 42px; cursor: pointer; }
.st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"] { display: none !important; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button {
  position: relative; z-index: 3; font-size: 0; min-width: 270px; height: auto;
  background: linear-gradient(135deg, #D08591 0%, #B9626F 100%) !important; border: 0 !important; color: #FFFFFF !important;
  border-radius: 999px !important; padding: 1rem 2.4rem 1rem 3.6rem !important; box-shadow: 0 12px 26px rgba(185, 98, 111, .32);
  transition: transform .2s ease, box-shadow .2s ease;
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button > * { display: none !important; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button::before {
  content: ""; position: absolute; left: 1.7rem; top: 50%; width: 26px; height: 26px; transform: translateY(-50%);
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='white'><path d='M3 6.5A2.5 2.5 0 0 1 5.5 4h4.1c.5 0 1 .2 1.4.6L12.4 6H18.5A2.5 2.5 0 0 1 21 8.5v9a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z'/></svg>") center / contain no-repeat;
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button::after { content: "Choose Files"; font-size: 1.12rem; font-weight: 700; color: #FFFFFF; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button:hover { transform: translateY(-2px); box-shadow: 0 16px 32px rgba(185, 98, 111, .4); }
.st-key-upload_card [data-testid="stFileUploaderFile"], .st-key-upload_card [data-testid="stFileUploaderDeleteBtn"] { position: relative; z-index: 4; }
.st-key-upload_card [data-testid="stFileUploaderFile"] { background: rgba(255, 255, 255, .7); border-radius: 14px; padding: .25rem .6rem; margin-top: .3rem; }

.robot-svg { width: 100%; max-width: 480px; height: auto; display: block; margin: 0 auto; }
.drop-arrow { width: 110px; height: auto; display: block; margin: 0 0 -.4rem 0; opacity: .85; }
.drop-title { font-family: var(--serif); font-weight: 700; font-size: clamp(1.6rem, 3vw, 2.3rem); color: #3B0F15; text-align: center; line-height: 1.2; }
.drop-sub { color: #7C5E62; font-size: 1.2rem; text-align: center; margin: .5rem 0 1rem; }
.drop-formats { color: #7C5E62; font-size: 1rem; text-align: center; margin-top: .3rem; }

.st-key-process_row, .st-key-home_row { margin-top: 1.2rem; }
.st-key-key_notice { margin: 0 0 1.1rem; }
.notice { border-radius: 16px; padding: .8rem 1.1rem; font-size: .95rem; line-height: 1.5; }
.notice.error { background: var(--danger-soft); border: 1px solid #E9C9C5; color: var(--danger); }
.notice.info { background: var(--sage-soft); border: 1px solid #D5E0CF; color: #566F4B; }

/* Footer decoration and trust message */
.home-foot { position: relative; margin-top: 2.2rem; min-height: 230px; display: flex; justify-content: center; align-items: flex-start; }
.home-foot .wave { position: absolute; left: -2.4rem; right: -2.4rem; bottom: -6rem; width: calc(100% + 4.8rem); height: 190px; pointer-events: none; }
.trust-pill {
  position: relative; z-index: 2; display: inline-flex; align-items: center; gap: 1.4rem; padding: 1rem 2.2rem; border-radius: 999px;
  background: rgba(251, 228, 229, .9); color: #4A2A2E; font-size: 1rem; box-shadow: 0 8px 22px rgba(196, 114, 127, .10);
}
.trust-item { display: inline-flex; align-items: center; gap: .65rem; }
.trust-pill .sep { width: 1px; height: 30px; background: #E3AEB4; }
.foot-books { position: absolute; left: 3%; bottom: -2.2rem; width: 200px; z-index: 1; }
.foot-cup { position: absolute; right: 3%; bottom: -2.2rem; width: 150px; z-index: 1; }
.decor-books, .decor-cup { width: 100%; height: auto; display: block; }

/* Success animation */
.celebrate {
  position: relative; overflow: hidden; display: flex; align-items: center; gap: 1.1rem; padding: 1rem 1.5rem; margin: .4rem 0 1.2rem;
  background: linear-gradient(90deg, #EEF4EA, #FDF1F1); border: 1px solid #D3E0CB; border-radius: 26px;
  animation: popin .6s cubic-bezier(.2, .9, .3, 1.25) both;
}
.celebrate svg { width: 56px; height: 56px; flex: none; }
.check-circle { stroke-dasharray: 152; stroke-dashoffset: 152; animation: draw .7s .1s ease forwards; }
.check-mark { stroke-dasharray: 42; stroke-dashoffset: 42; animation: draw .45s .6s ease forwards; }
.celebrate-title { font-family: var(--serif); font-weight: 700; font-size: 1.3rem; color: #34502C; }
.celebrate-sub { color: #61795A; font-size: .96rem; margin-top: .1rem; }
.spark { position: absolute; left: 38px; top: 50%; width: 8px; height: 8px; border-radius: 2px; background: var(--gold); opacity: 0; transform: rotate(45deg); animation: burst 1.1s .55s ease-out forwards; }
.spark.s2 { background: #E58E9A; animation-delay: .62s; } .spark.s3 { background: #9DB38E; animation-delay: .7s; }
.spark.s4 { background: #E58E9A; animation-delay: .58s; } .spark.s5 { background: var(--gold); animation-delay: .66s; } .spark.s6 { background: #9DB38E; animation-delay: .74s; }
.spark.s1 { --dx: 70px;  --dy: -26px; } .spark.s2 { --dx: 118px; --dy: 18px; } .spark.s3 { --dx: 40px;  --dy: 30px; }
.spark.s4 { --dx: 170px; --dy: -20px; } .spark.s5 { --dx: 96px;  --dy: -34px; } .spark.s6 { --dx: 210px; --dy: 12px; }

/* ---------- Animations ---------- */
@keyframes floaty { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-10px); } }
@keyframes floaty-soft { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
@keyframes twinkle { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: .45; transform: scale(.82); } }
@keyframes sway { 0%, 100% { transform: rotate(-2deg); } 50% { transform: rotate(2.5deg); } }
@keyframes beat { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.14); } }
@keyframes popin { 0% { opacity: 0; transform: translateY(8px) scale(.96); } 100% { opacity: 1; transform: none; } }
@keyframes draw { to { stroke-dashoffset: 0; } }
@keyframes burst { 0% { opacity: 1; transform: translate(0, 0) rotate(45deg) scale(1); } 100% { opacity: 0; transform: translate(var(--dx), var(--dy)) rotate(225deg) scale(.4); } }
@keyframes blink { 50% { opacity: 0; } }
.float-robot { animation: floaty-soft 5.5s ease-in-out infinite; }
.float-a { animation: floaty 6s ease-in-out infinite; }
.float-b { animation: floaty 7s -2s ease-in-out infinite; }
.twinkle { animation: twinkle 3.4s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }
.twinkle.tw1 { animation-delay: -.8s; } .twinkle.tw2 { animation-delay: -1.6s; } .twinkle.tw3 { animation-delay: -2.4s; }
.sway { animation: sway 6.5s ease-in-out infinite; transform-box: fill-box; transform-origin: 50% 100%; }

/* ---------- Page titles and cards (Documents, Settings) ---------- */
.page-title { font-family: var(--serif); font-weight: 700; font-size: clamp(2rem, 4vw, 2.9rem); color: #3B0F15; line-height: 1.1; margin: .6rem 0 .35rem; }
.page-sub { color: #7C5E62; font-size: 1.1rem; margin-bottom: 1.4rem; max-width: 46rem; }
.card-title { font-family: var(--serif); font-weight: 700; font-size: 1.3rem; color: #3B1A1F; margin-bottom: .6rem; }
[class*="st-key-set_"], .st-key-empty_docs {
  background: rgba(255, 255, 255, .72); border: 1px solid var(--line); border-radius: 26px; padding: 1.3rem 1.5rem 1.1rem;
  box-shadow: 0 8px 24px rgba(196, 114, 127, .07); margin-bottom: 1rem;
}
.status-line { display: flex; align-items: center; gap: .55rem; font-size: .95rem; color: var(--muted); margin-bottom: .6rem; }
.stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .9rem; margin-bottom: 1.2rem; }
.stat { background: rgba(255, 255, 255, .72); border: 1px solid var(--line); border-radius: 22px; padding: .9rem 1.2rem; }
.stat b { display: block; font-family: var(--serif); font-size: 1.9rem; color: #3B1A1F; line-height: 1.1; }
.stat span { color: var(--muted); font-size: .9rem; }
[class*="st-key-doc_"] {
  background: rgba(255, 255, 255, .78); border: 1px solid var(--line); border-radius: 24px; padding: .9rem 1.2rem; margin-bottom: .7rem;
  transition: box-shadow .25s ease, transform .25s ease;
}
[class*="st-key-doc_"]:hover { box-shadow: 0 12px 28px rgba(196, 114, 127, .14); transform: translateY(-1px); }
.doc-row { display: flex; align-items: center; gap: 1rem; }
.doc-badge { flex: none; min-width: 52px; text-align: center; background: var(--blush); color: var(--rose-strong); font-weight: 800; font-size: .78rem; letter-spacing: .04em; padding: .7rem .5rem; border-radius: 16px; }
.doc-name { font-size: 1rem; font-weight: 700; color: #3B1A1F; word-break: break-word; line-height: 1.3; }
.doc-meta { font-size: .86rem; color: var(--muted); margin-top: 2px; }

/* ---------- Chat ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap; margin: .4rem 0 1.2rem; padding: .85rem 1.3rem;
  background: rgba(255, 255, 255, .78); border: 1px solid var(--line); border-radius: 22px; box-shadow: 0 6px 20px rgba(196, 114, 127, .07); }
.topbar-title { font-family: var(--serif); font-weight: 700; font-size: 1.4rem; color: #3B1A1F; }
.pills { display: flex; gap: .45rem; flex-wrap: wrap; }
.pill { background: #FBEEEE; border: 1px solid #F1D5D8; color: #86626A; border-radius: 999px; padding: 4px 12px; font-size: .82rem; font-weight: 600; }
.hero { max-width: 46rem; padding: 2rem 0 1rem; }
.hero h1 { font-family: var(--serif); font-weight: 700; color: #3B0F15; font-size: clamp(2.1rem, 4vw, 3rem); line-height: 1.1; margin: 0 0 1rem; padding: 0; }
.hero p { color: #735A5E; font-size: 1.08rem; line-height: 1.75; margin: 0 0 .6rem; }
.hero .hint { color: var(--muted); font-size: .93rem; }
.try-title { font-family: var(--serif); font-weight: 700; font-size: 1.15rem; color: #3B1A1F; margin: 1.4rem 0 .6rem; }
.question {
  background: #F9E6E7; border: 1px solid #F0D2D5; border-left: 4px solid var(--rose); border-radius: 6px 18px 18px 6px;
  padding: .85rem 1.1rem; color: #4A2D32; font-size: 1.08rem; font-weight: 600; line-height: 1.45; margin: 1.6rem 0 .9rem; max-width: 50rem;
}
[class*="st-key-answer_"] {
  max-width: 50rem; background: rgba(255, 255, 255, .8); border: 1px solid #F1DEE0; border-radius: 22px; padding: 1.25rem 1.45rem;
  box-shadow: 0 6px 20px rgba(196, 114, 127, .06);
}
[class*="st-key-answer_"] p, [class*="st-key-answer_"] li { color: #54393E; font-size: 1.02rem; line-height: 1.75; }
[class*="st-key-answer_"] h1, [class*="st-key-answer_"] h2, [class*="st-key-answer_"] h3, [class*="st-key-answer_"] h4 {
  font-family: var(--serif) !important; color: #3B1A1F; font-weight: 700; margin: 1.1rem 0 .4rem; padding: 0;
}
[class*="st-key-answer_"] h2 { font-size: 1.35rem; } [class*="st-key-answer_"] h3 { font-size: 1.15rem; }
[class*="st-key-answer_"] table { border-collapse: collapse; font-size: .92rem; background: #FFFFFF; }
[class*="st-key-answer_"] th, [class*="st-key-answer_"] td { border: 1px solid var(--line); padding: .4rem .7rem; }
[class*="st-key-answer_"] th { background: #FAEDEE; font-weight: 700; }
[class*="st-key-answer_"] code { font-size: .88em; background: #F8ECEC; color: #96545F; padding: 1px 5px; border-radius: 6px; }
sup.cite {
  display: inline-block; min-width: 1.45em; text-align: center; font-weight: 800; font-size: .68em; color: var(--rose-strong); background: #F9E3E5;
  border-radius: 6px; padding: 0 .3em; margin: 0 .1em; position: relative; top: -.2em; line-height: 1.5; vertical-align: baseline;
}
.meta { font-size: .82rem; color: #9A8084; margin: .2rem 0 .5rem; }
.caret { display: inline-block; width: 2px; height: 1.05em; background: var(--rose); margin-left: 2px; vertical-align: text-bottom; animation: blink 1s steps(2) infinite; }

/* Evidence pane */
[data-testid="stHorizontalBlock"]:has(.st-key-evidence_pane) { align-items: stretch; }
.st-key-evidence_pane {
  position: sticky; top: 3.6rem; max-height: calc(100vh - 9rem); overflow-y: auto; background: #FFFCFB; border: 1px solid var(--line);
  border-radius: 24px; box-shadow: 0 6px 20px rgba(196, 114, 127, .07); padding: 1.25rem 1.25rem .5rem;
}
.pane-title { font-family: var(--serif); font-weight: 700; font-size: 1.3rem; color: #3B1A1F; margin-bottom: .2rem; }
.pane-sub { font-size: .86rem; color: var(--muted); line-height: 1.45; margin-bottom: 1rem; }
.pane-empty { font-size: .95rem; color: var(--muted); line-height: 1.6; padding-bottom: .8rem; }
.src { border-left: 3px solid #EBD6D8; padding: .15rem 0 .2rem .85rem; margin-bottom: 1.3rem; }
.src.cited { border-left-color: var(--sage); }
.src-head { display: flex; align-items: baseline; gap: .5rem; flex-wrap: wrap; }
.src-n { background: var(--sage-soft); color: #5C7551; font-weight: 800; font-size: .78rem; border-radius: 6px; padding: 0 .4rem; }
.src-doc { font-weight: 700; font-size: .92rem; word-break: break-word; color: #3B1A1F; }
.src-loc { color: var(--muted); font-size: .84rem; }
.bar { height: 4px; background: #F1E6E2; border-radius: 2px; margin: .5rem 0 .6rem; overflow: hidden; }
.bar > span { display: block; height: 100%; background: var(--sage); border-radius: 2px; }
.src-text { font-size: .94rem; line-height: 1.6; color: #5C4549; white-space: pre-wrap; }
.src-text mark { background: var(--mark); color: inherit; padding: 0 1px; border-radius: 3px; }
.src-foot { font-size: .8rem; color: #9A8084; margin-top: .4rem; }
.src.cited .src-foot { color: #6F896F; font-weight: 700; }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .block-container { padding: 1.4rem 1rem 5rem; }
  .st-key-upload_card { border-radius: 32px; padding: 1.1rem 1.1rem; }
  .st-key-evidence_pane { position: static; max-height: none; }
  .title-strokes { display: none; }
  .stats { grid-template-columns: 1fr; }
  .foot-books, .foot-cup { width: 110px; }
}
@media (max-width: 640px) {
  .drop-arrow { display: none; }
  .st-key-upload_card [data-testid="stFileUploaderDropzone"] button { min-width: 0; width: 100%; }
  .trust-pill { flex-direction: column; gap: .6rem; border-radius: 28px; padding: 1rem 1.3rem; text-align: left; align-items: flex-start; }
  .trust-pill .sep { display: none; }
  .home-foot { min-height: 280px; }
  .foot-books, .foot-cup { display: none; }
}
/* ---------- Fit the layout to the viewport (100vh) ---------- */
[data-testid="stSidebarHeader"] { height: 2.4rem; padding: .5rem 1rem 0; }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: .2rem; }
.side-brand { padding-top: 0; }
.logo-svg { width: clamp(96px, 15vh, 140px); }
.side-name { font-size: clamp(2.2rem, 5.6vh, 3rem); }
.side-tag { font-size: clamp(.9rem, 1.9vh, 1.02rem); margin-top: .2rem; }
.side-rule { margin: clamp(.7rem, 2vh, 1.4rem) .4rem clamp(.5rem, 1.4vh, 1.1rem); }
.st-key-nav .stButton > button { padding: clamp(.5rem, 1.3vh, .75rem) 1.1rem; }
.st-key-nav [data-testid="stVerticalBlock"] { gap: .3rem; }
.st-key-nav .stButton > button > div, .st-key-nav .stButton > button > div > span { justify-content: flex-start; width: 100%; }
.side-decor { margin-top: clamp(.8rem, 3vh, 2.2rem); padding-bottom: .4rem; }
.leaf-branch { width: clamp(70px, 12vh, 120px); }

.block-container:has(.home-marker) { padding-top: 3.4rem; padding-bottom: 0; }
.block-container:has(.home-marker) > [data-testid="stVerticalBlock"] { gap: .5rem; }
.home-marker { display: none; }
.block-container:has(.home-marker) .welcome { padding: 0 0 .5rem; }
.block-container:has(.home-marker) .welcome-title { font-size: clamp(2rem, 5.6vh, 3.5rem); }
.block-container:has(.home-marker) .welcome-sub { font-size: clamp(1rem, 2.5vh, 1.45rem); margin-top: .25rem; }
.block-container:has(.home-marker) .title-strokes { top: -.4rem; width: 3rem; right: -3.8rem; }

.st-key-upload_card { padding: .8rem 2rem; border-radius: 40px; }
.st-key-upload_card [data-testid="stVerticalBlock"] { gap: .35rem; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] { padding: 0 0 .3rem !important; }
.st-key-upload_card .robot-svg { width: auto; max-width: 100%; height: clamp(210px, 38vh, 410px); }
.st-key-upload_card .drop-arrow { width: clamp(70px, 11vh, 110px); margin-bottom: -.8rem; }
.st-key-upload_card .drop-title { font-size: clamp(1.4rem, 3.8vh, 2.2rem); }
.st-key-upload_card .drop-sub { font-size: clamp(1rem, 2.4vh, 1.2rem); margin: .2rem 0 .5rem; }
.st-key-upload_card .drop-formats { font-size: clamp(.88rem, 1.9vh, 1rem); }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button { padding-top: clamp(.7rem, 1.8vh, 1rem) !important; padding-bottom: clamp(.7rem, 1.8vh, 1rem) !important; }

.st-key-process_row, .st-key-home_row { margin-top: 0; }
.st-key-key_notice { margin: 0; }
.st-key-key_notice .notice { padding: .55rem 1rem; }
.celebrate { padding: .55rem 1.2rem; margin: 0; border-radius: 22px; }
.celebrate svg { width: 42px; height: 42px; }
.celebrate-title { font-size: 1.15rem; }
.st-key-celebrate_chat { margin-top: -.2rem; }

.home-foot { margin: .6rem -2.4rem 0; padding: .35rem 2.4rem 0; height: clamp(96px, 15vh, 150px); min-height: 0; overflow: hidden; }
.home-foot .wave { left: 0; right: 0; bottom: 0; width: 100%; height: 100%; }
.trust-pill { padding: clamp(.55rem, 1.6vh, 1rem) 2rem; font-size: clamp(.9rem, 1.9vh, 1rem); }
.foot-books { left: 3%; bottom: 0; width: clamp(100px, 15vh, 165px); }
.foot-cup { right: 3%; bottom: 0; width: clamp(80px, 12vh, 130px); }

@media (max-height: 760px) { .st-key-upload_card .drop-arrow { display: none; } }
@media (max-width: 1100px) { .foot-books, .foot-cup { display: none; } }
@media (max-width: 900px) {
  .status-row { margin: 0 0 .4rem; }
  .st-key-upload_card .robot-svg { height: auto; width: 100%; max-width: 320px; }
  .home-foot { margin: .6rem -1rem 0; padding: .35rem 1rem 0; height: auto; min-height: 120px; }
}
@media (max-width: 640px) { .home-foot { min-height: 190px; } }
/* ---------- Home footer fills the remaining viewport height ---------- */
@media (min-width: 901px) {
  .block-container:has(.home-marker) { min-height: 100vh; box-sizing: border-box; display: flex; flex-direction: column; }
  .block-container:has(.home-marker) > [data-testid="stVerticalBlock"] { flex: 1 1 auto; }
  [data-testid="stElementContainer"]:has(.home-foot), [data-testid="stElementContainer"]:has(.home-foot) :has(.home-foot) {
    flex: 1 1 auto; display: flex; flex-direction: column; min-height: 0; margin-bottom: 0 !important;
  }
  .home-foot { --wave-h: clamp(110px, 19vh, 170px); margin-top: 0; flex: 1 1 auto; height: auto; min-height: calc(var(--wave-h) + 1.4rem); align-items: flex-end; padding: 0 2.4rem; }
  .home-foot .wave { height: var(--wave-h); }
  .trust-pill { margin-bottom: calc(var(--wave-h) * .36); }
}
@media (min-width: 901px) and (min-height: 761px) {
  .st-key-upload_card .robot-svg { height: clamp(230px, 42vh, 450px); }
  .home-foot { --wave-h: clamp(120px, 22vh, 230px); }
}

/* ---------- Settings page layout (compact, fits the viewport) ---------- */
.settings-marker { display: none; }
.block-container:has(.settings-marker) { padding-top: 3.2rem; padding-bottom: .6rem; }
.block-container:has(.settings-marker) > [data-testid="stVerticalBlock"] { gap: .8rem; }
.block-container:has(.settings-marker) .page-title { font-size: clamp(1.6rem, 4vh, 2.2rem); margin: 0; }
.block-container:has(.settings-marker) .page-sub { font-size: .95rem; margin: .15rem 0 .5rem; max-width: none; }
[class*="st-key-set_"] { padding: .9rem 1.2rem 1rem; margin-bottom: 0; gap: .6rem; box-sizing: border-box; border-radius: 22px; }
[class*="st-key-set_"] [data-testid="stVerticalBlock"] { gap: .6rem; }
[class*="st-key-set_"] [data-testid="stHorizontalBlock"] { gap: 1rem; }
.card-head { display: flex; align-items: baseline; flex-wrap: wrap; gap: .2rem .7rem; padding-bottom: .6rem; margin-bottom: .45rem; border-bottom: 1px solid var(--line); }
.card-head .card-title, .card-title.inline { font-size: 1.15rem; margin: 0; white-space: nowrap; }
.card-desc { color: var(--muted); font-size: .88rem; line-height: 1.35; }
.st-key-settings_grid {
  display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .7rem; align-items: stretch; width: 100%;
}
.st-key-settings_grid > * { min-width: 0; }
.st-key-settings_grid [class*="st-key-set_"] { height: 100%; }
[class*="st-key-set_"] [data-testid="stWidgetLabel"] p { font-size: .88rem; }
[class*="st-key-set_"] .stButton > button, [class*="st-key-set_"] .stDownloadButton > button { width: 100%; min-height: 2.6rem; }
[class*="st-key-set_"] .stButton, [class*="st-key-set_"] .stDownloadButton { width: 100%; }
[class*="st-key-set_"] .stButton > button, [class*="st-key-set_"] .stDownloadButton > button { padding-left: .6rem; padding-right: .6rem; white-space: nowrap; }
[class*="st-key-set_"] [data-testid="stMarkdownContainer"]:has(.card-title), [class*="st-key-set_"] [data-testid="stMarkdownContainer"]:has(.status-line) { margin-bottom: 0 !important; }
[class*="st-key-set_"] .status-line { margin-bottom: 0; }
[class*="st-key-set_"] [data-testid="stCaptionContainer"] { margin: 0; }
[class*="st-key-set_"] .card-title, [class*="st-key-set_"] .card-desc { margin: 0; }
[class*="st-key-set_"] [data-testid="stCheckbox"] [data-testid="stMarkdownContainer"], [class*="st-key-set_"] [data-testid="stCheckbox"] [data-testid="stMarkdownContainer"] p { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.3; }
@media (min-width: 901px) and (max-height: 760px) {
  .block-container:has(.settings-marker) { padding-top: 2.9rem; padding-bottom: .3rem; }
  .block-container:has(.settings-marker) > [data-testid="stVerticalBlock"] { gap: .5rem; }
  .block-container:has(.settings-marker) .page-title { font-size: 1.5rem; }
  .block-container:has(.settings-marker) .page-sub { font-size: .88rem; margin-bottom: .2rem; }
  [class*="st-key-set_"] { padding: .6rem 1rem .7rem; gap: .35rem; }
  [class*="st-key-set_"] [data-testid="stVerticalBlock"] { gap: .35rem; }
  .card-head { padding-bottom: .4rem; margin-bottom: .2rem; }
  [class*="st-key-set_"] [data-testid="stWidgetLabel"] p { font-size: .82rem; }
}
.block-container:has(.topbar) .status-row { margin: 0 0 .5rem; }
.st-key-focus_helper { position: absolute; height: 0; width: 0; overflow: hidden; margin: 0; }
@media (max-width: 900px) {
  .st-key-settings_grid { grid-template-columns: minmax(0, 1fr); }
  .block-container:has(.settings-marker) { padding-bottom: 4rem; }
}

/* ---------- Clickable "API key needed" badge ---------- */
.st-key-status_badge { align-items: flex-end; margin: -.5rem 0 -1.9rem; position: relative; z-index: 2; }
.st-key-status_badge [data-testid="stElementContainer"] { width: auto; }
.st-key-status_badge button {
  display: inline-flex; align-items: center; gap: .5rem; min-height: 0; width: auto;
  background: #FBEBD6 !important; color: #8A5A12 !important; border: 0 !important; box-shadow: none !important;
  border-radius: 999px !important; padding: .45rem 1.05rem !important; font-size: .92rem; font-weight: 700 !important;
}
.st-key-status_badge button::before { content: ""; width: 9px; height: 9px; border-radius: 50%; background: #C4801A; }
.st-key-status_badge button:hover { background: #F7DDB8 !important; color: #6E460C !important; transform: translateY(-1px); box-shadow: 0 6px 14px rgba(196, 128, 26, .2) !important; }
@media (max-width: 900px) { .st-key-status_badge { margin: 0 0 .4rem; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
"""

# --------------------------------------------------------------------------- #
# Text processing and retrieval
# --------------------------------------------------------------------------- #


def stem(word: str) -> str:
    for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOPWORDS]


class BM25:
    """Okapi BM25 with an inverted index. Pure Python, no dependencies."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.lengths = [len(d) for d in docs]
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 1.0
        self.avgdl = self.avgdl or 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, count in Counter(doc).items():
                self.postings[term].append((i, count))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: list[str]) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for term in set(query):
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for i, tf in self.postings[term]:
                denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                out[i] += idf * tf * (self.k1 + 1) / denom
        return out


def split_units(text: str, limit: int) -> list[str]:
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            while len(sentence) > limit:
                cut = sentence.rfind(" ", 0, limit)
                cut = cut if cut > limit * 0.5 else limit
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)
    return units


def chunk_pages(pages: list[tuple[int | None, str]], size: int, overlap: int) -> list[tuple[int | None, str]]:
    """Sentence-aware chunking with overlap. Chunks never span pages, so page citations stay exact."""
    out: list[tuple[int | None, str]] = []
    for page, text in pages:
        current: list[str] = []
        length = 0
        for unit in split_units(text, size):
            if current and length + len(unit) + 1 > size:
                out.append((page, " ".join(current)))
                tail: list[str] = []
                tail_len = 0
                for prev in reversed(current):
                    if tail_len + len(prev) > overlap:
                        break
                    tail.insert(0, prev)
                    tail_len += len(prev) + 1
                current, length = tail, tail_len
            current.append(unit)
            length += len(unit) + 1
        if current:
            joined = " ".join(current)
            if not out or out[-1][1] != joined:
                out.append((page, joined))
    return out


def highlight(text: str, query: str) -> str:
    escaped = html.escape(text).replace("$", "&#36;")
    stems = {stem(w) for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2 and w not in STOPWORDS}
    if not stems:
        return escaped
    pattern = re.compile(
        r"(?<![&#\w])(" + "|".join(re.escape(s) for s in sorted(stems, key=len, reverse=True)) + r")\w*", re.I
    )
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped)


# --------------------------------------------------------------------------- #
# Document loading
# --------------------------------------------------------------------------- #


def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Reading PDF files needs the pypdf package. Run: pip install pypdf") from exc
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == "docx":
        try:
            import docx
        except ImportError as exc:
            raise RuntimeError("Reading Word files needs the python-docx package. Run: pip install python-docx") from exc
        document = docx.Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [(None, "\n\n".join(parts))]
    text = data.decode("utf-8", errors="replace")
    if ext == "csv":
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) > 1:
            header = rows[0]
            lines = ["; ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in rows[1:]]
            return [(None, "\n\n".join(lines))]
    return [(None, text)]


# --------------------------------------------------------------------------- #
# Knowledge base (kept in session state)
# --------------------------------------------------------------------------- #


def kb() -> dict:
    if "kb" not in st.session_state:
        st.session_state.kb = {"docs": {}, "chunks": [], "bm25": None, "emb": None, "built_with": None}
    return st.session_state.kb


def chunk_params() -> tuple[int, int]:
    size = int(st.session_state.get("chunk_size", 800))
    overlap = min(int(st.session_state.get("chunk_overlap", 100)), size // 2)
    return size, overlap


def rebuild_index() -> None:
    store = kb()
    size, overlap = chunk_params()
    chunks: list[dict] = []
    for name, doc in store["docs"].items():
        count = 0
        for page, text in chunk_pages(doc["pages"], size, overlap):
            loc = f"page {page}" if page else f"passage {count + 1}"
            chunks.append({"id": len(chunks), "doc": name, "page": page, "loc": loc, "text": text})
            count += 1
        doc["n_chunks"] = count
    store["chunks"] = chunks
    store["bm25"] = BM25([tokenize(c["text"]) for c in chunks]) if chunks else None
    store["emb"] = None
    store["built_with"] = (size, overlap)


@st.cache_resource(show_spinner="Loading the embedding model")
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]):
    return get_embedder().encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)


def ensure_embeddings(store: dict) -> None:
    if store["emb"] is None or len(store["emb"]) != len(store["chunks"]):
        store["emb"] = embed([c["text"] for c in store["chunks"]])


def retrieve(query: str, mode: str, top_k: int) -> list[dict]:
    store = kb()
    chunks = store["chunks"]
    if not chunks:
        return []

    bm = store["bm25"].scores(tokenize(query)) if store["bm25"] else {}
    bm_rank = [i for i, _ in sorted(bm.items(), key=lambda kv: -kv[1])][:50]

    sem: dict[int, float] = {}
    if mode in ("Semantic", "Hybrid") and SEMANTIC_AVAILABLE:
        ensure_embeddings(store)
        sims = store["emb"] @ embed([query])[0]
        order = sims.argsort()[::-1][:50]
        sem = {int(i): float(sims[i]) for i in order if sims[i] >= SEM_MIN_SIMILARITY}

    if mode == "Keyword" or not SEMANTIC_AVAILABLE:
        ranking = [(i, bm[i]) for i in bm_rank]
    elif mode == "Semantic":
        ranking = list(sem.items())
    else:
        fused: dict[int, float] = defaultdict(float)
        for rank, i in enumerate(bm_rank):
            fused[i] += 1.0 / (60 + rank + 1)
        for rank, i in enumerate(sem):
            fused[i] += 1.0 / (60 + rank + 1)
        ranking = sorted(fused.items(), key=lambda kv: -kv[1])

    top = ranking[:top_k]
    if not top:
        return []
    best = top[0][1] or 1.0
    return [
        {
            "n": n,
            "doc": chunks[i]["doc"],
            "loc": chunks[i]["loc"],
            "text": chunks[i]["text"],
            "strength": max(0.04, min(1.0, score / best)),
        }
        for n, (i, score) in enumerate(top, start=1)
    ]


# --------------------------------------------------------------------------- #
# LLM calls
# --------------------------------------------------------------------------- #


@st.cache_resource
def get_client(api_key: str):
    from groq import Groq

    return Groq(api_key=api_key)


def resolve_api_key() -> tuple[str | None, str]:
    try:
        secret = st.secrets.get("GROQ_API_KEY")
    except Exception:
        secret = None
    if secret:
        return secret, "secrets"
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"], "environment"
    typed = st.session_state.get("typed_key", "").strip()
    return (typed or None), "sidebar"


def strip_citations(text: str) -> str:
    return CITE_RE.sub("", text).strip()


def llm_history() -> list[dict]:
    items = [
        {"role": m["role"], "content": strip_citations(m["content"]) if m["role"] == "assistant" else m["content"]}
        for m in st.session_state.messages
        if not m.get("error")
    ]
    return items[-MAX_HISTORY:]


def rewrite_question(client, history: list[dict], question: str, model: str) -> str:
    """Turn a follow-up such as 'and the second one?' into a standalone search query."""
    transcript = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-6:])
    prompt = (
        "Rewrite the final user question as a standalone search query that makes sense without the conversation. "
        "Resolve pronouns and references. Return only the rewritten query, with no quotes or commentary.\n\n"
        f"Conversation:\n{transcript}\n\nFinal question: {question}"
    )
    for candidate in (REWRITE_MODEL, model):
        try:
            res = client.chat.completions.create(
                model=candidate,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=120,
            )
            text = (res.choices[0].message.content or "").strip().strip('"')
            if text:
                return text.splitlines()[0]
        except Exception:
            continue
    return question


def build_messages(history: list[dict], question: str, sources: list[dict], cfg: dict, has_docs: bool) -> list[dict]:
    if not has_docs:
        system = SYSTEM_GENERAL
    elif sources:
        system = SYSTEM_STRICT if cfg["strict"] else SYSTEM_OPEN
    else:
        system = SYSTEM_OPEN_NO_MATCH
    if sources:
        context = "\n\n".join(f"[{s['n']}] Source: {s['doc']}, {s['loc']}\n{s['text']}" for s in sources)
        user = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    else:
        user = question
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]


def stream_answer(client, messages: list[dict], cfg: dict):
    kwargs = {}
    if "gpt-oss" in cfg["model"]:
        kwargs["extra_body"] = {"reasoning_effort": cfg["effort"]}
    stream = client.chat.completions.create(
        model=cfg["model"],
        messages=messages,
        stream=True,
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        **kwargs,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        piece = chunk.choices[0].delta.content
        if piece:
            yield piece


# --------------------------------------------------------------------------- #
# State helpers and callbacks
# --------------------------------------------------------------------------- #


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("messages", [])
    ss.setdefault("active_id", None)
    ss.setdefault("pending", None)
    ss.setdefault("uid", 0)
    ss.setdefault("uploader_nonce", 0)
    ss.setdefault("flash", [])
    ss.setdefault("page", "Home")


def new_id() -> int:
    st.session_state.uid += 1
    return st.session_state.uid


def cb_pending(text: str) -> None:
    st.session_state.pending = text


def cb_active(message_id: int) -> None:
    st.session_state.active_id = message_id


def cb_regenerate() -> None:
    msgs = st.session_state.messages
    if msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    if msgs and msgs[-1]["role"] == "user":
        st.session_state.pending = msgs.pop()["content"]


def cb_clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.active_id = None


def cb_clear_kb() -> None:
    st.session_state.pop("kb", None)
    cb_clear_chat()


def cb_remove_doc(name: str) -> None:
    kb()["docs"].pop(name, None)
    rebuild_index()


def cb_reindex() -> None:
    rebuild_index()


def add_document(name: str, pages: list[tuple[int | None, str]], size: int, digest: str) -> None:
    words = sum(len(t.split()) for _, t in pages)
    kb()["docs"][name] = {"pages": pages, "digest": digest, "size": size, "words": words, "n_chunks": 0, "n_pages": len(pages)}


def cb_sample() -> None:
    data = SAMPLE_TEXT.encode()
    add_document(SAMPLE_NAME, [(None, SAMPLE_TEXT)], len(data), hashlib.md5(data).hexdigest())
    rebuild_index()
    st.session_state.celebrate = ("Sample document ready!", "Ask Folio about it from the Chat page.")


def ingest(files) -> None:
    added, skipped = [], []
    for f in files:
        data = f.getvalue()
        digest = hashlib.md5(data).hexdigest()
        existing = kb()["docs"].get(f.name)
        if existing and existing["digest"] == digest:
            continue
        try:
            pages = extract_pages(f.name, data)
            if sum(len(t.strip()) for _, t in pages) < 20:
                raise ValueError("No readable text was found. Scanned documents need OCR before they can be indexed.")
            add_document(f.name, pages, len(data), digest)
            added.append(f.name)
        except Exception as exc:
            skipped.append(f"{f.name}: {exc}")
    rebuild_index()
    if added:
        n = len(added)
        st.session_state.celebrate = (
            f"{n} document{'s' if n != 1 else ''} ready!",
            f"{len(kb()['chunks'])} passages indexed. You can start asking questions now.",
        )
    for line in skipped:
        st.session_state.flash.append(("error", f"Could not add {line}"))
    st.session_state.uploader_nonce += 1


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def render_answer(text: str, sources: list[dict]) -> str:
    valid = {s["n"] for s in sources}
    text = text.replace("$", "\\$")

    def sub(match: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*,\s*", match.group(1))]
        if not valid or not all(n in valid for n in nums):
            return match.group(0)
        return "".join(f'<sup class="cite">{n}</sup>' for n in nums)

    return CITE_RE.sub(sub, text)


def show_question(text: str) -> None:
    safe = html.escape(text).replace("$", "&#36;")
    st.markdown(f'<div class="question">{safe}</div>', unsafe_allow_html=True)


def render_message(m: dict, is_last: bool) -> None:
    if m["role"] == "user":
        show_question(m["content"])
        return
    with st.container(key=f"answer_{m['id']}"):
        if m.get("error"):
            safe = html.escape(m["content"])
            st.markdown(
                f'<div class="notice error"><strong>The request did not complete.</strong> {safe}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(render_answer(m["content"], m["sources"]), unsafe_allow_html=True)
            if m.get("meta"):
                st.markdown(f'<div class="meta">{html.escape(m["meta"])}</div>', unsafe_allow_html=True)
        cols = st.columns([1.3, 1.3, 3])
        slot = 0
        if m.get("sources"):
            cols[slot].button(
                "Sources shown" if st.session_state.active_id == m["id"] else "Show sources",
                key=f"src_{m['id']}",
                on_click=cb_active,
                args=(m["id"],),
                disabled=st.session_state.active_id == m["id"],
                use_container_width=True,
            )
            slot += 1
        if is_last:
            cols[slot].button(
                "Try again" if m.get("error") else "Regenerate",
                key=f"regen_{m['id']}",
                on_click=cb_regenerate,
                use_container_width=True,
            )


def render_evidence() -> None:
    with st.container(key="evidence_pane"):
        st.markdown('<div class="pane-title">Evidence</div>', unsafe_allow_html=True)
        active = next((m for m in st.session_state.messages if m["id"] == st.session_state.active_id), None)
        if not active or not active.get("sources"):
            st.markdown(
                '<div class="pane-empty">Passages used for an answer appear here, with the matching words highlighted. '
                "Select Show sources under any answer to review its evidence.</div>",
                unsafe_allow_html=True,
            )
            return
        question = active.get("question", "")
        shorter = question if len(question) < 90 else question[:87] + "..."
        parts = [f'<div class="pane-sub">Passages retrieved for: {html.escape(shorter)}. Bars show relevance relative to the best match.</div>']
        cited = set(active.get("cited", []))
        for s in active["sources"]:
            is_cited = s["n"] in cited
            parts.append(
                f'<div class="src{" cited" if is_cited else ""}">'
                f'<div class="src-head"><span class="src-n">{s["n"]}</span>'
                f'<span class="src-doc">{html.escape(s["doc"])}</span>'
                f'<span class="src-loc">{html.escape(s["loc"])}</span></div>'
                f'<div class="bar"><span style="width:{int(s["strength"] * 100)}%"></span></div>'
                f'<div class="src-text">{highlight(s["text"], active.get("query", ""))}</div>'
                f'<div class="src-foot">{"Cited in the answer" if is_cited else "Retrieved, not cited"}</div>'
                "</div>"
            )
        st.markdown("".join(parts), unsafe_allow_html=True)


def export_markdown() -> str:
    lines = ["# Folio conversation", ""]
    for m in st.session_state.messages:
        if m.get("error"):
            continue
        if m["role"] == "user":
            lines += [f"## {m['content']}", ""]
        else:
            lines += [m["content"], ""]
            if m.get("sources"):
                lines.append("Sources:")
                for s in m["sources"]:
                    lines.append(f"- [{s['n']}] {s['doc']}, {s['loc']}")
                lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Conversation turn
# --------------------------------------------------------------------------- #


def run_turn(prompt: str, cfg: dict) -> None:
    ss = st.session_state
    client = get_client(cfg["key"])
    history = llm_history()
    ss.messages.append({"id": new_id(), "role": "user", "content": prompt})
    show_question(prompt)

    aid = new_id()
    has_docs = bool(kb()["chunks"])
    started = time.perf_counter()
    answer, sources, standalone, error = "", [], prompt, None

    with st.container(key=f"answer_{aid}"):
        status = st.status("Working", expanded=True)
        body = st.empty()
        try:
            if has_docs:
                if cfg["rewrite"] and history:
                    status.update(label="Interpreting the follow-up question")
                    standalone = rewrite_question(client, history, prompt, cfg["model"])
                    if standalone.strip().lower() != prompt.strip().lower():
                        status.write(f"Searching for: {standalone}")
                status.update(label="Searching the knowledge base")
                sources = retrieve(standalone, cfg["mode"], cfg["top_k"])
                status.write(f"Found {len(sources)} relevant passage{'s' if len(sources) != 1 else ''}")

            if has_docs and not sources and cfg["strict"]:
                answer = NO_MATCH_MESSAGE
                body.markdown(answer)
            else:
                status.update(label="Writing the answer")
                messages = build_messages(history, prompt, sources, cfg, has_docs)
                for piece in stream_answer(client, messages, cfg):
                    answer += piece
                    body.markdown(render_answer(answer, sources) + '<span class="caret"></span>', unsafe_allow_html=True)
                if not answer.strip():
                    raise RuntimeError(
                        "The model returned no text. Raise the maximum answer length or lower the reasoning effort in Settings."
                    )
                body.markdown(render_answer(answer, sources), unsafe_allow_html=True)
            status.update(label="Done", state="complete", expanded=False)
        except Exception as exc:
            error = f"{str(exc)[:400]} Check the API key and model in the sidebar, then try again."
            status.update(label="Stopped", state="error", expanded=False)

    if error:
        ss.messages.append({"id": aid, "role": "assistant", "content": error, "error": True, "sources": []})
    else:
        valid = {s["n"] for s in sources}
        cited = sorted({int(x) for m in CITE_RE.finditer(answer) for x in re.split(r"\s*,\s*", m.group(1))} & valid)
        elapsed = time.perf_counter() - started
        name = MODELS.get(cfg["model"], cfg["model"])
        meta = f"{name} answered in {elapsed:.1f} s"
        if sources:
            meta += f" using {len(sources)} passage{'s' if len(sources) != 1 else ''}"
        ss.messages.append(
            {
                "id": aid,
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "cited": cited,
                "query": standalone,
                "question": prompt,
                "meta": meta,
            }
        )
        if sources:
            ss.active_id = aid
    st.rerun()


# --------------------------------------------------------------------------- #
# Configuration (settings live on the Settings page but must survive page changes)
# --------------------------------------------------------------------------- #

SETTING_KEYS = (
    "typed_key", "mode", "top_k", "chunk_size", "chunk_overlap", "rewrite",
    "model_choice", "model_custom", "strict", "temperature", "max_tokens", "effort",
)
NAV_ITEMS = (
    ("Home", ":material/home:"),
    ("Chat", ":material/search:"),
    ("My Documents", ":material/bookmark:"),
    ("Settings", ":material/settings:"),
)


def keep_settings_alive() -> None:
    """Streamlit drops widget state when a widget is not drawn on the current page. Re-assigning keeps it."""
    ss = st.session_state
    for k in SETTING_KEYS:
        if k in ss:
            ss[k] = ss[k]


def search_modes() -> list[str]:
    return ["Keyword"] + (["Semantic", "Hybrid"] if SEMANTIC_AVAILABLE else [])


def get_config() -> dict:
    ss = st.session_state
    key, origin = resolve_api_key()
    modes = search_modes()
    mode = ss.get("mode")
    if mode not in modes:
        mode = "Hybrid" if "Hybrid" in modes else "Keyword"
    custom = (ss.get("model_custom") or "").strip()
    model = custom or ss.get("model_choice", DEFAULT_MODEL)
    return {
        "key": key,
        "origin": origin,
        "mode": mode,
        "top_k": ss.get("top_k", 5),
        "rewrite": ss.get("rewrite", True),
        "model": model,
        "strict": ss.get("strict", True),
        "temperature": ss.get("temperature", 0.2),
        "max_tokens": ss.get("max_tokens", 2048),
        "effort": ss.get("effort", "medium") if "gpt-oss" in model else "medium",
    }


def cb_nav(page: str) -> None:
    st.session_state.page = page


def cb_goto_key() -> None:
    st.session_state.page = "Settings"
    st.session_state.focus_key = True


def focus_api_key() -> None:
    """Scroll the Groq API key field into view and focus it (runs once, right after the badge is clicked)."""
    script = (
        "<script>const go=(n)=>{const el=window.parent.document.querySelector('input[aria-label=\"Groq API key\"]');"
        "if(el){el.scrollIntoView({behavior:'smooth',block:'center'});el.focus({preventScroll:true});}"
        "else if(n>0){setTimeout(()=>go(n-1),150);}};go(20);</script>"
    )
    with st.container(key="focus_helper"):
        if hasattr(st, "iframe"):  # newer Streamlit
            st.iframe(script, height=1)
        else:
            import streamlit.components.v1 as components

            components.html(script, height=0)


def fmt_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


# --------------------------------------------------------------------------- #
# Shared chrome
# --------------------------------------------------------------------------- #


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="side-brand">' + LOGO_SVG + '<div class="side-name">Folio</div>'
            '<div class="side-tag">Your AI Document<br>Companion \u2728</div></div><div class="side-rule"></div>',
            unsafe_allow_html=True,
        )
        with st.container(key="nav"):
            for name, icon in NAV_ITEMS:
                st.button(
                    name,
                    key=f"nav_{name}",
                    icon=icon,
                    type="primary" if st.session_state.page == name else "secondary",
                    use_container_width=True,
                    on_click=cb_nav,
                    args=(name,),
                )
        st.markdown(SIDE_DECOR, unsafe_allow_html=True)


def page_header(cfg: dict) -> bool:
    """Status pill, one-off messages and the success animation. Returns True when the success banner is shown."""
    ss = st.session_state
    if cfg["key"]:
        pill = '<span class="status-pill"><span class="dot"></span>Online</span>'
        st.markdown(f'<div class="status-row">{pill}</div>', unsafe_allow_html=True)
    elif ss.page == "Home":
        with st.container(key="status_badge"):
            st.button("API key needed", key="badge_key", on_click=cb_goto_key,
                      help="Open Settings and enter your Groq API key")

    for level, message in ss.flash:
        (st.error if level == "error" else st.info)(message)
    ss.flash = []

    celebration = ss.pop("celebrate", None)
    if not celebration:
        return False
    title, sub = celebration
    sparks = "".join(f'<span class="spark s{i}"></span>' for i in range(1, 7))
    st.markdown(
        '<div class="celebrate">' + sparks +
        '<svg viewBox="0 0 56 56" aria-hidden="true">'
        '<circle class="check-circle" cx="28" cy="28" r="24" fill="#EAF2E6" stroke="#7F9A72" stroke-width="3" transform="rotate(-90 28 28)"/>'
        '<path class="check-mark" d="M17 29 l8 8 l15 -17" fill="none" stroke="#5F7F52" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg><div><div class="celebrate-title">{html.escape(title)}</div>'
        f'<div class="celebrate-sub">{html.escape(sub)}</div></div></div>',
        unsafe_allow_html=True,
    )
    if ss.page != "Chat":
        st.button("Start chatting", key="celebrate_chat", type="primary", on_click=cb_nav, args=("Chat",))
    return True


def key_notice(settings_button: bool = False) -> None:
    with st.container(key="key_notice"):
        st.markdown(
            '<div class="notice info">Add your Groq API key in Settings to start asking questions.</div>',
            unsafe_allow_html=True,
        )
        if settings_button:
            st.button("Open Settings", key="notice_settings", on_click=cb_nav, args=("Settings",))


# --------------------------------------------------------------------------- #
# Home (upload)
# --------------------------------------------------------------------------- #


def page_home(cfg: dict) -> None:
    celebrating = page_header(cfg)
    st.markdown(HOME_HERO, unsafe_allow_html=True)
    with st.container(key="upload_card"):
        left, right = st.columns([1.1, 1], gap="small", vertical_alignment="center")
        with left:
            st.markdown(ROBOT_SVG, unsafe_allow_html=True)
        with right:
            st.markdown(DROP_COPY, unsafe_allow_html=True)
            files = st.file_uploader(
                "Add documents",
                type=FILE_TYPES,
                accept_multiple_files=True,
                key=f"uploader_{st.session_state.uploader_nonce}",
                label_visibility="collapsed",
            )
            st.markdown(DROP_FORMATS, unsafe_allow_html=True)

    store = kb()
    if files:
        with st.container(key="process_row"):
            _, mid, _ = st.columns([1, 1.5, 1])
            label = f"Add {len(files)} file{'s' if len(files) != 1 else ''} to knowledge base"
            if mid.button(label, key="process_btn", type="primary", use_container_width=True):
                with st.spinner("Reading and indexing"):
                    ingest(files)
                st.rerun()
    elif not store["docs"]:
        with st.container(key="home_row"):
            _, mid, _ = st.columns([1, 1.5, 1])
            mid.button("Try a sample document", key="home_sample", on_click=cb_sample, use_container_width=True)
    elif not celebrating:
        with st.container(key="home_row"):
            _, mid, _ = st.columns([1, 1.5, 1])
            n = len(store["docs"])
            mid.button(
                f"Start chatting with {n} document{'s' if n != 1 else ''}",
                key="home_chat", type="primary", on_click=cb_nav, args=("Chat",), use_container_width=True,
            )

    st.markdown(HOME_FOOT, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #


def render_empty_state(cfg: dict) -> None:
    has_docs = bool(kb()["docs"])
    st.markdown(
        '<div class="hero"><h1>Answers you can check</h1>'
        "<p>Add your files, then ask in plain language. Every answer cites the passages it came from, "
        "and you can read those passages beside it.</p>"
        '<p class="hint">Supported files: PDF, Word, text, Markdown and CSV.</p></div>',
        unsafe_allow_html=True,
    )
    if not cfg["key"]:
        return
    if has_docs:
        st.markdown('<div class="try-title">Try asking</div>', unsafe_allow_html=True)
        for i, q in enumerate(STARTER_QUESTIONS):
            st.button(q, key=f"starter_{i}", on_click=cb_pending, args=(q,))
    else:
        st.markdown('<div class="try-title">Start with a document</div>', unsafe_allow_html=True)
        c1, c2, _ = st.columns([1, 1, 1.4])
        c1.button("Add documents", key="empty_add", type="primary", on_click=cb_nav, args=("Home",), use_container_width=True)
        c2.button("Load a sample", key="empty_sample", on_click=cb_sample, use_container_width=True)


def page_chat(cfg: dict) -> None:
    ss = st.session_state
    store = kb()

    placeholder = (
        "Ask a question about your documents" if store["docs"]
        else "Ask anything, or add documents from Home"
    ) if cfg["key"] else "Add your Groq API key in Settings to begin"
    prompt = st.chat_input(placeholder, disabled=not cfg["key"])
    if ss.pending and cfg["key"]:
        prompt = ss.pending
    ss.pending = None

    page_header(cfg)

    pills = [
        f'<span class="pill">{MODELS.get(cfg["model"], cfg["model"])}</span>',
        f'<span class="pill">{len(store["docs"])} document{"s" if len(store["docs"]) != 1 else ""}</span>',
        f'<span class="pill">{len(store["chunks"])} passages indexed</span>',
    ]
    if store["docs"]:
        pills.append(f'<span class="pill">{cfg["mode"] if SEMANTIC_AVAILABLE else "Keyword"} search</span>')
    st.markdown(
        f'<div class="topbar"><div class="topbar-title">Chat with your documents</div><div class="pills">{"".join(pills)}</div></div>',
        unsafe_allow_html=True,
    )

    chat_col, evidence_col = st.columns([7, 4], gap="large")
    with chat_col:
        messages = ss.messages
        if not messages and not prompt:
            render_empty_state(cfg)
        for idx, m in enumerate(messages):
            render_message(m, is_last=(idx == len(messages) - 1))
        if prompt:
            run_turn(prompt, cfg)
    with evidence_col:
        render_evidence()


# --------------------------------------------------------------------------- #
# My Documents
# --------------------------------------------------------------------------- #


def reindex_notice(store: dict) -> None:
    if store["docs"] and store["built_with"] != chunk_params():
        st.caption("Chunk settings changed. Re-index to apply them to existing documents.")
        st.button("Re-index documents", key="reindex_btn", on_click=cb_reindex)


def page_documents(cfg: dict) -> None:
    page_header(cfg)
    store = kb()
    st.markdown(
        '<div class="page-title">My Documents</div>'
        '<div class="page-sub">Everything Folio can search right now. Files stay in this session only.</div>',
        unsafe_allow_html=True,
    )
    if not store["docs"]:
        with st.container(key="empty_docs"):
            st.markdown(
                '<div class="card-title">Your shelf is empty</div>'
                '<div class="page-sub" style="margin-bottom:.8rem">Add a PDF, Word file, text, Markdown or CSV and it will appear here.</div>',
                unsafe_allow_html=True,
            )
            c1, c2, _ = st.columns([1, 1, 1.6])
            c1.button("Add documents", key="docs_add", type="primary", on_click=cb_nav, args=("Home",), use_container_width=True)
            c2.button("Load a sample", key="docs_sample", on_click=cb_sample, use_container_width=True)
        return

    words = sum(d["words"] for d in store["docs"].values())
    st.markdown(
        '<div class="stats">'
        f'<div class="stat"><b>{len(store["docs"])}</b><span>document{"s" if len(store["docs"]) != 1 else ""}</span></div>'
        f'<div class="stat"><b>{len(store["chunks"])}</b><span>passages indexed</span></div>'
        f'<div class="stat"><b>{words:,}</b><span>words</span></div></div>',
        unsafe_allow_html=True,
    )
    for name, doc in store["docs"].items():
        digest = hashlib.md5(name.encode()).hexdigest()[:10]
        ext = (name.rsplit(".", 1)[-1] if "." in name else "file").upper()[:4]
        detail = f'{doc["n_chunks"]} passages, {doc["words"]:,} words, {fmt_size(doc["size"])}'
        if doc.get("n_pages", 1) > 1:
            detail += f', {doc["n_pages"]} pages'
        with st.container(key=f"doc_{digest}"):
            c1, c2 = st.columns([6, 1.3], vertical_alignment="center")
            c1.markdown(
                f'<div class="doc-row"><div class="doc-badge">{html.escape(ext)}</div>'
                f'<div><div class="doc-name">{html.escape(name)}</div><div class="doc-meta">{detail}</div></div></div>',
                unsafe_allow_html=True,
            )
            c2.button("Remove", key="rm_" + digest, on_click=cb_remove_doc, args=(name,), use_container_width=True)
    reindex_notice(store)
    a, b, _ = st.columns([1, 1, 2])
    a.button("Add more files", key="docs_more", type="primary", on_click=cb_nav, args=("Home",), use_container_width=True)
    b.button("Remove all documents", key="docs_clear", on_click=cb_clear_kb, use_container_width=True)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def card_head(title: str, desc: str) -> str:
    return (f'<div class="card-head"><div class="card-title">{title}</div>'
            f'<div class="card-desc">{desc}</div></div>')


def page_settings(cfg: dict) -> None:
    page_header(cfg)
    store = kb()
    st.markdown(
        '<div class="page-title"><span class="settings-marker"></span>Settings</div>'
        '<div class="page-sub">Connect Groq and tune how Folio searches your documents and writes answers.</div>',
        unsafe_allow_html=True,
    )

    # Connection: one compact row
    with st.container(key="set_connection"):
        c0, c1, c2 = st.columns([1, 1.3, 2.2], gap="medium", vertical_alignment="center")
        c0.markdown('<div class="card-title inline">Connection</div>', unsafe_allow_html=True)
        with c1:
            if cfg["key"]:
                where = {"secrets": "Streamlit secrets", "environment": "environment variable", "sidebar": "Settings"}[cfg["origin"]]
                st.markdown(f'<div class="status-line"><span class="dot"></span>Groq connected from {where}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-line"><span class="dot off"></span>Groq API key needed</div>', unsafe_allow_html=True)
        with c2:
            if cfg["origin"] == "sidebar":
                st.text_input("Groq API key", type="password", key="typed_key", placeholder="gsk_...", label_visibility="collapsed")
            else:
                st.caption("The key is supplied by your configuration, so there is nothing to enter here.")

    if st.session_state.pop("focus_key", False):
        focus_api_key()

    # Two equal columns: Retrieval (left) and Model (right)
    with st.container(key="settings_grid"):
        with st.container(key="set_retrieval"):
            st.markdown(card_head("Retrieval Settings", "How Folio finds the right passages."), unsafe_allow_html=True)
            modes = search_modes()
            default_idx = modes.index("Hybrid") if "Hybrid" in modes else 0
            r1a, r1b = st.columns(2, gap="medium")
            r1a.selectbox("Search method", modes, index=default_idx, key="mode")
            r1b.slider("Passages per question", 1, 10, 5, key="top_k")
            if not SEMANTIC_AVAILABLE:
                st.caption("Install sentence-transformers to enable semantic and hybrid search.")
            r2a, r2b = st.columns(2, gap="medium")
            r2a.slider("Passage length (characters)", 300, 2000, 800, step=100, key="chunk_size")
            r2b.slider("Overlap (characters)", 0, 400, 100, step=50, key="chunk_overlap")
            st.toggle("Understand follow-up questions", value=True, key="rewrite",
                      help="Rewrites a follow-up such as 'and the second one?' into a standalone search.")
            reindex_notice(store)

        with st.container(key="set_answers"):
            st.markdown(card_head("Model Settings", "Which model answers and how it writes."), unsafe_allow_html=True)
            m1a, m1b = st.columns(2, gap="medium")
            m1a.selectbox("Model", list(MODELS), format_func=lambda k: MODELS[k], key="model_choice")
            m1b.text_input("Custom model id", key="model_custom", placeholder="Optional")
            m2a, m2b = st.columns(2, gap="medium")
            m2a.slider("Temperature", 0.0, 1.0, 0.2, step=0.1, key="temperature")
            m2b.slider("Maximum answer length (tokens)", 512, 4096, 2048, step=256, key="max_tokens")
            current = (st.session_state.get("model_custom") or "").strip() or st.session_state.get("model_choice", DEFAULT_MODEL)
            m3a, m3b = st.columns(2, gap="medium", vertical_alignment="bottom")
            if "gpt-oss" in current:
                m3a.selectbox("Reasoning effort", ["low", "medium", "high"], index=1, key="effort",
                              help="Lower effort answers faster. Higher effort can help with complex questions.")
                strict_slot = m3b
            else:
                strict_slot = m3a
            strict_slot.toggle("Answer from documents only", value=True, key="strict",
                               help="When on, Folio declines to answer if the documents do not cover the question.")

    # Session: label on the left, three equal buttons on one row
    with st.container(key="set_session"):
        s0, s1, s2, s3 = st.columns([1.9, 1, 1, 1], gap="small", vertical_alignment="center")
        s0.markdown(
            '<div class="card-title inline">Session</div>'
            '<div class="card-desc">Export or reset this conversation and your documents.</div>',
            unsafe_allow_html=True,
        )
        s1.download_button(
            "Export conversation",
            data=export_markdown(),
            file_name="folio-conversation.md",
            mime="text/markdown",
            disabled=not st.session_state.messages,
            use_container_width=True,
        )
        s2.button("Clear conversation", key="btn_clear_chat", on_click=cb_clear_chat,
                  disabled=not st.session_state.messages, use_container_width=True)
        s3.button("Remove all documents", key="btn_clear_kb", on_click=cb_clear_kb,
                  disabled=not store["docs"], use_container_width=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

PAGES = {
    "Home": page_home,
    "Chat": page_chat,
    "My Documents": page_documents,
    "Settings": page_settings,
}


def main() -> None:
    version = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
    if version < (1, 40):
        st.error("Folio needs Streamlit 1.40 or newer. Upgrade with: pip install -U streamlit")
        st.stop()

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    init_state()
    keep_settings_alive()
    cfg = get_config()
    render_sidebar()
    PAGES.get(st.session_state.page, page_home)(cfg)


main()

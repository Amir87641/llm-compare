import html
import os
import re
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Support Streamlit Secrets (used when the app is deployed) as well as a local .env file.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and not os.getenv(_k):
            os.environ[_k] = _v
except Exception:
    pass

from providers import active_providers, run_all, run_provider, summary_hint  # noqa: E402

MAX_PROMPT_CHARS = 4000
COOLDOWN_SECONDS = 4  # minimum gap between two submits, protects free-tier quotas

BRAND = {  # accent colour per provider: colour tells you which model a card belongs to
    "ChatGPT": "#10A37F",
    "Claude": "#C96442",
    "Gemini": "#4285F4",
    "Groq": "#F55036",
    "OpenRouter": "#6467F2",
}


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_css():
    per_card = "\n".join(
        f".st-key-card_{slug(n)} {{ border-top: 4px solid {c} !important; }}" for n, c in BRAND.items()
    )
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Sora:wght@600;700&family=JetBrains+Mono:wght@500&display=swap');

html, body, [class*="st-"], .stApp {{ font-family: 'Manrope', sans-serif; }}
.stApp {{ background: #EEF1F7; color: #16213E; }}
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], .stDeployButton {{ display: none !important; }}
.block-container {{ max-width: 1240px; padding: 2.6rem 2rem 4rem; }}

/* Header */
.app-title {{ font-family: 'Sora', sans-serif; font-weight: 700; font-size: 2.3rem; letter-spacing: -0.03em;
              color: #16213E; margin: 0 0 .35rem; line-height: 1.15; }}
.app-sub {{ color: #5B6785; font-size: 1.02rem; margin: 0 0 1.6rem; max-width: 60ch; }}

/* Prompt card */
.st-key-prompt_card {{ background: #FFFFFF; border: 1px solid #DCE2EE; border-radius: 16px; padding: 1.4rem 1.5rem 1.5rem;
                       box-shadow: 0 1px 2px rgba(22,33,62,.04); }}
.st-key-prompt_card label p {{ font-weight: 600; color: #16213E; font-size: .95rem; }}
.stTextArea textarea {{ background: #F7F9FC !important; border: 1px solid #D3DAE8 !important; border-radius: 12px !important;
                        color: #16213E !important; font-size: 1rem; padding: .9rem 1rem; }}
.stTextArea textarea:focus {{ border-color: #16213E !important; box-shadow: 0 0 0 3px rgba(22,33,62,.12) !important; }}
.stTextArea textarea::placeholder {{ color: #8A94AE; }}

/* Submit button */
.stButton > button {{ background: #16213E; color: #FFFFFF; border: 0; border-radius: 10px; padding: .65rem 1.7rem;
                      font-weight: 600; font-size: 1rem; transition: background .15s ease; }}
.stButton > button:hover {{ background: #2A3A66; color: #FFFFFF; }}
.stButton > button:focus-visible {{ outline: 3px solid #9DB4FF; outline-offset: 2px; }}

/* Ready chips */
.chips {{ display: flex; flex-wrap: wrap; gap: .5rem; margin: 1rem 0 0; align-items: center; }}
.chips .lead {{ color: #5B6785; font-size: .88rem; margin-right: .25rem; }}
.chip {{ display: inline-flex; align-items: center; gap: .45rem; background: #F1F4FA; border: 1px solid #DCE2EE;
         border-radius: 999px; padding: .28rem .8rem; font-size: .86rem; font-weight: 600; color: #16213E; }}
.dot {{ width: .6rem; height: .6rem; border-radius: 50%; display: inline-block; }}

/* Submitted prompt echo */
.asked {{ margin: 2rem 0 1rem; padding: .2rem 0 .2rem 1rem; border-left: 3px solid #16213E; color: #16213E; }}
.asked small {{ display: block; color: #5B6785; font-size: .82rem; margin-bottom: .15rem; }}
.asked span {{ font-weight: 600; font-size: 1.05rem; }}

/* Result cards */
[class*="st-key-card_"] {{ background: #FFFFFF; border: 1px solid #DCE2EE; border-radius: 16px; padding: 1.2rem 1.35rem 1.1rem;
                           box-shadow: 0 1px 2px rgba(22,33,62,.04); }}
{per_card}
.card-head {{ display: flex; align-items: center; gap: .55rem; margin-bottom: .55rem; }}
.card-head .prov {{ font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.25rem; letter-spacing: -0.01em; color: #16213E; }}
.model-pill {{ display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: .76rem; color: #3B4768;
               background: #EEF1F7; border-radius: 6px; padding: .22rem .55rem; margin-bottom: .9rem; word-break: break-all; }}
[class*="st-key-card_"] [data-testid="stMarkdownContainer"] p,
[class*="st-key-card_"] [data-testid="stMarkdownContainer"] li {{ color: #1F2A48; line-height: 1.65; font-size: .98rem; }}
[class*="st-key-card_"] h1, [class*="st-key-card_"] h2, [class*="st-key-card_"] h3 {{ font-family: 'Sora', sans-serif; letter-spacing: -0.01em; color: #16213E; }}
.stats {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem; padding-top: .9rem; border-top: 1px solid #E5E9F2; }}
.stat {{ font-size: .8rem; color: #5B6785; background: #F4F6FB; border-radius: 8px; padding: .25rem .6rem; }}
.stat b {{ color: #16213E; font-weight: 700; }}

@media (max-width: 700px) {{ .block-container {{ padding: 1.5rem 1rem 3rem; }} .app-title {{ font-size: 1.8rem; }} }}
</style>
"""



EXTRA_CSS = '''
<style>
.errbox { background:#FFF4F2; border:1px solid #F5C9C0; border-radius:12px; padding:.85rem 1rem; color:#7A271A;
          font-size:.95rem; line-height:1.55; margin-bottom:.6rem; }
.errbox b { display:block; color:#5C1D13; margin-bottom:.2rem; }
.stat.warn { background:#FFF6E5; color:#7A5200; }
[class*="st-key-card_"] .stButton > button { background:#FFFFFF; color:#16213E; border:1px solid #C9D1E3;
          padding:.4rem 1.1rem; font-size:.9rem; }
[class*="st-key-card_"] .stButton > button:hover { background:#F1F4FA; color:#16213E; }
[class*="st-key-card_"] [data-testid="stExpander"] { border:1px solid #E5E9F2; border-radius:10px; background:#FAFBFD; }
[class*="st-key-card_"] [data-testid="stExpander"] summary p { font-size:.85rem; color:#5B6785; }

/* keep Streamlit's own icon font (the custom body font was breaking the expander arrow) */
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }

/* long answers: keep headings in proportion to the card */
[class*="st-key-card_"] h1 { font-size: 1.35rem !important; margin: 1.1rem 0 .4rem; padding: 0; }
[class*="st-key-card_"] h2 { font-size: 1.15rem !important; margin: 1rem 0 .35rem; padding: 0; }
[class*="st-key-card_"] h3, [class*="st-key-card_"] h4 { font-size: 1rem !important; margin: .9rem 0 .3rem; padding: 0; }

/* technical details: wrap long lines instead of hiding them */
[data-testid="stCode"] pre, [data-testid="stCode"] code { white-space: pre-wrap !important; word-break: break-word; font-size: .8rem !important; }
</style>
'''


st.set_page_config(page_title="Multi-LLM Comparison", page_icon="⚖️", layout="wide")
st.markdown(build_css(), unsafe_allow_html=True)
st.markdown(EXTRA_CSS, unsafe_allow_html=True)

st.markdown('<h1 class="app-title">Multi-LLM Comparison</h1>', unsafe_allow_html=True)
st.markdown('<p class="app-sub">Write one prompt and read the answers from every connected model side by side.</p>',
            unsafe_allow_html=True)

active = active_providers()

with st.container(key="prompt_card"):
    prompt = st.text_area("Your prompt", height=110, max_chars=MAX_PROMPT_CHARS,
                          placeholder="e.g. Explain overfitting in simple words")
    submitted = st.button("Submit", type="primary")
    if active:
        chips = "".join(
            f'<span class="chip"><span class="dot" style="background:{BRAND.get(n, "#16213E")}"></span>{html.escape(n)}</span>'
            for n in active
        )
        st.markdown(f'<div class="chips"><span class="lead">Ready:</span>{chips}</div>', unsafe_allow_html=True)

if submitted:
    now = time.time()
    wait = COOLDOWN_SECONDS - (now - st.session_state.get("last_submit", 0))
    if not active:
        st.error("No API keys found. Add at least one key to the .env file (or Secrets) and restart the app.")
    elif not prompt.strip():
        st.error("Enter a prompt to compare.")
    elif wait > 0:
        st.warning(f"Please wait {int(wait) + 1} more seconds before submitting again.")
    else:
        st.session_state["last_submit"] = now
        with st.spinner(f"Asking {len(active)} model{'s' if len(active) > 1 else ''}..."):
            st.session_state["results"] = run_all(prompt.strip(), active)
        st.session_state["asked"] = prompt.strip()

results = st.session_state.get("results")
if results:
    st.markdown(
        f'<div class="asked"><small>Prompt</small><span>{html.escape(st.session_state.get("asked", ""))}</span></div>',
        unsafe_allow_html=True,
    )
    hint = summary_hint(results)
    if hint:
        st.warning(hint)

    per_row = {1: 1, 2: 2, 3: 3, 4: 2}.get(len(results), 3)
    for i in range(0, len(results), per_row):
        cols = st.columns(per_row, gap="medium")
        for j, (col, r) in enumerate(zip(cols, results[i:i + per_row])):
            with col:
                with st.container(border=True, key=f"card_{slug(r.name)}"):
                    color = BRAND.get(r.name, "#16213E")
                    st.markdown(
                        f'<div class="card-head"><span class="dot" style="background:{color}"></span>'
                        f'<span class="prov">{html.escape(r.name)}</span></div>',
                        unsafe_allow_html=True,
                    )
                    if r.ok:
                        st.markdown(f'<span class="model-pill">{html.escape(r.model)}</span>', unsafe_allow_html=True)
                        st.markdown(r.text)
                        extra = ""
                        if r.cached:
                            extra += '<span class="stat warn">Cached answer</span>'
                        elif r.attempts > 1:
                            extra += f'<span class="stat warn">Succeeded after <b>{r.attempts}</b> attempts</span>'
                        st.markdown(
                            f'<div class="stats"><span class="stat">Time <b>{r.seconds:.2f}s</b></span>'
                            f'<span class="stat">Input <b>{r.tokens_in}</b> tokens</span>'
                            f'<span class="stat">Output <b>{r.tokens_out}</b> tokens</span>{extra}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="errbox"><b>{html.escape(r.error_title)}</b>{html.escape(r.error_message)}</div>',
                            unsafe_allow_html=True,
                        )
                        if r.detail:
                            with st.expander("Technical details"):
                                st.code(r.detail, language=None)
                        if st.button("Retry", key=f"retry_{slug(r.name)}"):
                            with st.spinner(f"Retrying {r.name}..."):
                                st.session_state["results"][i + j] = run_provider(
                                    r.name, st.session_state["asked"], use_cache=False)
                            st.rerun()

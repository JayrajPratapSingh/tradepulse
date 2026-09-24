"""Custom CSS for the dashboard. Streamlit's default look is fine but plain
— this adds a modern font, smooth hover/transition motion, and a hand-built
"pick card" component (raw HTML, not st.container(border=True)) so the
card's exact markup and styling is ours to control rather than depending on
Streamlit's internal, version-fragile emotion-generated class names.
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="st-emotion-cache"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Gentle fade-in on load/rerun so a refresh doesn't feel like a hard flash */
[data-testid="stMainBlockContainer"] {
    animation: tp-fade-in 0.45s ease;
}
@keyframes tp-fade-in {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Gradient page title */
[data-testid="stMainBlockContainer"] h1 {
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 60%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
}

/* Buttons: smooth lift + glow on hover */
[data-testid^="stBaseButton"] {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease, border-color 0.2s ease !important;
}
[data-testid^="stBaseButton"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(96, 165, 250, 0.25);
    border-color: rgba(96, 165, 250, 0.5) !important;
}

/* Expanders: rounded, subtle hover highlight */
[data-testid="stExpander"] {
    border-radius: 12px !important;
    overflow: hidden;
    transition: border-color 0.2s ease;
}
[data-testid="stExpander"]:hover {
    border-color: rgba(255, 255, 255, 0.2) !important;
}

/* Tabs: smoother underline transition */
[data-testid="stTabs"] [data-baseweb="tab"] {
    transition: color 0.2s ease;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    transition: left 0.25s ease, width 0.25s ease !important;
}

/* DataFrames: rounded corners to match the rest of the UI */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* --- Pick cards (custom markup, see render_pick_card) --- */
.tp-card {
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 14px;
    background: linear-gradient(155deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
    border: 1px solid rgba(255,255,255,0.09);
    box-shadow: 0 4px 18px rgba(0,0,0,0.18);
    transition: transform 0.2s ease, box-shadow 0.25s ease, border-color 0.2s ease;
}
.tp-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 36px rgba(0,0,0,0.3);
    border-color: rgba(255,255,255,0.22);
}
.tp-card--call { border-left: 4px solid #34d399; }
.tp-card--put { border-left: 4px solid #f87171; }

.tp-card__symbol {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.65;
    margin-bottom: 6px;
}
.tp-card__bias {
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    margin-bottom: 4px;
}
.tp-card--call .tp-card__bias { color: #34d399; }
.tp-card--put .tp-card__bias { color: #f87171; }

.tp-card__direction {
    font-size: 0.8rem;
    opacity: 0.55;
    margin-bottom: 14px;
}

.tp-card__bar-track {
    height: 8px;
    border-radius: 4px;
    background: rgba(255,255,255,0.08);
    overflow: hidden;
    margin-bottom: 8px;
}
.tp-card__bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.7s cubic-bezier(0.22, 1, 0.36, 1);
}
.tp-card--call .tp-card__bar-fill { background: linear-gradient(90deg, #10b981, #34d399); }
.tp-card--put .tp-card__bar-fill { background: linear-gradient(90deg, #ef4444, #f87171); }

.tp-card__confidence {
    font-size: 0.85rem;
    font-weight: 600;
    opacity: 0.85;
    margin-bottom: 12px;
}

.tp-card__risk {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    background: rgba(255,255,255,0.06);
    letter-spacing: 0.03em;
}

/* --- Summary strip above Top Picks --- */
.tp-summary {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin: 4px 0 22px 0;
}
.tp-summary__chip {
    flex: 1;
    min-width: 130px;
    border-radius: 14px;
    padding: 14px 18px;
    background: linear-gradient(155deg, rgba(255,255,255,0.045), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.08);
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.tp-summary__chip:hover {
    transform: translateY(-2px);
    border-color: rgba(255,255,255,0.18);
}
.tp-summary__value {
    font-size: 1.5rem;
    font-weight: 800;
    letter-spacing: -0.01em;
}
.tp-summary__label {
    font-size: 0.72rem;
    opacity: 0.6;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 2px;
}
</style>
"""

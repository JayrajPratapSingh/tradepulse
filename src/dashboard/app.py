"""tradepulse dashboard — Streamlit web UI showing today's top picks and the
full scan for crypto + NSE stocks. This is a VIEW on the exact same
pipeline daily_run.py uses (same scan()/scan_stocks(), same ML models, same
quality gate, same risk gate) — not a separate prediction path, so what you
see here always matches what Telegram already sends. Works on a phone
browser too (no native app needed for a single-user personal tool).

Run: venv/Scripts/streamlit run src/dashboard/app.py
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from scanner.scan import scan
from stocks.scan_stocks import scan_stocks
from reporting.top_picks import top_picks
from dashboard.i18n import t
from dashboard.styles import CSS
from dashboard.detail import build_detail

st.set_page_config(page_title="tradepulse", page_icon="📈", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

# Scanning hits several live APIs (Binance, yfinance x15, Fear & Greed, funding
# rate x15, news RSS) — slow enough that re-running on every click/rerun
# would be a bad experience. Cache and let the sidebar button force a refresh.
CACHE_TTL = 1800  # 30 minutes


@st.cache_data(ttl=CACHE_TTL, show_spinner="Scanning crypto (Binance, Fear & Greed, funding rate, news)...")
def get_crypto_scan() -> pd.DataFrame:
    return scan()


@st.cache_data(ttl=CACHE_TTL, show_spinner="Scanning NSE stocks (Yahoo Finance)...")
def get_stock_scan() -> pd.DataFrame:
    return scan_stocks()


RISK_EMOJI = {"HIGH": "🔴", "NORMAL": "🟡", "LOW": "🟢", "UNKNOWN": "⚪"}


@st.dialog("Pick Details")
def show_detail_dialog(row: pd.Series, lang: str) -> None:
    modifier = "call" if row["option_bias"] == "CALL" else "put"
    color = "#34d399" if modifier == "call" else "#f87171"
    st.markdown(
        f"### {row['symbol']} — <span style='color:{color}'>{row['option_bias']}</span> "
        f"({row['confidence']:.0%})",
        unsafe_allow_html=True,
    )

    detail = build_detail(row, lang)

    st.markdown(f"**{t(lang, 'detail_track_record_header')}**")
    st.caption(detail["track_record"])

    st.markdown(f"**{t(lang, 'detail_good_header')}**")
    for line in detail["good"]:
        st.markdown(f"- {line}")

    st.markdown(f"**{t(lang, 'detail_warnings_header')}**")
    for line in detail["warnings"]:
        st.markdown(f"- ⚠️ {line}")

    st.markdown(f"**{t(lang, 'detail_timing_header')}**")
    for line in detail["timing"]:
        st.markdown(f"- {line}")


def render_pick_card(row: pd.Series, col, lang: str) -> None:
    modifier = "call" if row["option_bias"] == "CALL" else "put"
    direction_text = t(lang, "direction_label", d=row["direction"])
    confidence_text = t(lang, "confidence_label", c=row["confidence"])
    risk_emoji = RISK_EMOJI.get(row["risk_level"], "⚪")

    with col:
        st.markdown(
            f"""
            <div class="tp-card tp-card--{modifier}">
                <div class="tp-card__symbol">{row['symbol']}</div>
                <div class="tp-card__bias">{row['option_bias']}</div>
                <div class="tp-card__direction">{direction_text}</div>
                <div class="tp-card__bar-track">
                    <div class="tp-card__bar-fill" style="width:{row['confidence']*100:.0f}%"></div>
                </div>
                <div class="tp-card__confidence">{confidence_text}</div>
                <div class="tp-card__risk">{risk_emoji} {row['risk_level']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(t(lang, "details_button"), key=f"details_{row['symbol']}_{modifier}", use_container_width=True):
            show_detail_dialog(row, lang)


def render_summary_strip(all_picks: pd.DataFrame, lang: str) -> None:
    total = len(all_picks)
    avg_conf = all_picks["confidence"].mean()
    calls = int((all_picks["option_bias"] == "CALL").sum())
    puts = int((all_picks["option_bias"] == "PUT").sum())

    st.markdown(
        f"""
        <div class="tp-summary">
            <div class="tp-summary__chip">
                <div class="tp-summary__value">{total}</div>
                <div class="tp-summary__label">{t(lang, "summary_total")}</div>
            </div>
            <div class="tp-summary__chip">
                <div class="tp-summary__value">{avg_conf:.0%}</div>
                <div class="tp-summary__label">{t(lang, "summary_avg_conf")}</div>
            </div>
            <div class="tp-summary__chip">
                <div class="tp-summary__value" style="color:#34d399">{calls}</div>
                <div class="tp-summary__label">{t(lang, "summary_calls")}</div>
            </div>
            <div class="tp-summary__chip">
                <div class="tp-summary__value" style="color:#f87171">{puts}</div>
                <div class="tp-summary__label">{t(lang, "summary_puts")}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    if "lang" not in st.session_state:
        st.session_state.lang = "en"

    with st.sidebar:
        st.header("tradepulse")
        choice = st.radio(
            "Language / Bhasha", ["English", "Hinglish"],
            index=0 if st.session_state.lang == "en" else 1,
            horizontal=True,
        )
        st.session_state.lang = "en" if choice == "English" else "hi"
        lang = st.session_state.lang

        if st.button(t(lang, "refresh"), use_container_width=True):
            get_crypto_scan.clear()
            get_stock_scan.clear()
            st.rerun()
        st.caption(t(lang, "cache_caption", mins=CACHE_TTL // 60))

    lang = st.session_state.lang

    st.title("📈 tradepulse")
    st.caption(t(lang, "caption"))

    crypto_df = get_crypto_scan()
    stock_df = get_stock_scan()

    st.caption(t(lang, "last_loaded", ts=f"{datetime.now():%Y-%m-%d %H:%M}"))

    st.header(t(lang, "top_picks_header"))
    pick_frames = []
    if not crypto_df.empty:
        picks = top_picks(crypto_df, n=5)
        if not picks.empty:
            pick_frames.append(picks.assign(market="Crypto"))
    if not stock_df.empty:
        picks = top_picks(stock_df, n=5)
        if not picks.empty:
            pick_frames.append(picks.assign(market="NSE Stock"))

    all_picks = pd.concat(pick_frames, ignore_index=True) if pick_frames else pd.DataFrame()

    if all_picks.empty:
        st.info(t(lang, "no_picks"))
    else:
        all_picks = all_picks.sort_values("confidence", ascending=False).head(6)
        render_summary_strip(all_picks, lang)
        cols = st.columns(min(len(all_picks), 4))
        for i, (_, row) in enumerate(all_picks.iterrows()):
            render_pick_card(row, cols[i % len(cols)], lang)

    with st.expander(t(lang, "expander1_title")):
        st.markdown(t(lang, "expander1_body"))

    with st.expander(t(lang, "expander2_title")):
        st.markdown(t(lang, "expander2_body"))

    st.divider()
    tab1, tab2 = st.tabs([t(lang, "tab1"), t(lang, "tab2")])
    with tab1:
        if crypto_df.empty:
            st.write(t(lang, "no_data"))
        else:
            st.dataframe(
                crypto_df.sort_values("rsi_14")[
                    ["symbol", "close", "rsi_14", "trend", "risk_level", "ml_verdict", "news_count", "news_sentiment"]
                ],
                use_container_width=True,
                hide_index=True,
            )
    with tab2:
        if stock_df.empty:
            st.write(t(lang, "no_data"))
        else:
            st.dataframe(
                stock_df.sort_values("rsi_14")[
                    ["symbol", "close", "rsi_14", "trend", "risk_level", "ml_verdict"]
                ],
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()

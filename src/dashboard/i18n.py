"""English / Hinglish text for the dashboard. Short technical labels
(Direction, confidence, risk, CALL/PUT) stay in English in both modes —
that's how the terms actually got used throughout this project's own
Hinglish conversations, translating them would make them LESS recognizable,
not more. Only the explanatory prose switches.
"""

STRINGS = {
    "en": {
        "caption": (
            "Personal signal scanner — crypto (Binance) + NSE stocks (Yahoo Finance). "
            "Every pick already passed two gates: the model beat its own honest "
            "backtested baseline, AND today's volatility isn't abnormally high for "
            "that specific symbol. Not financial advice — see README for full caveats."
        ),
        "refresh": "🔄 Refresh now",
        "cache_caption": "Cache: {mins} min",
        "last_loaded": "Last loaded: {ts}",
        "top_picks_header": "Today's Top Picks",
        "no_picks": (
            "No actionable, risk-safe picks right now — every model is either "
            "unreliable, unsure today, or today's volatility is too high. Sitting "
            "out is the correct move on a day like this, not forcing a trade."
        ),
        "direction_label": "Direction: {d}",
        "confidence_label": "{c:.0%} confidence",
        "expander1_title": "What do 'confidence', 'risk', and 'CALL/PUT' mean?",
        "expander1_body": (
            "- **Confidence**: how sure the model is about the direction it called "
            "(70% confidence DOWN = model estimates a 70% chance price falls). Only "
            "models that beat their own honest backtested accuracy against a "
            "coin-flip baseline are shown at all — see README's 'Honest results'.\n"
            "- **Risk**: today's volatility (ATR%) vs. that symbol's own last 90 "
            "days. HIGH means today is unusually choppy for THIS symbol "
            "specifically — the pick is suppressed even if the model is confident.\n"
            "- **CALL / PUT**: UP maps to a Call bias, DOWN to a Put bias — but this "
            "system predicts DIRECTION only, not magnitude or timing, both of which "
            "matter a lot for options (premium decay, strike, expiry). Treat this "
            "as a directional lean, not a ready-made options trade."
        ),
        "expander2_title": "What time period is this signal FOR? (when to enter/exit)",
        "expander2_body": (
            "- **This is a next-day signal, not intraday.** The model predicts "
            "*tomorrow's close vs. today's close* — it was tested and validated on "
            "daily bars, not on minute/hour bars. A rigorous intraday attempt "
            "(15m/1h/4h, with a confidence-threshold fix and full walk-forward "
            "validation across multiple symbols and time windows) found no real "
            "edge — see README's 'Honest results' for the full negative finding. "
            "Don't use this signal for same-day intraday trades.\n"
            "- **How to act on it**: enter around when you see the signal (today), "
            "hold overnight, review again tomorrow when the next signal comes in.\n"
            "- **NSE stocks — weekend gap risk**: if a signal shows up on a Friday, "
            "'tomorrow' means the next trading session — **Monday**, not Saturday. "
            "That's a 3-day hold, not 1, with the market closed the whole time in "
            "between. Any news/event over the weekend can gap the stock open on "
            "Monday in either direction — this system does NOT model that gap risk "
            "specifically, so treat Friday stock signals with extra caution.\n"
            "- **Crypto doesn't have this problem** — the market trades 24/7, so "
            "'tomorrow' is always a clean ~24 hours from now, no weekend gap."
        ),
        "tab1": "Crypto — full scan",
        "tab2": "NSE Stocks — full scan",
        "no_data": "No data.",
        "summary_total": "Actionable Picks",
        "summary_avg_conf": "Avg Confidence",
        "summary_calls": "CALL bias",
        "summary_puts": "PUT bias",
        "details_button": "🔍 Details",
        "detail_dialog_title": "Pick Details",
        "detail_good_header": "Why this pick",
        "detail_warnings_header": "Risks & warnings",
        "detail_timing_header": "When to enter / exit",
        "detail_track_record_header": "Model's honest track record",
    },
    "hi": {
        "caption": (
            "Personal signal scanner — crypto (Binance) + NSE stocks (Yahoo Finance) ke liye. "
            "Har pick do gates pass kar chuka hai: model ne apna khud ka honest backtested "
            "baseline beat kiya hai, AND aaj ki volatility us symbol ke liye abnormally high "
            "nahi hai. Ye financial advice nahi hai — poore caveats README mein dekho."
        ),
        "refresh": "🔄 Abhi refresh karo",
        "cache_caption": "Cache: {mins} min",
        "last_loaded": "Aakhri baar load hua: {ts}",
        "top_picks_header": "Aaj ke Top Picks",
        "no_picks": (
            "Abhi koi actionable, risk-safe pick nahi hai — har model ya to unreliable hai, "
            "ya aaj unsure hai, ya aaj ki volatility bahut zyada hai. Aise din trade na karna "
            "hi sahi move hai, jabardasti trade mat lo."
        ),
        "direction_label": "Direction: {d}",
        "confidence_label": "{c:.0%} confidence",
        "expander1_title": "'Confidence', 'risk', aur 'CALL/PUT' ka kya matlab hai?",
        "expander1_body": (
            "- **Confidence**: model ko apne diye direction pe kitna bharosa hai (70% "
            "confidence DOWN = model ka estimate hai ki 70% chance hai price girega). Sirf "
            "wahi models dikhaye jaate hain jo apna khud ka honest backtested accuracy "
            "coin-flip baseline se beat karte hain — README ka 'Honest results' section dekho.\n"
            "- **Risk**: aaj ki volatility (ATR%) us symbol ke apne pichhle 90 din ke history "
            "se compare karke. HIGH ka matlab hai aaj is SYMBOL ke liye khaas taur pe zyada "
            "choppy hai — pick ko suppress kar diya jaata hai chahe model confident ho.\n"
            "- **CALL / PUT**: UP ka matlab Call bias, DOWN ka matlab Put bias — lekin ye "
            "system sirf DIRECTION predict karta hai, magnitude ya timing nahi, jo options ke "
            "liye bahut matter karte hain (premium decay, strike, expiry). Ise ek directional "
            "lean samjho, ready-made options trade nahi."
        ),
        "expander2_title": "Ye signal KIS time period ke liye hai? (kab enter/exit karein)",
        "expander2_body": (
            "- **Ye next-day signal hai, intraday nahi.** Model predict karta hai *kal ka "
            "close vs aaj ka close* — ye daily bars pe test aur validate hua hai, minute/hour "
            "bars pe nahi. Ek rigorous intraday attempt (15m/1h/4h, confidence-threshold fix "
            "ke saath, aur multiple symbols/time-windows pe poora walk-forward validation) "
            "mein koi real edge nahi mila — poori honest negative finding README mein dekho. "
            "Is signal ko same-day intraday trade ke liye mat use karo.\n"
            "- **Kaise act karein**: signal dekhte hi (aaj) enter karo, overnight hold karo, "
            "kal agla signal aane pe review karo.\n"
            "- **NSE stocks — weekend gap risk**: agar signal Friday ko aata hai, to 'kal' ka "
            "matlab hai agla trading session — **Monday**, Saturday nahi. Ye 3-din ka hold hai, "
            "1 din ka nahi, jisme market beech mein poora band rehta hai. Weekend mein koi bhi "
            "news/event stock ko Monday ko gap-open kara sakta hai kisi bhi direction mein — "
            "ye system us gap-risk ko specifically model NAHI karta, isliye Friday ke stock "
            "signals ko extra caution se treat karo.\n"
            "- **Crypto mein ye problem nahi hai** — market 24/7 chalta hai, isliye 'kal' "
            "hamesha ek clean ~24 ghante hota hai, koi weekend gap nahi."
        ),
        "tab1": "Crypto — poora scan",
        "tab2": "NSE Stocks — poora scan",
        "no_data": "Koi data nahi.",
        "summary_total": "Actionable Picks",
        "summary_avg_conf": "Average Confidence",
        "summary_calls": "CALL bias",
        "summary_puts": "PUT bias",
        "details_button": "🔍 Details dekho",
        "detail_dialog_title": "Pick Details",
        "detail_good_header": "Ye pick achha kyun hai",
        "detail_warnings_header": "Risks aur warnings",
        "detail_timing_header": "Kab enter / exit karein",
        "detail_track_record_header": "Model ka honest track record",
    },
}


def t(lang: str, key: str, **kwargs) -> str:
    text = STRINGS.get(lang, STRINGS["en"]).get(key, STRINGS["en"][key])
    return text.format(**kwargs) if kwargs else text

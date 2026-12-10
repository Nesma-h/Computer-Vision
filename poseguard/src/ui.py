"""Presentation layer for the Streamlit app: theme CSS and small HTML components."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #0B1020;
  --panel: #121A2E;
  --panel-2: #172138;
  --stroke: rgba(255, 255, 255, 0.08);
  --stroke-strong: rgba(255, 255, 255, 0.14);
  --text: #E8ECF7;
  --muted: #98A5C4;
  --accent: #7C6CF6;
  --accent-2: #3FD0C9;
  --up: #35D07F;
  --down: #FF5C7A;
}

html, body, .stApp, [data-testid="stAppViewContainer"], button, input, textarea, select {
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

.stApp {
  background:
    radial-gradient(1100px 520px at 10% -12%, rgba(124, 108, 246, 0.20), transparent 62%),
    radial-gradient(900px 460px at 92% -4%, rgba(63, 208, 201, 0.13), transparent 58%),
    var(--bg);
  color: var(--text);
}

header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"] { right: 0.6rem; top: 0.4rem; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stAppDeployButton"], [data-testid="stBaseButton-header"] { display: none; }
#MainMenu, footer { visibility: hidden; }

.block-container { padding-top: 2.1rem; padding-bottom: 4rem; max-width: 1180px; }

/* ---------------- hero ---------------- */
.hero {
  position: relative;
  padding: 34px 38px 32px;
  border-radius: 26px;
  border: 1px solid var(--stroke);
  background:
    radial-gradient(680px 240px at 4% 0%, rgba(124, 108, 246, 0.38), transparent 68%),
    linear-gradient(135deg, rgba(24, 34, 58, 0.96), rgba(14, 20, 36, 0.96));
  box-shadow: 0 30px 70px -40px rgba(0, 0, 0, 0.95);
  overflow: hidden;
  margin-bottom: 22px;
}
.hero-art {
  position: absolute;
  right: 26px;
  top: 50%;
  transform: translateY(-50%);
  height: 200px;
  opacity: 0.5;
  pointer-events: none;
}
@media (max-width: 1100px) { .hero-art { display: none; } }
.hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(255, 255, 255, 0.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, 0.045) 1px, transparent 1px);
  background-size: 44px 44px;
  -webkit-mask-image: radial-gradient(circle at 78% 22%, #000 0%, transparent 72%);
  mask-image: radial-gradient(circle at 78% 22%, #000 0%, transparent 72%);
  pointer-events: none;
}
.hero-eyebrow {
  position: relative;
  font-size: 11.5px;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--accent-2);
  font-weight: 700;
  margin-bottom: 14px;
}
.hero h1 {
  position: relative;
  font-size: 42px;
  line-height: 1.08;
  letter-spacing: -0.025em;
  font-weight: 800;
  color: #FFFFFF;
  margin: 0 0 14px;
}
.hero h1 span { color: #B7AEFF; }
.hero-sub {
  position: relative;
  font-size: 17px;
  font-weight: 600;
  letter-spacing: 0.01em;
  color: #B7AEFF;
  margin: 0 0 12px;
}
.hero p {
  position: relative;
  color: #AFBAD6;
  font-size: 15.5px;
  line-height: 1.6;
  margin: 0 0 20px;
  max-width: 760px;
}
.chips { position: relative; display: flex; gap: 9px; flex-wrap: wrap; }
.chip {
  font-size: 12.5px;
  font-weight: 600;
  color: #C7D1E9;
  background: rgba(255, 255, 255, 0.055);
  border: 1px solid rgba(255, 255, 255, 0.1);
  padding: 7px 13px;
  border-radius: 999px;
  white-space: nowrap;
}
.chip.accent {
  color: #DED9FF;
  border-color: rgba(124, 108, 246, 0.55);
  background: rgba(124, 108, 246, 0.17);
}

/* ---------------- section titles ---------------- */
.section { margin: 6px 0 14px; }
.section h3 {
  font-size: 19px;
  font-weight: 700;
  color: #F2F5FF;
  letter-spacing: -0.01em;
  margin: 0 0 5px;
}
.section p { color: var(--muted); font-size: 13.5px; line-height: 1.55; margin: 0; }

/* ---------------- cards ---------------- */
.card {
  background: linear-gradient(160deg, rgba(23, 33, 56, 0.92), rgba(15, 21, 36, 0.92));
  border: 1px solid var(--stroke);
  border-radius: 20px;
  padding: 20px 22px;
}
.stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 12px; }
.stat {
  background: rgba(255, 255, 255, 0.035);
  border: 1px solid var(--stroke);
  border-radius: 14px;
  padding: 13px 15px;
}
.stat .k {
  font-size: 10.5px;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: #8B97B8;
  font-weight: 700;
  margin-bottom: 7px;
}
.stat .v { font-size: 22px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em; line-height: 1.15; }
.stat .v.small { font-size: 15px; font-weight: 700; }
.stat .v.green { color: var(--up); }
.stat .v.red { color: var(--down); }

/* ---------------- result panel ---------------- */
.result-head { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  font-size: 14.5px;
  font-weight: 800;
  letter-spacing: 0.02em;
  padding: 10px 17px;
  border-radius: 999px;
}
.badge .dot { width: 9px; height: 9px; border-radius: 50%; background: currentColor; opacity: 0.75; }
.badge-up { color: #06251A; background: linear-gradient(135deg, #56E7A4, #24B26C); }
.badge-down { color: #2B0611; background: linear-gradient(135deg, #FF9AAC, #FF5674); }
.badge-none { color: #C3CCE4; background: rgba(255, 255, 255, 0.08); border: 1px solid var(--stroke-strong); }
.conf { font-size: 13px; font-weight: 600; color: #9AA6C4; }

.probs { margin-top: 16px; display: grid; gap: 10px; }
.prob-row { display: grid; grid-template-columns: 54px 1fr 52px; align-items: center; gap: 12px; }
.prob-row .name { font-size: 12.5px; font-weight: 700; color: #C3CCE4; text-transform: uppercase; letter-spacing: 0.08em; }
.prob-row .val { font-size: 12.5px; font-weight: 700; color: #E8ECF7; text-align: right; }
.track { height: 9px; border-radius: 999px; background: rgba(255, 255, 255, 0.07); overflow: hidden; }
.fill { height: 100%; border-radius: 999px; }
.fill.up { background: linear-gradient(90deg, #24B26C, #56E7A4); }
.fill.down { background: linear-gradient(90deg, #FF5674, #FF9AAC); }

/* ---------------- tabs ---------------- */
[role="tablist"] {
  gap: 7px;
  background: rgba(17, 25, 44, 0.92);
  padding: 7px;
  border-radius: 16px;
  border: 1px solid var(--stroke);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
  width: fit-content;
  max-width: 100%;
}
[data-testid="stTab"] {
  height: 42px;
  border-radius: 11px;
  padding: 0 17px;
  color: #A3AFCB;
  background: transparent;
  display: flex;
  align-items: center;
  cursor: pointer;
  border: none;
  transition: background 0.15s ease, color 0.15s ease;
}
[data-testid="stTab"] p {
  font-size: 14px !important;
  font-weight: 600 !important;
  color: inherit !important;
  margin: 0 !important;
  white-space: nowrap;
}
[data-testid="stTab"]:hover { background: rgba(255, 255, 255, 0.06); color: #FFFFFF; }
[data-testid="stTab"][aria-selected="true"] {
  background: linear-gradient(135deg, #7C6CF6, #4E8BFF);
  color: #FFFFFF;
  box-shadow: 0 12px 26px -16px rgba(124, 108, 246, 1);
}
[data-testid="stTab"][aria-selected="true"] p { color: #FFFFFF !important; }
.react-aria-SelectionIndicator { display: none !important; }
[data-testid="stTabs"] { border-bottom: none !important; }

/* ---------------- data table ---------------- */
.table-wrap {
  border: 1px solid var(--stroke);
  border-radius: 16px;
  overflow: hidden;
  background: rgba(255, 255, 255, 0.02);
}
table.dtable { width: 100%; border-collapse: collapse; font-size: 13.5px; }
table.dtable th {
  text-align: left;
  padding: 11px 16px;
  font-size: 10.5px;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: #8B97B8;
  font-weight: 700;
  background: rgba(255, 255, 255, 0.035);
  border-bottom: 1px solid var(--stroke);
}
table.dtable td {
  padding: 11px 16px;
  color: #DCE3F2;
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
  font-variant-numeric: tabular-nums;
}
table.dtable tr:last-child td { border-bottom: none; }
table.dtable tr.best td { background: rgba(124, 108, 246, 0.13); color: #FFFFFF; font-weight: 650; }
table.dtable td.name { font-weight: 700; color: #FFFFFF; }

/* ---------------- widgets ---------------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 12px;
  border: 1px solid var(--stroke-strong);
  background: rgba(255, 255, 255, 0.055);
  color: #E8ECF7;
  font-weight: 650;
  font-size: 14px;
  padding: 0.55rem 1.05rem;
  transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: rgba(124, 108, 246, 0.65);
  background: rgba(124, 108, 246, 0.16);
  color: #FFFFFF;
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #7C6CF6, #4E8BFF);
  border: 1px solid transparent;
  color: #FFFFFF;
  box-shadow: 0 14px 30px -18px rgba(124, 108, 246, 1);
}
.stButton > button[kind="primary"]:hover { filter: brightness(1.08); }

/* segmented control (camera mode, run length, model picker) */
[data-testid="stButtonGroup"] { gap: 6px; }
[data-testid="stButtonGroup"] button[role="radio"] {
  border-radius: 10px;
  border: 1px solid var(--stroke-strong);
  background: rgba(255, 255, 255, 0.04);
  color: #A9B4CE;
  font-weight: 600;
  font-size: 13px;
  min-height: 36px;
  padding: 0.35rem 0.9rem;
  transition: all 0.15s ease;
}
[data-testid="stButtonGroup"] button[role="radio"] p {
  font-size: 13px !important;
  font-weight: 600 !important;
  color: inherit !important;
}
[data-testid="stButtonGroup"] button[role="radio"]:hover {
  border-color: rgba(124, 108, 246, 0.6);
  color: #FFFFFF;
}
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] {
  background: linear-gradient(135deg, #7C6CF6, #4E8BFF);
  border-color: transparent;
  color: #FFFFFF;
  box-shadow: 0 10px 24px -16px rgba(124, 108, 246, 1);
}

/* callouts */
.callout {
  display: flex;
  gap: 11px;
  align-items: flex-start;
  border-radius: 14px;
  padding: 13px 16px;
  border: 1px solid var(--stroke);
  font-size: 13.5px;
  line-height: 1.55;
}
.callout.good { background: rgba(53, 208, 127, 0.1); border-color: rgba(53, 208, 127, 0.32); color: #CDF3E1; }
.callout.warn { background: rgba(255, 194, 75, 0.1); border-color: rgba(255, 194, 75, 0.32); color: #FBEBC8; }
.callout.bad { background: rgba(255, 92, 122, 0.1); border-color: rgba(255, 92, 122, 0.32); color: #FFD8DF; }
.callout .ic { font-weight: 800; opacity: 0.9; }

[data-testid="stFileUploaderDropzone"] {
  background: rgba(18, 26, 46, 0.8);
  border: 1.5px dashed rgba(124, 108, 246, 0.42);
  border-radius: 18px;
  padding: 20px 18px;
  transition: all 0.15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: rgba(124, 108, 246, 0.9);
  background: rgba(24, 34, 58, 0.9);
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 10px;
  border: 1px solid var(--stroke-strong);
  background: rgba(255, 255, 255, 0.07);
  color: #E8ECF7;
}
[data-testid="stWidgetLabel"] p {
  font-size: 13px !important;
  font-weight: 600 !important;
  color: #A9B4CE !important;
  letter-spacing: 0.01em;
}

[data-testid="stCameraInput"], .stCameraInput {
  border-radius: 18px;
  border: 1px solid var(--stroke);
  background: rgba(18, 26, 46, 0.8);
  padding: 14px;
}
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img { border-radius: 12px; }

[data-testid="stAlert"] {
  border-radius: 14px;
  border: 1px solid var(--stroke);
  background: rgba(23, 33, 56, 0.85);
}
[data-testid="stAlert"] p { font-size: 13.5px; }

[data-testid="stExpander"] details {
  border-radius: 14px;
  border: 1px solid var(--stroke);
  background: rgba(18, 26, 46, 0.7);
}
[data-testid="stExpander"] summary { font-weight: 600; font-size: 13.5px; }

[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid var(--stroke); }

.stProgress > div > div > div > div {
  background: linear-gradient(90deg, #7C6CF6, #3FD0C9);
}

/* ---------------- sidebar ---------------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0E1526, #0B1120);
  border-right: 1px solid var(--stroke);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.9rem; }
.side-brand { display: flex; align-items: center; gap: 11px; margin-bottom: 22px; }
.side-logo {
  width: 38px; height: 38px; border-radius: 12px;
  background: linear-gradient(135deg, #7C6CF6, #3FD0C9);
  display: flex; align-items: center; justify-content: center;
  font-size: 19px; box-shadow: 0 10px 24px -14px rgba(124, 108, 246, 1);
}
.side-brand .t1 { font-size: 14.5px; font-weight: 750; color: #FFFFFF; line-height: 1.2; }
.side-brand .t2 { font-size: 11.5px; color: #8B97B8; margin-top: 2px; }
.side-title {
  font-size: 10.5px; letter-spacing: 0.17em; text-transform: uppercase;
  color: #7D89A8; font-weight: 700; margin: 4px 0 10px;
}
.pill {
  display: flex; align-items: center; gap: 9px;
  font-size: 12.5px; font-weight: 600; color: #C7D1E9;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid var(--stroke);
  border-radius: 11px; padding: 9px 12px; margin-bottom: 8px;
}
.pill .dot { width: 8px; height: 8px; border-radius: 50%; flex: 0 0 auto; }
.pill .dot.ok { background: #35D07F; box-shadow: 0 0 10px rgba(53, 208, 127, 0.7); }
.pill .dot.warn { background: #FFC24B; box-shadow: 0 0 10px rgba(255, 194, 75, 0.6); }
.pill .sub { color: #8B97B8; font-weight: 500; }

/* ---------------- flow (how it works) ---------------- */
.flow { display: grid; gap: 12px; }
.flow-step {
  display: grid; grid-template-columns: 34px 1fr; gap: 14px;
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid var(--stroke);
  border-radius: 15px; padding: 15px 17px;
}
.flow-num {
  width: 30px; height: 30px; border-radius: 10px;
  background: rgba(124, 108, 246, 0.18);
  border: 1px solid rgba(124, 108, 246, 0.45);
  color: #CFC7FF; font-weight: 800; font-size: 13px;
  display: flex; align-items: center; justify-content: center;
}
.flow-step .h { font-size: 14px; font-weight: 700; color: #F2F5FF; margin-bottom: 4px; }
.flow-step .d { font-size: 13px; color: #9AA6C4; line-height: 1.55; }

.note {
  font-size: 12.5px; color: #8B97B8; line-height: 1.6;
  border-left: 2px solid rgba(124, 108, 246, 0.5);
  padding-left: 12px; margin-top: 6px;
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(eyebrow, title_html, subtitle, chips, kicker=""):
    """Big header block at the top of the page, with a pose skeleton drawn on the right."""
    chip_html = "".join(
        f'<span class="chip{" accent" if accent else ""}">{text}</span>' for text, accent in chips
    )
    art = (
        '<svg class="hero-art" viewBox="0 0 220 264" fill="none" aria-hidden="true">'
        '<g stroke="rgba(180, 170, 255, 0.55)" stroke-width="3.4" stroke-linecap="round">'
        '<path d="M110 52v34"/>'
        '<path d="M72 74h76"/>'
        '<path d="M110 74v12"/>'
        '<path d="M110 86l-22 64"/><path d="M110 86l22 64"/>'
        '<path d="M88 150h44"/>'
        '<path d="M72 74l-14 46"/><path d="M58 120l-8 44"/>'
        '<path d="M148 74l14 46"/><path d="M162 120l8 44"/>'
        '<path d="M88 150l-6 50"/><path d="M82 200l-4 48"/>'
        '<path d="M132 150l6 50"/><path d="M138 200l4 48"/>'
        "</g>"
        '<circle cx="110" cy="34" r="15" stroke="rgba(63, 208, 201, 0.75)" stroke-width="3.4"/>'
        '<g fill="#B7AEFF">'
        '<circle cx="110" cy="74" r="4.6"/><circle cx="72" cy="74" r="4.6"/><circle cx="148" cy="74" r="4.6"/>'
        '<circle cx="58" cy="120" r="4.2"/><circle cx="162" cy="120" r="4.2"/>'
        '<circle cx="50" cy="164" r="4.2"/><circle cx="170" cy="164" r="4.2"/>'
        '<circle cx="110" cy="86" r="4.6"/><circle cx="88" cy="150" r="4.6"/><circle cx="132" cy="150" r="4.6"/>'
        '<circle cx="82" cy="200" r="4.2"/><circle cx="138" cy="200" r="4.2"/>'
        '<circle cx="78" cy="248" r="4.2"/><circle cx="142" cy="248" r="4.2"/>'
        "</g></svg>"
    )
    st.markdown(
        f"""
        <div class="hero">
          {art}
          <div class="hero-eyebrow">{eyebrow}</div>
          <h1>{title_html}</h1>
          {f'<div class="hero-sub">{kicker}</div>' if kicker else ""}
          <p>{subtitle}</p>
          <div class="chips">{chip_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title, hint=""):
    st.markdown(
        f'<div class="section"><h3>{title}</h3>' + (f"<p>{hint}</p>" if hint else "") + "</div>",
        unsafe_allow_html=True,
    )


def stats(items):
    """items: list of (label, value, tone) where tone is '', 'green', 'red' or 'small'."""
    cells = "".join(
        f'<div class="stat"><div class="k">{label}</div><div class="v {tone}">{value}</div></div>'
        for label, value, tone in items
    )
    st.markdown(f'<div class="stat-grid">{cells}</div>', unsafe_allow_html=True)


def _prob_html(probabilities):
    """Class probability rows straight out of predict_proba."""
    if not probabilities:
        return ""
    rows = []
    for name in ("up", "down"):
        if name not in probabilities:
            continue
        value = probabilities[name]
        rows.append(
            f'<div class="prob-row"><span class="name">{name}</span>'
            f'<div class="track"><div class="fill {name}" style="width:{max(value * 100, 1.5):.1f}%"></div></div>'
            f'<span class="val">{value * 100:.1f}%</span></div>'
        )
    return f'<div class="probs">{"".join(rows)}</div>'


def prob_bars(probabilities):
    st.markdown(_prob_html(probabilities), unsafe_allow_html=True)


def result_card(result, compact=False):
    """Prediction panel: classifier label, confidence, model and class probabilities."""
    if not result.get("landmarks_found"):
        st.markdown(
            '<div class="card"><div class="result-head">'
            '<span class="badge badge-none">No person detected</span>'
            "</div>"
            '<div class="note">MediaPipe did not find a body in this frame. '
            "Use a clearer photo or video where the whole body is visible.</div></div>",
            unsafe_allow_html=True,
        )
        return

    label = result.get("label")
    display = "UP - standing" if label == "up" else "DOWN - fall" if label == "down" else str(label)
    badge_class = "badge-up" if label == "up" else "badge-down" if label == "down" else "badge-none"
    confidence = result.get("confidence")
    conf_text = f"{confidence * 100:.1f}% confidence" if confidence is not None else "confidence not reported"
    model = str(result.get("source", "")).replace("model:", "")

    stats_html = ""
    if not compact:
        stats_html = (
            '<div class="stat-grid" style="margin-top:16px">'
            f'<div class="stat"><div class="k">Decision</div><div class="v small">{display}</div></div>'
            f'<div class="stat"><div class="k">Model</div><div class="v small">{model or "-"}</div></div>'
            f'<div class="stat"><div class="k">Landmarks</div><div class="v small">33 / 33</div></div>'
            "</div>"
        )

    st.markdown(
        f'<div class="card">'
        f'<div class="result-head"><span class="badge {badge_class}"><span class="dot"></span>{display}</span>'
        f'<span class="conf">{conf_text}</span></div>'
        f'{_prob_html(result.get("probabilities"))}'
        f"{stats_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def callout(text, tone="good"):
    """Inline message that matches the page instead of the default Streamlit alert."""
    icon = {"good": "✓", "warn": "!", "bad": "×"}.get(tone, "i")
    st.markdown(
        f'<div class="callout {tone}"><span class="ic">{icon}</span><span>{text}</span></div>',
        unsafe_allow_html=True,
    )


def data_table(headers, rows, highlight=None):
    """Simple HTML table so the results match the rest of the page."""
    head = "".join(f"<th>{cell}</th>" for cell in headers)
    body = ""
    for index, row in enumerate(rows):
        row_class = ' class="best"' if highlight is not None and index == highlight else ""
        cells = "".join(
            f'<td class="name">{cell}</td>' if position == 0 else f"<td>{cell}</td>"
            for position, cell in enumerate(row)
        )
        body += f"<tr{row_class}>{cells}</tr>"
    st.markdown(
        f'<div class="table-wrap"><table class="dtable">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def empty_state(title, text):
    st.markdown(
        f'<div class="card" style="border-style:dashed">'
        f'<div style="font-size:14px;font-weight:700;color:#DCE3F2;margin-bottom:6px">{title}</div>'
        f'<div style="font-size:13px;color:#8B97B8;line-height:1.6">{text}</div></div>',
        unsafe_allow_html=True,
    )


def flow(steps):
    """Numbered pipeline steps: list of (heading, description)."""
    html = "".join(
        f'<div class="flow-step"><div class="flow-num">{index}</div>'
        f'<div><div class="h">{heading}</div><div class="d">{description}</div></div></div>'
        for index, (heading, description) in enumerate(steps, start=1)
    )
    st.markdown(f'<div class="flow">{html}</div>', unsafe_allow_html=True)


def side_brand(title, subtitle):
    icon = (
        '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="4.4" r="2.1" fill="#FFFFFF" stroke="none"/>'
        '<path d="M12 7.4v5.4"/><path d="M12 9.4l-4.2 2"/><path d="M12 9.4l4.2 2"/>'
        '<path d="M12 12.8l-3 6"/><path d="M12 12.8l3 6"/></svg>'
    )
    st.markdown(
        f'<div class="side-brand"><div class="side-logo">{icon}</div>'
        f'<div><div class="t1">{title}</div><div class="t2">{subtitle}</div></div></div>',
        unsafe_allow_html=True,
    )


def side_title(text):
    st.markdown(f'<div class="side-title">{text}</div>', unsafe_allow_html=True)


def pill(text, ok=True, sub=""):
    dot = "ok" if ok else "warn"
    sub_html = f' <span class="sub">{sub}</span>' if sub else ""
    st.markdown(
        f'<div class="pill"><span class="dot {dot}"></span><span>{text}{sub_html}</span></div>',
        unsafe_allow_html=True,
    )

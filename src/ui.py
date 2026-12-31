"""Design system shared with my Textbook AI app: colours, icons, CSS and small components.

Icons: Lucide (ISC licence), embedded as SVG, so no extra package is needed.
"""
import html
import urllib.parse

import streamlit as st

THEMES = {
    "dark": {
        "bg": "#090B10", "bg2": "#10141D", "card": "#151B27", "sidebar": "#0D1119", "input": "#10141D",
        "accent": "#8B7CFF", "accent2": "#42D6C8", "accent-deep": "#6A5AF0", "text": "#F5F7FA", "muted": "#929BAA",
        "border": "rgba(255,255,255,0.08)", "border-strong": "rgba(255,255,255,0.16)",
        "success": "#36C991", "warning": "#F5B94C", "error": "#F16B75",
        "glass": "rgba(21,27,39,0.72)", "hover": "rgba(255,255,255,0.045)",
        "accent-soft": "rgba(139,124,255,0.14)", "accent-border": "rgba(139,124,255,0.45)",
        "accent-glow": "rgba(139,124,255,0.55)", "accent2-soft": "rgba(66,214,200,0.10)",
        "success-soft": "rgba(54,201,145,0.12)", "warning-soft": "rgba(245,185,76,0.12)",
        "error-soft": "rgba(241,107,117,0.12)", "eq-bg": "rgba(139,124,255,0.06)",
        "user-bubble": "linear-gradient(135deg, rgba(139,124,255,0.22), rgba(106,90,240,0.16))",
        "glow1": "rgba(139,124,255,0.16)", "glow2": "rgba(66,214,200,0.10)", "track": "rgba(255,255,255,0.07)",
        "shadow-sm": "0 1px 2px rgba(0,0,0,0.35)", "shadow-md": "0 8px 24px -10px rgba(0,0,0,0.55)",
        "shadow-lg": "0 22px 50px -18px rgba(0,0,0,0.7)", "scheme": "dark",
    },
    "light": {
        "bg": "#F7F8FC", "bg2": "#FFFFFF", "card": "#FFFFFF", "sidebar": "#FFFFFF", "input": "#FFFFFF",
        "accent": "#6856E8", "accent2": "#12A99A", "accent-deep": "#5443D6", "text": "#171923", "muted": "#707789",
        "border": "#E8EAF1", "border-strong": "#D5D9E4",
        "success": "#1E9E6E", "warning": "#B97A0E", "error": "#D64552",
        "glass": "rgba(255,255,255,0.82)", "hover": "rgba(23,25,35,0.04)",
        "accent-soft": "rgba(104,86,232,0.10)", "accent-border": "rgba(104,86,232,0.38)",
        "accent-glow": "rgba(104,86,232,0.45)", "accent2-soft": "rgba(18,169,154,0.08)",
        "success-soft": "rgba(30,158,110,0.10)", "warning-soft": "rgba(185,122,14,0.10)",
        "error-soft": "rgba(214,69,82,0.09)", "eq-bg": "rgba(104,86,232,0.045)",
        "user-bubble": "linear-gradient(135deg, rgba(104,86,232,0.12), rgba(104,86,232,0.07))",
        "glow1": "rgba(104,86,232,0.10)", "glow2": "rgba(18,169,154,0.08)", "track": "rgba(23,25,35,0.07)",
        "shadow-sm": "0 1px 2px rgba(23,25,35,0.06)", "shadow-md": "0 8px 24px -12px rgba(23,25,35,0.18)",
        "shadow-lg": "0 22px 50px -20px rgba(23,25,35,0.25)", "scheme": "light",
    },
}

ICONS = {
    'layout-dashboard': '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
    'wand-sparkles': '<path d="m21.64 3.64-1.28-1.28a1.21 1.21 0 0 0-1.72 0L2.36 18.64a1.21 1.21 0 0 0 0 1.72l1.28 1.28a1.2 1.2 0 0 0 1.72 0L21.64 5.36a1.2 1.2 0 0 0 0-1.72"/><path d="m14 7 3 3"/><path d="M5 6v4"/><path d="M19 14v4"/><path d="M10 2v2"/><path d="M7 8H3"/><path d="M21 16h-4"/><path d="M11 3H9"/>',
    'chart-column': '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    'sun': '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
    'moon': '<path d="M20.985 12.486a9 9 0 1 1-9.473-9.472c.405-.022.617.46.402.803a6 6 0 0 0 8.268 8.268c.344-.215.825-.004.803.401"/>',
    'flame': '<path d="M12 3q1 4 4 6.5t3 5.5a1 1 0 0 1-14 0 5 5 0 0 1 1-3 1 1 0 0 0 5 0c0-2-1.5-3-1.5-5q0-2 2.5-4"/>',
    'target': '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    'gauge': '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    'library': '<path d="m16 6 4 14"/><path d="M12 6v14"/><path d="M8 8v12"/><path d="M4 4v16"/>',
    'history': '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    'arrow-right': '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    'sparkles': '<path d="M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z"/><path d="M20 2v4"/><path d="M22 4h-4"/><circle cx="4" cy="20" r="2"/>',
    'upload': '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>',
    'circle-check': '<circle cx="12" cy="12" r="10"/><path d="m16 9-5.5 5.5L8 12"/>',
    'music': '<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>',
    'audio-lines': '<path d="M2 10v3"/><path d="M6 6v11"/><path d="M10 3v18"/><path d="M14 8v7"/><path d="M18 5v13"/><path d="M22 10v3"/>',
    'cloud-rain': '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path d="M16 14v6"/><path d="M8 14v6"/><path d="M12 16v6"/>',
    'download': '<path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/>',
}


def icon(name: str, size: int = 18, cls: str = "ta-ico") -> str:
    return (f'<svg class="{cls}" xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{ICONS.get(name, "")}</svg>')


def icon_uri(name: str) -> str:
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
           f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{ICONS.get(name, '')}</svg>")
    return 'url("data:image/svg+xml;utf8,' + urllib.parse.quote(svg.replace('"', "'"), safe="") + '")'


STYLES = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
:root { --font: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
  --font-display: 'Plus Jakarta Sans', 'Inter', -apple-system, 'Segoe UI', sans-serif;
  --r-sm: 10px; --r-md: 14px; --r-lg: 20px; --ease: cubic-bezier(.2,.75,.2,1); }

/* ---------- canvas ---------- */
.stApp { background: var(--bg); color: var(--text); font-family: var(--font); isolation: isolate; color-scheme: var(--scheme); }
.stApp::before { content: ""; position: fixed; inset: -15%; z-index: -1; pointer-events: none;
  background: radial-gradient(38% 32% at 18% 8%, var(--glow1), transparent 70%),
              radial-gradient(30% 28% at 88% 4%, var(--glow2), transparent 70%),
              radial-gradient(30% 30% at 70% 95%, var(--glow1), transparent 75%);
  animation: ta-drift 40s ease-in-out infinite alternate; }
@keyframes ta-drift { to { transform: translate3d(2.5%, 2%, 0) scale(1.04); } }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMainBlockContainer"] { max-width: 1240px; padding: 2rem 2.2rem 5rem; }
section[data-testid="stSidebar"], [data-testid="stMain"], [data-testid="stBottom"] { color: var(--text); }
[data-testid="stMarkdownContainer"] { color: var(--text); font-size: 15px; line-height: 1.65; }
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3, [data-testid="stMarkdownContainer"] h4 {
  font-family: var(--font-display); color: var(--text); letter-spacing: -0.01em; }
[data-testid="stMarkdownContainer"] a { color: var(--accent); text-decoration: none; }
[data-testid="stMarkdownContainer"] code { background: var(--bg2); color: var(--accent2); border: 1px solid var(--border);
  border-radius: 6px; padding: 0.1em 0.35em; }
[data-testid="stMarkdownContainer"] hr { border-color: var(--border); }
[data-testid="stWidgetLabel"] p { color: var(--muted) !important; font-size: 13px; font-weight: 500; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }

/* ---------- page transitions ---------- */
[class*="st-key-page_"] { animation: ta-fade-up .45s var(--ease) both; }
@keyframes ta-fade-up { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 0.4rem 1rem 1.2rem; }
.ta-brand { display: flex; align-items: center; gap: 12px; padding: 4px 4px 14px; }
.ta-logo { width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; color: #fff;
  background: linear-gradient(135deg, var(--accent), var(--accent2)); box-shadow: 0 8px 22px -8px var(--accent-glow);
  animation: ta-logo 6s ease-in-out infinite; }
@keyframes ta-logo { 0%, 100% { transform: rotate(0deg); } 50% { transform: rotate(-8deg) scale(1.04); } }
.ta-brand b { font-family: var(--font-display); font-size: 17px; letter-spacing: .06em; color: var(--text); display: block; }
.ta-brand b { line-height: 1.2; }
.ta-brand small { display: block; white-space: nowrap; line-height: 1.3; margin-top: 3px; font-size: 10px; letter-spacing: .16em; color: var(--muted); font-weight: 600; }
.st-key-navgroup { gap: 0.2rem !important; }
[class*="st-key-nav_"] button { background: transparent !important; border: 1px solid transparent !important;
  color: var(--muted) !important; justify-content: flex-start !important; padding: 0 .9rem 0 2.8rem !important;
  min-height: 42px; position: relative; box-shadow: none !important; transition: background .2s var(--ease), color .2s, transform .2s var(--ease); }
[class*="st-key-nav_"] button > div { justify-content: flex-start; }
[class*="st-key-nav_"] button p { font-size: 14px; font-weight: 500; }
[class*="st-key-nav_"] button::before { content: ""; position: absolute; left: .95rem; top: 50%; width: 18px; height: 18px;
  margin-top: -9px; background-color: currentColor; -webkit-mask: var(--ico) center / contain no-repeat;
  mask: var(--ico) center / contain no-repeat; transition: transform .25s var(--ease); }
[class*="st-key-nav_"] button:hover { background: var(--hover) !important; color: var(--text) !important; transform: translateX(2px); }
[class*="st-key-nav_"] button:hover::before { transform: scale(1.12); }
[class*="st-key-nav_"] button:active { transform: scale(.98); }
.ta-status { border: 1px solid var(--border); border-radius: var(--r-md); padding: 12px 12px 6px; background: var(--glass); margin-top: 10px; }
.ta-status-row { display: flex; align-items: center; gap: 10px; font-size: 12.5px; color: var(--muted); padding: 4px 0 8px; }
.ta-status-row div { color: var(--muted); line-height: 1.35; }
.ta-status-row b { color: var(--text); font-weight: 600; display: block; font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 170px; }
.ta-dot { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 9px; box-shadow: 0 0 0 3px var(--hover); }
.ta-dot.ok { background: var(--success); box-shadow: 0 0 0 3px var(--success-soft); animation: ta-pulse 2.4s infinite; }
.ta-dot.idle { background: var(--accent); } .ta-dot.warn { background: var(--warning); } .ta-dot.bad { background: var(--error); }
@keyframes ta-pulse { 50% { box-shadow: 0 0 0 6px transparent; } }
.ta-version { font-size: 11.5px; color: var(--muted) !important; text-align: center; padding-top: 8px; letter-spacing: .04em; }

/* ---------- buttons ---------- */
.stApp button[data-testid="stBaseButton-secondary"], .stApp button[data-testid="stBaseButton-secondaryFormSubmit"],
.stApp [data-testid="stPopoverButton"], .stApp [data-testid="stDownloadButton"] button {
  background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 12px; min-height: 44px;
  font-weight: 500; box-shadow: var(--shadow-sm);
  transition: transform .18s var(--ease), background .18s, border-color .18s, box-shadow .18s, filter .18s; }
.stApp button[data-testid="stBaseButton-secondary"]:hover, .stApp [data-testid="stPopoverButton"]:hover,
.stApp [data-testid="stDownloadButton"] button:hover, .stApp button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
  border-color: var(--accent-border); background: var(--hover); color: var(--text); transform: translateY(-1px); box-shadow: var(--shadow-md); }
.stApp button[data-testid="stBaseButton-primary"], .stApp button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(135deg, var(--accent), var(--accent-deep)); color: #fff; border: 0; border-radius: 12px;
  min-height: 44px; font-weight: 600; letter-spacing: .01em; box-shadow: 0 8px 22px -10px var(--accent-glow);
  transition: transform .18s var(--ease), box-shadow .18s, filter .18s; }
.stApp button[data-testid="stBaseButton-primary"] p, .stApp button[data-testid="stBaseButton-primaryFormSubmit"] p { color: #fff; }
.stApp button[data-testid="stBaseButton-primary"]:hover, .stApp button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  filter: brightness(1.08); transform: translateY(-1px) scale(1.01); box-shadow: 0 12px 28px -10px var(--accent-glow); color: #fff; }
.stApp button[data-testid="stBaseButton-tertiary"] { color: var(--muted); border-radius: 10px; min-height: 40px; padding: 0 .7rem;
  transition: background .18s, color .18s, transform .18s var(--ease); }
.stApp button[data-testid="stBaseButton-tertiary"]:hover { color: var(--text); background: var(--hover); }
.stApp button:active { transform: scale(.97) !important; }
.stApp button:disabled, .stApp button[disabled] { opacity: .42; cursor: not-allowed; transform: none !important;
  box-shadow: none !important; filter: none !important; }
[class*="st-key-ib_"] button { gap: .1rem; justify-content: center; }
[class*="st-key-ib_"] button > div { flex: 0 1 auto !important; width: auto !important; }
[class*="st-key-ib_"] button::before { content: ""; width: 17px; height: 17px; flex: 0 0 17px; margin-right: .45rem;
  background-color: currentColor; -webkit-mask: var(--ico) center / contain no-repeat; mask: var(--ico) center / contain no-repeat;
  transition: transform .25s var(--ease); }
[class*="st-key-ib_"] button:hover::before { transform: translateX(1px) scale(1.08); }

/* ---------- inputs ---------- */
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"], [data-testid="stNumberInputContainer"],
[data-testid="stSelectbox"] [data-rac][role="group"], [data-testid="stMultiSelect"] [data-rac][role="group"] {
  background: var(--input) !important; border: 1px solid var(--border) !important; border-radius: 12px !important;
  transition: border-color .18s, box-shadow .18s; min-height: 44px; }
[data-testid="stTextInputRootElement"]:hover, [data-testid="stTextAreaRootElement"]:hover,
[data-testid="stSelectbox"] [data-rac][role="group"]:hover { border-color: var(--border-strong) !important; }
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stTextAreaRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within, [data-testid="stSelectbox"] [data-rac][role="group"]:focus-within {
  border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--accent-soft); }
[data-testid="stTextInputRootElement"] input, [data-testid="stTextAreaRootElement"] textarea,
[data-testid="stNumberInputContainer"] input, [data-testid="stSelectbox"] input {
  background: transparent !important; color: var(--text) !important; caret-color: var(--accent); font-size: 14.5px; }
.stApp input::placeholder, .stApp textarea::placeholder { color: var(--muted) !important; opacity: .8; }
[data-testid="stSelectbox"] button, [data-testid="stNumberInputContainer"] button { color: var(--muted) !important; background: transparent !important; }
[data-testid="stSelectboxVirtualDropdown"], [data-trigger="ComboBox"] { background: var(--card) !important;
  border: 1px solid var(--border) !important; border-radius: 12px !important; box-shadow: var(--shadow-lg) !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"], [data-trigger="ComboBox"] [role="option"] { color: var(--text) !important; border-radius: 8px; }
[data-trigger="ComboBox"] [role="option"][data-focused="true"], [data-trigger="ComboBox"] [role="option"]:hover { background: var(--accent-soft) !important; }
[data-trigger="ComboBox"] [role="option"][aria-selected="true"] { color: var(--accent) !important; font-weight: 600; }
[data-testid="stButtonGroup"] button { background: var(--card) !important; border: 1px solid var(--border) !important;
  color: var(--muted) !important; min-height: 40px; border-radius: 10px; transition: all .18s var(--ease); }
[data-testid="stButtonGroup"] button:hover { color: var(--text) !important; border-color: var(--border-strong) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] { background: var(--accent-soft) !important; color: var(--text) !important;
  border-color: var(--accent-border) !important; box-shadow: inset 0 0 0 1px var(--accent-border); }
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color: var(--text); }
[data-testid="stCheckbox"] label > div:not([data-testid]) { background: var(--track) !important; border: 1px solid var(--border-strong); transition: background .2s; }
[data-testid="stCheckbox"][data-selected="true"] label > div:not([data-testid]) { background: linear-gradient(135deg, var(--accent), var(--accent-deep)) !important; border-color: transparent; }
[data-testid="stCheckbox"] label > div:not([data-testid]) > div { background: #fff !important; }
.ta-sec { display: flex; align-items: center; gap: 8px; font-family: var(--font-display); font-weight: 700; font-size: 16px; color: var(--text); margin: 18px 0 6px; }
.ta-sec svg { color: var(--accent); }
[data-testid="stFileUploaderDropzone"] { background: var(--input) !important; border: 1.5px dashed var(--border-strong) !important;
  border-radius: 16px !important; transition: border-color .2s, background .2s; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent) !important; background: var(--accent-soft) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] * { color: var(--muted) !important; }
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * { color: var(--text); }

/* ---------- containers ---------- */
[data-testid="stExpander"] details { background: var(--card); border: 1px solid var(--border) !important; border-radius: 14px; }
[data-testid="stExpander"] summary { color: var(--text) !important; background: transparent !important; border-radius: 14px; transition: color .18s; }
[data-testid="stExpander"] summary * { color: inherit !important; }
[data-testid="stExpander"] summary:hover { color: var(--accent) !important; }
[data-testid="stExpander"] summary p { font-weight: 500; }
[data-testid="stAlertContainer"] { border-radius: 12px; border: 1px solid var(--border); color: var(--text) !important; background: var(--card) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background: var(--success-soft) !important; border-color: var(--success); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background: var(--warning-soft) !important; border-color: var(--warning); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background: var(--error-soft) !important; border-color: var(--error); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background: var(--accent-soft) !important; border-color: var(--accent-border); }
[data-testid="stCode"] pre { background: var(--bg2) !important; border: 1px solid var(--border); border-radius: 12px; }
[data-testid="stCode"] code { color: var(--text); }
[data-testid="stPopoverBody"] { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 14px !important; color: var(--text); }
[data-testid="stProgress"] [data-testid="stProgressBarTrack"] > div { background: var(--track); }
[data-testid="stProgress"] [role="progressbar"] > div > div { background: linear-gradient(90deg, var(--accent), var(--accent2)) !important; }
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--border); }
[data-testid="stForm"] { border: 0; padding: 0; }
.st-key-mobile_js { position: absolute; width: 0; height: 0; overflow: hidden; }

/* ---------- cards & components ---------- */
[class*="st-key-card_"], .st-key-hero, .st-key-panel_left, .st-key-panel_right, [class*="st-key-tile_"] {
  background: var(--glass); border: 1px solid var(--border); border-radius: var(--r-lg); padding: 1.15rem 1.2rem 1.2rem;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); box-shadow: var(--shadow-sm);
  transition: transform .25s var(--ease), box-shadow .25s var(--ease), border-color .25s; }
[class*="st-key-card_"]:hover { transform: translateY(-3px); border-color: var(--accent-border); box-shadow: var(--shadow-lg); }
[class*="st-key-card_"]:hover .ta-tile-ico { transform: translateY(-2px) scale(1.06); }
.st-key-hero { position: relative; overflow: hidden; padding: 2rem 2rem 1.6rem; border-radius: 24px;
  background: linear-gradient(120deg, var(--accent-soft), transparent 55%), var(--glass); }
.st-key-hero::before, .st-key-hero::after { content: ""; position: absolute; border-radius: 50%; filter: blur(40px); pointer-events: none; }
.st-key-hero::before { width: 320px; height: 320px; right: -60px; top: -120px; background: var(--glow1); animation: ta-orb 14s ease-in-out infinite alternate; }
.st-key-hero::after { width: 240px; height: 240px; right: 180px; bottom: -150px; background: var(--glow2); animation: ta-orb 18s ease-in-out infinite alternate-reverse; }
@keyframes ta-orb { to { transform: translate3d(-30px, 24px, 0) scale(1.1); } }
.st-key-hero > div { position: relative; z-index: 1; }
.ta-kicker { font-size: 12px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; color: var(--accent); }
.ta-h1 { font-family: var(--font-display); font-size: 36px; font-weight: 800; letter-spacing: -0.025em; line-height: 1.15; margin: 6px 0 6px; color: var(--text); }
.ta-h2 { font-family: var(--font-display); font-size: 23px; font-weight: 700; letter-spacing: -0.015em; margin: 4px 0 2px; color: var(--text); }
.ta-h3 { font-family: var(--font-display); font-size: 17px; font-weight: 700; color: var(--text); margin: 0; }
.ta-sub { color: var(--muted); font-size: 15px; margin: 0; }
.ta-small { color: var(--muted); font-size: 12.5px; }
.ta-page-head { display: flex; align-items: center; gap: 14px; margin: 0 0 14px; }
.ta-page-head .ta-tile-ico { width: 46px; height: 46px; border-radius: 14px; }
.ta-section { display: flex; align-items: center; justify-content: space-between; margin: 26px 0 10px; }
.ta-tile-ico { width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; color: var(--accent);
  background: var(--accent-soft); border: 1px solid var(--accent-border); transition: transform .25s var(--ease); flex: 0 0 auto; }
.ta-tile-ico.alt { color: var(--accent2); background: var(--accent2-soft); border-color: rgba(66,214,200,.35); }
.ta-stat { display: flex; flex-direction: column; gap: 6px; }
.ta-stat-top { display: flex; align-items: center; justify-content: space-between; }
.ta-stat-val { font-family: var(--font-display); font-size: 30px; font-weight: 800; letter-spacing: -0.02em; color: var(--text); line-height: 1.1;
  animation: ta-fade-up .6s var(--ease) both; }
.ta-stat-label { font-size: 13.5px; color: var(--text); font-weight: 600; }
.ta-stat-hint { font-size: 12px; color: var(--muted); min-height: 17px; }
[class*="st-key-card_s_"] { height: 100%; }
.ta-clamp { display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.ta-trend { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 999px; background: var(--success-soft); color: var(--success); }
.ta-trend.down { background: var(--error-soft); color: var(--error); }
.ta-trend.flat { background: var(--hover); color: var(--muted); }
.ta-chip { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; margin: 3px 6px 3px 0; border-radius: 999px;
  font-size: 12.5px; color: var(--text); border: 1px solid var(--border); background: var(--card); }
.ta-chip.accent { border-color: var(--accent-border); background: var(--accent-soft); }
.ta-badge { display: inline-block; font-size: 11.5px; font-weight: 600; padding: 3px 9px; border-radius: 999px; letter-spacing: .02em; }
.ta-badge.done { color: var(--success); background: var(--success-soft); }
.ta-badge.prog { color: var(--accent); background: var(--accent-soft); }
.ta-badge.new { color: var(--muted); background: var(--hover); }
.ta-bar { height: 7px; border-radius: 99px; background: var(--track); overflow: hidden; }
.ta-bar > span { display: block; height: 100%; width: var(--w); border-radius: 99px;
  background: linear-gradient(90deg, var(--accent), var(--accent2)); animation: ta-grow 1s var(--ease) both; }
@keyframes ta-grow { from { width: 0; } to { width: var(--w); } }
.ta-ring { position: relative; display: inline-grid; place-items: center; }
.ta-ring svg { transform: rotate(-90deg); }
.ta-ring .fg { stroke: url(#ta-ring-grad); stroke-dasharray: var(--c); stroke-dashoffset: var(--off); animation: ta-ring 1.2s var(--ease) both; }
.ta-ring .bg { stroke: var(--track); }
@keyframes ta-ring { from { stroke-dashoffset: var(--c); } to { stroke-dashoffset: var(--off); } }
.ta-ring b { position: absolute; font-family: var(--font-display); font-weight: 800; color: var(--text); }
.ta-empty { text-align: center; padding: 2.4rem 1.2rem; border: 1px dashed var(--border-strong); border-radius: var(--r-lg); background: var(--glass); }
.ta-empty .ta-tile-ico { margin: 0 auto 12px; width: 52px; height: 52px; border-radius: 16px; }
.ta-empty h4 { font-family: var(--font-display); font-size: 18px; margin: 0 0 4px; color: var(--text); }
.ta-empty p { color: var(--muted); font-size: 14px; margin: 0 auto; max-width: 460px; }
.ta-act { display: flex; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--border); align-items: flex-start; }
.ta-act:last-child { border-bottom: 0; }
.ta-act .ta-tile-ico { width: 32px; height: 32px; border-radius: 10px; }
.ta-act b { font-size: 14px; color: var(--text); font-weight: 500; display: block; }
.ta-kv { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px; }
.ta-kv div { border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; background: var(--card); }
.ta-kv b { display: block; font-family: var(--font-display); font-size: 20px; color: var(--text); }
.ta-kv span { font-size: 12px; color: var(--muted); }
.ta-callout { border-radius: 14px; padding: 14px 16px; border: 1px solid var(--accent-border); background: var(--accent-soft); color: var(--text); }
.ta-answer-final { border-radius: 16px; padding: 16px 18px; border: 1px solid rgba(54,201,145,.45); background: var(--success-soft); }
.ta-answer-final .ta-kicker { color: var(--success); }

/* ---------- tables ---------- */
.stApp [data-testid="stMarkdownContainer"] table { border-collapse: separate; border-spacing: 0; border: 1px solid var(--border);
  border-radius: 12px; overflow: hidden; margin: .6rem 0; font-size: 14px; display: block; overflow-x: auto; width: max-content; max-width: 100%; }
.stApp [data-testid="stMarkdownContainer"] th { background: var(--accent-soft); color: var(--text); font-weight: 600; }
.stApp [data-testid="stMarkdownContainer"] th, .stApp [data-testid="stMarkdownContainer"] td { border: 0; border-bottom: 1px solid var(--border); padding: .5rem .8rem; }

/* ---------- music studio ---------- */
[data-testid="stSlider"] [role="slider"] { box-shadow: 0 0 0 4px var(--accent-soft); }
[data-testid="stSlider"] p, [data-testid="stSliderThumbValue"] { color: var(--text) !important; }
[data-testid="stFileChip"] { background: var(--card) !important; border: 1px solid var(--border); }
[data-testid="stFileChip"] *, [data-testid="stFileUploaderDropzone"] button { color: var(--text) !important; }
[data-testid="stFileChip"] > div:first-child { background: var(--accent-deep) !important; }
[data-testid="stFileChip"] > div:first-child * { color: #fff !important; }
[data-testid="stAudio"] { border-radius: 12px; color-scheme: var(--scheme); }
.ta-mood { display: flex; align-items: center; gap: 14px; }

/* ---------- responsive & accessibility ---------- */
@media (max-width: 1024px) { [data-testid="stMainBlockContainer"] { padding: 1.6rem 1.4rem 5rem; } .ta-h1 { font-size: 31px; } }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 1rem .85rem 5.5rem; }
  .ta-h1 { font-size: 26px; } .ta-h2 { font-size: 21px; } .ta-stat-val { font-size: 26px; }
  .st-key-hero { padding: 1.4rem 1.1rem 1.2rem; }
}
@media (hover: none) {
  [class*="st-key-card_"]:hover, .stApp button:hover { transform: none !important; }
  .stApp button:active, [class*="st-key-card_"]:active { transform: scale(.98) !important; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-iteration-count: 1 !important; transition-duration: 0.001ms !important; }
}
"""



def build_css(theme: str, nav_icons: tuple[tuple[str, str], ...], active: str) -> str:
    tokens = THEMES[theme]
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in tokens.items()) + f"--ico-spark:{icon_uri('sparkles')};}}"
    nav = "".join(f".st-key-nav_{pid}{{--ico:{icon_uri(ico)};}}" for pid, ico in nav_icons)
    act = (f".st-key-nav_{active} button{{background:var(--accent-soft)!important;color:var(--text)!important;"
           f"border-color:var(--accent-border)!important;}}"
           f".st-key-nav_{active} button::after{{content:'';position:absolute;left:5px;top:11px;bottom:11px;width:3px;"
           f"border-radius:3px;background:linear-gradient(var(--accent),var(--accent2));animation:ta-fade-up .3s both;}}")
    return f"<style>{root}{STYLES}{nav}{act}</style>"


def esc(s) -> str:
    return html.escape(str(s))


def md_html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def page_head(ico: str, title: str, subtitle: str) -> None:
    md_html(f'<div class="ta-page-head"><div class="ta-tile-ico">{icon(ico, 22)}</div><div>'
            f'<div class="ta-h2">{esc(title)}</div><p class="ta-sub">{esc(subtitle)}</p></div></div>')


def section(title: str, right: str = "") -> None:
    md_html(f'<div class="ta-section"><div class="ta-h3">{esc(title)}</div><span class="ta-small">{right}</span></div>')


def empty_state(ico: str, title: str, text: str) -> None:
    md_html(f'<div class="ta-empty"><div class="ta-tile-ico">{icon(ico, 24)}</div><h4>{esc(title)}</h4><p>{text}</p></div>')


def bar(pct: float) -> str:
    return f'<div class="ta-bar"><span style="--w:{max(0.0, min(100.0, pct)):.1f}%"></span></div>'


def stat_card(key: str, ico: str, value: str, label: str, hint: str = "", trend: str = "", trend_cls: str = "") -> None:
    with st.container(key=f"card_{key}"):
        t = f'<span class="ta-trend {trend_cls}">{esc(trend)}</span>' if trend else ""
        md_html(f'<div class="ta-stat"><div class="ta-stat-top"><div class="ta-tile-ico">{icon(ico, 19)}</div>{t}</div>'
                f'<div class="ta-stat-val">{esc(value)}</div><div class="ta-stat-label">{esc(label)}</div>'
                f'<div class="ta-stat-hint">{esc(hint)}</div></div>')

"""Visual building blocks for the Streamlit app: theme CSS, generated title
posters, KPI cards with line icons, and a shared Plotly look.

Posters are original SVG artwork generated from each title's genre (colour
palette + a simple motif) and its Bengali name. No real poster or logo is used.
"""
from __future__ import annotations

import hashlib
import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ACCENT = "#e50914"
FONT = "'Inter', 'Noto Sans Bengali', 'Hind Siliguri', 'Nirmala UI', 'Vrinda', sans-serif"

# genre -> (gradient top, gradient bottom, motif colour)
PALETTE = {
    "thriller": ("#7a0c14", "#12070a", "#ff4d5a"),
    "crime": ("#3b3f46", "#0d0e11", "#e0a030"),
    "detective": ("#123a5c", "#07111c", "#5fc4ff"),
    "mystery": ("#0f4b4a", "#061514", "#58e0c8"),
    "horror": ("#3a1450", "#0b0510", "#b580ff"),
    "comedy": ("#c77a00", "#4a2400", "#ffe066"),
    "romance": ("#a3194f", "#2a0716", "#ff9ac0"),
    "drama": ("#2c3570", "#0c0f24", "#9fb0ff"),
    "family": ("#1f6b3f", "#082414", "#9ff0b8"),
    "adventure": ("#9a4a10", "#2b1204", "#ffc078"),
    "musical": ("#5b1f8c", "#170726", "#f5a3ff"),
    "literary_adaptation": ("#6b4a26", "#1e130a", "#f0d6a8"),
    "kids": ("#1478b8", "#06263b", "#ffe680"),
    "historical": ("#5c5a2a", "#1a190a", "#e6dc9a"),
}
REGION_EN = {"kolkata": "Kolkata", "rest_of_wb": "Rest of West Bengal", "bangladesh": "Bangladesh",
             "rest_of_india": "Rest of India", "diaspora": "Diaspora"}
GENRE_EN = {"literary_adaptation": "literary adaptation"}
PLAN_BN = {"monthly": "মাসিক প্ল্যান", "quarterly": "ত্রৈমাসিক প্ল্যান", "annual": "বার্ষিক প্ল্যান"}
GENRE_BN = {
    "detective": "গোয়েন্দা", "mystery": "রহস্য", "thriller": "থ্রিলার", "crime": "অপরাধ", "horror": "ভৌতিক",
    "comedy": "কমেডি", "romance": "প্রেম", "drama": "ড্রামা", "family": "পারিবারিক", "adventure": "অভিযান",
    "musical": "গান", "literary_adaptation": "সাহিত্য", "kids": "ছোটদের", "historical": "ইতিহাস",
}
REGION_BN = {"kolkata": "কলকাতা", "rest_of_wb": "বাকি পশ্চিমবঙ্গ", "bangladesh": "বাংলাদেশ",
             "rest_of_india": "বাকি ভারত", "diaspora": "প্রবাসী"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Noto+Sans+Bengali:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stCaption, h1, h2, h3 {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1300px; }}
h1 {{ font-weight: 800; letter-spacing: -0.5px; }}
.hero {{ border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
        background: radial-gradient(circle at 85% 20%, #e5091455 0, transparent 45%),
                    linear-gradient(120deg, #1b1b22 0%, #2a0d12 100%); }}
.hero h1 {{ margin: 0; font-size: 2.3rem; }}
.hero p {{ margin: 6px 0 0; opacity: .75; font-size: 1.05rem; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin: 6px 0 18px; }}
.kpi {{ background: #1c1c22; border: 1px solid #2c2c34; border-radius: 14px; padding: 14px 16px;
       display: flex; gap: 12px; align-items: center; }}
.kpi svg {{ flex: 0 0 34px; }}
.kpi .v {{ font-size: 1.45rem; font-weight: 800; line-height: 1.1; }}
.kpi .l {{ font-size: .82rem; opacity: .7; }}
.row {{ display: flex; gap: 14px; overflow-x: auto; padding: 4px 2px 12px; scrollbar-width: thin; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 16px; }}
.card {{ flex: 0 0 150px; transition: transform .15s ease; }}
.card:hover {{ transform: translateY(-4px) scale(1.02); }}
.card svg {{ width: 100%; height: auto; border-radius: 10px; display: block; box-shadow: 0 6px 18px #0008; }}
.card .cap {{ font-size: .8rem; opacity: .75; margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.card .bar {{ height: 4px; border-radius: 2px; background: #333; margin-top: 5px; }}
.card .bar > div {{ height: 4px; border-radius: 2px; background: {ACCENT}; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
.tile {{ border-radius: 14px; padding: 16px; background: #1c1c22; border: 1px solid #2c2c34; }}
.tile b {{ display: block; margin-top: 8px; font-size: 1.02rem; }}
.tile span {{ font-size: .8rem; opacity: .65; }}
.foot {{ font-size: .72rem; opacity: .45; margin-top: 28px; }}
</style>
"""

# 24x24 line icons (stroke = currentColor)
ICONS = {
    "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c.6-3.6 3.2-5.5 6.5-5.5s5.9 1.9 6.5 5.5"/><circle cx="17" cy="9" r="2.6"/><path d="M16 14.6c2.8.1 4.8 1.8 5.4 4.9"/>',
    "play": '<rect x="2.5" y="4" width="19" height="16" rx="3"/><path d="M10 9l5 3-5 3z"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    "repeat": '<path d="M4 11V9a3 3 0 0 1 3-3h12l-3-3M20 13v2a3 3 0 0 1-3 3H5l3 3"/>',
    "film": '<rect x="3" y="3" width="18" height="18" rx="2.5"/><path d="M7 3v18M17 3v18M3 8h4M3 16h4M17 8h4M17 16h4"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "trend": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "alert": '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17.2v.3"/>',
    "flask": '<path d="M9 3h6M10 3v6L4.5 19a1.6 1.6 0 0 0 1.4 2.3h12.2a1.6 1.6 0 0 0 1.4-2.3L14 9V3"/><path d="M7.5 15h9"/>',
    "chat": '<path d="M4 5h16v11H9l-5 4z"/><path d="M8 9.5h8M8 12.5h5"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
}


def icon(name: str, color: str = ACCENT, size: int = 30) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def setup_theme():
    st.markdown(CSS, unsafe_allow_html=True)
    tmpl = go.layout.Template(pio.templates["plotly_dark"])
    tmpl.layout.update(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font=dict(family=FONT, size=13), margin=dict(t=30, b=10, l=10, r=10),
                       colorway=[ACCENT, "#5fc4ff", "#ffc078", "#9ff0b8", "#b580ff", "#ff9ac0", "#e6dc9a"])
    pio.templates["ott"] = tmpl
    pio.templates.default = "ott"


def hero(title: str, subtitle: str = ""):
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1>{sub}</div>', unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str]]):
    """items: (icon name, value, label)."""
    cells = "".join(f'<div class="kpi">{icon(i)}<div><div class="v">{html.escape(v)}</div>'
                    f'<div class="l">{html.escape(lbl)}</div></div></div>' for i, v, lbl in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def tiles(items: list[tuple[str, str, str]]):
    """items: (icon name, title, short line)."""
    cells = "".join(f'<div class="tile">{icon(i, size=26)}<b>{html.escape(t)}</b><span>{html.escape(s)}</span></div>'
                    for i, t, s in items)
    st.markdown(f'<div class="tiles">{cells}</div>', unsafe_allow_html=True)


def footer(text: str):
    st.markdown(f'<div class="foot">{html.escape(text)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- posters ---

def _motif(genre: str, c: str, rnd: int) -> str:
    """A simple, abstract shape per genre (all original geometry)."""
    o = rnd % 40
    m = {
        "thriller": f'<g stroke="{c}" stroke-width="5" opacity=".55"><path d="M{-20+o} 40 L{140+o} 200"/><path d="M{10+o} 20 L{170+o} 180"/><path d="M{-40+o} 90 L{90+o} 220" stroke-width="2"/></g>',
        "crime": f'<g fill="{c}" opacity=".35">' + "".join(
            f'<rect x="{8+i*22}" y="{150-((i*37+rnd) % 70)}" width="18" height="{70+((i*37+rnd) % 70)}"/>' for i in range(7)) + "</g>",
        "detective": f'<g stroke="{c}" stroke-width="6" fill="none" opacity=".6"><circle cx="{70+o//2}" cy="95" r="34"/><path d="M{94+o//2} 120 L{128+o//2} 154" stroke-linecap="round"/></g>',
        "mystery": f'<g fill="none" stroke="{c}" stroke-width="4" opacity=".55"><circle cx="80" cy="85" r="20"/><path d="M73 103 L66 145 H94 L87 103"/><circle cx="80" cy="85" r="{44+o//4}" stroke-dasharray="4 8"/></g>',
        "horror": f'<g opacity=".7"><circle cx="{110-o//3}" cy="55" r="24" fill="{c}"/><circle cx="{120-o//3}" cy="48" r="22" fill="#0b0510"/>'
                  f'<path d="M30 200 C35 150 28 130 40 110 M40 140 L60 125 M36 160 L18 148" stroke="{c}" stroke-width="3" fill="none"/></g>',
        "comedy": f'<g fill="{c}" opacity=".55">' + "".join(
            f'<circle cx="{(i*53+rnd) % 160}" cy="{(i*31+rnd*3) % 170 + 10}" r="{4+(i % 4)*3}"/>' for i in range(14)) + "</g>",
        "romance": f'<g fill="none" stroke="{c}" stroke-width="5" opacity=".6"><circle cx="{62+o//4}" cy="90" r="30"/><circle cx="{96+o//4}" cy="90" r="30"/></g>',
        "drama": f'<g fill="none" stroke="{c}" stroke-width="3" opacity=".5">' + "".join(
            f'<path d="M-10 {60+i*22} Q 40 {45+i*22+o//3} 80 {60+i*22} T 170 {60+i*22}"/>' for i in range(5)) + "</g>",
        "family": f'<g fill="none" stroke="{c}" stroke-width="4" opacity=".6"><path d="M35 105 L80 65 L125 105 V150 H35 Z"/>'
                  f'<circle cx="62" cy="125" r="7"/><circle cx="80" cy="122" r="9"/><circle cx="98" cy="125" r="7"/></g>',
        "adventure": f'<g opacity=".55"><path d="M-5 170 L{45+o//3} 80 L95 170 Z" fill="{c}"/><path d="M55 170 L{105+o//3} 60 L165 170 Z" fill="{c}" opacity=".7"/>'
                     f'<circle cx="125" cy="45" r="12" fill="{c}"/></g>',
        "musical": f'<g fill="none" stroke="{c}" stroke-width="3" opacity=".6">' + "".join(
            f'<path d="M0 {70+i*20} C 30 {40+i*20+o//2}, 60 {100+i*20}, 90 {70+i*20} S 150 {40+i*20}, 170 {70+i*20}"/>' for i in range(4)) + "</g>",
        "literary_adaptation": f'<g fill="none" stroke="{c}" stroke-width="3" opacity=".6"><path d="M80 70 C 60 58 35 58 22 64 V150 C 35 144 60 144 80 156 C 100 144 125 144 138 150 V64 C 125 58 100 58 80 70 Z M80 70 V156"/></g>',
        "kids": f'<g fill="{c}" opacity=".6"><path d="M80 52 L91 84 H125 L98 104 L108 136 L80 116 L52 136 L62 104 L35 84 H69 Z"/></g>',
        "historical": f'<g fill="{c}" opacity=".45"><rect x="25" y="62" width="110" height="10"/>' + "".join(
            f'<rect x="{32+i*26}" y="76" width="12" height="74"/>' for i in range(4)) + '<rect x="20" y="152" width="120" height="10"/></g>',
    }
    return m.get(genre, m["drama"])


def poster_svg(title_bn: str, title_en: str, genre: str, origin: str, kind: str, item_id: int,
               badge: str | None = None, tooltip: str = "") -> str:
    top, bottom, motif_c = PALETTE.get(genre, PALETTE["drama"])
    rnd = int(hashlib.md5(str(item_id).encode()).hexdigest(), 16) % 997
    gid = f"g{item_id}"
    lines: list[str] = []
    for w in title_bn.split():  # greedy wrap, at most 3 lines of ~11 characters
        if lines and len(lines[-1]) + 1 + len(w) <= 11:
            lines[-1] += " " + w
        else:
            lines.append(w)
    if len(lines) > 3:
        lines = lines[:2] + [" ".join(lines[2:])]
    longest = max(len(x) for x in lines)
    fs = 22 if longest <= 9 else 18 if longest <= 12 else 14
    y0 = 196 - (len(lines) - 1) * (fs + 4)
    text = "".join(f'<text x="12" y="{y0 + i * (fs + 4)}" font-size="{fs}" font-weight="800" fill="#fff">{html.escape(t)}</text>'
                   for i, t in enumerate(lines))
    made = "বাংলাদেশ" if origin == "BD" else "কলকাতা"
    fmt = "সিরিজ" if kind == "series" else "সিনেমা"
    badge_svg = (f'<rect x="8" y="33" width="40" height="17" rx="8.5" fill="{ACCENT}"/>'
                 f'<text x="28" y="45.5" font-size="10.5" text-anchor="middle" font-weight="700" fill="#fff">{html.escape(badge)}</text>'
                 if badge else "")
    return (
        f'<svg viewBox="0 0 160 240" xmlns="http://www.w3.org/2000/svg" font-family="{html.escape(FONT)}">'
        f'<title>{html.escape(tooltip or title_bn)}</title>'
        f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="{(rnd % 3) / 2}" y2="1">'
        f'<stop offset="0" stop-color="{top}"/><stop offset="1" stop-color="{bottom}"/></linearGradient>'
        f'<linearGradient id="{gid}s" x1="0" y1="0" x2="0" y2="1"><stop offset=".45" stop-color="#000" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="#000" stop-opacity=".85"/></linearGradient></defs>'
        f'<rect width="160" height="240" fill="url(#{gid})"/>{_motif(genre, motif_c, rnd)}'
        f'<rect width="160" height="240" fill="url(#{gid}s)"/>{badge_svg}'
        f'<rect x="6" y="9" width="{int(22 + 6.4 * (len(fmt) + len(made)))}" height="19" rx="9.5" fill="#000" opacity=".5"/>'
        f'<text x="13" y="23" font-size="10" fill="{motif_c}" font-weight="700">{fmt} · {made}</text>'
        f'{text}<text x="12" y="226" font-size="10" fill="#fff" opacity=".6">{html.escape(title_en)}</text></svg>'
    )


def posters(df, caption_col: str | None = None, score_col: str | None = None, grid: bool = False,
            new_after_day: int | None = None):
    """Render a row (or grid) of poster cards from a catalogue slice."""
    cards = []
    smax = float(df[score_col].max()) if score_col and len(df) else 1.0
    for r in df.itertuples():
        genre = str(getattr(r, "primary_genre", None) or str(r.genres).split("|")[0])
        badge = None
        if new_after_day is not None and getattr(r, "release_day", -1) >= new_after_day:
            badge = "নতুন"
        svg = poster_svg(r.title_bn, r.title, genre, r.origin, r.kind, int(r.item_id), badge,
                         tooltip=str(getattr(r, "description_bn", "") or ""))
        cap = f'<div class="cap">{html.escape(str(getattr(r, caption_col)))}</div>' if caption_col else ""
        bar = ""
        if score_col:
            w = max(4, int(100 * float(getattr(r, score_col)) / smax)) if smax else 4
            bar = f'<div class="bar"><div style="width:{w}%"></div></div>'
        cards.append(f'<div class="card">{svg}{cap}{bar}</div>')
    cls = "grid" if grid else "row"
    st.markdown(f'<div class="{cls}">{"".join(cards)}</div>', unsafe_allow_html=True)

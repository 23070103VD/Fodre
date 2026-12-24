"""
Fodre Visual Design System — Harmonious & Eye-Catching Edition.
Palette: Crimson Red (#D62828) · Warm Ivory/White (#FFFDF9 / #FFFFFF) · Radiant Gold (#F7B801).
"""

from __future__ import annotations

FODRE_LOGO_SVG = (
    '<svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs>'
    '<linearGradient id="fodreGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#E63946"/><stop offset="0.55" stop-color="#D62828"/><stop offset="1" stop-color="#8E1515"/>'
    '</linearGradient>'
    '<linearGradient id="goldRim" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#FFE082"/><stop offset="1" stop-color="#F7B801"/>'
    '</linearGradient>'
    '</defs>'
    '<rect x="1.5" y="1.5" width="61" height="61" rx="16" fill="url(#fodreGrad)" stroke="url(#goldRim)" stroke-width="2.5"/>'
    '<path d="M14 22V16C14 14.8954 14.8954 14 16 14H22" stroke="#FFD166" stroke-width="3" stroke-linecap="round"/>'
    '<path d="M50 22V16C50 14.8954 49.1046 14 48 14H42" stroke="#FFD166" stroke-width="3" stroke-linecap="round"/>'
    '<path d="M14 42V48C14 49.1046 14.8954 50 16 50H22" stroke="#FFD166" stroke-width="3" stroke-linecap="round"/>'
    '<path d="M50 42V48C50 49.1046 49.1046 50 48 50H42" stroke="#FFD166" stroke-width="3" stroke-linecap="round"/>'
    '<circle cx="32" cy="22" r="3.2" fill="#FFD166"/>'
    '<path d="M19 39C19 31.8203 24.8203 26 32 26C39.1797 26 45 31.8203 45 39H19Z" fill="#FFFFFF"/>'
    '<rect x="15.5" y="41" width="33" height="4" rx="2" fill="#FFD166"/>'
    '</svg>'
)


def clean_html(html: str) -> str:
    """Strip per-line leading whitespace so Markdown never parses HTML blocks as code blocks."""
    return "\n".join(line.strip() for line in html.splitlines() if line.strip())


FODRE_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --fodre-red: #D62828;
  --fodre-red-dark: #9B1B1B;
  --fodre-ember: #E85D04;
  --fodre-yellow: #F7B801;
  --fodre-yellow-bright: #FFD166;
  --fodre-bg: #FFFDF9;
  --fodre-bg-warm: #FFF5E4;
  --fodre-card: #FFFFFF;
  --fodre-border: #F2DEC1;
  --fodre-ink: #1E1916;
  --fodre-muted: #6C5E53;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: var(--fodre-ink);
}

h1, h2, h3, h4, h5,
.fodre-brand-title, .fodre-kpi-val, .fodre-pred-score {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-variant-numeric: tabular-nums;
}

.stApp {
  background:
    radial-gradient(circle at 8% 4%, rgba(247, 184, 1, 0.10), transparent 34%),
    radial-gradient(circle at 92% 8%, rgba(214, 40, 40, 0.08), transparent 32%),
    linear-gradient(180deg, #FFFDF9 0%, #FFF6E8 100%);
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #FFFFFF 0%, #FFF6E5 100%);
  border-right: 2px solid #F3DCBA;
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
  color: #A4161A;
  font-size: 1.02rem;
  letter-spacing: -0.01em;
}

/* Top Brand Hero Banner — Bold, Harmonious & Eye-Catching */
.fodre-hero {
  position: relative;
  overflow: hidden;
  background: linear-gradient(122deg, #9E1919 0%, #D62828 45%, #E85D04 82%, #F48C06 100%);
  border-radius: 22px;
  padding: 1.5rem 1.9rem;
  color: #FFFFFF;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1.25rem;
  box-shadow: 0 16px 36px rgba(214, 40, 40, 0.24), 0 2px 8px rgba(247, 184, 1, 0.20);
  border: 2px solid #FFD166;
  margin-bottom: 1.25rem;
}
.fodre-hero::before {
  content: "";
  position: absolute;
  top: -60%;
  right: -8%;
  width: 340px;
  height: 340px;
  background: radial-gradient(circle, rgba(255, 209, 102, 0.28) 0%, rgba(255, 209, 102, 0) 70%);
  pointer-events: none;
}
.fodre-hero-left {
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  gap: 1.05rem;
}
.fodre-hero-left svg {
  flex-shrink: 0;
  min-width: 52px;
  filter: drop-shadow(0 6px 12px rgba(92, 16, 16, 0.35));
}
.fodre-brand-title {
  font-size: 2.05rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.05;
  margin: 0;
  color: #FFFFFF;
  text-shadow: 0 2px 10px rgba(90, 12, 12, 0.25);
}
.fodre-brand-sub {
  font-size: 0.94rem;
  color: #FFF6DC;
  margin: 0.3rem 0 0 0;
  font-weight: 500;
}
.fodre-hero-badges {
  position: relative;
  z-index: 1;
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  justify-content: flex-end;
}
.fodre-pill-yellow {
  background: linear-gradient(135deg, #FFE082 0%, #F7B801 100%);
  color: #4A1405;
  font-weight: 800;
  font-size: 0.78rem;
  padding: 0.4rem 0.9rem;
  border-radius: 999px;
  white-space: nowrap;
  box-shadow: 0 4px 12px rgba(74, 20, 5, 0.18);
  letter-spacing: 0.01em;
}
.fodre-pill-white {
  background: rgba(255, 255, 255, 0.18);
  backdrop-filter: blur(8px);
  color: #FFFFFF;
  border: 1px solid rgba(255, 255, 255, 0.45);
  font-weight: 600;
  font-size: 0.78rem;
  padding: 0.4rem 0.9rem;
  border-radius: 999px;
  white-space: nowrap;
}

/* Mode Banner (Live Inference vs Saved Benchmark) */
@keyframes fodrePulse {
  0% { box-shadow: 0 0 0 0 rgba(214, 40, 40, 0.55); }
  70% { box-shadow: 0 0 0 7px rgba(214, 40, 40, 0); }
  100% { box-shadow: 0 0 0 0 rgba(214, 40, 40, 0); }
}
.fodre-pulse-dot {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #D62828;
  animation: fodrePulse 1.8s infinite;
}
.fodre-mode-live {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  background: linear-gradient(90deg, #FFF0F0 0%, #FFF7ED 100%);
  color: #B91C1C;
  border: 1.5px solid #F5B7B1;
  border-radius: 999px;
  padding: 0.34rem 1rem;
  font-size: 0.79rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  margin-bottom: 0.8rem;
  box-shadow: 0 2px 8px rgba(214, 40, 40, 0.08);
}
.fodre-mode-saved {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  background: linear-gradient(90deg, #FFF6D6 0%, #FFECB3 100%);
  color: #7A4B00;
  border: 1.5px solid #F7B801;
  border-radius: 999px;
  padding: 0.34rem 1rem;
  font-size: 0.79rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  margin-bottom: 0.8rem;
  box-shadow: 0 2px 8px rgba(247, 184, 1, 0.16);
}

/* Native Streamlit bordered containers styled as crisp elevated Fodre cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF;
  border: 1.5px solid #F2DEC1 !important;
  border-top: 4px solid #D62828 !important;
  border-radius: 18px !important;
  padding: 1rem 1.15rem !important;
  box-shadow: 0 8px 24px rgba(166, 28, 28, 0.07);
  transition: box-shadow 0.22s ease, transform 0.22s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow: 0 12px 28px rgba(166, 28, 28, 0.11);
}

/* White Culinary Cards (for self-contained HTML blocks) */
.fodre-card {
  background: #FFFFFF;
  border: 1.5px solid #F2DEC1;
  border-radius: 16px;
  padding: 1.15rem 1.35rem;
  box-shadow: 0 6px 18px rgba(130, 74, 24, 0.06);
  margin-bottom: 0.95rem;
}
.fodre-card-accent {
  background: #FFFFFF;
  border: 1.5px solid #F2DEC1;
  border-top: 4px solid #D62828;
  border-radius: 16px;
  padding: 1.15rem 1.35rem;
  box-shadow: 0 8px 22px rgba(214, 40, 40, 0.08);
  margin-bottom: 0.95rem;
}
.fodre-card-gold {
  background: linear-gradient(135deg, #FFFDF4 0%, #FFF2C6 100%);
  border: 1.5px solid #F7B801;
  border-radius: 16px;
  padding: 1.05rem 1.25rem;
  margin-bottom: 0.9rem;
  box-shadow: 0 6px 18px rgba(247, 184, 1, 0.14);
}

/* Prediction Bars */
.fodre-pred-row {
  margin-bottom: 0.78rem;
  padding: 0.45rem 0.65rem;
  border-radius: 12px;
  background: #FFFDF9;
  border: 1px solid #F6E7D0;
}
.fodre-pred-row-top1 {
  background: linear-gradient(90deg, #FFF5F5 0%, #FFFBEB 100%);
  border: 1.5px solid #F4C2A6;
}
.fodre-pred-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 0.3rem;
}
.fodre-pred-name {
  font-weight: 700;
  font-size: 0.97rem;
  color: #1E1916;
}
.fodre-pred-score {
  font-weight: 800;
  font-size: 0.96rem;
  color: #D62828;
}
.fodre-bar-track {
  width: 100%;
  height: 12px;
  background: #F4E8D6;
  border-radius: 999px;
  overflow: hidden;
}
.fodre-bar-fill-top1 {
  height: 100%;
  background: linear-gradient(90deg, #C81D25 0%, #E85D04 55%, #F7B801 100%);
  border-radius: 999px;
  box-shadow: 0 0 10px rgba(214, 40, 40, 0.35);
}
.fodre-bar-fill-other {
  height: 100%;
  background: linear-gradient(90deg, #F7B801 0%, #FFE082 100%);
  border-radius: 999px;
}

/* Tags & Dietary Alerts */
.fodre-tag {
  display: inline-block;
  padding: 0.26rem 0.72rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 700;
  margin: 0.16rem 0.26rem 0.16rem 0;
}
.fodre-tag-red {
  background: #FEECEC;
  color: #B91C1C;
  border: 1px solid #F7BABA;
}
.fodre-tag-yellow {
  background: #FFF3C4;
  color: #7D4E00;
  border: 1px solid #F7C948;
}
.fodre-tag-green {
  background: #E7F7EC;
  color: #196233;
  border: 1px solid #A9DFBF;
}

.fodre-alert-warn {
  background: linear-gradient(90deg, #FFF2E6 0%, #FFF8EE 100%);
  border-left: 5px solid #D62828;
  border-radius: 12px;
  padding: 0.9rem 1.05rem;
  color: #5C1A12;
  font-size: 0.9rem;
  margin-bottom: 0.85rem;
  box-shadow: 0 4px 12px rgba(214, 40, 40, 0.08);
}
.fodre-alert-ok {
  background: linear-gradient(90deg, #EBFAF0 0%, #F4FCF6 100%);
  border-left: 5px solid #2E8540;
  border-radius: 12px;
  padding: 0.9rem 1.05rem;
  color: #174924;
  font-size: 0.9rem;
  margin-bottom: 0.85rem;
}

.fodre-disclaimer {
  background: #FFF9E6;
  border: 1.5px dashed #E6A800;
  border-radius: 12px;
  padding: 0.75rem 1rem;
  font-size: 0.82rem;
  color: #6B4D00;
  margin-top: 0.7rem;
}

/* KPI Mini Tile */
.fodre-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 0.65rem;
  margin: 0.7rem 0;
}
.fodre-kpi-box {
  background: linear-gradient(180deg, #FFFFFF 0%, #FFF9EC 100%);
  border: 1.5px solid #F2DEC1;
  border-top: 3px solid #F7B801;
  border-radius: 14px;
  padding: 0.72rem 0.8rem;
  text-align: center;
  box-shadow: 0 4px 12px rgba(130, 74, 24, 0.05);
  transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}
.fodre-kpi-box:hover {
  transform: translateY(-2px);
  border-top-color: #D62828;
  box-shadow: 0 8px 18px rgba(214, 40, 40, 0.10);
}
.fodre-kpi-val {
  font-size: 1.28rem;
  font-weight: 800;
  color: #D62828;
  line-height: 1.2;
}
.fodre-kpi-lbl {
  font-size: 0.74rem;
  color: #6C5E53;
  font-weight: 600;
  margin-top: 0.2rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

/* Streamlit Tabs — Bold Red-Gold Navigation Pill Bar */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.45rem;
  background: #FFFFFF;
  padding: 0.45rem;
  border-radius: 16px;
  border: 1.5px solid #F2DEC1;
  box-shadow: 0 6px 18px rgba(130, 74, 24, 0.06);
}
.stTabs [data-baseweb="tab"] {
  border-radius: 11px;
  padding: 0.58rem 1.1rem;
  font-weight: 700;
  color: #5E4E42;
  transition: all 0.18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  background: #FFF6DF;
  color: #B91C1C;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, #D62828 0%, #E85D04 100%) !important;
  color: #FFFFFF !important;
  box-shadow: 0 6px 14px rgba(214, 40, 40, 0.28);
}

/* Primary & Secondary Buttons */
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #D62828 0%, #E85D04 100%);
  color: #FFFFFF;
  border: 1.5px solid #FFD166;
  border-radius: 12px;
  font-weight: 700;
  letter-spacing: 0.01em;
  box-shadow: 0 6px 16px rgba(214, 40, 40, 0.24);
  transition: transform 0.16s ease, box-shadow 0.16s ease;
}
.stButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #B91C1C 0%, #D62828 100%);
  border-color: #F7B801;
  transform: translateY(-1px);
  box-shadow: 0 10px 22px rgba(214, 40, 40, 0.32);
}
.stButton > button[kind="secondary"] {
  background: #FFFFFF;
  color: #9E1B1B;
  border: 1.5px solid #EBC999;
  border-radius: 12px;
  font-weight: 600;
  transition: all 0.16s ease;
}
.stButton > button[kind="secondary"]:hover {
  background: #FFF6DC;
  border-color: #D62828;
  transform: translateY(-1px);
}

/* Recipe Step Card */
.fodre-step {
  display: flex;
  gap: 0.8rem;
  align-items: flex-start;
  padding: 0.72rem 0.9rem;
  background: #FFFDF8;
  border: 1px solid #F3E2C6;
  border-radius: 13px;
  margin-bottom: 0.55rem;
  transition: border-color 0.18s ease, transform 0.18s ease;
}
.fodre-step:hover {
  border-color: #F7B801;
  transform: translateX(3px);
}
.fodre-step-num {
  min-width: 30px;
  height: 30px;
  border-radius: 999px;
  background: linear-gradient(135deg, #D62828 0%, #E85D04 100%);
  color: #FFFFFF;
  font-weight: 800;
  font-size: 0.84rem;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 2px solid #FFD166;
  box-shadow: 0 3px 8px rgba(214, 40, 40, 0.22);
}

/* Live Camera Viewfinder Styling (Laptop & Mobile) */
div[data-testid="stCameraInput"] {
  background: linear-gradient(180deg, #FFFDF8 0%, #FFF4D9 100%);
  border: 2px solid #D62828;
  border-radius: 16px;
  padding: 0.55rem;
  box-shadow: 0 8px 22px rgba(214, 40, 40, 0.14);
}
div[data-testid="stCameraInput"] video,
div[data-testid="stCameraInput"] img {
  border-radius: 12px !important;
}
div[data-testid="stCameraInput"] button {
  background: linear-gradient(135deg, #D62828 0%, #E85D04 100%) !important;
  color: #FFFFFF !important;
  border: 1.5px solid #FFD166 !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
}

/* Instant Scan HUD Card (shows key dish info immediately after camera snap) */
.fodre-scan-hud {
  background: linear-gradient(135deg, #B81D24 0%, #D62828 58%, #E86F0C 100%);
  color: #FFFFFF;
  border: 2px solid #FFD166;
  border-radius: 16px;
  padding: 1rem 1.15rem;
  margin-bottom: 0.9rem;
  box-shadow: 0 10px 24px rgba(214, 40, 40, 0.22);
}
.fodre-scan-hud-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.45rem;
}
.fodre-scan-hud-title {
  font-size: 1.32rem;
  font-weight: 800;
  color: #FFFFFF;
  line-height: 1.15;
}
.fodre-scan-hud-meta {
  font-size: 0.83rem;
  color: #FFF4D6;
  margin-top: 0.2rem;
}
.fodre-scan-hud-macros {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.45rem;
  margin-top: 0.72rem;
}
.fodre-hud-stat {
  background: rgba(255, 255, 255, 0.15);
  border: 1px solid rgba(255, 209, 102, 0.45);
  border-radius: 10px;
  padding: 0.4rem 0.3rem;
  text-align: center;
}
.fodre-hud-stat-val {
  font-size: 1.0rem;
  font-weight: 800;
  color: #FFD166;
}
.fodre-hud-stat-lbl {
  font-size: 0.7rem;
  color: #FFFFFF;
  font-weight: 600;
}

/* Mobile Responsive Polish (Smartphones <= 768px) */
@media (max-width: 768px) {
  .fodre-hero {
    flex-direction: column;
    align-items: flex-start;
    padding: 1.05rem 1.15rem;
    gap: 0.75rem;
  }
  .fodre-brand-title {
    font-size: 1.55rem;
  }
  .fodre-hero-badges {
    justify-content: flex-start;
  }
  .fodre-scan-hud-macros {
    grid-template-columns: repeat(2, 1fr);
  }
  .fodre-kpi-grid {
    grid-template-columns: repeat(2, 1fr);
  }
}
</style>
"""

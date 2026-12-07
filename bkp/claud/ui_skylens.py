"""Capa visual de SkyLens: estilos globales y componentes HTML reutilizables.

Todo lo que se dibuja con HTML/CSS vive acá para que ``app.py`` quede enfocado en la
lógica. Ningún componente toca la base de datos ni los modelos.
"""

from __future__ import annotations

import html
import math
import re
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Constantes de diseño
# ---------------------------------------------------------------------------

ESCALA_MAX_KM = 13.0
CORTE_BAJAS_KM = 2.0
CORTE_MEDIAS_KM = 6.0

COLOR_SOL = "#F2A22B"
COLOR_ZENIT = "#1B5FAA"
COLOR_HORIZONTE = "#4FA3E0"
COLOR_TINTA = "#0C1E3A"
COLOR_LLUVIA = "#8CC4EC"

PISOS: Dict[str, Dict[str, str]] = {
    "baja": {"nombre": "Nubes bajas", "color": "#2F7FB8"},
    "media": {"nombre": "Nubes medias", "color": "#6BA6E3"},
    "alta": {"nombre": "Nubes altas", "color": "#9CCBF0"},
    "vertical": {"nombre": "Desarrollo vertical", "color": "#7B52AB"},
}

DIAS_CORTOS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


DIAS_ES = {
    "Monday": "lunes", "Tuesday": "martes", "Wednesday": "miércoles", "Thursday": "jueves",
    "Friday": "viernes", "Saturday": "sábado", "Sunday": "domingo",
}


def traducir_dias(texto: str) -> str:
    for en, es in DIAS_ES.items():
        texto = texto.replace(en, es)
    return texto


def h(valor: Any) -> str:
    """Escapa texto dinámico antes de insertarlo en HTML."""
    return html.escape(str(valor), quote=True)


def _compacto(fragmento: str) -> str:
    """Quita indentación y líneas vacías: Markdown corta los bloques HTML en las líneas
    en blanco y toma como código las que empiezan con 4 espacios."""
    return "\n".join(l.strip() for l in fragmento.splitlines() if l.strip())


def render(fragmento: str) -> None:
    st.markdown(_compacto(fragmento), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Estilos globales
# ---------------------------------------------------------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root{
  --ink:#0C1E3A; --ink-2:#2A4263; --muted:#5A6F8E;
  --zenith:#1B5FAA; --zenith-d:#134A88; --horizon:#4FA3E0;
  --haze:#EEF5FC; --haze-2:#E1EDF9; --line:#D9E6F3;
  --sun:#F2A22B; --ok:#1F9D6B; --bad:#D14343;
  --f-display:'Sora','Manrope',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
  --f-body:'Manrope',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
  --shadow:0 1px 2px rgba(12,30,58,.05),0 10px 28px rgba(19,74,136,.08);
}

/* ---------- Base ---------- */
html, body, .stApp,
.stApp :is(p,span,div,label,li,input,textarea,button,select,td,th,a,small,summary):not([data-testid="stIconMaterial"]):not(.material-icons){
  font-family:var(--f-body);
}
.stApp :is(h1,h2,h3,h4){font-family:var(--f-display);letter-spacing:-.01em;color:var(--ink);}
.stApp{
  background:
    radial-gradient(1100px 420px at 88% -90px,#CFE4F8 0%,rgba(207,228,248,0) 72%),
    linear-gradient(180deg,#EAF3FC 0,#F5F9FD 360px,#F7FAFD 100%);
  color:var(--ink);
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stAppDeployButton"],.stDeployButton{display:none!important;}
[data-testid="stMainBlockContainer"], .block-container{
  max-width:1180px;padding:3.4rem 1.4rem 4rem;
}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line);}
:focus-visible{outline:3px solid rgba(79,163,224,.55)!important;outline-offset:2px;}

/* ---------- Hero ---------- */
.stApp .hero{
  position:relative;overflow:hidden;isolation:isolate;
  border-radius:24px;padding:1.8rem 2rem 1.6rem;margin-bottom:1.1rem;color:#fff;
  background:linear-gradient(135deg,#0C1E3A 0%,#144A87 50%,#3A8DD3 100%);
  box-shadow:0 18px 44px rgba(12,30,58,.22);
}
.stApp .hero-clouds{position:absolute;inset:0;width:100%;height:100%;z-index:-1;pointer-events:none;}
.stApp .hero-clouds .drift{animation:drift 40s ease-in-out infinite alternate;}
@keyframes drift{from{transform:translateX(0)}to{transform:translateX(-40px)}}
.stApp .hero .brand{display:flex;align-items:center;gap:.6rem;font:700 .98rem var(--f-display);color:#fff;}
.stApp .hero h1{
  font:700 2.2rem/1.1 var(--f-display);letter-spacing:-.02em;color:#fff;
  margin:.95rem 0 .5rem;padding:0;max-width:22ch;text-wrap:balance;
}
.stApp .hero p{margin:0;max-width:58ch;font-size:1.02rem;line-height:1.55;color:rgba(255,255,255,.9);}
.stApp .hero-steps{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.15rem;}
.stApp .hero-step{
  display:inline-flex;align-items:center;gap:.5rem;
  background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.3);
  border-radius:999px;padding:.3rem .85rem .3rem .3rem;font-size:.86rem;font-weight:600;color:#fff;
  backdrop-filter:blur(4px);
}
.stApp .hero-step i{
  font-style:normal;display:grid;place-items:center;width:22px;height:22px;border-radius:50%;
  background:#fff;color:var(--zenith-d);font-size:.76rem;font-weight:800;
}

/* ---------- Tarjetas ---------- */
.stApp [class*="st-key-card"]{
  background:#fff;border:1px solid var(--line);border-radius:20px;
  padding:1.15rem 1.3rem 1.25rem;box-shadow:var(--shadow);
}
.stApp .sec{display:flex;align-items:center;gap:.55rem;margin:0;}
.stApp .sec h3{font:700 1.14rem var(--f-display);margin:0;padding:0;color:var(--ink);}
.stApp .sec-ico{
  display:grid;place-items:center;width:30px;height:30px;border-radius:10px;
  background:var(--haze);font-size:1rem;
}
.stApp .sec-sub{margin:.25rem 0 .2rem;color:var(--muted);font-size:.92rem;line-height:1.45;}

/* ---------- Resultado de clasificación ---------- */
.stApp .res-head{display:flex;gap:1rem;justify-content:space-between;align-items:flex-start;}
.stApp .res-head h2{font:700 1.75rem/1.15 var(--f-display);margin:.55rem 0 .3rem;padding:0;color:var(--ink);}
.stApp .res-sub{color:var(--muted);font-size:.86rem;line-height:1.5;}
.stApp .res-sub code{background:var(--haze);color:var(--ink-2);padding:.05rem .4rem;border-radius:6px;font-size:.8rem;}
.stApp .chips{display:flex;flex-wrap:wrap;gap:.4rem;}
.stApp .chip{
  display:inline-flex;align-items:center;gap:.4rem;border-radius:999px;padding:.22rem .7rem;
  font-size:.8rem;font-weight:700;background:var(--haze);color:var(--ink-2);border:1px solid var(--line);
}
.stApp .chip .dot{width:9px;height:9px;border-radius:50%;background:var(--c,var(--zenith));}
.stApp .chip.ok{background:#E6F6EF;border-color:#BFE6D4;color:#13704B;}
.stApp .chip.fix{background:#FFF3DE;border-color:#F6D9A5;color:#8A5A07;}

.stApp .ring{
  --p:0;--rc:var(--zenith);flex:none;width:96px;height:96px;border-radius:50%;display:grid;place-items:center;
  background:conic-gradient(var(--rc) calc(var(--p)*1%),var(--haze-2) 0);
}
.stApp .ring-in{
  width:76px;height:76px;border-radius:50%;background:#fff;display:grid;place-content:center;text-align:center;
}
.stApp .ring-in b{font:700 1.45rem/1 var(--f-display);color:var(--ink);}
.stApp .ring-in b small{font-size:.8rem;color:var(--muted);margin-left:1px;}
.stApp .ring-in span{font-size:.62rem;color:var(--muted);margin-top:2px;}

/* Medidor de altitud */
.stApp .gauge-wrap{margin:1.05rem 0 .3rem;}
.stApp .gauge-cap{display:flex;justify-content:space-between;gap:.6rem;flex-wrap:wrap;font-size:.86rem;color:var(--muted);margin-bottom:.55rem;}
.stApp .gauge-cap b{color:var(--ink);}
.stApp .gauge{position:relative;padding:0 0 1.4rem;}
.stApp .g-track{margin-top:2px;}
.stApp .g-track{position:relative;display:flex;height:30px;}
.stApp .g-names{display:flex;margin-bottom:.4rem;}
.stApp .g-names span{text-align:center;font-size:.72rem;font-weight:700;color:var(--ink-2);}
.stApp .g-baja{background:#2F7FB8;color:#fff;border-radius:10px 0 0 10px;}
.stApp .g-media{background:#6BA6E3;color:var(--ink);}
.stApp .g-alta{background:#B5D8F4;color:var(--ink);border-radius:0 10px 10px 0;}
.stApp .g-range{
  position:absolute;top:-5px;bottom:-5px;border:3px solid var(--ink);border-radius:10px;
  background:transparent;box-shadow:0 3px 10px rgba(12,30,58,.28);
}
.stApp .g-ticks{position:absolute;left:0;right:0;bottom:0;height:1rem;}
.stApp .g-ticks span{position:absolute;font-size:.7rem;color:var(--muted);transform:translateX(-50%);white-space:nowrap;}
.stApp .g-ticks span.first{transform:none;}
.stApp .g-ticks span.last{transform:translateX(-100%);}

/* Fichas de datos */
.stApp .alts{display:grid;gap:.45rem;margin:.9rem 0 .2rem;}
.stApp .alts-t{font-size:.86rem;color:var(--muted);font-weight:600;}
.stApp .alt{display:grid;grid-template-columns:minmax(100px,38%) 1fr 56px;align-items:center;gap:.6rem;font-size:.88rem;}
.stApp .alt-bar{height:8px;border-radius:99px;background:var(--haze-2);overflow:hidden;}
.stApp .alt-bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--horizon),var(--zenith));}
.stApp .alt b{text-align:right;white-space:nowrap;}
.stApp .facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.7rem;margin-top:.9rem;}
.stApp .fact{background:var(--haze);border-radius:14px;padding:.75rem .95rem;}
.stApp .fact h4{margin:0 0 .22rem;font:700 .82rem var(--f-body);color:var(--zenith-d);padding:0;}
.stApp .fact p{margin:0;font-size:.92rem;line-height:1.5;color:var(--ink-2);}
.stApp .signal{
  margin-top:.8rem;padding:.85rem 1rem;border-left:4px solid var(--sun);background:#FFF8EC;
  border-radius:0 14px 14px 0;font-size:.93rem;line-height:1.55;color:var(--ink-2);
}
.stApp .signal p{margin:0 0 .35rem;}
.stApp .signal p:last-child{margin:0;}
.stApp .signal strong,.stApp .callout strong{color:var(--ink);}
.stApp .callout{
  margin:.5rem 0;padding:.8rem 1rem;border-left:4px solid var(--zenith);background:var(--haze);
  border-radius:0 14px 14px 0;font-size:.93rem;line-height:1.5;color:var(--ink-2);
}
.stApp .callout.ia{border-left-color:#7B52AB;background:#F5F0FB;}

/* ---------- Clima ---------- */
.stApp .wx-hero{
  display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap;
  border-radius:20px;padding:1.2rem 1.5rem;color:#fff;margin:.2rem 0 .8rem;
  background:linear-gradient(120deg,#144A87 0%,#3A8DD3 100%);box-shadow:0 14px 30px rgba(19,74,136,.25);
}
.stApp .wx-loc{font-weight:700;font-size:1rem;color:#fff;}
.stApp .wx-coords{font-size:.78rem;color:rgba(255,255,255,.75);margin-top:.1rem;}
.stApp .wx-temp{font:700 3.3rem/1 var(--f-display);margin:.6rem 0 .25rem;color:#fff;}
.stApp .wx-temp small{font-size:1.3rem;font-weight:600;margin-left:.15rem;}
.stApp .wx-cond{font-size:1rem;color:rgba(255,255,255,.92);}
.stApp .wx-ico svg{width:96px;height:96px;filter:drop-shadow(0 6px 10px rgba(12,30,58,.25));}

.stApp .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.7rem;margin:.5rem 0 .7rem;}
.stApp .stat{background:#fff;border:1px solid var(--line);border-radius:16px;padding:.8rem .95rem;}
.stApp .stat-v{font:700 1.55rem/1.1 var(--f-display);color:var(--ink);}
.stApp .stat-v small{font:600 .85rem var(--f-body);color:var(--muted);margin-left:.2rem;}
.stApp .stat-l{font-size:.82rem;color:var(--muted);margin-top:.3rem;}

.stApp .fc{
  display:grid;grid-auto-flow:column;grid-auto-columns:minmax(124px,1fr);gap:.6rem;
  overflow-x:auto;padding:.3rem .15rem .7rem;scroll-snap-type:x proximity;-webkit-overflow-scrolling:touch;
}
.stApp .fc-day{
  scroll-snap-align:start;background:#fff;border:1px solid var(--line);border-radius:16px;
  padding:.8rem .7rem;text-align:center;
}
.stApp .fc-day.hoy{border-color:var(--zenith);box-shadow:0 0 0 3px rgba(27,95,170,.13);}
.stApp .fc-d{font-weight:800;font-size:.88rem;color:var(--ink);}
.stApp .fc-date{font-size:.74rem;color:var(--muted);}
.stApp .fc-ico svg{width:48px;height:48px;margin:.35rem 0 .1rem;}
.stApp .fc-st{font-size:.78rem;font-weight:700;color:var(--ink-2);min-height:2.3em;line-height:1.25;}
.stApp .fc-t{font:700 1.08rem var(--f-display);color:var(--ink);margin-top:.15rem;}
.stApp .fc-t span{color:var(--muted);font-weight:500;}
.stApp .fc-rain{margin-top:.5rem;font-size:.74rem;color:var(--zenith-d);font-weight:600;}
.stApp .fc-rain i{display:block;height:5px;border-radius:99px;background:var(--haze-2);margin-top:.25rem;overflow:hidden;}
.stApp .fc-rain i b{display:block;height:100%;background:var(--horizon);border-radius:99px;}

/* ---------- Guía de nubes ---------- */
.stApp .gcard h3{font:700 1.15rem var(--f-display);margin:.5rem 0 .1rem;padding:0;color:var(--ink);}
.stApp .gcard .sub{font-size:.86rem;color:var(--muted);}
.stApp .gcard details{margin-top:.6rem;border-top:1px dashed var(--line);padding-top:.5rem;}
.stApp .gcard summary{cursor:pointer;font-weight:700;font-size:.9rem;color:var(--zenith-d);padding:.35rem 0;list-style:none;}
.stApp .gcard summary::-webkit-details-marker{display:none;}
.stApp .gcard summary::after{content:" ▾";}
.stApp .gcard details[open] summary::after{content:" ▴";}
.stApp .gcard details p{margin:.45rem 0;font-size:.9rem;line-height:1.5;color:var(--ink-2);}

/* ---------- Barra lateral ---------- */
.stApp .side-brand{display:flex;align-items:center;gap:.65rem;margin:.2rem 0 .6rem;}
.stApp .side-brand b{font:700 1.15rem var(--f-display);color:var(--ink);}
.stApp .side-brand span{display:block;font-size:.76rem;color:var(--muted);font-weight:500;}

.stApp .foot{text-align:center;color:var(--muted);font-size:.8rem;margin:2.2rem 0 0;line-height:1.6;}

/* ---------- Pestañas (escritorio: píldora · móvil: barra inferior) ---------- */
.stApp [role="tablist"]{
  gap:.3rem;background:#fff;padding:.35rem;border-radius:16px;border:1px solid var(--line);
  box-shadow:var(--shadow);margin-bottom:.9rem;overflow-x:auto;
}
.stApp [role="tablist"] .react-aria-SelectionIndicator,
.stApp [data-baseweb="tab-highlight"],.stApp [data-baseweb="tab-border"]{display:none!important;}
.stApp [role="tab"]{
  height:46px;padding:0 1.1rem;border-radius:12px;background:transparent;flex:1 1 auto;
  display:flex;align-items:center;justify-content:center;
  color:var(--ink-2);font-weight:700;border:0;transition:background .15s,color .15s;
}
.stApp [role="tab"] p{
  margin:0;display:flex;align-items:center;justify-content:center;gap:.45rem;
  font-size:.95rem;font-weight:700;color:inherit;
}
.stApp [role="tab"] p span[translate="no"],.stApp [role="tab"] [data-testid="stIconMaterial"]{font-size:1.3rem;vertical-align:middle;}
.stApp [role="tab"]:hover:not([aria-selected="true"]){background:var(--haze);color:var(--zenith-d);}
.stApp [role="tab"][aria-selected="true"]{
  background:linear-gradient(135deg,var(--zenith),#2B7BCB);color:#fff;box-shadow:0 6px 14px rgba(27,95,170,.28);
}
.stApp [role="tab"][aria-selected="true"] p{color:#fff;}

/* ---------- Widgets de Streamlit ---------- */
.stApp [data-testid^="stBaseButton"]{
  border-radius:12px;min-height:46px;font-weight:700;transition:transform .12s,box-shadow .12s,filter .12s,background .12s;
}
.stApp [data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,var(--zenith),#2B7BCB);border:0;color:#fff;box-shadow:0 8px 18px rgba(27,95,170,.28);
}
.stApp [data-testid="stBaseButton-primary"] p{color:#fff;}
.stApp [data-testid="stBaseButton-primary"]:hover{filter:brightness(1.07);transform:translateY(-1px);}
.stApp [data-testid="stBaseButton-primary"]:active{transform:translateY(0);}
.stApp [data-testid="stBaseButton-primary"]:disabled{background:#C5D6E8;box-shadow:none;filter:none;transform:none;}
.stApp [data-testid="stBaseButton-secondary"]{background:#fff;border:1px solid var(--line);color:var(--ink);}
.stApp [data-testid="stBaseButton-secondary"]:hover{border-color:var(--horizon);background:var(--haze);color:var(--zenith-d);}

.stApp [data-baseweb="input"],.stApp [data-baseweb="select"]>div,.stApp [data-baseweb="textarea"]{
  border-radius:12px;background:#fff;border:1px solid var(--line);min-height:44px;
}
.stApp [data-baseweb="input"]>div{background:transparent;}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="select"]>div:focus-within{
  border-color:var(--zenith);box-shadow:0 0 0 3px rgba(27,95,170,.15);
}
.stApp [data-testid="stFileUploaderDropzone"]{
  border:2px dashed #9CC3E8;background:var(--haze);border-radius:16px;padding:1.1rem;
}
.stApp [data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:#fff;}
.stApp [data-testid="stExpander"] summary{font-weight:700;}
.stApp [data-testid="stAlert"]{border-radius:14px;}
.stApp [data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;}
.stApp [data-testid="stImage"] img{border-radius:14px;}
.stApp [data-testid="stCameraInput"] video,.stApp [data-testid="stCameraInput"] img{border-radius:14px;}
.stApp [data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:16px;padding:.8rem 1rem;}
.stApp [data-testid="stToast"]{border-radius:14px;}

/* ---------- Móvil / tablet vertical ---------- */
@media (max-width:768px){
  [data-testid="stMainBlockContainer"], .block-container{padding:3.2rem .8rem 7.5rem;}
  .stApp .hero{padding:1.25rem 1.15rem 1.15rem;border-radius:20px;}
  .stApp .hero h1{font-size:1.6rem;margin-top:.75rem;}
  .stApp .hero p{font-size:.95rem;}
  .stApp .hero-step{font-size:.8rem;}
  .stApp [class*="st-key-card"]{padding:.95rem 1rem 1.05rem;border-radius:18px;}
  .stApp .res-head h2{font-size:1.4rem;}
  .stApp .ring{width:78px;height:78px;}
  .stApp .ring-in{width:62px;height:62px;}
  .stApp .ring-in b{font-size:1.15rem;}
  .stApp .ring-in span{font-size:.55rem;}
  .stApp .wx-temp{font-size:2.7rem;}
  .stApp .wx-ico svg{width:72px;height:72px;}
  .stApp .alt{grid-template-columns:minmax(90px,40%) 1fr 52px;}
  .stApp input,.stApp textarea,.stApp [data-baseweb="select"] div{font-size:16px;}

  /* Navegación inferior estilo app */
  .stApp [role="tablist"]{
    position:fixed;left:0;right:0;bottom:0;z-index:999;margin:0;gap:0;justify-content:space-between;
    border:0;border-top:1px solid var(--line);border-radius:18px 18px 0 0;
    padding:.4rem .4rem calc(.4rem + env(safe-area-inset-bottom,0px));
    background:rgba(255,255,255,.97);backdrop-filter:blur(10px);box-shadow:0 -8px 26px rgba(12,30,58,.12);
  }
  .stApp [role="tab"]{flex:1 1 0;min-width:0;height:56px;padding:0 .1rem;border-radius:14px;}
  .stApp [role="tab"] p{flex-direction:column;gap:.1rem;font-size:.68rem;line-height:1.1;}
  .stApp [role="tab"] p span[translate="no"],.stApp [role="tab"] [data-testid="stIconMaterial"]{font-size:1.5rem;}
  .stApp [role="tab"][aria-selected="true"]{box-shadow:none;}
}

@media (prefers-reduced-motion:reduce){
  .stApp *{animation:none!important;transition:none!important;}
}
"""


def inyectar_estilos() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Íconos
# ---------------------------------------------------------------------------

_NUBE = (
    '<path d="M14 37h20a9 9 0 0 0 1.4-17.9A12 12 0 0 0 12.2 23 7 7 0 0 0 14 37z" '
    'fill="#FFFFFF" stroke="#9DBBDD" stroke-width="1.6" stroke-linejoin="round"/>'
)
_NUBE_GRIS = _NUBE.replace('fill="#FFFFFF"', 'fill="#C9D6E6"')


def _sol(cx: float, cy: float, r: float) -> str:
    rayos = ""
    for i in range(8):
        a = math.radians(i * 45)
        x1, y1 = cx + math.cos(a) * (r + 3), cy + math.sin(a) * (r + 3)
        x2, y2 = cx + math.cos(a) * (r + 7), cy + math.sin(a) * (r + 7)
        rayos += (
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{COLOR_SOL}" stroke-width="2.4" stroke-linecap="round"/>'
        )
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{COLOR_SOL}"/>{rayos}'


def icono_clima(tipo: str) -> str:
    """SVG inline (viewBox 48x48) según el tipo de clima."""
    cuerpo = ""
    if tipo == "sol":
        cuerpo = _sol(24, 24, 9)
    elif tipo == "parcial":
        cuerpo = _sol(18, 17, 7) + _NUBE
    elif tipo == "nublado":
        cuerpo = _NUBE_GRIS
    elif tipo == "niebla":
        cuerpo = (
            _NUBE
            + '<line x1="10" y1="41" x2="38" y2="41" stroke="#9DBBDD" stroke-width="2.4" stroke-linecap="round"/>'
        )
    elif tipo == "lluvia":
        gotas = "".join(
            f'<line x1="{x}" y1="39" x2="{x - 2}" y2="45" stroke="{COLOR_HORIZONTE}" stroke-width="2.6" stroke-linecap="round"/>'
            for x in (17, 25, 33)
        )
        cuerpo = _NUBE_GRIS + gotas
    elif tipo == "nieve":
        puntos = "".join(f'<circle cx="{x}" cy="42" r="2" fill="#9CCBF0"/>' for x in (17, 25, 33))
        cuerpo = _NUBE_GRIS + puntos
    elif tipo == "tormenta":
        cuerpo = (
            _NUBE_GRIS.replace("#C9D6E6", "#9DAEC6")
            + f'<polygon points="26,33 20,43 25,43 23,49 32,38 27,38 29,33" fill="{COLOR_SOL}"/>'
        )
    elif tipo == "viento":
        cuerpo = (
            '<path d="M8 18h22a5 5 0 1 0-5-5" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"/>'
            '<path d="M8 26h30a5 5 0 1 1-5 5" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"/>'
            '<path d="M8 34h16" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"/>'
        )
    else:
        cuerpo = _sol(18, 17, 7) + _NUBE
    return f'<svg viewBox="0 0 48 48" role="img" aria-hidden="true">{cuerpo}</svg>'


def tipo_desde_wmo(codigo: Any) -> str:
    try:
        c = int(codigo)
    except (TypeError, ValueError):
        return "parcial"
    if c in (0, 1):
        return "sol"
    if c == 2:
        return "parcial"
    if c == 3:
        return "nublado"
    if c in (45, 48):
        return "niebla"
    if c in (71, 73, 75, 77, 85, 86):
        return "nieve"
    if c >= 95:
        return "tormenta"
    if 51 <= c <= 67 or 80 <= c <= 82:
        return "lluvia"
    return "parcial"


def tipo_desde_estado(estado: str) -> str:
    e = (estado or "").lower()
    if "lluvia" in e or "tormenta" in e:
        return "tormenta" if "tormenta" in e else "lluvia"
    if "inestable" in e:
        return "lluvia"
    if "ventoso" in e:
        return "viento"
    if "cálido" in e or "calido" in e:
        return "sol"
    return "parcial"


# ---------------------------------------------------------------------------
# Componentes
# ---------------------------------------------------------------------------

def _logo(size: int = 34) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 40 40" aria-hidden="true">'
        '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#4FA3E0"/><stop offset="1" stop-color="#1B5FAA"/></linearGradient></defs>'
        '<rect width="40" height="40" rx="12" fill="url(#lg)"/>'
        '<circle cx="20" cy="20" r="9.5" fill="none" stroke="#fff" stroke-width="2.4"/>'
        f'<circle cx="23.5" cy="16.5" r="3.4" fill="{COLOR_SOL}"/>'
        '<path d="M11 25.5c2.5-2 5.5-2.2 8-.6 2.2 1.4 5 1.3 7.6-.4" fill="none" stroke="#fff" '
        'stroke-width="2.2" stroke-linecap="round"/></svg>'
    )


def hero() -> None:
    render(
        f"""
        <div class="hero">
        <svg class="hero-clouds" viewBox="0 0 1200 300" preserveAspectRatio="xMaxYMax slice" aria-hidden="true">
        <defs><radialGradient id="sunglow" cx="50%" cy="50%" r="50%">
        <stop offset="0" stop-color="#F2A22B" stop-opacity=".55"/><stop offset="1" stop-color="#F2A22B" stop-opacity="0"/>
        </radialGradient></defs>
        <circle cx="1040" cy="70" r="150" fill="url(#sunglow)"/>
        <g class="drift" fill="#fff">
        <g opacity=".10"><circle cx="760" cy="215" r="58"/><circle cx="835" cy="190" r="82"/><circle cx="930" cy="212" r="62"/><rect x="705" y="212" width="290" height="70" rx="35"/></g>
        <g opacity=".15"><circle cx="1010" cy="258" r="50"/><circle cx="1085" cy="232" r="70"/><circle cx="1165" cy="256" r="52"/><rect x="960" y="256" width="260" height="60" rx="30"/></g>
        <g opacity=".07"><circle cx="470" cy="250" r="44"/><circle cx="530" cy="228" r="62"/><circle cx="600" cy="250" r="46"/><rect x="430" y="250" width="215" height="56" rx="28"/></g>
        </g></svg>
        <div class="brand">{_logo(30)}<span>SkyLens</span></div>
        <h1>Mirá el cielo. Entendé el tiempo.</h1>
        <p>Identificá nubes con IA, validá cada resultado para que el modelo aprenda y consultá el clima y los patrones de cualquier localidad argentina.</p>
        <div class="hero-steps">
        <span class="hero-step"><i>1</i>Subí fotos o elegí ciudad</span>
        <span class="hero-step"><i>2</i>Analizá o predecí</span>
        <span class="hero-step"><i>3</i>Verificá aciertos y entrená</span>
        </div>
        </div>
        """
    )


def marca_sidebar() -> None:
    render(
        f"""
        <div class="side-brand">{_logo(38)}<div><b>SkyLens</b><span>Observatorio de nubes y clima</span></div></div>
        """
    )


def titulo_seccion(titulo: str, subtitulo: str = "", icono: str = "") -> None:
    ico = f'<span class="sec-ico">{icono}</span>' if icono else ""
    sub = f'<p class="sec-sub">{h(subtitulo)}</p>' if subtitulo else ""
    render(f'<div class="sec">{ico}<h3>{h(titulo)}</h3></div>{sub}')


def piso_clave(piso: str) -> str:
    p = (piso or "").lower()
    if "vertical" in p:
        return "vertical"
    if "altas" in p:
        return "alta"
    if "bajas" in p:
        return "baja"
    if "medias" in p:
        return "media"
    return "baja"


def chip_piso(piso: str) -> str:
    info = PISOS[piso_clave(piso)]
    return f'<span class="chip" style="--c:{info["color"]}"><span class="dot"></span>{h(piso)}</span>'


def parsear_altitud(texto: str) -> Optional[Tuple[float, float]]:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*[–—-]\s*(\d+(?:[.,]\d+)?)(\+)?", texto or "")
    if not m:
        return None
    a = float(m.group(1).replace(",", "."))
    b = float(m.group(2).replace(",", "."))
    if m.group(3):
        b = ESCALA_MAX_KM
    return (min(a, b), max(a, b))


def _pos(km: float) -> float:
    """Posición 0-100 en el medidor. Escala de raíz cuadrada: da espacio a los pisos bajos."""
    km = max(0.0, min(km, ESCALA_MAX_KM))
    return math.sqrt(km / ESCALA_MAX_KM) * 100.0


def gauge_altitud(altitud_txt: Optional[str] = None) -> str:
    p_baja, p_media = _pos(CORTE_BAJAS_KM), _pos(CORTE_MEDIAS_KM)
    rango = parsear_altitud(altitud_txt) if altitud_txt else None
    marca = ""
    if rango:
        izq = _pos(rango[0])
        ancho = max(_pos(rango[1]) - izq, 3.0)
        if izq + ancho > 100:
            izq = 100 - ancho
        marca = f'<span class="g-range" style="left:{izq:.2f}%;width:{ancho:.2f}%"></span>'
    aria = f"Altura típica {altitud_txt}" if altitud_txt else "Pisos de nubes"
    return (
        f'<div class="gauge" role="img" aria-label="{h(aria)}">'
        '<div class="g-names">'
        f'<span style="width:{p_baja:.2f}%">Bajas</span>'
        f'<span style="width:{p_media - p_baja:.2f}%">Medias</span>'
        f'<span style="width:{100 - p_media:.2f}%">Altas</span></div>'
        '<div class="g-track">'
        f'<span class="g-band g-baja" style="width:{p_baja:.2f}%"></span>'
        f'<span class="g-band g-media" style="width:{p_media - p_baja:.2f}%"></span>'
        f'<span class="g-band g-alta" style="width:{100 - p_media:.2f}%"></span>'
        f"{marca}</div>"
        '<div class="g-ticks">'
        '<span class="first" style="left:0">0 km</span>'
        f'<span style="left:{p_baja:.2f}%">2</span>'
        f'<span style="left:{p_media:.2f}%">6</span>'
        '<span class="last" style="left:100%">13 km</span>'
        "</div></div>"
    )


def anillo_confianza(pct: float) -> str:
    p = max(0.0, min(100.0, float(pct)))
    color = "#1F9D6B" if p >= 75 else (COLOR_ZENIT if p >= 50 else COLOR_SOL)
    return (
        f'<div class="ring" style="--p:{p:.0f};--rc:{color}" role="img" aria-label="Confianza {p:.0f} por ciento">'
        f'<div class="ring-in"><b>{p:.0f}<small>%</small></b><span>confianza</span></div></div>'
    )


def render_resultado(
    ficha: Dict[str, str],
    confianza: float,
    metodo: str,
    etiqueta_modelo: str,
    alternativas: Sequence[Tuple[str, float]],
    diagnostico_extra: str = "",
    estado_feedback: Optional[Tuple[str, str]] = None,
) -> None:
    """Tarjeta principal del diagnóstico. ``estado_feedback`` = (tipo, texto) con tipo ok|fix."""
    chips = chip_piso(ficha["piso"])
    if estado_feedback:
        tipo, texto = estado_feedback
        chips += f'<span class="chip {tipo}">{h(texto)}</span>'
    else:
        chips += '<span class="chip">Sin revisar</span>'

    alts_html = ""
    if alternativas:
        filas = "".join(
            f'<div class="alt"><span>{h(n)}</span><span class="alt-bar"><i style="width:{max(2, min(100, p)):.0f}%"></i></span>'
            f"<b>{p:g}%</b></div>"
            for n, p in alternativas
        )
        alts_html = f'<div class="alts"><div class="alts-t">Otras posibilidades</div>{filas}</div>'

    ia_html = ""
    if diagnostico_extra:
        ia_html = f'<div class="callout ia"><strong>Observación IA:</strong> {h(diagnostico_extra)}</div>'

    render(
        f"""
        <div class="res-head">
        <div>
        <div class="chips">{chips}</div>
        <h2>{h(ficha["nombre_es"])}</h2>
        <div class="res-sub">Motor: {h(metodo)}<br>Etiqueta: <code>{h(etiqueta_modelo)}</code></div>
        </div>
        {anillo_confianza(confianza)}
        </div>
        <div class="gauge-wrap">
        <div class="gauge-cap"><span>Altura típica en el cielo</span><b>{h(ficha["altitud_km"])}</b></div>
        {gauge_altitud(ficha["altitud_km"])}
        </div>
        {alts_html}
        <div class="facts">
        <div class="fact"><h4>Aspecto visual</h4><p>{h(ficha["aspecto"])}</p></div>
        <div class="fact"><h4>Composición</h4><p>{h(ficha["composicion"])}</p></div>
        </div>
        <div class="signal">
        <p><strong>Señal meteorológica:</strong> {h(ficha["senial_meteorologica"])}</p>
        <p><strong>Evolución esperada:</strong> {h(ficha["evolucion"])}</p>
        </div>
        <div class="facts"><div class="fact"><h4>Relación con el terreno y relieve</h4><p>{h(ficha["relacion_terreno_geologia"])}</p></div></div>
        {ia_html}
        """
    )


def stat_grid(items: Iterable[Tuple[str, Any, str]]) -> str:
    """items = (etiqueta, valor, unidad)."""
    celdas = "".join(
        f'<div class="stat"><div class="stat-v">{h(v)}<small>{h(u)}</small></div><div class="stat-l">{h(l)}</div></div>'
        for l, v, u in items
    )
    return f'<div class="stats">{celdas}</div>'


def render_stats(items: Iterable[Tuple[str, Any, str]]) -> None:
    render(stat_grid(items))


def callout(texto: str) -> None:
    render(f'<div class="callout">{h(texto)}</div>')


def render_clima_actual(loc: Dict[str, Any], curr: Dict[str, Any], descripcion: str) -> None:
    temp = curr.get("temperature_2m", "—")
    tipo = tipo_desde_wmo(curr.get("weather_code"))
    render(
        f"""
        <div class="wx-hero">
        <div>
        <div class="wx-loc">{h(loc["etiqueta"])}</div>
        <div class="wx-coords">Lat {h(loc["latitud"])} · Lon {h(loc["longitud"])}</div>
        <div class="wx-temp">{h(temp)}<small>°C</small></div>
        <div class="wx-cond">{h(descripcion)}</div>
        </div>
        <div class="wx-ico">{icono_clima(tipo)}</div>
        </div>
        """
    )


def _etiqueta_dia(fecha_str: str) -> Tuple[str, str]:
    try:
        d = datetime.strptime(fecha_str, "%Y-%m-%d").date()
    except ValueError:
        return fecha_str, ""
    nombre = "Hoy" if d == date.today() else DIAS_CORTOS[d.weekday()]
    return nombre, d.strftime("%d/%m")


def render_pronostico(filas: Sequence[Dict[str, Any]]) -> None:
    dias = []
    hoy = date.today().strftime("%Y-%m-%d")
    for f in filas:
        nombre, fecha = _etiqueta_dia(str(f["fecha_str"]))
        estado = str(f["Estado Predicho"])
        corto = estado.split(" / ")[0]
        prob = max(0.0, min(100.0, float(f["Prob. Lluvia (%)"] or 0)))
        clase = " hoy" if str(f["fecha_str"]) == hoy else ""
        dias.append(
            f'<div class="fc-day{clase}" title="{h(estado)} · confianza {h(f["Confianza (%)"])}%">'
            f'<div class="fc-d">{h(nombre)}</div><div class="fc-date">{h(fecha)}</div>'
            f'<div class="fc-ico">{icono_clima(tipo_desde_estado(estado))}</div>'
            f'<div class="fc-st">{h(corto)}</div>'
            f'<div class="fc-t">{float(f["Temp Máx (°C)"]):.0f}°<span> / {float(f["Temp Mín (°C)"]):.0f}°</span></div>'
            f'<div class="fc-rain">Lluvia {prob:.0f}%<i><b style="width:{prob:.0f}%"></b></i></div>'
            "</div>"
        )
    render(f'<div class="fc">{"".join(dias)}</div>')


def render_guia_nube(ficha: Dict[str, str]) -> None:
    info = PISOS[piso_clave(ficha["piso"])]
    render(
        f"""
        <div class="gcard">
        <div class="chips">{chip_piso(ficha["piso"])}</div>
        <h3>{h(ficha["nombre_es"])}</h3>
        <div class="sub">Altura típica: {h(ficha["altitud_km"])}</div>
        <div class="gauge-wrap">{gauge_altitud(ficha["altitud_km"])}</div>
        <div class="fact" style="border-left:4px solid {info["color"]}"><h4>Aspecto</h4><p>{h(ficha["aspecto"])}</p></div>
        <details><summary>Ver ficha completa</summary>
        <p><strong>Composición:</strong> {h(ficha["composicion"])}</p>
        <p><strong>Señal meteorológica:</strong> {h(ficha["senial_meteorologica"])}</p>
        <p><strong>Evolución:</strong> {h(ficha["evolucion"])}</p>
        <p><strong>Terreno y relieve:</strong> {h(ficha["relacion_terreno_geologia"])}</p>
        </details>
        </div>
        """
    )


def pie_de_pagina() -> None:
    render(
        '<div class="foot">SkyLens · Datos meteorológicos de Open-Meteo · '
        "Tus validaciones se guardan en <b>skylens.db</b> y alimentan el entrenamiento</div>"
    )


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------

def _estilizar_fig(fig: go.Figure, altura: int = 340, titulo: str = "") -> go.Figure:
    fig.update_layout(
        height=altura,
        margin=dict(l=6, r=6, t=78 if titulo else 40, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, system-ui, sans-serif", size=12, color="#2A4263"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hovermode="x unified",
        title=dict(text=titulo, x=0, font=dict(family="Sora, sans-serif", size=15, color=COLOR_TINTA)),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D9E6F3")
    fig.update_yaxes(gridcolor="#E6EFF8", zeroline=False)
    return fig


def grafico_clima(df_hist: Any, localidad: str) -> go.Figure:
    """Temperaturas (líneas) + lluvia diaria (barras, eje secundario)."""
    fig = go.Figure()
    if "precipitacion_mm" in df_hist.columns:
        fig.add_bar(
            x=df_hist["fecha"],
            y=df_hist["precipitacion_mm"],
            name="Lluvia (mm)",
            marker_color=COLOR_LLUVIA,
            yaxis="y2",
            opacity=0.85,
        )
    fig.add_scatter(
        x=df_hist["fecha"], y=df_hist["temp_max"], name="Máx (°C)", mode="lines",
        line=dict(color=COLOR_SOL, width=2.6, shape="spline", smoothing=0.6),
    )
    fig.add_scatter(
        x=df_hist["fecha"], y=df_hist["temp_min"], name="Mín (°C)", mode="lines",
        line=dict(color=COLOR_ZENIT, width=2.6, shape="spline", smoothing=0.6),
    )
    _estilizar_fig(fig, 360, f"Evolución térmica y lluvia · {localidad}")
    fig.update_layout(
        yaxis=dict(title="°C"),
        yaxis2=dict(
            title="mm", overlaying="y", side="right", showgrid=False,
            range=[0, max(float(df_hist["precipitacion_mm"].fillna(0).max()) * 2.5, 10)],
            tickformat=".0f", nticks=4,
        ),
        xaxis=dict(tickformat="%d/%m"),
    )
    return fig


def grafico_barras(etiquetas: Sequence[str], valores: Sequence[float], titulo: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=list(valores), y=list(etiquetas), orientation="h",
            marker=dict(color=COLOR_ZENIT), text=list(valores), textposition="outside", cliponaxis=False,
        )
    )
    _estilizar_fig(fig, max(220, 44 * len(etiquetas) + 70), titulo)
    fig.update_layout(hovermode="closest", yaxis=dict(autorange="reversed"), margin=dict(l=6, r=30, t=48, b=6))
    fig.update_xaxes(showgrid=True, gridcolor="#E6EFF8", zeroline=False)
    fig.update_yaxes(showgrid=False)
    return fig


def grafico_linea(x: Sequence[Any], y: Sequence[float], titulo: str, nombre: str) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=list(x), y=list(y), mode="lines+markers", name=nombre,
            line=dict(color=COLOR_ZENIT, width=3), marker=dict(size=8, color=COLOR_SOL, line=dict(color="#fff", width=2)),
        )
    )
    _estilizar_fig(fig, 280, titulo)
    fig.update_layout(showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Avisos que sobreviven a st.rerun()
# ---------------------------------------------------------------------------

_ICONOS_AVISO = {"success": "✅", "warning": "⚠️", "error": "❌", "info": "ℹ️"}


def avisar(nivel: str, mensaje: str) -> None:
    """Guarda un aviso para mostrarlo como toast después del próximo rerun."""
    st.session_state["_aviso_pendiente"] = (nivel, mensaje)


def mostrar_aviso_pendiente() -> None:
    pendiente = st.session_state.pop("_aviso_pendiente", None)
    if not pendiente:
        return
    nivel, mensaje = pendiente
    icono = _ICONOS_AVISO.get(nivel, "ℹ️")
    try:
        st.toast(mensaje, icon=icono, duration="long" if nivel != "success" else "short")
    except TypeError:  # versiones de Streamlit sin el parámetro duration
        st.toast(mensaje, icon=icono)

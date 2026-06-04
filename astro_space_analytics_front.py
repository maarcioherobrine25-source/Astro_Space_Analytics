"""
ASTRO Space Analytics — Front interativo para o projeto Data Science GS

Como executar:
1) pip install streamlit pandas numpy plotly scikit-learn requests
2) streamlit run astro_space_analytics_front.py

O app recria em formato de dashboard web os gráficos e modelos do notebook Data_Science_GS.ipynb:
- pipeline de limpeza da base NASA Meteorite Landings;
- gráficos interativos Plotly;
- mapas globais;
- regressão, classificação e clusterização;
- simulador executivo de criticidade.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_SOURCES = [
    {
        "nome": "NASA Open Data — Socrata API",
        "url": "https://data.nasa.gov/resource/gh4g-9sfh.json?$limit=50000",
        "tipo": "json",
    },
    {
        "nome": "NASA Open Data — Legacy JSON",
        "url": "https://data.nasa.gov/docs/legacy/meteorite_landings/gh4g-9sfh.json",
        "tipo": "json",
    },
    {
        "nome": "Plotly/GitHub mirror — Meteorite Landings CSV",
        "url": "https://raw.githubusercontent.com/plotly/datasets/master/meteorite-landings.csv",
        "tipo": "csv",
    },
    {
        "nome": "Bcdunbar/GitHub subset — Meteorites CSV",
        "url": "https://raw.githubusercontent.com/bcdunbar/datasets/master/meteorites_subset.csv",
        "tipo": "csv",
    },
]

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

def inject_css() -> None:
    st.markdown(
        r"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
        @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=block');

        :root {
            --bg: #020204;
            --panel: rgba(255, 255, 255, 0.055);
            --panel-strong: rgba(255, 255, 255, 0.092);
            --line: rgba(255, 255, 255, 0.14);
            --text: #f5f7fb;
            --muted: rgba(245, 247, 251, 0.68);
            --muted-2: rgba(245, 247, 251, 0.44);
            --white-glow: rgba(255, 255, 255, 0.28);
            --cyan-glow: rgba(125, 229, 255, 0.12);
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background: radial-gradient(circle at 50% -20%, rgba(255,255,255,0.13) 0%, rgba(255,255,255,0.035) 31%, rgba(2,2,4,1) 72%) !important;
            color: var(--text) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }

        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: fixed;
            top: -260px;
            left: 50%;
            width: 900px;
            height: 900px;
            transform: translateX(-50%);
            background: radial-gradient(circle, rgba(255,255,255,0.33) 0%, rgba(255,255,255,0.12) 22%, rgba(255,255,255,0.035) 43%, transparent 69%);
            filter: blur(46px);
            pointer-events: none;
            z-index: 0;
        }

        [data-testid="stAppViewContainer"]::after {
            content: "";
            position: fixed;
            inset: 0;
            background-image:
              linear-gradient(rgba(255,255,255,0.032) 1px, transparent 1px),
              linear-gradient(90deg, rgba(255,255,255,0.026) 1px, transparent 1px);
            background-size: 68px 68px;
            mask-image: radial-gradient(circle at top, black, transparent 68%);
            pointer-events: none;
            z-index: 0;
        }

        [data-testid="stHeader"] {
            backdrop-filter: blur(18px);
            border-bottom: 1px solid rgba(255,255,255,0.08);
        }

        .block-container {
            max-width: 1500px;
            padding-top: 2.4rem;
            padding-bottom: 5rem;
            position: relative;
            z-index: 1;
        }

        [data-testid="stSidebar"] {
            background: rgba(2, 2, 5, 0.82) !important;
            border-right: 1px solid rgba(255,255,255,0.10);
            backdrop-filter: blur(28px);
        }

        [data-testid="stSidebar"] * {
            color: rgba(255,255,255,0.88) !important;
        }

        /* Correção importante: o Streamlit usa Material Symbols em botões internos
           (seta de recolher sidebar, ícone de upload, seta de expandir etc.).
           Sem essa exceção, o nome do ícone aparece como texto: keyboard_double_arrow, upload, arrow_right. */
        .material-symbols-rounded,
        .material-symbols-outlined,
        .material-icons,
        [class*="material-symbols"],
        [class*="material-icons"] {
            font-family: 'Material Symbols Rounded' !important;
            font-weight: normal !important;
            font-style: normal !important;
            font-size: 20px !important;
            line-height: 1 !important;
            letter-spacing: normal !important;
            text-transform: none !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            white-space: nowrap !important;
            word-wrap: normal !important;
            direction: ltr !important;
            -webkit-font-feature-settings: 'liga' !important;
            -webkit-font-smoothing: antialiased !important;
            font-feature-settings: 'liga' !important;
        }

        /* Sidebar mais estável: evita textos e botões sobrepostos no upload/expander. */
        [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
            min-height: 96px !important;
            padding: 12px !important;
            border-radius: 14px !important;
            background: rgba(255,255,255,0.055) !important;
            border: 1px solid rgba(255,255,255,0.10) !important;
        }

        [data-testid="stSidebar"] [data-testid="stFileUploader"] button {
            min-width: 92px !important;
            white-space: nowrap !important;
        }

        [data-testid="stSidebar"] [data-testid="stFileUploader"] small,
        [data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
            display: block !important;
            clear: both !important;
        }

        [data-testid="stSidebar"] details summary {
            align-items: center !important;
            gap: 6px !important;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(255,255,255,0.095), rgba(255,255,255,0.035));
            border: 1px solid rgba(255,255,255,0.13);
            border-radius: 24px;
            padding: 20px 22px;
            box-shadow: 0 24px 70px rgba(0,0,0,0.36), inset 0 1px 0 rgba(255,255,255,0.10);
            backdrop-filter: blur(22px);
        }

        .hero {
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.14);
            background:
                linear-gradient(120deg, rgba(255,255,255,0.12), rgba(255,255,255,0.035) 44%, rgba(255,255,255,0.075)),
                radial-gradient(circle at 76% 0%, rgba(255,255,255,0.18), transparent 38%),
                radial-gradient(circle at 18% 86%, rgba(80,185,255,0.13), transparent 42%);
            border-radius: 34px;
            padding: 58px 54px 48px 54px;
            box-shadow: 0 38px 130px rgba(0,0,0,0.58), inset 0 1px 0 rgba(255,255,255,0.12);
            backdrop-filter: blur(26px);
            margin-bottom: 26px;
        }

        .hero::before {
            content: "";
            position: absolute;
            width: 560px;
            height: 560px;
            right: -180px;
            top: -250px;
            background: radial-gradient(circle, rgba(255,255,255,0.34), rgba(255,255,255,0.08) 40%, transparent 66%);
            filter: blur(38px);
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            color: rgba(255,255,255,0.72);
            font-size: 0.82rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            font-weight: 800;
            margin-bottom: 18px;
        }

        .pulse-dot {
            width: 9px;
            height: 9px;
            border-radius: 999px;
            background: #ffffff;
            box-shadow: 0 0 0 8px rgba(255,255,255,0.08), 0 0 26px rgba(255,255,255,0.55);
            display: inline-block;
        }

        .hero-title {
            font-size: clamp(3.0rem, 8vw, 7.2rem);
            line-height: 0.92;
            font-weight: 900;
            letter-spacing: -0.078em;
            margin: 0;
            color: #fff;
            text-shadow: 0 0 54px rgba(255,255,255,0.12);
        }

        .hero-subtitle {
            max-width: 980px;
            margin-top: 24px;
            color: rgba(255,255,255,0.68);
            font-size: clamp(1.02rem, 1.5vw, 1.22rem);
            line-height: 1.72;
            font-weight: 450;
        }

        .hero-actions {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 28px;
        }

        .chip {
            display: inline-flex;
            align-items: center;
            padding: 10px 15px;
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.14);
            background: rgba(255,255,255,0.062);
            color: rgba(255,255,255,0.78);
            font-weight: 700;
            font-size: 0.88rem;
            backdrop-filter: blur(18px);
        }

        .section-title {
            font-size: clamp(1.8rem, 3vw, 3.5rem);
            line-height: 1.02;
            font-weight: 900;
            letter-spacing: -0.055em;
            margin: 50px 0 10px 0;
        }

        .section-copy {
            color: rgba(255,255,255,0.62);
            max-width: 930px;
            font-size: 1.02rem;
            line-height: 1.72;
            margin-bottom: 18px;
        }

        .glass-panel {
            background: linear-gradient(180deg, rgba(255,255,255,0.082), rgba(255,255,255,0.035));
            border: 1px solid rgba(255,255,255,0.125);
            border-radius: 28px;
            padding: 20px;
            box-shadow: 0 26px 90px rgba(0,0,0,0.46), inset 0 1px 0 rgba(255,255,255,0.09);
            backdrop-filter: blur(24px);
            margin: 18px 0 30px 0;
        }

        .mini-card-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin: 18px 0 8px 0;
        }

        .mini-card {
            position: relative;
            overflow: hidden;
            min-height: 126px;
            background: linear-gradient(180deg, rgba(255,255,255,0.09), rgba(255,255,255,0.035));
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 26px;
            padding: 21px;
            box-shadow: 0 18px 70px rgba(0,0,0,0.34), inset 0 1px 0 rgba(255,255,255,0.12);
        }

        .mini-card::after {
            content: "";
            position: absolute;
            inset: auto -45px -65px auto;
            width: 190px;
            height: 190px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255,255,255,0.16), transparent 67%);
            filter: blur(8px);
        }

        .mini-label {
            color: rgba(255,255,255,0.52);
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.10em;
            text-transform: uppercase;
        }

        .mini-value {
            color: #fff;
            margin-top: 11px;
            font-size: clamp(1.55rem, 2.2vw, 2.28rem);
            line-height: 1;
            font-weight: 900;
            letter-spacing: -0.045em;
        }

        .mini-desc {
            margin-top: 9px;
            color: rgba(255,255,255,0.50);
            font-size: 0.86rem;
            line-height: 1.45;
        }

        .callout {
            padding: 22px 24px;
            border-radius: 26px;
            background: linear-gradient(135deg, rgba(255,255,255,0.105), rgba(255,255,255,0.035));
            border: 1px solid rgba(255,255,255,0.14);
            color: rgba(255,255,255,0.74);
            line-height: 1.65;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.10);
        }

        .kpi-row {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 12px;
            background: rgba(255,255,255,0.035);
            border: 1px solid rgba(255,255,255,0.10);
            padding: 8px;
            border-radius: 20px;
        }

        .stTabs [data-baseweb="tab"] {
            height: 44px;
            border-radius: 16px;
            color: rgba(255,255,255,0.62);
            font-weight: 800;
            padding: 0 18px;
        }

        .stTabs [aria-selected="true"] {
            color: #111 !important;
            background: rgba(255,255,255,0.91) !important;
        }

        .stDataFrame, [data-testid="stTable"] {
            border-radius: 22px !important;
            overflow: hidden !important;
            border: 1px solid rgba(255,255,255,0.13) !important;
        }

        div[data-testid="stPlotlyChart"] {
            background: radial-gradient(circle at top, rgba(255,255,255,0.055), rgba(255,255,255,0.018));
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 28px;
            padding: 10px;
            box-shadow: 0 28px 100px rgba(0,0,0,0.44), inset 0 1px 0 rgba(255,255,255,0.08);
            backdrop-filter: blur(20px);
        }

        .reveal {
            animation: fadeUp 0.92s cubic-bezier(.22,1,.36,1) both;
        }

        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(38px) scale(0.985); filter: blur(10px); }
            to { opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }
        }

        @supports (animation-timeline: view()) {
            .scroll-reveal {
                animation: fadeUp linear both;
                animation-timeline: view();
                animation-range: entry 0% cover 26%;
            }
        }

        .footer {
            margin-top: 72px;
            padding: 30px 0 10px 0;
            color: rgba(255,255,255,0.42);
            border-top: 1px solid rgba(255,255,255,0.10);
            font-size: 0.90rem;
        }

        @media (max-width: 1100px) {
            .mini-card-grid, .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .hero { padding: 42px 28px; }
        }

        @media (max-width: 720px) {
            .mini-card-grid, .kpi-row { grid-template-columns: 1fr; }
            .hero-title { letter-spacing: -0.055em; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def configure_plotly_template() -> None:
    pio.templates["impact_dark"] = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
                color="#F5F7FB",
            ),
            colorway=[
                "#F8F8F8",
                "#7DE5FF",
                "#A78BFA",
                "#5FFFD2",
                "#FF8C66",
                "#C8FF7D",
                "#FF6FAE",
                "#FFD166",
            ],
        )
    )
    pio.templates.default = "impact_dark"

def compact_number(value: float | int | None, decimals: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    value = float(value)
    sign = "-" if value < 0 else ""
    value_abs = abs(value)
    if value_abs >= 1_000_000_000:
        return f"{sign}{value_abs / 1_000_000_000:.{decimals}f}B"
    if value_abs >= 1_000_000:
        return f"{sign}{value_abs / 1_000_000:.{decimals}f}M"
    if value_abs >= 1_000:
        return f"{sign}{value_abs / 1_000:.{decimals}f}K"
    if value_abs >= 100:
        return f"{sign}{value_abs:,.0f}".replace(",", ".")
    return f"{sign}{value_abs:.{decimals}f}"

def pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.1%}".replace(".", ",")

def sample_df(dataframe: pd.DataFrame, max_rows: int, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe
    return dataframe.sample(min(max_rows, len(dataframe)), random_state=random_state)

def markdown_title(title: str, copy: str | None = None) -> None:
    st.markdown(f"<div class='scroll-reveal'><div class='section-title'>{title}</div>", unsafe_allow_html=True)
    if copy:
        st.markdown(f"<div class='section-copy'>{copy}</div></div>", unsafe_allow_html=True)
    else:
        st.markdown("</div>", unsafe_allow_html=True)

def escape_html(value: object) -> str:
    """Escapa textos antes de inserir em blocos HTML customizados."""
    import html as _html

    return _html.escape(str(value), quote=True)

def metric_cards(cards: List[Tuple[str, str, str]]) -> None:
    """Renderiza cards sem que o Markdown interprete trechos indentados como código.

    O Streamlit/Markdown pode transformar HTML com quebras de linha e indentação em
    bloco de código visual. Por isso o HTML é montado em uma única linha, com textos
    escapados e unsafe_allow_html apenas para as tags do componente.
    """
    parts = ["<div class='mini-card-grid scroll-reveal'>"]
    for label, value, desc in cards:
        parts.append(
            "<div class='mini-card'>"
            f"<div class='mini-label'>{escape_html(label)}</div>"
            f"<div class='mini-value'>{escape_html(value)}</div>"
            f"<div class='mini-desc'>{escape_html(desc)}</div>"
            "</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)

def polish_fig(fig: go.Figure, height: int = 620, title_size: int = 22) -> go.Figure:

    title_text = None
    try:
        title_text = fig.layout.title.text
    except Exception: 
        title_text = None

    layout_kwargs = dict(
        template="impact_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=28, r=28, t=78, b=48),
        legend=dict(
            bgcolor="rgba(255,255,255,0.035)",
            bordercolor="rgba(255,255,255,0.11)",
            borderwidth=1,
            font=dict(size=12),
        ),
        hoverlabel=dict(
            bgcolor="rgba(8,8,12,0.94)",
            bordercolor="rgba(255,255,255,0.18)",
            font=dict(size=13, color="#fff"),
        ),
    )
    if title_text:
        layout_kwargs["title"] = dict(
            text=title_text,
            x=0.02,
            xanchor="left",
            font=dict(size=title_size, color="#FFFFFF"),
        )

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.075)",
        zerolinecolor="rgba(255,255,255,0.10)",
        linecolor="rgba(255,255,255,0.14)",
        tickfont=dict(color="rgba(255,255,255,0.72)"),
        title_font=dict(color="rgba(255,255,255,0.72)"),
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.075)",
        zerolinecolor="rgba(255,255,255,0.10)",
        linecolor="rgba(255,255,255,0.14)",
        tickfont=dict(color="rgba(255,255,255,0.72)"),
        title_font=dict(color="rgba(255,255,255,0.72)"),
    )
    return fig

def polish_geo(fig: go.Figure, height: int = 720) -> go.Figure:
    fig = polish_fig(fig, height=height)
    fig.update_geos(
        bgcolor="rgba(0,0,0,0)",
        showland=True,
        landcolor="rgba(255,255,255,0.030)",
        showocean=True,
        oceancolor="rgba(255,255,255,0.018)",
        lakecolor="rgba(255,255,255,0.018)",
        coastlinecolor="rgba(255,255,255,0.22)",
        countrycolor="rgba(255,255,255,0.10)",
        showframe=True,
        framecolor="rgba(255,255,255,0.18)",
        projection_scale=1.05,
    )
    return fig

def _json_to_dataframe(payload) -> pd.DataFrame:
    if isinstance(payload, list):
        return pd.DataFrame(payload)

    if isinstance(payload, dict):
        if "data" in payload and "meta" in payload:
            data = payload["data"]
            columns_meta = payload.get("meta", {}).get("view", {}).get("columns", [])
            field_names = []
            for col in columns_meta:
                field_names.append(col.get("fieldName") or col.get("name") or col.get("id"))
            if field_names and len(data) > 0 and len(field_names) == len(data[0]):
                return pd.DataFrame(data, columns=field_names)
            return pd.DataFrame(data)

        for key in ["records", "result", "items"]:
            if key in payload:
                obj = payload[key]
                if isinstance(obj, list):
                    return pd.DataFrame(obj)
                if isinstance(obj, dict):
                    for subkey in ["records", "items", "data"]:
                        if subkey in obj:
                            return pd.DataFrame(obj[subkey])

    raise ValueError("Formato JSON não reconhecido.")

@st.cache_data(ttl=60 * 60, show_spinner=False)
def carregar_base_remota() -> Tuple[pd.DataFrame, str, str, List[str]]:
    erros = []
    for source in DATA_SOURCES:
        nome, url, tipo = source["nome"], source["url"], source["tipo"]
        try:
            if tipo == "csv":
                df_temp = pd.read_csv(url)
            else:
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                df_temp = _json_to_dataframe(response.json())

            if isinstance(df_temp, pd.DataFrame) and df_temp.shape[0] > 100 and df_temp.shape[1] >= 5:
                return df_temp, nome, url, erros

            erros.append(f"{nome}: retorno insuficiente {getattr(df_temp, 'shape', None)}")
        except Exception as exc:  # noqa: BLE001
            erros.append(f"{nome}: {str(exc)[:240]}")

    raise RuntimeError("Não foi possível carregar nenhuma fonte. Erros: " + " | ".join(erros))

def limpar_nome_coluna(col: str) -> str:
    col = str(col).strip().lower()
    col = col.replace("(", "").replace(")", "")
    col = col.replace("/", "_").replace("-", "_")
    col = re.sub(r"\s+", "_", col)
    col = re.sub(r"__+", "_", col)
    return col.strip("_")

def extrair_ano(valor) -> float:
    if pd.isna(valor):
        return np.nan
    texto = str(valor)
    match = re.search(r"(?:[8-9][0-9]{2}|1[0-9]{3}|20[0-9]{2})", texto)
    if match:
        return int(match.group(0))
    return np.nan

@st.cache_data(show_spinner=False)
def preparar_dados(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = df_raw.copy()
    linhas_iniciais = len(df)
    df.columns = [limpar_nome_coluna(c) for c in df.columns]

    rename_map = {
        "mass_g": "mass_g",
        "mass": "mass_g",
        "massg": "mass_g",
        "mass_g_": "mass_g",
        "reclat": "latitude",
        "lat": "latitude",
        "latitude": "latitude",
        "coordinate_1": "latitude",
        "coordinates_1": "latitude",
        "reclong": "longitude",
        "long": "longitude",
        "lon": "longitude",
        "lng": "longitude",
        "longitude": "longitude",
        "coordinate_2": "longitude",
        "coordinates_2": "longitude",
        "recclass": "recclass",
        "class": "recclass",
        "type_of_meteorite": "recclass",
        "fall": "fall",
        "fell_found": "fall",
        "nametype": "nametype",
        "name": "name",
        "place": "name",
        "year": "year",
    }

    final_cols = {col: rename_map[col] for col in df.columns if col in rename_map}
    df = df.rename(columns=final_cols)

    for col in ["name", "recclass", "mass_g", "fall", "year", "latitude", "longitude", "nametype"]:
        if col not in df.columns:
            df[col] = np.nan

    df = df[["name", "nametype", "recclass", "mass_g", "fall", "year", "latitude", "longitude"]].copy()

    df["mass_g"] = pd.to_numeric(df["mass_g"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["year"] = df["year"].apply(extrair_ano)

    df["name"] = df["name"].astype(str).str.strip()
    df["recclass"] = df["recclass"].astype(str).str.strip()
    df["fall"] = df["fall"].astype(str).str.strip().str.title()
    df["nametype"] = df["nametype"].astype(str).str.strip().str.title()

    df["fall"] = df["fall"].replace({"Nan": np.nan, "None": np.nan, "": np.nan})
    df["nametype"] = df["nametype"].replace({"Nan": np.nan, "None": np.nan, "": np.nan})

    duplicadas = int(df.duplicated().sum())
    df = df.drop_duplicates()

    essenciais = ["mass_g", "year", "latitude", "longitude", "recclass", "fall"]
    ausentes_essenciais_antes = int(df[essenciais].isna().any(axis=1).sum())
    df = df.dropna(subset=essenciais)

    ano_atual = datetime.now().year
    df = df[
        (df["mass_g"] > 0)
        & (df["year"].between(800, ano_atual))
        & (df["latitude"].between(-90, 90))
        & (df["longitude"].between(-180, 180))
    ].copy()

    coords_zero = int(((df["latitude"] == 0) & (df["longitude"] == 0)).sum())
    df = df[~((df["latitude"] == 0) & (df["longitude"] == 0))].copy()

    df["year"] = df["year"].astype(int)
    df["mass_g"] = df["mass_g"].astype(float)
    df["latitude"] = df["latitude"].astype(float)
    df["longitude"] = df["longitude"].astype(float)

    df["log_mass_g"] = np.log1p(df["mass_g"])
    df["decade"] = (df["year"] // 10) * 10
    df["hemisferio_lat"] = np.where(df["latitude"] >= 0, "Norte", "Sul")
    df["hemisferio_lon"] = np.where(df["longitude"] >= 0, "Leste", "Oeste")
    df["quadrante_geo"] = df["hemisferio_lat"] + "-" + df["hemisferio_lon"]

    df["recclass_base"] = (
        df["recclass"]
        .astype(str)
        .str.extract(r"^([A-Za-z0-9\-]+)", expand=False)
        .fillna("Unknown")
    )
    top_classes = df["recclass_base"].value_counts().head(15).index
    df["recclass_group"] = np.where(df["recclass_base"].isin(top_classes), df["recclass_base"], "Outras")

    limiar_risco = float(df["mass_g"].quantile(0.75))
    df["risco_alta_massa"] = (df["mass_g"] >= limiar_risco).astype(int)

    try:
        categorias = ["Baixa", "Moderada", "Alta", "Crítica"]
        _, bins = pd.qcut(df["mass_g"], q=4, retbins=True, duplicates="drop")
        labels = categorias[: max(1, len(bins) - 1)]
        df["faixa_massa"] = pd.cut(df["mass_g"], bins=bins, labels=labels, include_lowest=True)
    except Exception:  # noqa: BLE001
        df["faixa_massa"] = "Indefinida"

    df = df.reset_index(drop=True)

    meta = {
        "linhas_iniciais": linhas_iniciais,
        "linhas_finais": len(df),
        "duplicadas": duplicadas,
        "ausentes_essenciais": ausentes_essenciais_antes,
        "coords_zero": coords_zero,
        "limiar_risco": limiar_risco,
    }
    return df, meta

def criar_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


@st.cache_data(show_spinner=False)
def treinar_modelos(df: pd.DataFrame) -> Dict[str, object]:
    variaveis_modelagem = [
        "year",
        "latitude",
        "longitude",
        "fall",
        "nametype",
        "recclass_group",
        "quadrante_geo",
    ]
    alvo_regressao = "log_mass_g"
    alvo_classificacao = "risco_alta_massa"

    df_model = df[variaveis_modelagem + [alvo_regressao, alvo_classificacao, "mass_g"]].dropna().copy()

    numeric_features = ["year", "latitude", "longitude"]
    categorical_features = ["fall", "nametype", "recclass_group", "quadrante_geo"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", criar_onehot()),
        ]
    )
    preprocessador = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    X_reg = df_model[variaveis_modelagem]
    y_reg = df_model[alvo_regressao]
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.25, random_state=RANDOM_STATE
    )
    modelo_regressao = Pipeline(
        steps=[
            ("preprocessador", preprocessador),
            ("modelo", LinearRegression()),
        ]
    )
    modelo_regressao.fit(X_train_reg, y_train_reg)
    pred_reg = modelo_regressao.predict(X_test_reg)

    reg_metrics = pd.DataFrame(
        [
            {
                "modelo": "Regressão Linear",
                "MAE": mean_absolute_error(y_test_reg, pred_reg),
                "MSE": mean_squared_error(y_test_reg, pred_reg),
                "RMSE": float(np.sqrt(mean_squared_error(y_test_reg, pred_reg))),
                "R2": r2_score(y_test_reg, pred_reg),
            }
        ]
    )
    reg_resultados = pd.DataFrame(
        {"real_log_mass": y_test_reg.to_numpy(), "previsto_log_mass": pred_reg}
    )

    X_clf = df_model[variaveis_modelagem]
    y_clf = df_model[alvo_classificacao]
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf,
        y_clf,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_clf,
    )
    modelo_logistico = Pipeline(
        steps=[
            ("preprocessador", preprocessador),
            (
                "modelo",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    modelo_arvore = Pipeline(
        steps=[
            ("preprocessador", preprocessador),
            (
                "modelo",
                DecisionTreeClassifier(
                    max_depth=7,
                    min_samples_leaf=50,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    modelos_classificacao = {
        "Regressão Logística": modelo_logistico,
        "Árvore de Decisão": modelo_arvore,
    }

    clf_metricas = []
    confusions = {}
    for nome_modelo, pipe in modelos_classificacao.items():
        pipe.fit(X_train_clf, y_train_clf)
        pred = pipe.predict(X_test_clf)
        clf_metricas.append(
            {
                "modelo": nome_modelo,
                "accuracy": accuracy_score(y_test_clf, pred),
                "precision": precision_score(y_test_clf, pred, zero_division=0),
                "recall": recall_score(y_test_clf, pred, zero_division=0),
                "f1_score": f1_score(y_test_clf, pred, zero_division=0),
            }
        )
        confusions[nome_modelo] = confusion_matrix(y_test_clf, pred)

    clf_metrics_df = pd.DataFrame(clf_metricas).sort_values("f1_score", ascending=False).reset_index(drop=True)

    try:
        feature_names = modelo_arvore.named_steps["preprocessador"].get_feature_names_out()
        feature_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]
    except Exception:  # noqa: BLE001
        feature_names = [f"feature_{i}" for i in range(len(modelo_arvore.named_steps["modelo"].feature_importances_))]

    importances_tree = modelo_arvore.named_steps["modelo"].feature_importances_
    feat_imp_tree = (
        pd.DataFrame({"feature": feature_names, "importancia": importances_tree})
        .sort_values("importancia", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    cluster_cols = ["latitude", "longitude", "log_mass_g", "year"]
    cluster_df = df[cluster_cols].dropna().copy()
    scaler_cluster = StandardScaler()
    X_cluster_scaled = scaler_cluster.fit_transform(cluster_df)

    sample_idx = np.arange(len(X_cluster_scaled))
    if len(sample_idx) > 5500:
        rng = np.random.default_rng(RANDOM_STATE)
        sample_idx = rng.choice(sample_idx, size=5500, replace=False)

    scores = []
    for k in range(2, 9):
        kmeans_temp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels_temp = kmeans_temp.fit_predict(X_cluster_scaled[sample_idx])
        score = silhouette_score(X_cluster_scaled[sample_idx], labels_temp)
        scores.append({"k": k, "silhouette": score})

    silhouette_df = pd.DataFrame(scores)
    best_k = int(silhouette_df.sort_values("silhouette", ascending=False).iloc[0]["k"])

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=30)
    df_clustered = df.loc[cluster_df.index].copy()
    df_clustered["cluster"] = kmeans.fit_predict(X_cluster_scaled).astype(str)

    cluster_profile = (
        df_clustered.groupby("cluster")
        .agg(
            qtd=("name", "count"),
            massa_media_g=("mass_g", "mean"),
            massa_mediana_g=("mass_g", "median"),
            log_massa_media=("log_mass_g", "mean"),
            ano_medio=("year", "mean"),
            latitude_media=("latitude", "mean"),
            longitude_media=("longitude", "mean"),
            taxa_alta_massa=("risco_alta_massa", "mean"),
        )
        .reset_index()
        .sort_values("taxa_alta_massa", ascending=False)
    )

    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    pca_components = pca.fit_transform(X_cluster_scaled)
    pca_df = pd.DataFrame(pca_components, columns=["PC1", "PC2", "PC3"], index=df_clustered.index)
    pca_df["cluster"] = df_clustered["cluster"]
    pca_df["mass_g"] = df_clustered["mass_g"]
    pca_df["name"] = df_clustered["name"]
    pca_df["recclass_group"] = df_clustered["recclass_group"]
    pca_df["year"] = df_clustered["year"]

    return {
        "variaveis_modelagem": variaveis_modelagem,
        "modelo_regressao": modelo_regressao,
        "modelo_logistico": modelo_logistico,
        "modelo_arvore": modelo_arvore,
        "reg_metrics": reg_metrics,
        "reg_resultados": reg_resultados,
        "clf_metrics": clf_metrics_df,
        "confusions": confusions,
        "feat_imp_tree": feat_imp_tree,
        "silhouette_df": silhouette_df,
        "best_k": best_k,
        "df_clustered": df_clustered,
        "cluster_profile": cluster_profile,
        "pca_df": pca_df,
    }

def fig_distribuicao(df_view: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df_view,
        x="log_mass_g",
        nbins=70,
        marginal="box",
        title="Distribuição da massa dos meteoritos em escala logarítmica",
        labels={"log_mass_g": "log(1 + massa em gramas)", "count": "Quantidade de registros"},
        opacity=0.88,
    )
    return polish_fig(fig, height=560)

def fig_box_fall(df_view: pd.DataFrame) -> go.Figure:
    fig = px.box(
        df_view,
        x="fall",
        y="log_mass_g",
        color="fall",
        points="outliers",
        title="Dispersão da massa por status: Fell vs Found",
        labels={"fall": "Status", "log_mass_g": "log(1 + massa em gramas)"},
    )
    fig.update_layout(showlegend=False)
    return polish_fig(fig, height=560)


def fig_top_classes(df_view: pd.DataFrame) -> go.Figure:
    top_recclasses = df_view["recclass_group"].value_counts().head(15).reset_index()
    top_recclasses.columns = ["classe", "quantidade"]
    fig = px.bar(
        top_recclasses,
        x="quantidade",
        y="classe",
        orientation="h",
        title="Top 15 classes de meteoritos mais frequentes",
        labels={"quantidade": "Quantidade de registros", "classe": "Classe agrupada"},
        text="quantidade",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    fig.update_traces(textposition="outside", marker_line_width=0)
    return polish_fig(fig, height=650)

def fig_year_mass(df_view: pd.DataFrame, max_points: int) -> go.Figure:
    data = sample_df(df_view, max_points)
    fig = px.scatter(
        data,
        x="year",
        y="log_mass_g",
        color="fall",
        size="log_mass_g",
        size_max=26,
        hover_name="name",
        hover_data=["recclass_group", "mass_g", "latitude", "longitude"],
        title="Relação entre ano e massa dos meteoritos",
        labels={"year": "Ano", "log_mass_g": "log(1 + massa em gramas)", "fall": "Status"},
        opacity=0.78,
    )
    return polish_fig(fig, height=650)

def fig_corr(df_view: pd.DataFrame) -> go.Figure:
    corr_cols = ["mass_g", "log_mass_g", "year", "latitude", "longitude", "risco_alta_massa"]
    corr_matrix = df_view[corr_cols].corr(numeric_only=True)
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        aspect="auto",
        title="Heatmap de correlação entre variáveis numéricas",
        labels=dict(color="Correlação"),
        zmin=-1,
        zmax=1,
    )
    return polish_fig(fig, height=620)

def fig_mapa_massa(df_view: pd.DataFrame, max_points: int) -> go.Figure:
    data = sample_df(df_view, max_points)
    fig = px.scatter_geo(
        data,
        lat="latitude",
        lon="longitude",
        color="faixa_massa",
        size="log_mass_g",
        size_max=32,
        hover_name="name",
        hover_data=["recclass_group", "year", "fall", "mass_g"],
        projection="natural earth",
        title="Mapa global interativo de meteoritos por criticidade de massa",
        opacity=0.86,
    )
    return polish_geo(fig, height=760)

def fig_top_mass(df_view: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    top_mass = (
        df_view.sort_values("mass_g", ascending=False)
        .head(15)[["name", "mass_g", "year", "recclass_group", "fall", "latitude", "longitude"]]
        .copy()
    )
    fig = px.bar(
        top_mass.sort_values("mass_g"),
        x="mass_g",
        y="name",
        orientation="h",
        color="recclass_group",
        title="Top 15 meteoritos de maior massa registrados na base",
        labels={"mass_g": "Massa em gramas", "name": "Meteorito", "recclass_group": "Classe"},
        hover_data=["year", "fall", "latitude", "longitude"],
    )
    return polish_fig(fig, height=670), top_mass

def fig_prob_status(df_view: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    prob_por_status = (
        df_view.groupby("fall")["risco_alta_massa"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "P(alta_massa | status)", "count": "qtd"})
        .sort_values("P(alta_massa | status)", ascending=False)
    )
    prob_plot = prob_por_status.reset_index()
    fig = px.bar(
        prob_plot,
        x="fall",
        y="P(alta_massa | status)",
        text=prob_plot["P(alta_massa | status)"].map(lambda x: f"{x:.1%}"),
        title="Probabilidade condicional de alta massa por status do meteorito",
        labels={"fall": "Status", "P(alta_massa | status)": "Probabilidade"},
    )
    fig.update_layout(yaxis_tickformat=".0%")
    fig.update_traces(textposition="outside")
    return polish_fig(fig, height=540), prob_por_status

def fig_regressao(model_data: Dict[str, object]) -> go.Figure:
    reg_resultados = model_data["reg_resultados"]
    data = sample_df(reg_resultados, 4500)
    fig = px.scatter(
        data,
        x="real_log_mass",
        y="previsto_log_mass",
        title="Regressão Linear — massa real vs massa prevista",
        labels={
            "real_log_mass": "Valor real: log(1 + massa)",
            "previsto_log_mass": "Valor previsto: log(1 + massa)",
        },
        opacity=0.72,
    )
    min_axis = float(min(reg_resultados["real_log_mass"].min(), reg_resultados["previsto_log_mass"].min()))
    max_axis = float(max(reg_resultados["real_log_mass"].max(), reg_resultados["previsto_log_mass"].max()))
    fig.add_shape(
        type="line",
        x0=min_axis,
        y0=min_axis,
        x1=max_axis,
        y1=max_axis,
        line=dict(width=2, dash="dash", color="rgba(255,255,255,0.52)"),
    )
    return polish_fig(fig, height=650)

def fig_metricas_classificacao(model_data: Dict[str, object]) -> go.Figure:
    metrics_long = model_data["clf_metrics"].melt(id_vars="modelo", var_name="métrica", value_name="valor")
    fig = px.bar(
        metrics_long,
        x="métrica",
        y="valor",
        color="modelo",
        barmode="group",
        text=metrics_long["valor"].map(lambda x: f"{x:.2f}"),
        title="Comparação entre modelos de classificação",
        labels={"valor": "Score", "métrica": "Métrica"},
    )
    fig.update_layout(yaxis_range=[0, 1])
    fig.update_traces(textposition="outside")
    return polish_fig(fig, height=570)

def fig_confusion(cm: np.ndarray, title: str) -> go.Figure:
    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Previsto: não crítico", "Previsto: crítico"],
        y=["Real: não crítico", "Real: crítico"],
        aspect="auto",
        title=title,
        labels=dict(color="Qtd."),
    )
    return polish_fig(fig, height=450, title_size=18)

def fig_feature_importance(model_data: Dict[str, object]) -> go.Figure:
    feat = model_data["feat_imp_tree"].copy()
    fig = px.bar(
        feat.sort_values("importancia"),
        x="importancia",
        y="feature",
        orientation="h",
        title="Árvore de Decisão — variáveis mais importantes para classificar alta criticidade",
        labels={"importancia": "Importância", "feature": "Variável"},
    )
    return polish_fig(fig, height=680)

def fig_silhouette(model_data: Dict[str, object]) -> go.Figure:
    silhouette_df = model_data["silhouette_df"]
    fig = px.line(
        silhouette_df,
        x="k",
        y="silhouette",
        markers=True,
        title="Seleção do número de clusters por Silhouette Score",
        labels={"k": "Número de clusters", "silhouette": "Silhouette Score"},
    )
    fig.update_traces(line_width=4, marker_size=11)
    return polish_fig(fig, height=520)

def fig_pca_3d(model_data: Dict[str, object], df_view: pd.DataFrame, max_points: int) -> go.Figure:
    pca_df = model_data["pca_df"]
    idx = pca_df.index.intersection(df_view.index)
    data = pca_df.loc[idx]
    data = sample_df(data, max_points)
    fig = px.scatter_3d(
        data,
        x="PC1",
        y="PC2",
        z="PC3",
        color="cluster",
        size=np.log1p(data["mass_g"]),
        size_max=22,
        hover_name="name",
        hover_data=["recclass_group", "year", "mass_g"],
        title="Clusterização K-Means visualizada em 3D com PCA",
        opacity=0.84,
    )
    fig.update_layout(scene=dict(bgcolor="rgba(0,0,0,0)"))
    return polish_fig(fig, height=780)

def fig_mapa_cluster(model_data: Dict[str, object], df_view: pd.DataFrame, max_points: int) -> go.Figure:
    df_clustered = model_data["df_clustered"]
    idx = df_clustered.index.intersection(df_view.index)
    data = sample_df(df_clustered.loc[idx], max_points)
    fig = px.scatter_geo(
        data,
        lat="latitude",
        lon="longitude",
        color="cluster",
        size="log_mass_g",
        size_max=31,
        hover_name="name",
        hover_data=["year", "mass_g", "recclass_group", "fall"],
        projection="natural earth",
        title="Mapa global de clusters de meteoritos",
        opacity=0.86,
    )
    return polish_geo(fig, height=760)

def fig_decadas(df_view: pd.DataFrame) -> go.Figure:
    decade_summary = (
        df_view.groupby("decade")
        .agg(
            qtd=("name", "count"),
            massa_mediana=("mass_g", "median"),
            taxa_alta_massa=("risco_alta_massa", "mean"),
        )
        .reset_index()
        .sort_values("decade")
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=decade_summary["decade"],
            y=decade_summary["qtd"],
            mode="lines+markers",
            name="Quantidade de registros",
            line=dict(width=4),
            marker=dict(size=9),
        )
    )
    fig.add_trace(
        go.Bar(
            x=decade_summary["decade"],
            y=decade_summary["taxa_alta_massa"],
            name="Taxa crítica",
            yaxis="y2",
            opacity=0.32,
        )
    )
    fig.update_layout(
        title="Evolução histórica: registros por década e taxa de criticidade",
        xaxis=dict(title="Década"),
        yaxis=dict(title="Quantidade de registros"),
        yaxis2=dict(title="Taxa crítica", overlaying="y", side="right", tickformat=".0%"),
        bargap=0.18,
    )
    return polish_fig(fig, height=600)

def fig_gauge(prob: float, massa_prevista: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 52}},
            delta={"reference": 25, "suffix": " p.p. vs Q3"},
            title={"text": f"Probabilidade de alta criticidade<br><span style='font-size:0.72em;color:rgba(255,255,255,.62)'>Massa estimada: {compact_number(massa_prevista, 2)} g</span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "rgba(255,255,255,0.55)"},
                "bar": {"color": "rgba(255,255,255,0.90)"},
                "bgcolor": "rgba(255,255,255,0.035)",
                "borderwidth": 1,
                "bordercolor": "rgba(255,255,255,0.14)",
                "steps": [
                    {"range": [0, 45], "color": "rgba(125, 255, 210, 0.16)"},
                    {"range": [45, 70], "color": "rgba(255, 209, 102, 0.18)"},
                    {"range": [70, 100], "color": "rgba(255, 111, 174, 0.20)"},
                ],
                "threshold": {
                    "line": {"color": "rgba(255,255,255,0.95)", "width": 4},
                    "thickness": 0.78,
                    "value": prob * 100,
                },
            },
        )
    )
    return polish_fig(fig, height=420)

def hero() -> None:
    st.markdown(
        """
        <div class="hero reveal">
            <div class="eyebrow"><span class="pulse-dot"></span> NASA METEORITE LANDINGS · MACHINE LEARNING · GEOINT</div>
            <h1 class="hero-title">ASTRO<br/>Space Analytics</h1>
            <div class="hero-subtitle">
                Front executivo em Python para transformar o notebook de Data Science em uma experiência web interativa:
                mapas globais, clusters 3D, rankings, métricas de modelos e simulador de criticidade em uma interface escura,
                minimalista e cinematográfica.
            </div>
            <div class="hero-actions">
                <span class="chip">Plotly interativo</span>
                <span class="chip">K-Means + PCA 3D</span>
                <span class="chip">Regressão + Classificação</span>
                <span class="chip">Dashboard responsivo</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def sidebar_filters(df: pd.DataFrame, fonte_nome: str, fonte_url: str) -> Tuple[pd.DataFrame, int]:
    st.sidebar.markdown("### Painel de controle")
    st.sidebar.caption("Filtros globais alteram mapas, rankings e gráficos exploratórios em tempo real.")

    year_min, year_max = int(df["year"].min()), int(df["year"].max())
    default_min = max(year_min, 1800)
    year_range = st.sidebar.slider(
        "Janela histórica",
        min_value=year_min,
        max_value=year_max,
        value=(default_min, year_max),
        step=1,
        key="year_range_filter",
    )

    status_options = sorted(df["fall"].dropna().unique().tolist())
    selected_status = st.sidebar.multiselect("Status", status_options, default=status_options, key="status_filter")

    faixa_options = [str(x) for x in df["faixa_massa"].dropna().unique().tolist()]
    selected_faixas = st.sidebar.multiselect("Faixa de massa", faixa_options, default=faixa_options, key="mass_band_filter")

    top_classes = df["recclass_group"].value_counts().head(12).index.tolist()
    class_options = ["Todas"] + top_classes
    selected_classes = st.sidebar.multiselect("Classes principais", class_options, default=["Todas"], key="class_filter")

    max_points = st.sidebar.slider(
        "Pontos máximos por gráfico pesado",
        min_value=1000,
        max_value=15000,
        value=9000,
        step=1000,
        help="Aumente para mapas mais densos; reduza se seu computador estiver lento.",
        key="max_points_filter",
    )

    df_view = df[df["year"].between(year_range[0], year_range[1])].copy()
    if selected_status:
        df_view = df_view[df_view["fall"].isin(selected_status)]
    if selected_faixas:
        df_view = df_view[df_view["faixa_massa"].astype(str).isin(selected_faixas)]
    if selected_classes and "Todas" not in selected_classes:
        df_view = df_view[df_view["recclass_group"].isin(selected_classes)]

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Fonte")
    st.sidebar.caption(f"{fonte_nome}")
    st.sidebar.caption(f"Linhas filtradas: {len(df_view):,}".replace(",", "."))
    with st.sidebar.expander("URL da fonte carregada"):
        st.write(fonte_url)

    return df_view, max_points

def main() -> None:
    st.set_page_config(
        page_title="ASTRO Space Analytics",
        page_icon="☄️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    configure_plotly_template()

    uploaded_csv = st.sidebar.file_uploader(
        "CSV próprio opcional",
        type=["csv"],
        help="Se não enviar nada, o app carrega automaticamente a base pública de meteoritos da NASA.",
        key="csv_uploader",
    )

    with st.spinner("Carregando base e preparando pipeline analítico..."):
        if uploaded_csv is not None:
            df_raw = pd.read_csv(uploaded_csv)
            fonte_nome = "CSV enviado pelo usuário"
            fonte_url = uploaded_csv.name
        else:
            df_raw, fonte_nome, fonte_url, _ = carregar_base_remota()

        df, meta = preparar_dados(df_raw)
        model_data = treinar_modelos(df)

    df_view, max_points = sidebar_filters(df, fonte_nome, fonte_url)

    hero()

    if df_view.empty:
        st.error("Os filtros atuais deixaram a base vazia. Ajuste os filtros na lateral para visualizar os gráficos.")
        st.stop()

    melhor_classificador = str(model_data["clf_metrics"].iloc[0]["modelo"])
    melhor_f1 = float(model_data["clf_metrics"].iloc[0]["f1_score"])
    r2 = float(model_data["reg_metrics"].iloc[0]["R2"])
    best_k = int(model_data["best_k"])

    metric_cards(
        [
            ("Registros úteis", compact_number(meta["linhas_finais"], 1), "Base limpa após tratamento e remoção de inconsistências."),
            ("Limiar crítico", f"{compact_number(meta['limiar_risco'], 1)} g", "Quartil superior de massa usado como alvo de criticidade."),
            ("Melhor classificador", melhor_classificador, f"F1-score de {melhor_f1:.3f} no conjunto de teste."),
            ("Clusters ideais", f"k = {best_k}", "Escolhido por Silhouette Score em amostra controlada."),
        ]
    )

    st.markdown(
        f"""
        <div class="callout scroll-reveal">
            <b>Resumo executivo:</b> o dashboard usa dados históricos de meteoritos para análise geoespacial,
            classificação de criticidade, previsão aproximada de massa em escala logarítmica e segmentação por clusters.
            A proposta não tenta prever quedas futuras exatas; ela organiza evidências históricas para priorização e inteligência operacional.
        </div>
        """,
        unsafe_allow_html=True,
    )

    markdown_title(
        "1. Visão global interativa",
        "Mapa principal com filtros dinâmicos, hover detalhado e escala visual de criticidade por massa.",
    )
    st.plotly_chart(fig_mapa_massa(df_view, max_points), use_container_width=True, config=PLOTLY_CONFIG)

    markdown_title(
        "2. Distribuição e comportamento da massa",
        "A massa dos meteoritos é assimétrica e possui outliers extremos, por isso o projeto usa log(1 + massa) nas análises.",
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(fig_distribuicao(df_view), use_container_width=True, config=PLOTLY_CONFIG)
    with col_b:
        st.plotly_chart(fig_box_fall(df_view), use_container_width=True, config=PLOTLY_CONFIG)

    markdown_title(
        "3. Classes, ranking e correlação",
        "Cards e gráficos para enxergar rapidamente quais grupos aparecem mais, quais objetos dominam a massa e como as variáveis se relacionam.",
    )
    tab_classes, tab_top, tab_corr, tab_scatter = st.tabs(
        ["Classes", "Top 15 massa", "Correlação", "Ano × Massa"]
    )
    with tab_classes:
        st.plotly_chart(fig_top_classes(df_view), use_container_width=True, config=PLOTLY_CONFIG)
    with tab_top:
        fig_top, top_mass = fig_top_mass(df_view)
        st.plotly_chart(fig_top, use_container_width=True, config=PLOTLY_CONFIG)
        st.dataframe(
            top_mass.assign(mass_g=top_mass["mass_g"].map(lambda x: f"{x:,.0f}".replace(",", "."))),
            use_container_width=True,
            hide_index=True,
        )
    with tab_corr:
        st.plotly_chart(fig_corr(df_view), use_container_width=True, config=PLOTLY_CONFIG)
    with tab_scatter:
        st.plotly_chart(fig_year_mass(df_view, max_points), use_container_width=True, config=PLOTLY_CONFIG)

    markdown_title(
        "4. Probabilidade aplicada",
        "Probabilidade geral e condicional de um registro entrar no grupo de alta criticidade por massa.",
    )
    prob_geral = float(df_view["risco_alta_massa"].mean())
    fig_prob, prob_status = fig_prob_status(df_view)
    col_p1, col_p2 = st.columns([1.15, 1])
    with col_p1:
        st.plotly_chart(fig_prob, use_container_width=True, config=PLOTLY_CONFIG)
    with col_p2:
        metric_cards(
            [
                ("P(alta massa)", pct(prob_geral), "Probabilidade geral dentro do recorte filtrado."),
                ("Registros no filtro", compact_number(len(df_view), 1), "Base usada nesta leitura probabilística."),
                ("Massa mediana", f"{compact_number(df_view['mass_g'].median(), 1)} g", "Mediana do recorte atual."),
                ("Outliers", compact_number((df_view["mass_g"] > df_view["mass_g"].quantile(0.99)).sum(), 1), "Registros acima do percentil 99 no filtro."),
            ]
        )
        st.dataframe(
            prob_status.reset_index().assign(
                **{"P(alta_massa | status)": lambda x: x["P(alta_massa | status)"].map(lambda y: f"{y:.2%}".replace(".", ","))}
            ),
            use_container_width=True,
            hide_index=True,
        )

    markdown_title(
        "5. Modelagem preditiva",
        "Comparação entre regressão, classificação e importância das variáveis para transformar análise exploratória em decisão.",
    )
    tab_reg, tab_clf, tab_cm, tab_imp = st.tabs(
        ["Regressão", "Classificação", "Matriz de confusão", "Importância"]
    )
    with tab_reg:
        col_r1, col_r2 = st.columns([2, 1])
        with col_r1:
            st.plotly_chart(fig_regressao(model_data), use_container_width=True, config=PLOTLY_CONFIG)
        with col_r2:
            st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)
            st.metric("R² da Regressão Linear", f"{r2:.3f}")
            st.metric("RMSE", f"{float(model_data['reg_metrics'].iloc[0]['RMSE']):.3f}")
            st.metric("MAE", f"{float(model_data['reg_metrics'].iloc[0]['MAE']):.3f}")
            st.markdown("</div>", unsafe_allow_html=True)
            st.dataframe(model_data["reg_metrics"], use_container_width=True, hide_index=True)
    with tab_clf:
        st.plotly_chart(fig_metricas_classificacao(model_data), use_container_width=True, config=PLOTLY_CONFIG)
        st.dataframe(model_data["clf_metrics"], use_container_width=True, hide_index=True)
    with tab_cm:
        cm_cols = st.columns(2)
        for i, (nome, cm) in enumerate(model_data["confusions"].items()):
            with cm_cols[i % 2]:
                st.plotly_chart(fig_confusion(cm, f"Matriz de Confusão — {nome}"), use_container_width=True, config=PLOTLY_CONFIG)
    with tab_imp:
        st.plotly_chart(fig_feature_importance(model_data), use_container_width=True, config=PLOTLY_CONFIG)
        st.dataframe(model_data["feat_imp_tree"], use_container_width=True, hide_index=True)

    markdown_title(
        "6. Clusterização espacial e PCA 3D",
        "Segmentação K-Means com localização, ano e massa em escala logarítmica. O PCA reduz a dimensionalidade para uma visualização 3D imersiva.",
    )
    tab_sil, tab_pca, tab_cluster_map, tab_profile = st.tabs(
        ["Silhouette", "PCA 3D", "Mapa de clusters", "Perfil dos clusters"]
    )
    with tab_sil:
        st.plotly_chart(fig_silhouette(model_data), use_container_width=True, config=PLOTLY_CONFIG)
    with tab_pca:
        st.plotly_chart(fig_pca_3d(model_data, df_view, max_points), use_container_width=True, config=PLOTLY_CONFIG)
    with tab_cluster_map:
        st.plotly_chart(fig_mapa_cluster(model_data, df_view, max_points), use_container_width=True, config=PLOTLY_CONFIG)
    with tab_profile:
        profile = model_data["cluster_profile"].copy()
        profile["taxa_alta_massa"] = profile["taxa_alta_massa"].map(lambda x: f"{x:.2%}".replace(".", ","))
        for col in ["massa_media_g", "massa_mediana_g"]:
            profile[col] = profile[col].map(lambda x: f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
        st.dataframe(profile, use_container_width=True, hide_index=True)

    markdown_title(
        "7. Linha do tempo executiva",
        "Visão histórica por década combinando volume de registros e taxa de alta criticidade.",
    )
    st.plotly_chart(fig_decadas(df_view), use_container_width=True, config=PLOTLY_CONFIG)

    markdown_title(
        "8. Simulador executivo de criticidade",
        "Ajuste um cenário hipotético e veja a probabilidade estimada de alta massa, massa prevista e recomendação operacional.",
    )
    with st.container():
        col_s1, col_s2 = st.columns([1.05, 1.4])
        with col_s1:
            st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)
            year_in = st.slider("Ano", min_value=1800, max_value=int(df["year"].max()), value=min(2010, int(df["year"].max())), step=1)
            lat_in = st.slider("Latitude", min_value=-90.0, max_value=90.0, value=-23.55, step=0.25)
            lon_in = st.slider("Longitude", min_value=-180.0, max_value=180.0, value=-46.63, step=0.25)
            fall_in = st.selectbox("Status", sorted(df["fall"].dropna().unique().tolist()), index=0)
            nametype_in = st.selectbox("Name type", sorted(df["nametype"].dropna().unique().tolist()), index=0)
            classes_sorted = sorted(df["recclass_group"].dropna().unique().tolist())
            default_class_idx = classes_sorted.index("H") if "H" in classes_sorted else 0
            recclass_in = st.selectbox("Classe agrupada", classes_sorted, index=default_class_idx)
            quadrante_in = f"{'Norte' if lat_in >= 0 else 'Sul'}-{'Leste' if lon_in >= 0 else 'Oeste'}"
            st.caption(f"Quadrante calculado automaticamente: {quadrante_in}")
            st.markdown("</div>", unsafe_allow_html=True)

        entrada = pd.DataFrame(
            [
                {
                    "year": year_in,
                    "latitude": lat_in,
                    "longitude": lon_in,
                    "fall": fall_in,
                    "nametype": nametype_in,
                    "recclass_group": recclass_in,
                    "quadrante_geo": quadrante_in,
                }
            ]
        )
        prob = float(model_data["modelo_logistico"].predict_proba(entrada)[0, 1])
        pred_log_mass = float(model_data["modelo_regressao"].predict(entrada)[0])
        pred_mass_g = max(0.0, float(np.expm1(pred_log_mass)))

        if prob >= 0.70:
            recomendacao = "Prioridade crítica: acionar monitoramento detalhado e validação científica."
        elif prob >= 0.45:
            recomendacao = "Prioridade média: acompanhar e cruzar com sensores, órbita e registros históricos."
        else:
            recomendacao = "Prioridade baixa: manter registro e monitoramento passivo."

        prob_fmt = f"{prob:.2%}".replace(".", ",")
        pred_mass_fmt = f"{pred_mass_g:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

        with col_s2:
            st.plotly_chart(fig_gauge(prob, pred_mass_g), use_container_width=True, config=PLOTLY_CONFIG)
            st.markdown(
                f"""
                <div class="callout">
                    <b>Recomendação operacional:</b> {recomendacao}<br><br>
                    <b>Leitura técnica:</b> probabilidade estimada de alta massa = <b>{prob_fmt}</b> ·
                    massa prevista aproximada = <b>{pred_mass_fmt} g</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="footer">
            Desenvolvido em Python com Streamlit, Plotly e Scikit-learn · Visual dark minimalista · Dashboard executivo para Economia Espacial.
        </div>
        """,
        unsafe_allow_html=True,
    )

if __name__ == "__main__":
    main()
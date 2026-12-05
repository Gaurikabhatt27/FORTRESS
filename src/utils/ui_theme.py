"""Midnight Intelligence design system & custom application shell for FORTRESS."""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.prediction import PredictionService
from src.utils.config import Config

PALETTE = {
    "bg": "#09111F",
    "sidebar": "#0B1221",
    "card": "#11192C",
    "chart": "#0E1628",
    "table_header": "#151B28",
    "cyan": "#06B6D4",
    "cyan_bright": "#20D9F2",
    "burgundy": "#88294B",
    "burgundy_deep": "#9F1239",
    "text": "#F8FAFC",
    "secondary": "#CBD5E1",
    "muted": "#94A3B8",
    "border": "#1E293B",
    "success": "#10B981",
    "warning": "#F59E0B",
}

COLORWAY = ["#20D9F2", "#88294B", "#06B6D4", "#10B981", "#F59E0B", "#9F1239"]


def apply_fintech_theme() -> None:
    """Inject custom application-shell CSS and hide default Streamlit chrome."""
    st.markdown(
        """
        <style>
        /* Hide default Streamlit multipage nav & toolbar chrome */
        [data-testid="stSidebarNav"] { display: none !important; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stToolbar"] { visibility: hidden; height: 0; }
        header[data-testid="stHeader"] {
            background: transparent;
            height: 0.2rem;
        }

        /* Canvas & Main Container */
        .stApp {
            background-color: #09111F;
            color: #F8FAFC;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        .main .block-container {
            padding-top: 0.45rem;
            padding-bottom: 1.5rem;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
            max-width: 1480px;
        }

        /* Hide native Streamlit collapse controls (replaced by two-state rail toggle) */
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }

        /* Custom Branded Left Application Rail (base styles; width set by rail state) */
        section[data-testid="stSidebar"] {
            background-color: #0B1221 !important;
            border-right: 1px solid #1E293B !important;
            transform: none !important;
            visibility: visible !important;
            transition: width 0.18s ease, min-width 0.18s ease, max-width 0.18s ease !important;
        }
        [data-testid="stSidebarContent"],
        [data-testid="stSidebarUserContent"] {
            padding: 0.45rem 0.45rem !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            display: flex;
            flex-direction: column;
            height: 100vh;
        }
        .rail-toggle-btn button {
            background-color: #11192C !important;
            border: 1px solid #1E293B !important;
            color: #CBD5E1 !important;
            border-radius: 6px !important;
            padding: 0.2rem 0.45rem !important;
            min-height: 28px !important;
            font-size: 0.78rem !important;
        }
        .rail-toggle-btn button:hover {
            border-color: #20D9F2 !important;
            color: #20D9F2 !important;
        }
        .rail-top-brand {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            padding: 0.35rem 0.4rem 0.75rem 0.4rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid #1E293B;
        }
        .rail-top-title {
            font-size: 1.05rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            color: #FFFFFF;
            margin-top: 0.35rem;
        }
        .rail-top-sub {
            font-size: 0.6rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #20D9F2;
            margin-top: 1px;
        }
        section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
            border-radius: 7px;
            padding: 0.42rem 0.48rem;
            margin-bottom: 3px;
            font-size: 0.79rem;
            white-space: nowrap;
            color: #CBD5E1;
            border-left: 2px solid transparent;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
            background-color: #11192C;
            color: #20D9F2;
        }
        section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"],
        section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href=""] {
            background: linear-gradient(90deg, rgba(6, 182, 212, 0.18) 0%, rgba(17, 25, 44, 0.4) 100%);
            border-left: 2px solid #20D9F2;
            color: #FFFFFF;
            font-weight: 600;
        }
        .rail-status-card {
            margin-top: auto;
            padding: 0.7rem 0.75rem 0.5rem 0.75rem;
            background: linear-gradient(160deg, #11192C 0%, #0D1627 100%);
            border: 1px solid rgba(32, 217, 242, 0.28);
            border-radius: 9px;
            box-shadow: 0 0 18px rgba(6, 182, 212, 0.08);
        }
        .rail-status-head {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 0.76rem;
            font-weight: 600;
            color: #F8FAFC;
        }
        .dot-green {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #10B981;
            box-shadow: 0 0 6px #10B981;
            display: inline-block;
        }
        .dot-amber {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #F59E0B;
            box-shadow: 0 0 6px #F59E0B;
            display: inline-block;
        }
        .rail-status-sub {
            font-size: 0.7rem;
            color: #34D399;
            margin-top: 2px;
            margin-bottom: 4px;
        }

        /* Compact Masthead + Disclaimer Strip */
        .masthead {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.5rem;
            background: linear-gradient(115deg, #0E1628 0%, #11192C 62%, rgba(136, 41, 75, 0.28) 100%);
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.95rem 1.3rem;
            margin-bottom: 0.6rem;
        }
        .masthead-kicker {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #20D9F2;
            margin-bottom: 0.22rem;
        }
        .masthead-title {
            font-size: 1.4rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 0;
            line-height: 1.2;
        }
        .masthead-sub {
            font-size: 0.83rem;
            color: #94A3B8;
            margin-top: 0.18rem;
        }
        .masthead-pill {
            font-size: 0.72rem;
            font-weight: 600;
            color: #CBD5E1;
            background-color: #09111F;
            border: 1px solid #1E293B;
            border-radius: 9999px;
            padding: 0.28rem 0.75rem;
            white-space: nowrap;
        }
        .disclaimer-strip {
            background-color: #0E1628;
            border: 1px solid #1E293B;
            border-left: 3px solid #06B6D4;
            padding: 0.42rem 0.85rem;
            border-radius: 6px;
            font-size: 0.76rem;
            color: #94A3B8;
            margin-bottom: 1rem;
        }
        .disclaimer-strip strong { color: #CBD5E1; }

        /* Section Label */
        .sec-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #94A3B8;
            padding-bottom: 0.35rem;
            margin: 0.9rem 0 0.65rem 0;
            border-bottom: 1px solid #1E293B;
        }

        /* Hero Briefing Metric & Key-Value Ledger */
        .hero-stat {
            background: linear-gradient(145deg, #11192C 0%, #0E1628 100%);
            border: 1px solid #1E293B;
            border-left: 3px solid #06B6D4;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            height: 100%;
        }
        .hero-stat-burgundy { border-left-color: #88294B; }
        .hero-stat-kicker {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
        }
        .hero-stat-val {
            font-size: 2rem;
            font-weight: 700;
            color: #FFFFFF;
            font-variant-numeric: tabular-nums;
            margin: 0.2rem 0;
            line-height: 1.1;
        }
        .hero-stat-meta {
            font-size: 0.78rem;
            color: #20D9F2;
            font-variant-numeric: tabular-nums;
        }

        .kv-ledger {
            background-color: #11192C;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }
        .kv-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.42rem 0;
            border-bottom: 1px solid rgba(30, 41, 59, 0.75);
            font-size: 0.82rem;
        }
        .kv-row:last-child { border-bottom: none; }
        .kv-key { color: #94A3B8; }
        .kv-val {
            color: #F8FAFC;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }
        .kv-val-cyan { color: #20D9F2; }
        .kv-val-burgundy { color: #FB7185; }

        /* Compact KPI Tile */
        .kpi-card {
            background-color: #11192C;
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.5rem;
        }
        .kpi-accent-cyan { border-left: 3px solid #06B6D4; }
        .kpi-accent-burgundy { border-left: 3px solid #88294B; }
        .kpi-accent-success { border-left: 3px solid #10B981; }
        .kpi-accent-warning { border-left: 3px solid #F59E0B; }
        .kpi-label {
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #FFFFFF;
            font-variant-numeric: tabular-nums;
            margin-top: 0.18rem;
        }
        .kpi-delta {
            font-size: 0.72rem;
            color: #20D9F2;
            margin-top: 0.15rem;
        }

        /* Chart Panels */
        div[data-testid="stPlotlyChart"] {
            background-color: #0E1628;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.55rem 0.65rem 0.25rem 0.65rem;
        }

        /* Dense Quantitative Tables with Inline Score Bars */
        .fortress-table-wrap {
            background-color: #11192C;
            border: 1px solid #1E293B;
            border-radius: 8px;
            overflow-x: auto;
            margin-bottom: 0.75rem;
        }
        table.fortress-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.81rem;
            font-variant-numeric: tabular-nums;
        }
        table.fortress-table thead th {
            background-color: #151B28;
            color: #CBD5E1;
            font-size: 0.69rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            padding: 0.58rem 0.8rem;
            border-bottom: 1px solid #1E293B;
            text-align: left;
            white-space: nowrap;
        }
        table.fortress-table thead th.num,
        table.fortress-table tbody td.num { text-align: right; }
        table.fortress-table tbody td {
            padding: 0.5rem 0.8rem;
            color: #F8FAFC;
            border-bottom: 1px solid rgba(30, 41, 59, 0.7);
        }
        table.fortress-table tbody tr:hover {
            background-color: rgba(6, 182, 212, 0.07);
        }
        .bar-track {
            display: inline-block;
            width: 58px;
            height: 5px;
            background: #1E293B;
            border-radius: 9999px;
            vertical-align: middle;
            margin-right: 7px;
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #06B6D4, #20D9F2);
            border-radius: 9999px;
        }

        /* Risk Badges */
        .risk-badge {
            display: inline-block;
            padding: 0.16rem 0.58rem;
            border-radius: 9999px;
            font-weight: 600;
            font-size: 0.71rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .risk-low { background: rgba(16, 185, 129, 0.14); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.5); }
        .risk-medium, .risk-moderate { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.5); }
        .risk-high { background: rgba(249, 115, 22, 0.16); color: #FB923C; border: 1px solid rgba(249, 115, 22, 0.5); }
        .risk-critical { background: rgba(159, 18, 57, 0.32); color: #FDA4AF; border: 1px solid #88294B; }

        /* Controls & Tabs */
        button[kind="primary"] {
            background-color: #06B6D4 !important;
            color: #09111F !important;
            font-weight: 700 !important;
            border: none !important;
        }
        button[kind="primary"]:hover { background-color: #20D9F2 !important; }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid #1E293B;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #0E1628;
            border: 1px solid #1E293B;
            border-radius: 6px 6px 0 0;
            color: #94A3B8;
            padding: 0.42rem 0.9rem;
            font-size: 0.81rem;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            color: #20D9F2 !important;
            border-color: #06B6D4 !important;
            background-color: #11192C !important;
        }
        div[data-testid="stExpander"] {
            background-color: #11192C;
            border: 1px solid #1E293B;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_navigation_rail(status_ok: bool = True, status_label: Optional[str] = None) -> None:
    """Render two-state left navigation rail (212px expanded <-> 76px icon-only collapsed)."""
    if "sidebar_collapsed" not in st.session_state:
        st.session_state.sidebar_collapsed = False
    collapsed = bool(st.session_state.sidebar_collapsed)

    dot_cls = "dot-green" if status_ok else "dot-amber"
    status_txt = status_label or ("All Systems Online" if status_ok else "Check Pipeline Status")

    if collapsed:
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] {
                width: 76px !important;
                min-width: 76px !important;
                max-width: 76px !important;
            }
            section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
                justify-content: center !important;
                padding: 0.52rem 0 !important;
                width: 46px !important;
                margin: 0 auto 4px auto !important;
                border-left: none !important;
                border-radius: 8px !important;
            }
            section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"],
            section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href=""] {
                background: rgba(6, 182, 212, 0.18) !important;
                border: 1px solid rgba(32, 217, 242, 0.55) !important;
            }
            section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] {
                display: none !important;
            }
            .rail-collapsed-logo {
                display: flex;
                justify-content: center;
                padding: 0.35rem 0 0.65rem 0;
                margin-bottom: 0.45rem;
                border-bottom: 1px solid #1E293B;
            }
            .rail-status-mini {
                margin-top: auto;
                display: flex;
                justify-content: center;
                align-items: center;
                width: 42px;
                height: 36px;
                margin-left: auto;
                margin-right: auto;
                background: #11192C;
                border: 1px solid rgba(32, 217, 242, 0.28);
                border-radius: 8px;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] {
                width: 212px !important;
                min-width: 212px !important;
                max-width: 212px !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    nav_items = [
        ("app.py", "Command Center", "🏠"),
        ("pages/1_Overview.py", "Executive Briefing", "📊"),
        ("pages/2_Transaction_Monitoring.py", "Investigation Queue", "🔍"),
        ("pages/3_Fraud_Prediction.py", "Risk Assessment", "🛡️"),
        ("pages/4_Model_Performance.py", "Model Evaluation", "📈"),
        ("pages/5_Explainable_AI.py", "SHAP Attribution", "🧠"),
        ("pages/6_Data_Insights.py", "Data Research", "🔬"),
    ]

    with st.sidebar:
        if collapsed:
            st.markdown('<div class="rail-toggle-btn">', unsafe_allow_html=True)
            if st.button("❯", key="rail_toggle_btn", help="Expand navigation", width="stretch"):
                st.session_state.sidebar_collapsed = False
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                """
                <div class="rail-collapsed-logo" title="FORTRESS — Midnight Intelligence">
                    <svg width="30" height="28" viewBox="0 0 64 56" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M12 50V22H18V16H24V22H28V10H36V22H40V16H46V22H52V50H12Z"
                              fill="#0E223D" stroke="#20D9F2" stroke-width="2.4" stroke-linejoin="round"/>
                        <path d="M27 50V38C27 35.2 29.2 33 32 33C34.8 33 37 35.2 37 38V50"
                              fill="#09111F" stroke="#20D9F2" stroke-width="2"/>
                        <rect x="30" y="16" width="4" height="5" fill="#20D9F2"/>
                    </svg>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            top_l, top_r = st.columns([3.0, 1.0])
            with top_r:
                st.markdown('<div class="rail-toggle-btn">', unsafe_allow_html=True)
                if st.button("❮", key="rail_toggle_btn", help="Collapse navigation"):
                    st.session_state.sidebar_collapsed = True
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
            with top_l:
                st.markdown(
                    """
                    <div class="rail-top-brand" style="padding:0.15rem 0 0.55rem 0;margin-bottom:0.35rem;">
                        <svg width="36" height="32" viewBox="0 0 64 56" fill="none" xmlns="http://www.w3.org/2000/svg">
                            <path d="M12 50V22H18V16H24V22H28V10H36V22H40V16H46V22H52V50H12Z"
                                  fill="#0E223D" stroke="#20D9F2" stroke-width="2.2" stroke-linejoin="round"/>
                            <path d="M27 50V38C27 35.2 29.2 33 32 33C34.8 33 37 35.2 37 38V50"
                                  fill="#09111F" stroke="#20D9F2" stroke-width="2"/>
                            <rect x="30" y="16" width="4" height="5" fill="#20D9F2"/>
                        </svg>
                        <div class="rail-top-title">FORTRESS</div>
                        <div class="rail-top-sub">Midnight Intelligence</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        for target, label, icon in nav_items:
            st.page_link(target, label=label, icon=icon, help=label, width="stretch")

        if collapsed:
            st.markdown(
                f'<div class="rail-status-mini" title="System Status: {status_txt}">'
                f'<span class="{dot_cls}"></span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="rail-status-card">
                    <div class="rail-status-head">
                        <span class="{dot_cls}"></span>
                        <span>System Status</span>
                    </div>
                    <div class="rail-status-sub">{status_txt}</div>
                    <svg width="100%" height="22" viewBox="0 0 160 24" preserveAspectRatio="none">
                        <defs>
                            <linearGradient id="spkGrad" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="0%" stop-color="#20D9F2" stop-opacity="0.35"/>
                                <stop offset="100%" stop-color="#20D9F2" stop-opacity="0"/>
                            </linearGradient>
                        </defs>
                        <path d="M0 18 L20 14 L38 16 L58 10 L76 15 L96 8 L118 13 L138 7 L160 12 L160 24 L0 24 Z" fill="url(#spkGrad)"/>
                        <polyline points="0,18 20,14 38,16 58,10 76,15 96,8 118,13 138,7 160,12"
                                  fill="none" stroke="#20D9F2" stroke-width="1.6"/>
                    </svg>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_page_header(
    title: str,
    subtitle: str,
    tag: str = "Risk Intelligence",
    status_pill: Optional[str] = None,
) -> None:
    """Render custom navigation rail, masthead banner, and disclaimer strip."""
    apply_fintech_theme()
    render_navigation_rail()
    pill_html = (
        f'<div class="masthead-pill">{html.escape(status_pill)}</div>'
        if status_pill
        else '<div class="masthead-pill">IEEE-CIS · CPU Pipeline</div>'
    )
    st.markdown(
        f"""
        <div class="masthead">
            <div>
                <div class="masthead-kicker">{html.escape(tag)}</div>
                <div class="masthead-title">{html.escape(title)}</div>
                <div class="masthead-sub">{html.escape(subtitle)}</div>
            </div>
            {pill_html}
        </div>
        <div class="disclaimer-strip">
            <strong>Research &amp; Demonstration Platform:</strong> Decision-support risk signals
            trained on historical IEEE-CIS data — not proof of fraud or automated transaction blocking.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    """Render a compact uppercase section divider."""
    st.markdown(f'<div class="sec-label">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_hero_stat(
    kicker: str,
    value: str,
    meta: Optional[str] = None,
    burgundy: bool = False,
) -> None:
    """Render a prominent briefing metric panel."""
    cls = "hero-stat hero-stat-burgundy" if burgundy else "hero-stat"
    meta_html = f'<div class="hero-stat-meta">{html.escape(meta)}</div>' if meta else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="hero-stat-kicker">{html.escape(kicker)}</div>
            <div class="hero-stat-val">{html.escape(value)}</div>
            {meta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kv_ledger(rows: Sequence[Tuple[str, str, str]]) -> None:
    """Render a dense key-value ledger. Each tuple: (label, value, tone: 'default'|'cyan'|'burgundy')."""
    items: List[str] = []
    for k, v, tone in rows:
        tone_cls = (
            "kv-val kv-val-cyan"
            if tone == "cyan"
            else ("kv-val kv-val-burgundy" if tone == "burgundy" else "kv-val")
        )
        items.append(
            f'<div class="kv-row"><span class="kv-key">{html.escape(k)}</span>'
            f'<span class="{tone_cls}">{html.escape(v)}</span></div>'
        )
    st.markdown(f'<div class="kv-ledger">{"".join(items)}</div>', unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    delta: Optional[str] = None,
    accent: str = "cyan",
) -> None:
    """Render a compact KPI card with colored left accent bar."""
    accent_map = {
        "cyan": "kpi-accent-cyan",
        "burgundy": "kpi-accent-burgundy",
        "success": "kpi-accent-success",
        "warning": "kpi-accent-warning",
    }
    accent_cls = accent_map.get(accent, "kpi-accent-cyan")
    delta_html = f'<div class="kpi-delta">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card {accent_cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_styled_table(
    df: pd.DataFrame,
    badge_cols: Optional[Sequence[str]] = None,
    bar_cols: Optional[Sequence[str]] = None,
    float_decimals: int = 4,
) -> None:
    """Render a dense dark table with #151B28 headers, tabular numerals, and optional inline bars."""
    if df.empty:
        st.info("No records to display.")
        return

    badge_set = set(badge_cols or [])
    bar_set = set(bar_cols or [])
    numeric_cols = set(df.select_dtypes(include=["number"]).columns)

    headers = []
    for col in df.columns:
        cls = ' class="num"' if col in numeric_cols else ""
        headers.append(f"<th{cls}>{html.escape(str(col))}</th>")

    body_rows: List[str] = []
    for _, row in df.iterrows():
        cells: List[str] = []
        for col in df.columns:
            val = row[col]
            if col in badge_set and pd.notna(val):
                cells.append(f"<td>{risk_badge_html(str(val))}</td>")
            elif col in numeric_cols:
                if pd.isna(val):
                    txt = "—"
                    bar_html = ""
                elif isinstance(val, int) and not isinstance(val, bool):
                    txt = f"{val:,}"
                    bar_html = ""
                else:
                    fval = float(val)
                    txt = f"{fval:.{float_decimals}f}"
                    if col in bar_set:
                        pct = max(0.0, min(100.0, fval * 100.0))
                        bar_html = f'<span class="bar-track"><span class="bar-fill" style="width:{pct:.1f}%"></span></span>'
                    else:
                        bar_html = ""
                cells.append(f'<td class="num">{bar_html}{html.escape(txt)}</td>')
            else:
                txt = "—" if pd.isna(val) else str(val)
                cells.append(f"<td>{html.escape(txt)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        '<div class="fortress-table-wrap">'
        '<table class="fortress-table">'
        f"<thead><tr>{''.join(headers)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def style_plotly_fig(
    fig: go.Figure,
    height: int = 330,
    title: Optional[str] = None,
) -> go.Figure:
    """Apply Midnight Intelligence Plotly styling (#0E1628 panel, #1E293B gridlines)."""
    existing_title = fig.layout.title.text if fig.layout.title else None
    final_title = title if title is not None else existing_title
    layout_kwargs: Dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": "#0E1628",
        "plot_bgcolor": "#09111F",
        "font": {"color": "#CBD5E1", "family": "Inter, Segoe UI, sans-serif", "size": 11.5},
        "colorway": COLORWAY,
        "height": height,
        "margin": {"l": 44, "r": 20, "t": 40 if final_title else 18, "b": 38},
        "xaxis": {"gridcolor": "#1E293B", "zerolinecolor": "#1E293B", "linecolor": "#1E293B"},
        "yaxis": {"gridcolor": "#1E293B", "zerolinecolor": "#1E293B", "linecolor": "#1E293B"},
        "legend": {
            "bgcolor": "rgba(17, 25, 44, 0.85)",
            "bordercolor": "#1E293B",
            "borderwidth": 1,
            "font": {"size": 10.5, "color": "#CBD5E1"},
        },
    }
    if final_title:
        layout_kwargs["title"] = {
            "text": final_title,
            "font": {"size": 13.5, "color": "#F8FAFC"},
            "x": 0.01,
        }
    fig.update_layout(**layout_kwargs)
    return fig


@st.cache_resource(show_spinner=False)
def get_cached_prediction_service() -> PredictionService:
    """Load and cache PredictionService across Streamlit reruns."""
    cfg = Config()
    svc = PredictionService(
        models_dir=cfg.get_model_dir(),
        preprocessors_dir=cfg.get_preprocessors_dir(),
    )
    svc._ensure_loaded()
    return svc


def load_json_report(filename: str) -> Optional[Dict[str, Any]]:
    """Load a JSON report from artifacts/reports/ if it exists."""
    cfg = Config()
    path = cfg.get_reports_dir() / filename
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def risk_badge_html(category: str) -> str:
    """Return an HTML badge for a risk category."""
    norm = category.lower().replace(" risk", "").strip()
    css_class = f"risk-{norm}" if norm in {"low", "medium", "moderate", "high", "critical"} else "risk-low"
    return f'<span class="risk-badge {css_class}">{html.escape(category)}</span>'

"""
HeartCare-AI — Visual Design System & Shared UI Components
Developer & Owner: Ayush Anand
"""

import streamlit as st

BRAND_NAME = "HeartCare-AI"
BRAND_TAGLINE = "Clinical Cardiac Risk Intelligence & Patient Platform"
DEVELOPER_NAME = "Ayush Anand"


def apply_theme() -> None:
    """Inject modern clinical slate-teal & crimson CSS design system."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

        :root {
            --cp-bg: #0B1220;
            --cp-surface: #131D31;
            --cp-surface-2: #192640;
            --cp-border: rgba(148, 163, 184, 0.16);
            --cp-teal: #14B8A6;
            --cp-cyan: #38BDF8;
            --cp-crimson: #F43F5E;
            --cp-amber: #F59E0B;
            --cp-emerald: #10B981;
            --cp-text: #F1F5F9;
            --cp-muted: #94A3B8;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 12% 8%, rgba(20, 184, 166, 0.10), transparent 36%),
                        radial-gradient(circle at 88% 12%, rgba(244, 63, 94, 0.08), transparent 34%),
                        #0B1220;
            color: var(--cp-text);
        }

        #MainMenu, footer {
            visibility: hidden;
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }

        /* Sidebar refinement */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0E1729 0%, #09101D 100%);
            border-right: 1px solid var(--cp-border);
        }

        .cp-hero {
            background: linear-gradient(135deg, rgba(20, 184, 166, 0.14) 0%, rgba(19, 29, 49, 0.92) 55%, rgba(244, 63, 94, 0.12) 100%);
            border: 1px solid rgba(20, 184, 166, 0.28);
            border-radius: 18px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 40px rgba(2, 6, 23, 0.45);
        }

        .cp-hero-badge {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #5EEAD4;
            background: rgba(20, 184, 166, 0.16);
            border: 1px solid rgba(20, 184, 166, 0.35);
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
        }

        .cp-hero-title {
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0 0 0.35rem 0;
            line-height: 1.15;
        }

        .cp-hero-sub {
            font-size: 1rem;
            color: #CBD5E1;
            margin: 0;
        }

        .cp-kpi {
            background: linear-gradient(180deg, #131D31 0%, #101829 100%);
            border: 1px solid var(--cp-border);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.25);
        }

        .cp-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }

        .cp-kpi-val {
            font-size: 1.95rem;
            font-weight: 800;
            color: #F8FAFC;
            font-family: 'JetBrains Mono', monospace;
            line-height: 1.1;
        }

        .cp-kpi-foot {
            font-size: 0.78rem;
            margin-top: 0.35rem;
            color: #94A3B8;
        }

        .cp-section-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 1.1rem 0 0.75rem 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            border-left: 3px solid #14B8A6;
            padding-left: 0.75rem;
        }

        .cp-card {
            background: #131D31;
            border: 1px solid var(--cp-border);
            border-radius: 14px;
            padding: 1.25rem;
        }

        .cp-pill {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .cp-pill-high {
            background: rgba(244, 63, 94, 0.18);
            color: #FDA4AF;
            border: 1px solid rgba(244, 63, 94, 0.45);
        }
        .cp-pill-low {
            background: rgba(16, 185, 129, 0.18);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .cp-pill-pending {
            background: rgba(245, 158, 11, 0.18);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }

        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid rgba(20, 184, 166, 0.35);
            transition: all 0.18s ease;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #14B8A6 0%, #0D9488 100%);
            color: #042F2E;
            border: none;
            font-weight: 700;
        }

        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
            transform: translateY(-1px);
        }

        .cp-footer {
            margin-top: 2.5rem;
            padding: 1.25rem 0 0.5rem 0;
            border-top: 1px solid var(--cp-border);
            text-align: center;
            color: #94A3B8;
            font-size: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Render a consistent modern page hero banner."""
    st.markdown(
        f"""
        <div class="cp-hero">
            <div class="cp-hero-badge">{badge}</div>
            <h1 class="cp-hero-title">{title}</h1>
            <p class="cp-hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, foot: str, accent: str = "#14B8A6") -> None:
    """Render a crisp KPI metric card with custom accent border."""
    st.markdown(
        f"""
        <div class="cp-kpi" style="border-top: 3px solid {accent};">
            <div class="cp-kpi-label">{label}</div>
            <div class="cp-kpi-val">{value}</div>
            <div class="cp-kpi-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    """Render a styled section divider header."""
    st.markdown(f"<div class='cp-section-title'>{title}</div>", unsafe_allow_html=True)


def render_risk_pill(prediction: str) -> str:
    """Return styled HTML risk badge."""
    if prediction == "High Risk":
        return "<span class='cp-pill cp-pill-high'>HIGH RISK</span>"
    if prediction == "Low Risk":
        return "<span class='cp-pill cp-pill-low'>LOW RISK</span>"
    return "<span class='cp-pill cp-pill-pending'>PENDING</span>"


def render_sidebar_brand() -> None:
    """Display developer ownership and system info in the sidebar."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:0.75rem 0.85rem;border-radius:12px;background:rgba(20,184,166,0.10);border:1px solid rgba(20,184,166,0.28);margin-bottom:0.75rem;">
                <div style="font-size:1.15rem;font-weight:800;color:#F8FAFC;">{BRAND_NAME}</div>
                <div style="font-size:0.76rem;color:#94A3B8;margin-top:2px;">Cardiac Risk Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Owner & Developer: **{DEVELOPER_NAME}**")


def render_footer() -> None:
    """Render global application footer with Ayush Anand attribution."""
    st.markdown(
        f"""
        <div class="cp-footer">
            <strong style="color:#E2E8F0;">{BRAND_NAME}</strong> &middot; {BRAND_TAGLINE}<br/>
            Developed &amp; Owned by <strong style="color:#5EEAD4;">{DEVELOPER_NAME}</strong> &copy; 2026
        </div>
        """,
        unsafe_allow_html=True,
    )

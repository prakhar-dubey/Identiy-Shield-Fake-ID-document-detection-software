"""Reusable metric cards, risk badges, and Plotly chart components."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import plotly.express as px
import streamlit as st


def risk_badge_html(category: str) -> str:
    """Return styled HTML pill for risk or status categories."""
    mapping = {
        "Low Risk Indicators": "ids-badge-low",
        "Review Required": "ids-badge-review",
        "High Risk Indicators": "ids-badge-high",
        "Inconclusive": "ids-badge-inconclusive",
        "Not a Document": "ids-badge-notdoc",
        "Completed": "ids-badge-low",
        "Failed": "ids-badge-high",
        "Processing": "ids-badge-blue",
        "Pending Review": "ids-badge-review",
        "Reviewed": "ids-badge-low",
    }
    cls = mapping.get(category, "ids-badge-inconclusive")
    return f'<span class="ids-badge {cls}">{category}</span>'


def render_kpi_cards(metrics: Dict[str, Any]) -> None:
    """Render top-level dashboard KPI cards from real PostgreSQL aggregates."""
    avg_ms = metrics.get("avg_processing_time_ms")
    avg_display = f"{avg_ms / 1000:.2f}s" if avg_ms is not None else "—"

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Total Documents Analyzed", str(metrics.get("total_cases", 0))),
        (c2, "Cases Requiring Review", str(metrics.get("cases_requiring_review", 0))),
        (c3, "Completed Analyses", str(metrics.get("completed_cases", 0))),
        (c4, "Avg. Processing Time", avg_display),
    ]
    for col, label, value in cards:
        with col:
            st.markdown(
                f"""
                <div class="ids-card">
                    <div class="ids-metric-label">{label}</div>
                    <div class="ids-metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_dashboard_charts(cases: List[Any]) -> None:
    """Render Plotly visualizations derived strictly from live database cases."""
    if not cases:
        return

    col1, col2 = st.columns(2)
    with col1:
        risk_counts = Counter(
            (c.analysis_result.risk_category if c.analysis_result else "Inconclusive")
            for c in cases
        )
        fig_risk = px.bar(
            x=list(risk_counts.keys()),
            y=list(risk_counts.values()),
            labels={"x": "Risk Category", "y": "Cases"},
            title="Cases by Preliminary Risk Category",
            color=list(risk_counts.keys()),
            color_discrete_map={
                "Low Risk Indicators": "#16A34A",
                "Review Required": "#D97706",
                "High Risk Indicators": "#DC2626",
                "Inconclusive": "#64748B",
                "Not a Document": "#475569",
            },
        )
        fig_risk.update_layout(
            showlegend=False,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            margin=dict(t=40, l=16, r=16, b=16),
            height=300,
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with col2:
        doc_counts = Counter(c.document_type.replace("_", " ").title() for c in cases)
        fig_doc = px.pie(
            names=list(doc_counts.keys()),
            values=list(doc_counts.values()),
            title="Documents by Category",
            hole=0.45,
            color_discrete_sequence=["#2563EB", "#3B82F6", "#60A5FA", "#93C5FD"],
        )
        fig_doc.update_layout(
            paper_bgcolor="#FFFFFF",
            margin=dict(t=40, l=16, r=16, b=16),
            height=300,
        )
        st.plotly_chart(fig_doc, use_container_width=True)

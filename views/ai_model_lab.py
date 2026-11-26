"""
HeartCare-AI — ML Evaluation Lab, Benchmarks & Developer Attribution
Developer & Owner: Ayush Anand
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.ml_engine import load_metrics
from utils.theme import (
    BRAND_NAME,
    DEVELOPER_NAME,
    render_footer,
    render_hero,
    render_kpi_card,
    render_section_title,
)

render_hero(
    badge="MACHINE LEARNING TRANSPARENCY",
    title="AI Model Lab & System Architecture",
    subtitle="Multi-model cross-validation benchmarks, ROC-AUC diagnostics, feature importance, and project ownership",
)

metrics = load_metrics()
if not metrics:
    st.error("Model metrics artifact (`model_metrics.json`) not found. Run `train_model.py` first.")
    st.stop()

benchmarks = metrics.get("benchmarks", [])
best = benchmarks[0] if benchmarks else {}
dataset_info = metrics.get("dataset", {})

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Active Production Model", metrics.get("selected_model", "N/A"), "Selected by ROC-AUC", "#14B8A6")
with k2:
    render_kpi_card("Test ROC-AUC", f"{best.get('test_roc_auc', 0)}%", f"5-Fold CV: {best.get('cv_roc_auc', 0)}%", "#38BDF8")
with k3:
    render_kpi_card("Test Accuracy", f"{best.get('test_accuracy', 0)}%", f"F1 Score: {best.get('test_f1', 0)}%", "#10B981")
with k4:
    render_kpi_card("Training Cohort", f"{dataset_info.get('total_records', 0)}", f"{dataset_info.get('positive_rate', 0)}% disease prevalence", "#F59E0B")

render_section_title("Multi-Classifier Benchmark Comparison")
bench_df = pd.DataFrame(benchmarks)
bench_display = bench_df.rename(
    columns={
        "model": "Classifier",
        "cv_roc_auc": "5-Fold CV AUC (%)",
        "cv_accuracy": "5-Fold CV Acc (%)",
        "test_accuracy": "Test Acc (%)",
        "test_precision": "Precision (%)",
        "test_recall": "Recall (%)",
        "test_f1": "F1 Score (%)",
        "test_roc_auc": "Test ROC-AUC (%)",
    }
)
st.dataframe(bench_display, use_container_width=True, hide_index=True)

melted = bench_df.melt(
    id_vars="model",
    value_vars=["test_accuracy", "test_f1", "test_roc_auc"],
    var_name="Metric",
    value_name="Score",
)
melted["Metric"] = melted["Metric"].map(
    {"test_accuracy": "Test Accuracy", "test_f1": "F1 Score", "test_roc_auc": "ROC-AUC"}
)
fig_bench = px.bar(
    melted,
    x="model",
    y="Score",
    color="Metric",
    barmode="group",
    color_discrete_sequence=["#14B8A6", "#38BDF8", "#F43F5E"],
)
fig_bench.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(19,29,49,0.5)",
    font=dict(color="#E2E8F0"),
    height=320,
    yaxis=dict(range=[60, 100], gridcolor="rgba(148,163,184,0.12)"),
    xaxis=dict(title=""),
)
st.plotly_chart(fig_bench, use_container_width=True)

render_section_title("Diagnostic Performance & Global Explainability")
c1, c2 = st.columns(2)

with c1:
    st.markdown("##### ROC Curve (Holdout Test Set)")
    roc = metrics.get("roc_curve", {})
    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=roc.get("fpr", []),
            y=roc.get("tpr", []),
            mode="lines",
            name=f"{metrics.get('selected_model')} (AUC {best.get('test_roc_auc')}%)",
            line=dict(color="#14B8A6", width=3),
            fill="tozeroy",
            fillcolor="rgba(20, 184, 166, 0.14)",
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline",
            line=dict(color="#64748B", dash="dash"),
        )
    )
    fig_roc.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,29,49,0.5)",
        font=dict(color="#E2E8F0"),
        height=330,
        xaxis=dict(title="False Positive Rate", gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="True Positive Rate", gridcolor="rgba(148,163,184,0.12)"),
        legend=dict(y=0.05, x=0.45),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

with c2:
    st.markdown("##### Confusion Matrix (Test Set)")
    cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Pred: Low Risk", "Pred: High Risk"],
            y=["Actual: Low Risk", "Actual: High Risk"],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 18, "color": "white"},
            colorscale=[[0, "#131D31"], [1, "#14B8A6"]],
            showscale=False,
        )
    )
    fig_cm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        height=330,
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

st.markdown("##### Global Feature Importance Across Clinical Predictors")
fi_df = pd.DataFrame(metrics.get("feature_importance", [])).sort_values("importance", ascending=True)
fig_fi = go.Figure(
    go.Bar(
        x=fi_df["importance"],
        y=fi_df["label"],
        orientation="h",
        marker=dict(color="#38BDF8"),
        text=fi_df["importance"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
    )
)
fig_fi.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(19,29,49,0.5)",
    font=dict(color="#E2E8F0"),
    height=390,
    margin=dict(t=15, b=20, l=10, r=40),
    xaxis=dict(title="Relative Model Importance (%)", gridcolor="rgba(148,163,184,0.12)"),
)
st.plotly_chart(fig_fi, use_container_width=True)

render_section_title("About Project & Ownership")
st.markdown(
    f"""
    <div class="cp-card">
        <h3 style="margin-top:0;color:#5EEAD4;">{BRAND_NAME}</h3>
        <p><b>Developer &amp; Project Owner:</b> {DEVELOPER_NAME}</p>
        <p><b>Core Stack:</b> Python 3.11 &middot; Streamlit &middot; Scikit-learn &middot; Plotly &middot; SQLite &middot; ReportLab &middot; QRCode</p>
        <p style="margin-bottom:0;color:#CBD5E1;">
            HeartCare-AI is an end-to-end clinical cardiac risk intelligence system designed for college academic demonstration.
            It upgrades traditional binary prediction into a multi-model benchmarked pipeline featuring cohort analytics,
            patient-level Explainable AI (XAI) counterfactual attribution, batch CSV triage, and in-memory PDF clinical reporting.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

render_footer()

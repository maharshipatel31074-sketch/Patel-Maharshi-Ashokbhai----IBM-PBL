"""
app.py
------
Smart Healthcare Recommendation System — Streamlit Application

A professional healthcare decision-support dashboard that predicts
30-day hospital readmission risk for diabetic patients.

Dataset: UCI Diabetes 130-US Hospitals (1999-2008)
         CC BY 4.0 — https://archive.ics.uci.edu/dataset/296

DISCLAIMER: This is an educational decision-support tool only.
It does not provide medical advice or replace clinical judgment.

Run with:
    streamlit run app.py
"""

import os
import sys
import json
import datetime
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.prediction import load_model, predict_readmission, classify_risk
from src.recommendation import generate_recommendations

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
HISTORY_PATH = os.path.join(BASE_DIR, "results", "prediction_history.json")
os.makedirs(RESULTS_DIR, exist_ok=True)

APP_TITLE = "Smart Healthcare Recommendation System"
DISCLAIMER = (
    "⚠️ **DISCLAIMER:** This system is an educational decision-support tool only. "
    "It does **not** provide medical advice, diagnosis, or treatment recommendations. "
    "All clinical decisions must be made by qualified healthcare professionals."
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1565C0 0%, #0D47A1 100%);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; }
    .main-header p { margin: 0.3rem 0 0 0; opacity: 0.85; font-size: 0.95rem; }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #1565C0;
        padding: 1rem;
        border-radius: 8px;
    }
    .risk-high  { background:#fdecea; border-left:4px solid #d32f2f; padding:1rem; border-radius:8px; }
    .risk-mod   { background:#fff3e0; border-left:4px solid #f57c00; padding:1rem; border-radius:8px; }
    .risk-low   { background:#e8f5e9; border-left:4px solid #388e3c; padding:1rem; border-radius:8px; }
    .rec-high   { background:#fdecea; border-radius:8px; padding:0.8rem 1rem; margin:0.4rem 0; color:#7b1414 !important; }
    .rec-medium { background:#fff3e0; border-radius:8px; padding:0.8rem 1rem; margin:0.4rem 0; color:#7a3e00 !important; }
    .rec-low    { background:#e8f5e9; border-radius:8px; padding:0.8rem 1rem; margin:0.4rem 0; color:#1b5e20 !important; }
    .rec-high b, .rec-high span   { color:#7b1414 !important; }
    .rec-medium b, .rec-medium span { color:#7a3e00 !important; }
    .rec-low b, .rec-low span     { color:#1b5e20 !important; }
    .disclaimer-box {
        background:#e3f2fd; border:1px solid #90caf9;
        padding:0.8rem 1rem; border-radius:8px; margin:1rem 0;
        font-size:0.85rem; color:#1a237e;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "bundle" not in st.session_state:
    st.session_state.bundle = None
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_patient" not in st.session_state:
    st.session_state.last_patient = None


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model...")
def load_bundle():
    return load_model(MODEL_PATH)


def load_history():
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH) as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history: list):
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2, default=str)


def load_metrics():
    path = os.path.join(RESULTS_DIR, "model_metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_comparison():
    path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def risk_badge_html(risk_category: str, probability: float) -> str:
    colors = {
        "High Risk": ("#d32f2f", "#fdecea"),
        "Moderate Risk": ("#f57c00", "#fff3e0"),
        "Low Risk": ("#388e3c", "#e8f5e9"),
    }
    fg, bg = colors.get(risk_category, ("#1565C0", "#e3f2fd"))
    return (
        f'<div style="background:{bg};border-left:5px solid {fg};padding:1rem 1.2rem;'
        f'border-radius:8px;margin:0.5rem 0;">'
        f'<span style="font-size:1.6rem;font-weight:700;color:{fg};">{risk_category}</span>'
        f'<br><span style="font-size:1.1rem;color:#333;">Probability: <b>{probability:.1%}</b></span>'
        f'</div>'
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.markdown("""
    <div style="text-align:center;padding:1rem 0;">
        <span style="font-size:2.5rem;">🏥</span>
        <h3 style="margin:0.3rem 0;">Healthcare AI</h3>
        <p style="color:#666;font-size:0.8rem;">Decision Support System</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.sidebar.radio(
        "Navigation",
        ["📊 Dashboard", "🔮 Patient Prediction", "💡 Recommendations",
         "📈 Analytics"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    model_loaded = os.path.exists(MODEL_PATH)
    if model_loaded:
        st.sidebar.success("✅ Model loaded")
        bundle = load_bundle()
        st.sidebar.caption(f"Model: **{bundle['model_name']}**")
        metrics = bundle.get("metrics", {})
        if metrics:
            st.sidebar.caption(f"ROC-AUC: **{metrics.get('roc_auc', 0):.4f}**")
    else:
        st.sidebar.error("❌ Model not found")
        st.sidebar.caption("Run `python train_model.py` first.")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<small>📚 UCI Diabetes Dataset<br>CC BY 4.0 · 101,766 records</small>",
        unsafe_allow_html=True
    )
    return page.split(" ", 1)[1]


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_dashboard():
    st.markdown("""
    <div class="main-header">
        <h1>🏥 Smart Healthcare Recommendation System</h1>
        <p>AI-powered 30-day hospital readmission risk prediction for diabetic patients</p>
    </div>
    """, unsafe_allow_html=True)

    history = load_history()
    total = len(history)
    high = sum(1 for h in history if h.get("risk_category") == "High Risk")
    mod  = sum(1 for h in history if h.get("risk_category") == "Moderate Risk")
    low  = sum(1 for h in history if h.get("risk_category") == "Low Risk")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", total, help="All predictions made in this session")
    c2.metric("🔴 High Risk", high)
    c3.metric("🟠 Moderate Risk", mod)
    c4.metric("🟢 Low Risk", low)

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Risk Distribution")
        if total > 0:
            fig = px.pie(
                names=["High Risk", "Moderate Risk", "Low Risk"],
                values=[high, mod, low],
                color_discrete_map={
                    "High Risk": "#d32f2f",
                    "Moderate Risk": "#f57c00",
                    "Low Risk": "#388e3c",
                },
                hole=0.4,
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(height=300, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No predictions yet. Go to **Patient Prediction** to begin.")

    with col_b:
        st.subheader("Model Performance Overview")
        metrics = load_metrics()
        if metrics:
            comp = load_comparison()
            if not comp.empty:
                display_cols = ["model", "accuracy", "recall", "f1", "roc_auc", "pr_auc"]
                disp = comp[[c for c in display_cols if c in comp.columns]].copy()
                disp.columns = [c.replace("_", " ").title() for c in disp.columns]
                st.dataframe(disp, use_container_width=True, hide_index=True)
            else:
                # Show from metrics dict
                rows = []
                for m_name, m_data in metrics.items():
                    rows.append({
                        "Model": m_name,
                        "ROC-AUC": f"{m_data.get('roc_auc', 0):.4f}",
                        "F1": f"{m_data.get('f1', 0):.4f}",
                        "Recall": f"{m_data.get('recall', 0):.4f}",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Train the model first to see performance metrics.")

    if history:
        st.markdown("---")
        st.subheader("Recent Prediction Activity")
        df_hist = pd.DataFrame(history[-10:])
        if "timestamp" in df_hist.columns:
            df_hist["timestamp"] = pd.to_datetime(df_hist["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
        display = ["timestamp", "risk_category", "probability", "model_name"]
        display = [c for c in display if c in df_hist.columns]
        df_hist["probability"] = df_hist["probability"].apply(lambda x: f"{x:.1%}")
        st.dataframe(df_hist[display].iloc[::-1], use_container_width=True, hide_index=True)

    st.markdown(f'<div class="disclaimer-box">{DISCLAIMER}</div>', unsafe_allow_html=True)


def page_prediction():
    st.header("🔮 Patient Readmission Risk Prediction")
    st.markdown(f'<div class="disclaimer-box">{DISCLAIMER}</div>', unsafe_allow_html=True)

    if not os.path.exists(MODEL_PATH):
        st.error("No trained model found. Please run `python train_model.py` first.")
        return

    bundle = load_bundle()

    with st.form("prediction_form"):
        st.subheader("Patient Hospitalization Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Hospital Stay Details**")
            time_in_hospital = st.slider("Time in Hospital (days)", 1, 14, 3)
            num_lab_procedures = st.slider("Number of Lab Procedures", 1, 132, 44)
            num_procedures = st.slider("Number of Procedures", 0, 6, 1)
            num_medications = st.slider("Number of Medications", 1, 32, 15)
            number_diagnoses = st.slider("Number of Diagnoses", 1, 16, 7)

        with col2:
            st.markdown("**Previous Visits**")
            number_outpatient = st.slider("Prior Outpatient Visits", 0, 10, 0)
            number_emergency = st.slider("Prior Emergency Visits", 0, 10, 0)
            number_inpatient = st.slider("Prior Inpatient Visits", 0, 10, 0)

            st.markdown("**Admission Details**")
            admission_type_id = st.selectbox(
                "Admission Type",
                options=[1, 2, 3, 4, 5, 6, 7, 8],
                format_func=lambda x: {
                    1:"Emergency", 2:"Urgent", 3:"Elective",
                    4:"Newborn", 5:"Not Available", 6:"NULL",
                    7:"Trauma Center", 8:"Not Mapped"
                }.get(x, str(x))
            )
            discharge_disposition_id = st.selectbox(
                "Discharge Destination",
                options=[1, 2, 3, 4, 5, 6, 7, 11, 13, 14, 18, 25],
                format_func=lambda x: {
                    1:"Discharged to home", 2:"Discharged to care facility",
                    3:"Discharged to SNF", 4:"ICF", 5:"Home health service",
                    6:"Home with IV", 7:"AMA", 11:"Expired",
                    13:"Hospice home", 14:"Hospice facility",
                    18:"NULL", 25:"Not Mapped",
                }.get(x, str(x))
            )
            admission_source_id = st.selectbox(
                "Admission Source",
                options=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                format_func=lambda x: {
                    1:"Physician referral", 2:"Clinic referral",
                    3:"HMO referral", 4:"Transfer from hospital",
                    5:"Transfer from SNF", 6:"Transfer from other",
                    7:"Emergency room", 8:"Court/law",
                    9:"Not available",
                }.get(x, str(x))
            )

        with col3:
            st.markdown("**Diabetes Management**")
            age = st.selectbox("Age Group", [
                "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
                "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
            ], index=6)
            max_glu_serum = st.selectbox("Max Glucose Serum", ["None", "Norm", ">200", ">300"])
            a1c_result = st.selectbox("HbA1c Result", ["None", "Norm", ">7", ">8"])
            change = st.selectbox("Diabetes Medication Change", ["No", "Ch"])
            diabetes_med = st.selectbox("On Diabetes Medication", ["Yes", "No"])
            insulin = st.selectbox("Insulin", ["No", "Steady", "Up", "Down"])
            metformin = st.selectbox("Metformin", ["No", "Steady", "Up", "Down"])

        submitted = st.form_submit_button("🔮 Predict Readmission Risk", type="primary", use_container_width=True)

    if submitted:
        patient_data = {
            "time_in_hospital": time_in_hospital,
            "num_lab_procedures": num_lab_procedures,
            "num_procedures": num_procedures,
            "num_medications": num_medications,
            "number_outpatient": number_outpatient,
            "number_emergency": number_emergency,
            "number_inpatient": number_inpatient,
            "number_diagnoses": number_diagnoses,
            "age": age,
            "admission_type_id": str(admission_type_id),
            "discharge_disposition_id": str(discharge_disposition_id),
            "admission_source_id": str(admission_source_id),
            "max_glu_serum": max_glu_serum,
            "A1Cresult": a1c_result,
            "change": change,
            "diabetesMed": diabetes_med,
            "insulin": insulin,
            "metformin": metformin,
            # Other meds default to "No"
            "repaglinide": "No", "nateglinide": "No", "chlorpropamide": "No",
            "glimepiride": "No", "acetohexamide": "No", "glipizide": "No",
            "glyburide": "No", "tolbutamide": "No", "pioglitazone": "No",
            "rosiglitazone": "No", "acarbose": "No", "miglitol": "No",
            "troglitazone": "No", "tolazamide": "No",
            "glyburide-metformin": "No", "glipizide-metformin": "No",
            "glimepiride-pioglitazone": "No", "metformin-rosiglitazone": "No",
            "metformin-pioglitazone": "No",
            "diag_1_category": "Endocrine",
            "diag_2_category": "Circulatory",
            "diag_3_category": "Unknown",
        }

        with st.spinner("Generating prediction..."):
            result = predict_readmission(patient_data, bundle=bundle)

        st.session_state.last_prediction = result
        st.session_state.last_patient = patient_data

        # Save to history
        history = load_history()
        history.append({
            "timestamp": datetime.datetime.now().isoformat(),
            "risk_category": result["risk_category"],
            "probability": result["probability"],
            "model_name": result["model_name"],
        })
        save_history(history)
        st.session_state.prediction_history = history

        # Display result
        st.markdown("---")
        st.subheader("Prediction Result")

        st.markdown(
            risk_badge_html(result["risk_category"], result["probability"]),
            unsafe_allow_html=True
        )

        col_r1, col_r2 = st.columns([1, 1])
        with col_r1:
            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["probability"] * 100,
                number={"suffix": "%", "font": {"size": 24}},
                title={"text": "Readmission Risk", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": result["risk_color"]},
                    "steps": [
                        {"range": [0, 30], "color": "#c8e6c9"},
                        {"range": [30, 55], "color": "#ffe0b2"},
                        {"range": [55, 100], "color": "#ffcdd2"},
                    ],
                    "threshold": {
                        "line": {"color": result["risk_color"], "width": 4},
                        "thickness": 0.75,
                        "value": result["probability"] * 100,
                    },
                },
            ))
            fig_gauge.update_layout(height=250, margin=dict(t=30, b=0, l=10, r=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_r2:
            st.markdown(f"**{result['risk_description']}**")
            st.markdown(f"*Predicted by: {result['model_name']}*")

            # Top contributing factors
            if result["feature_importances"]:
                st.markdown("**Top Contributing Factors:**")
                top_feats = result["feature_importances"][:8]
                for feat, importance in top_feats:
                    clean = feat.replace("_", " ").title()
                    st.markdown(f"- **{clean}**: {importance:.1f}%")

        st.info("💡 Navigate to **Recommendations** to view follow-up suggestions.")


def page_recommendations():
    st.header("💡 Follow-up Recommendations")

    if st.session_state.last_prediction is None:
        st.info("No prediction available. Please go to **Patient Prediction** first.")
        return

    result = st.session_state.last_prediction
    patient = st.session_state.last_patient

    recs = generate_recommendations(patient, result)

    # Summary header
    risk_colors = {
        "High Risk": "#d32f2f", "Moderate Risk": "#f57c00", "Low Risk": "#388e3c"
    }
    color = risk_colors.get(result["risk_category"], "#1565C0")
    st.markdown(f"""
    <div style="background:#f8f9fa;border-left:5px solid {color};padding:1rem;border-radius:8px;">
        <b>Patient Risk:</b> <span style="color:{color};font-weight:700;">{result['risk_category']}</span>
        &nbsp;|&nbsp; <b>Probability:</b> {result['probability']:.1%}
        <br><small style="color:#666;">{recs['summary']}</small>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Priority filter
    priority_filter = st.multiselect(
        "Filter by Priority",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )

    filtered = [r for r in recs["recommendations"] if r.get("priority") in priority_filter]

    col_h, col_m, col_l = st.columns(3)
    col_h.metric("🔴 High Priority", recs["high_count"])
    col_m.metric("🟠 Medium Priority", recs["medium_count"])
    col_l.metric("🟢 Low Priority", recs["low_count"])

    st.markdown("---")

    for rec in filtered:
        priority = rec.get("priority", "Low")
        css_class = {"High": "rec-high", "Medium": "rec-medium", "Low": "rec-low"}.get(priority, "rec-low")
        badge_color = {"High": "#d32f2f", "Medium": "#f57c00", "Low": "#388e3c"}.get(priority, "#388e3c")
        st.markdown(f"""
        <div class="{css_class}">
            <b>{rec['icon']} {rec['category']}</b>
            &nbsp;<span style="background:{badge_color};color:white;padding:1px 7px;
            border-radius:10px;font-size:0.75rem;">{priority}</span>
            <br><span style="font-size:0.95rem;">{rec['text']}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f'<div class="disclaimer-box">{recs["disclaimer"]}</div>', unsafe_allow_html=True)


def page_analytics():
    st.header("📈 Analytics & Model Performance")

    metrics = load_metrics()
    comp = load_comparison()

    if not metrics:
        st.warning("No metrics found. Please run `python train_model.py` first.")
        return

    tab1, tab2, tab3 = st.tabs(["Model Comparison", "Risk Analytics", "Feature Importance"])

    with tab1:
        st.subheader("Model Performance Comparison")
        if not comp.empty:
            fig = go.Figure()
            metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
            metric_cols = [c for c in metric_cols if c in comp.columns]
            for _, row in comp.iterrows():
                fig.add_trace(go.Bar(
                    name=row["model"],
                    x=[c.replace("_", " ").upper() for c in metric_cols],
                    y=[row[c] for c in metric_cols],
                ))
            fig.update_layout(
                barmode="group",
                title="Classifier Performance Metrics",
                yaxis=dict(range=[0, 1]),
                height=400,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                comp.rename(columns=lambda c: c.replace("_", " ").title()),
                use_container_width=True, hide_index=True
            )

        # Individual model metrics
        st.subheader("Detailed Metrics by Model")
        for model_name, m_data in metrics.items():
            with st.expander(f"📊 {model_name}"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{m_data.get('accuracy',0):.4f}")
                c2.metric("ROC-AUC", f"{m_data.get('roc_auc',0):.4f}")
                c3.metric("Recall", f"{m_data.get('recall',0):.4f}")
                c1.metric("Precision", f"{m_data.get('precision',0):.4f}")
                c2.metric("F1-Score", f"{m_data.get('f1',0):.4f}")
                c3.metric("PR-AUC", f"{m_data.get('pr_auc',0):.4f}")

                # Confusion matrix
                if "confusion_matrix" in m_data:
                    cm = m_data["confusion_matrix"]
                    cm_fig = go.Figure(go.Heatmap(
                        z=cm[::-1],
                        x=["Predicted: Not Readmitted", "Predicted: Readmitted"],
                        y=["Actual: Readmitted", "Actual: Not Readmitted"],
                        colorscale="Blues",
                        text=cm[::-1],
                        texttemplate="%{text}",
                        showscale=True,
                    ))
                    cm_fig.update_layout(title=f"Confusion Matrix — {model_name}", height=300)
                    st.plotly_chart(cm_fig, use_container_width=True)

    with tab2:
        st.subheader("Prediction Risk Analytics")
        history = load_history()
        if not history:
            st.info("No prediction history yet. Make predictions to see analytics.")
        else:
            df_h = pd.DataFrame(history)
            df_h["timestamp"] = pd.to_datetime(df_h["timestamp"])
            df_h["date"] = df_h["timestamp"].dt.date

            col_a, col_b = st.columns(2)
            with col_a:
                risk_counts = df_h["risk_category"].value_counts()
                fig_pie = px.pie(
                    names=risk_counts.index,
                    values=risk_counts.values,
                    color_discrete_map={
                        "High Risk": "#d32f2f",
                        "Moderate Risk": "#f57c00",
                        "Low Risk": "#388e3c",
                    },
                    title="Risk Distribution",
                    hole=0.35,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_b:
                fig_hist = px.histogram(
                    df_h, x="probability", nbins=20,
                    title="Probability Distribution",
                    color_discrete_sequence=["#1565C0"],
                )
                fig_hist.update_layout(xaxis_title="Readmission Probability", yaxis_title="Count")
                st.plotly_chart(fig_hist, use_container_width=True)

    with tab3:
        st.subheader("Feature Importance")
        bundle_path = os.path.join(BASE_DIR, "models", "best_model.joblib")
        if os.path.exists(bundle_path):
            import joblib
            bundle = load_bundle()
            model = bundle["model"]
            feature_names = bundle["feature_names"]
            importances = None
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "coef_"):
                importances = np.abs(model.coef_[0])

            if importances is not None and len(importances) == len(feature_names):
                df_imp = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importances,
                }).sort_values("Importance", ascending=True).tail(20)
                fig_imp = px.bar(
                    df_imp, x="Importance", y="Feature",
                    orientation="h",
                    title=f"Top Feature Importances — {bundle['model_name']}",
                    color="Importance",
                    color_continuous_scale="Blues",
                )
                fig_imp.update_layout(height=500)
                st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.info("Feature importances not available for this model type.")
        else:
            st.info("Train the model first.")


def page_history():
    st.header("🗂 Prediction History")

    history = load_history()
    if not history:
        st.info("No prediction history found.")
        return

    df = pd.DataFrame(history)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df["probability"] = df["probability"].apply(lambda x: f"{x:.1%}")

    st.dataframe(
        df.rename(columns=lambda c: c.replace("_", " ").title()).iloc[::-1],
        use_container_width=True, hide_index=True
    )

    # Export
    csv_data = pd.DataFrame(history).to_csv(index=False)
    st.download_button(
        label="📥 Export History as CSV",
        data=csv_data,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    if st.button("🗑 Clear History", type="secondary"):
        save_history([])
        st.session_state.prediction_history = []
        st.success("History cleared.")
        st.rerun()


def page_about():
    st.header("ℹ️ About This System")

    st.markdown("""
    ## Smart Healthcare Recommendation System

    This is an **educational AI/ML decision-support system** that predicts the probability of
    30-day hospital readmission for diabetic patients using historical hospitalization data.

    ---

    ### 🎯 Purpose
    - Predict 30-day readmission risk from hospitalization data
    - Identify key contributing factors
    - Generate structured follow-up recommendations
    - Support healthcare administrators and clinicians with data-driven insights

    ### 📊 Dataset
    **UCI Diabetes 130-US Hospitals for Years 1999-2008**
    - **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
    - **Records**: 101,766 patient encounters
    - **Features**: 50 columns including medications, lab results, diagnoses
    - **Target**: Readmission within 30 days (`<30`)
    - **License**: CC BY 4.0
    - **Citation**: Clore, M., et al. (2014). Diabetes 130-US Hospitals for Years 1999-2008.
      UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

    ### 🤖 Models Trained
    | Model | Type |
    |-------|------|
    | Logistic Regression | Linear classifier |
    | Random Forest | Ensemble (bagging) |
    | Gradient Boosting | Ensemble (boosting) |

    The best model is selected automatically based on ROC-AUC.

    ### 🛠 Technology Stack
    - **Language**: Python 3.x
    - **ML**: Scikit-learn, imbalanced-learn
    - **Data**: Pandas, NumPy
    - **Visualisation**: Plotly, Matplotlib
    - **Dashboard**: Streamlit

    ### ⚠️ Disclaimer
    > This system is for **educational purposes only**. It is **not** a certified medical device
    > and must **not** be used for clinical decision-making without review by a qualified
    > healthcare professional. All suggestions are general and informational.

    ---
    *Developed as part of an AI/ML college project. All code is original.*
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.info("📂 **Project Structure**\n\n"
                "- `app.py` — Streamlit dashboard\n"
                "- `train_model.py` — Model training\n"
                "- `src/preprocessing.py` — Data pipeline\n"
                "- `src/prediction.py` — Inference engine\n"
                "- `src/recommendation.py` — Recommendations\n"
                "- `src/evaluation.py` — Metrics & plots\n"
                "- `dataset/` — UCI dataset\n"
                "- `models/` — Saved model\n"
                "- `results/` — Metrics & charts")
    with col2:
        st.info("🚀 **Quick Start**\n\n"
                "```bash\n"
                "pip install -r requirements.txt\n\n"
                "python train_model.py\n\n"
                "streamlit run app.py\n"
                "```")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    page = render_sidebar()

    page_map = {
        "Dashboard": page_dashboard,
        "Patient Prediction": page_prediction,
        "Recommendations": page_recommendations,
        "Analytics": page_analytics,
    }

    if page in page_map:
        page_map[page]()
    else:
        page_dashboard()


if __name__ == "__main__":
    main()

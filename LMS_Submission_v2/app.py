import json, sys, time
from pathlib import Path
import streamlit as st
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.inference import load_bundle, predict_patient
from src.config import RAW_DIR, MODEL_DIR, HIGH_RISK_DISEASES
from src.risk import normalize_label

st.set_page_config(page_title="Pediatric Risk Stratification",page_icon="ðŸ©º",layout="wide")
st.title("Pediatric Disease Risk Stratification System")
st.caption("AIC-301 Semester Design Project | DDXPlus synthetic data | CPU-only prototype")
st.warning("Educational decision-support prototype only. Not a medical device or diagnosis. Never delay urgent medical assessment based on this output.")
model_files = sorted(
    MODEL_DIR.glob("*_leakage_fixed.joblib")
)

if not model_files:
    st.error("No leakage-fixed model found. Run python -m src.train first.")
    st.stop()

default_model = MODEL_DIR / "linearsvc_baseline_leakage_fixed.joblib"

default_index = (
    model_files.index(default_model)
    if default_model in model_files
    else 0
)

selected = st.selectbox(
    "Model artifact",
    model_files,
    index=default_index,
    format_func=lambda p: p.stem.replace("_leakage_fixed", ""),
)
try:
    bundle=load_bundle(selected)
except Exception as e:
    st.error(f"Could not load model: {e}"); st.stop()

evidence_path=RAW_DIR/"release_evidences.json"
evidence_meta={}
if evidence_path.exists():
    evidence_meta=json.loads(evidence_path.read_text(encoding="utf-8"))
st.subheader("Patient information")
c1,c2=st.columns(2)
with c1:
    age=st.number_input("Age (years)",min_value=0.0,max_value=12.0,value=5.0,step=0.5)
with c2:
    sex=st.selectbox("Sex",["F","M"])
st.markdown("### Reported symptoms / antecedents")
st.caption("Select only evidence that has actually been elicited. Unasked or unknown items must not be treated as absent.")
selected_tokens=[]
if evidence_meta:
    groups={}
    for key,item in evidence_meta.items():
        if isinstance(item,dict):
            q=item.get("question_en") or key
            groups[key]=q
    # Restrict long list with text filter, but retain exact evidence IDs.
    query=st.text_input("Filter evidence questions",placeholder="e.g. fever, cough, breathing")
    options=[(k,v) for k,v in groups.items() if query.lower() in str(v).lower() or query.lower() in k.lower()]
    chosen=st.multiselect("Evidence items",options,format_func=lambda x:f"{x[1]} [{x[0]}]")
    for key,_ in chosen:
        item=evidence_meta[key]
        dtype=item.get("data_type","B")
        if dtype=="B":
            selected_tokens.append(key)
        else:
            vals=item.get("possible-values",[])
            meanings=item.get("value_meaning",{})
            labels=[]
            for v in vals:
                meaning=meanings.get(v,{})
                label=meaning.get("en",v) if isinstance(meaning,dict) else str(meaning)
                labels.append((v,label))
            if dtype=="M":
                chosen_vals=st.multiselect(f"{item.get('question_en',key)}",labels,
                    format_func=lambda x:x[1],key=f"value_{key}")
                selected_tokens.extend([f"{key}_@_{v[0]}" for v in chosen_vals])
            else:
                chosen_val=st.selectbox(f"{item.get('question_en',key)}",labels,
                    format_func=lambda x:x[1],key=f"value_{key}")
                if chosen_val:
                    selected_tokens.append(f"{key}_@_{chosen_val[0]}")
else:
    st.error("release_evidences.json missing; run the dataset download step.")
    st.stop()

if st.button("Generate prediction",type="primary"):
    patient={"AGE":age,"SEX":sex,"PATHOLOGY":"", "EVIDENCES":selected_tokens}
    start=time.perf_counter()
    try:
        result=predict_patient(patient,bundle)
        elapsed=(time.perf_counter()-start)*1000
        st.subheader("Model output")
        st.metric("Predicted pathology",result["disease"])
        st.metric("Assignment risk category",result["risk"])
        if result["confidence"] is not None:
            st.metric("Maximum class probability",f"{result['confidence']:.1%}")
        else:
            st.info("This SVM model does not produce calibrated probabilities. Decision scores are not displayed as confidence.")
        st.metric("Prediction + explanation time", f"{elapsed:.2f} ms")
        if result["risk"]=="High Risk":
            st.error("High-risk label predicted. This is a triage flag, not a diagnosis. Seek qualified clinical assessment.")
        else:
            st.info("The model did not predict one of the assignment's six high-risk labels. This does not rule out serious illness.")
        st.markdown("### Top contributing reported evidence (ablation-based)")
        impacts=result.get("local_evidence_impacts", [])
        if impacts:
            for item in impacts:
                st.write(f"- `{item['evidence']}` â€” selected-class score change on removal: {item['score_drop']:.4f}")
        else:
            st.write("No evidence was selected; no symptom-level explanation is available.")
        st.caption("Ablation impact is an approximate model sensitivity measure, not causation or clinical reasoning.")
        st.caption("Selected evidence: "+(", ".join(selected_tokens) if selected_tokens else "None"))
    except Exception as e:
        st.exception(e)
st.divider()
st.caption("Risk mapping: the six diseases explicitly named as high-risk in the assignment are labelled High Risk. Other labels are Not High-Risk; this does not mean medically low risk.")


# ============================================================

# ============================================================
# PROFESSIONAL INTERACTIVE ML ANALYTICS DASHBOARD
# ============================================================

import plotly.express as px
import plotly.graph_objects as go

REPORT_TABLES = ROOT / "reports" / "leakage_fixed" / "tables"
REPORT_FIGURES = ROOT / "reports" / "leakage_fixed" / "figures"

PALETTE = [
    "#00BFA6", "#7C4DFF", "#FF9800", "#2196F3",
    "#E91E63", "#8BC34A", "#FF5722", "#607D8B"
]

def load_report(filename):
    path = REPORT_TABLES / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


def show_chart(fig, height=450):
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Arial", size=12),
        title_font_size=18,
        margin=dict(l=30, r=30, t=65, b=40),
        legend_title_text="",
        hovermode="closest",
    )
    st.plotly_chart(fig, width="stretch")


st.divider()
st.header("Interactive ML Analytics Dashboard")
st.caption(
    "Model evaluation, disease-level analysis, explainability "
    "and demographic performance."
)

performance = load_report("model_comparison.csv")
evaluation = load_report("evaluation_summary.csv")
disease_metrics = load_report("high_risk_disease_metrics_all_models.csv")
importance = load_report("permutation_importance_linearsvc_baseline.csv")

tabs = st.tabs([
    "Overview",
    "Model Comparison",
    "Inference Analysis",
    "Disease Analysis",
    "Explainability",
    "Bias Analysis",
    "Confusion Matrices"
])


# ============================================================
# TAB 1: OVERVIEW
# ============================================================

with tabs[0]:
    st.subheader("Project Performance Overview")

    if performance is not None and not performance.empty:

        best_row = performance.loc[
            performance["validation_accuracy"].idxmax()
        ]

        best_recall = performance.loc[
            performance["validation_high_risk_recall"].idxmax()
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Best Validation Accuracy",
            f"{best_row['validation_accuracy']:.2%}"
        )

        c2.metric(
            "Best High-Risk Recall",
            f"{best_recall['validation_high_risk_recall']:.2%}"
        )

        c3.metric(
            "Models Evaluated",
            str(len(performance))
        )

        if evaluation is not None and not evaluation.empty:
            fastest = evaluation.loc[
                evaluation["latency_mean_ms"].idxmin()
            ]
            c4.metric(
                "Fastest Mean Latency",
                f"{fastest['latency_mean_ms']:.2f} ms"
            )

        st.markdown("### Validation Accuracy Distribution")

        fig = px.histogram(
            performance,
            x="validation_accuracy",
            color="feature_strategy",
            nbins=10,
            barmode="group",
            color_discrete_sequence=PALETTE,
            title="Distribution of Validation Accuracy"
        )
        fig.update_xaxes(title="Validation Accuracy")
        fig.update_yaxes(title="Number of Models")
        show_chart(fig)

        st.markdown("### Accuracy vs High-Risk Recall")

        fig = px.scatter(
            performance,
            x="validation_accuracy",
            y="validation_high_risk_recall",
            color="feature_strategy",
            symbol="feature_strategy",
            hover_name="model",
            size="validation_weighted_f1",
            color_discrete_sequence=PALETTE,
            title="Validation Accuracy and High-Risk Recall"
        )
        fig.update_xaxes(title="Validation Accuracy")
        fig.update_yaxes(title="High-Risk Recall")
        show_chart(fig)

    else:
        st.warning("Model comparison report not found.")


# ============================================================
# TAB 2: MODEL COMPARISON
# ============================================================

with tabs[1]:
    st.subheader("Detailed Model Comparison")

    if performance is not None and not performance.empty:

        metric_options = {
            "Accuracy": "validation_accuracy",
            "Weighted Precision": "validation_weighted_precision",
            "Weighted Recall": "validation_weighted_recall",
            "Weighted F1": "validation_weighted_f1",
            "High-Risk Recall": "validation_high_risk_recall",
        }

        selected_metric = st.selectbox(
            "Choose evaluation metric",
            list(metric_options.keys())
        )

        metric_column = metric_options[selected_metric]

        fig = px.bar(
            performance,
            x="model",
            y=metric_column,
            color="feature_strategy",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=PALETTE,
            title=f"{selected_metric} Across Models"
        )
        fig.update_yaxes(title=selected_metric, rangemode="tozero")
        fig.update_xaxes(title="Model")
        show_chart(fig)

        st.markdown("### Multi-Metric Radar Comparison")

        radar_metrics = [
            "validation_accuracy",
            "validation_weighted_precision",
            "validation_weighted_recall",
            "validation_weighted_f1",
            "validation_high_risk_recall",
        ]

        radar_labels = [
            "Accuracy",
            "Precision",
            "Weighted Recall",
            "F1 Score",
            "High-Risk Recall",
        ]

        fig = go.Figure()

        for _, row in performance.iterrows():
            values = [float(row[col]) for col in radar_metrics]
            values.append(values[0])

            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                name=f"{row['model']} - {row['feature_strategy']}",
                opacity=0.55,
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
            title="Validation Metrics Radar Chart",
        )
        show_chart(fig, 550)

        st.markdown("### Complete Validation Results")
        st.dataframe(
            performance,
            width="stretch",
            hide_index=True
        )

    else:
        st.warning("Model comparison report not found.")


# ============================================================
# TAB 3: INFERENCE ANALYSIS
# ============================================================

with tabs[2]:
    st.subheader("Inference Latency Analysis")

    if evaluation is not None and not evaluation.empty:

        latency = evaluation.sort_values("latency_mean_ms")

        fig = px.bar(
            latency,
            x="latency_mean_ms",
            y="model",
            orientation="h",
            color="latency_mean_ms",
            color_continuous_scale="Viridis",
            text_auto=".3f",
            title="Mean End-to-End Inference Latency"
        )
        fig.update_xaxes(title="Latency (milliseconds)")
        fig.update_yaxes(title="Model")
        show_chart(fig, 500)

        latency_metrics = [
            ("latency_mean_ms", "Mean"),
            ("latency_median_ms", "Median"),
            ("latency_p95_ms", "95th Percentile"),
            ("latency_max_ms", "Maximum"),
        ]

        available = [
            col for col, _ in latency_metrics
            if col in evaluation.columns
        ]

        latency_long = evaluation.melt(
            id_vars="model",
            value_vars=available,
            var_name="measurement",
            value_name="latency_ms"
        )

        latency_long["measurement"] = latency_long["measurement"].map(
            dict(latency_metrics)
        )

        fig = px.box(
            latency_long,
            x="measurement",
            y="latency_ms",
            color="measurement",
            points="all",
            color_discrete_sequence=PALETTE,
            title="Latency Measurement Comparison"
        )
        fig.update_yaxes(title="Latency (milliseconds)")
        show_chart(fig)

        st.caption(
            "Latency figures are from the previously inspected "
            "test evaluation sample and are exploratory."
        )

        st.dataframe(
            evaluation,
            width="stretch",
            hide_index=True
        )

    else:
        st.warning("Evaluation summary CSV not found.")


# ============================================================
# TAB 4: HIGH-RISK DISEASE ANALYSIS
# ============================================================

with tabs[3]:
    st.subheader("Disease-Level High-Risk Analysis")

    if disease_metrics is not None and not disease_metrics.empty:

        selected_model = st.selectbox(
            "Choose model",
            sorted(disease_metrics["model"].dropna().unique()),
            key="disease_analysis_model"
        )

        disease_data = disease_metrics[
            disease_metrics["model"] == selected_model
        ].copy()

        disease_data = disease_data.sort_values("recall")

        disease_data["recall_percent"] = disease_data["recall"] * 100

        fig = px.bar(
            disease_data,
            x="recall_percent",
            y="disease",
            orientation="h",
            color="recall_percent",
            color_continuous_scale="RdYlGn",
            text_auto=".2f",
            title=f"Disease-Wise Recall: {selected_model}"
        )
        fig.update_xaxes(
            title="Recall (%)",
            range=[0, 105]
        )
        fig.update_yaxes(title="Disease")
        show_chart(fig, 500)

        fig = px.pie(
            disease_data,
            names="disease",
            values="support",
            hole=0.48,
            color_discrete_sequence=PALETTE,
            title="Distribution of High-Risk Disease Test Support"
        )
        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )
        show_chart(fig, 500)

        fig = px.bar(
            disease_data,
            x="disease",
            y=["precision", "recall", "f1"],
            barmode="group",
            color_discrete_sequence=PALETTE,
            title="Precision, Recall and F1 by Disease"
        )
        fig.update_yaxes(title="Score", range=[0, 1])
        show_chart(fig, 500)

        st.dataframe(
            disease_data[
                ["disease", "precision", "recall", "f1", "support"]
            ],
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Per-disease results are exploratory because the test "
            "split was previously inspected during model development."
        )

    else:
        st.warning("Disease metrics report not found.")


# ============================================================
# TAB 5: FEATURE IMPORTANCE
# ============================================================

with tabs[4]:
    st.subheader("Model Explainability")

    if importance is not None and not importance.empty:

        top_n = st.slider(
            "Number of features to display",
            min_value=5,
            max_value=min(30, len(importance)),
            value=min(15, len(importance))
        )

        top_features = importance.sort_values(
            "high_risk_recall_drop",
            ascending=True
        ).tail(top_n).copy()

        top_features["importance_percent"] = (
            top_features["high_risk_recall_drop"] * 100
        )

        fig = px.bar(
            top_features,
            x="importance_percent",
            y="feature",
            orientation="h",
            color="importance_percent",
            color_continuous_scale="Plasma",
            title="Permutation Feature Importance"
        )
        fig.update_xaxes(
            title="High-Risk Recall Drop (%)"
        )
        fig.update_yaxes(title="Feature")
        show_chart(fig, 600)

        fig = px.scatter(
            top_features,
            x="baseline_high_risk_recall",
            y="permuted_high_risk_recall",
            size="high_risk_recall_drop",
            color="feature",
            color_discrete_sequence=PALETTE,
            hover_name="feature",
            title="Baseline vs Permuted High-Risk Recall"
        )
        show_chart(fig, 500)

        st.dataframe(
            top_features.sort_values(
                "high_risk_recall_drop",
                ascending=False
            ),
            width="stretch",
            hide_index=True
        )

        st.info(
            "Permutation importance measures model sensitivity. "
            "It does not establish causation or clinical importance."
        )

    else:
        st.warning("Feature importance CSV not found.")


# ============================================================
# TAB 6: AGE AND GENDER BIAS ANALYSIS
# ============================================================

with tabs[5]:
    st.subheader("Demographic Performance Analysis")

    bias_files = sorted(
        REPORT_TABLES.glob("bias_*_leakage_fixed.csv")
    )

    if bias_files:

        bias_choice = st.selectbox(
            "Select model",
            bias_files,
            format_func=lambda p: p.stem.replace(
                "bias_", ""
            ).replace("_leakage_fixed", ""),
        )

        bias_data = pd.read_csv(bias_choice)

        for attribute in ["SEX", "age_group"]:

            group_data = bias_data[
                bias_data["attribute"] == attribute
            ].copy()

            if not group_data.empty:

                title = (
                    "Gender-Based Performance"
                    if attribute == "SEX"
                    else "Age-Group Performance"
                )

                st.markdown(f"### {title}")

                metric_choice = st.selectbox(
                    f"Select metric for {title}",
                    ["accuracy", "weighted_f1", "high_risk_recall"],
                    key=f"bias_metric_{attribute}"
                )

                fig = px.bar(
                    group_data,
                    x="group",
                    y=metric_choice,
                    color="group",
                    text_auto=".3f",
                    color_discrete_sequence=PALETTE,
                    title=f"{metric_choice.replace('_', ' ').title()} by {attribute}"
                )
                fig.update_yaxes(
                    title="Score",
                    range=[0, 1]
                )
                show_chart(fig, 400)

                fig = px.bar(
                    group_data,
                    x="group",
                    y="n",
                    color="group",
                    text_auto=True,
                    color_discrete_sequence=PALETTE,
                    title=f"Sample Count by {attribute}"
                )
                fig.update_yaxes(title="Number of records")
                show_chart(fig, 350)

                st.dataframe(
                    group_data,
                    width="stretch",
                    hide_index=True
                )

        st.caption(
            "Demographic results are exploratory test-split analyses. "
            "Consider group sample sizes when interpreting differences."
        )

    else:
        st.warning("Bias analysis CSV files not found.")


# ============================================================
# TAB 7: CONFUSION MATRICES
# ============================================================

with tabs[6]:
    st.subheader("42-Class Confusion Matrix")

    confusion_files = sorted(
        REPORT_FIGURES.glob("confusion_*_leakage_fixed.png")
    )

    if confusion_files:

        selected_confusion = st.selectbox(
            "Choose model",
            confusion_files,
            format_func=lambda p: p.stem.replace(
                "confusion_", ""
            ).replace("_leakage_fixed", ""),
        )

        st.image(
            str(selected_confusion),
            caption=selected_confusion.stem,
            width="stretch"
        )

        st.caption(
            "Confusion matrix generated from the previously "
            "inspected test split."
        )

    else:
        st.warning("Confusion matrix images not found.")


st.divider()
st.caption(
    "DDXPlus synthetic dataset | CPU-based ML prototype | "
    "Educational use only. Not a clinical diagnostic system."
)

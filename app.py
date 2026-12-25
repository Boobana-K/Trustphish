import streamlit as st
import pandas as pd
import torch
import matplotlib.pyplot as plt

from feature_extractor import extract_features, extract_urls
from xai_explainer import TrustPhishExplainer


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="TrustPhish | AI Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# ADVANCED DARK THEME
# =====================================================

st.markdown("""
<style>

:root {
    color-scheme: dark;
}

.stApp {
    background:
        radial-gradient(circle at 85% 0%, #172d49 0%, transparent 28%),
        linear-gradient(135deg, #080f1c, #0c1728, #101a2c);
    color: #edf5ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3, h4 {
    color: #edf5ff !important;
}

p, label {
    color: #d4e1ef;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101e31, #0b1524);
    border-right: 1px solid #29435f;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #55d9ff !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label {
    color: #e2edfa !important;
}

.sidebar-brand {
    color: #55d9ff;
    font-size: 27px;
    font-weight: 850;
    letter-spacing: 0.5px;
}

.sidebar-subtitle {
    color: #9db5d0;
    font-size: 10px;
    letter-spacing: 2px;
}

.sidebar-card {
    background: #172a40;
    border: 1px solid #34516e;
    border-radius: 12px;
    padding: 13px;
    margin-bottom: 12px;
}

.sidebar-card-title {
    color: #55d9ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 10px;
}

.sidebar-item {
    color: #e6f1ff;
    font-size: 13px;
    padding: 5px 0;
    cursor: help;
}

.sidebar-item:hover {
    color: #55d9ff;
}

.sidebar-status {
    color: #54e0b0;
    font-size: 12px;
    font-weight: 700;
}

/* HEADER */

.dashboard-header {
    background: linear-gradient(110deg, #142f4c, #102039);
    border: 1px solid #345675;
    border-radius: 19px;
    padding: 28px;
    margin-bottom: 24px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.2);
}

.dashboard-title {
    color: #55d9ff;
    font-size: 39px;
    font-weight: 850;
}

.dashboard-subtitle {
    color: #c1d2e5;
    font-size: 14px;
    margin-top: 6px;
}

.status-label {
    color: #54e0b0;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
}

/* SECTION HEADINGS */

.section-title {
    color: #55d9ff;
    font-size: 21px;
    font-weight: 800;
    margin-top: 22px;
    margin-bottom: 10px;
}

.section-description {
    color: #b5c8de;
    font-size: 13px;
}

/* ALL CONTAINERS */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #111f32 !important;
    border: 1px solid #34516e !important;
    border-radius: 15px !important;
}

/* INPUTS */

div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
    background: #0b192b !important;
    color: #ffffff !important;
    border: 1px solid #3c5b7a !important;
    border-radius: 10px !important;
}

div[data-testid="stTextInput"] input::placeholder,
div[data-testid="stTextArea"] textarea::placeholder {
    color: #91a9c3 !important;
}

/* BUTTON */

.stButton > button {
    background: linear-gradient(90deg, #0879ce, #00b8d9);
    color: white !important;
    border: none;
    border-radius: 11px;
    height: 50px;
    font-weight: 800;
    font-size: 15px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0099e5, #00d4ee);
    color: white !important;
    border: none;
}

/* MODEL CARDS */

.metric-card {
    background: linear-gradient(145deg, #172f4a, #101e32);
    border: 1px solid #345675;
    border-radius: 15px;
    padding: 20px 15px;
    min-height: 130px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.15);
}

.metric-name {
    color: #b9cce0;
    font-size: 13px;
    font-weight: 650;
}

.metric-score {
    color: #55d9ff;
    font-size: 29px;
    font-weight: 850;
    margin-top: 12px;
}

/* PREDICTION */

.result-danger {
    background: linear-gradient(110deg, #3b1c2d, #251a2b);
    border: 1px solid #ff5577;
    border-left: 6px solid #ff5577;
    border-radius: 15px;
    padding: 23px;
    margin-top: 15px;
}

.result-danger h2 {
    color: #ff7790 !important;
}

.result-danger p {
    color: #f4dce5 !important;
}

.result-safe {
    background: linear-gradient(110deg, #143c36, #142a32);
    border: 1px solid #20c997;
    border-left: 6px solid #20c997;
    border-radius: 15px;
    padding: 23px;
    margin-top: 15px;
}

.result-safe h2 {
    color: #54e0b0 !important;
}

.result-safe p {
    color: #d7f3e9 !important;
}

/* TABS */

div[data-testid="stTabs"] button {
    color: #d8e8f8 !important;
    font-weight: 700;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #55d9ff !important;
}

/* TABLE */

div[data-testid="stDataFrame"] {
    background: #111f32 !important;
    border: 1px solid #34516e;
    border-radius: 12px;
}

/* ALERTS */

div[data-testid="stAlert"] {
    background: #172a40 !important;
    border-radius: 12px;
}

div[data-testid="stAlert"] p {
    color: #e5f0fc !important;
}

/* CODE BOXES */

.stCode,
div[data-testid="stCode"],
div[data-testid="stCodeBlock"] {
    background: #101f32 !important;
    border: 1px solid #345477 !important;
    border-radius: 12px !important;
}

.stCode pre,
.stCode code,
div[data-testid="stCode"] pre,
div[data-testid="stCodeBlock"] pre {
    background: #101f32 !important;
    color: #eaf4ff !important;
}

/* NEW: ANALYSIS COMPLETED MESSAGE */

.analysis-complete {
    display: flex;
    align-items: center;
    gap: 13px;
    background: linear-gradient(110deg, #123d35, #15332f);
    border: 1px solid #20c997;
    border-left: 6px solid #20c997;
    border-radius: 12px;
    padding: 17px 20px;
    margin: 18px 0;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.18);
}

.analysis-check {
    font-size: 25px;
    color: #54e0b0;
}

.analysis-message {
    color: #ffffff;
    font-size: 16px;
    font-weight: 800;
}

.analysis-submessage {
    color: #b8ead9;
    font-size: 12px;
    margin-top: 3px;
}

/* NEW: SECURITY NOTE */

.security-note {
    display: flex;
    align-items: flex-start;
    gap: 15px;
    background: linear-gradient(110deg, #172f4a, #10243a);
    border: 1px solid #3c7199;
    border-left: 5px solid #55d9ff;
    border-radius: 13px;
    padding: 19px;
    margin-top: 18px;
}

.security-icon {
    font-size: 30px;
    color: #55d9ff;
    line-height: 1.3;
}

.security-heading {
    color: #55d9ff;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 6px;
}

.security-text {
    color: #edf5ff;
    font-size: 13px;
    line-height: 1.7;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #a9bfd8;
    font-size: 12px;
    padding: 24px;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">🛡️ TrustPhish</div>
    <div class="sidebar-subtitle">AI EMAIL SECURITY SYSTEM</div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div class="sidebar-card">
        <div class="sidebar-card-title">◈ DASHBOARD</div>
        <div class="sidebar-item">⌕ &nbsp; Email Analysis</div>
        <div class="sidebar-item">◉ &nbsp; Explainable AI</div>
        <div class="sidebar-item">▥ &nbsp; Model Insights</div>
    </div>

    <div class="sidebar-card">
        <div class="sidebar-card-title">◈ AI MODELS</div>
        <div class="sidebar-item"
             title="DistilBERT analyses the email text and language patterns to identify suspicious messages.">
            <span class="sidebar-status">●</span> &nbsp; DistilBERT
        </div>
        <div class="sidebar-item"
             title="XGBoost analyses structured email features such as message length, URL indicators and other extracted signals.">
            <span class="sidebar-status">●</span> &nbsp; XGBoost
        </div>
        <div class="sidebar-item"
             title="Ensemble combines the DistilBERT and XGBoost scores to produce the final prediction.">
            <span class="sidebar-status">●</span> &nbsp; Ensemble Model
        </div>
    </div>

    <div class="sidebar-card">
        <div class="sidebar-card-title">◈ EXPLAINABLE AI METHODS</div>
        <div class="sidebar-item"
             title="Captum explains which email words influenced the DistilBERT phishing-class output.">
            🧠 &nbsp; Captum
        </div>
        <div class="sidebar-item"
             title="SHAP explains how individual structured email features influenced the XGBoost phishing-class output.">
            📊 &nbsp; SHAP
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption("TRUSTPHISH · VERSION 1.0")
    st.caption("Explainable AI Project")


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_models():

    explainer = TrustPhishExplainer()

    return {
        "explainer": explainer,
        "tokenizer": explainer.tokenizer,
        "bert_model": explainer.bert_model,
        "xgb_model": explainer.xgb_model,
        "feature_columns": explainer.feature_columns,
        "config": explainer.config
    }


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_email(subject, body, models):

    tokenizer = models["tokenizer"]
    bert_model = models["bert_model"]
    xgb_model = models["xgb_model"]

    feature_columns = models["feature_columns"]
    config = models["config"]
    explainer = models["explainer"]

    device = next(bert_model.parameters()).device

    text = "Subject: " + subject + " Body: " + body

    encoded = tokenizer(
        text,
        max_length=192,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():

        outputs = bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        bert_probability = torch.softmax(
            outputs.logits,
            dim=1
        )[0, 1].item()

    url_flag = int(
        bool(extract_urls(subject + " " + body))
    )

    features = extract_features(
        subject,
        body,
        url_flag
    )

    feature_df = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    xgb_probability = float(
        xgb_model.predict_proba(feature_df)[0, 1]
    )

    bert_weight = config["bert_weight"]
    xgb_weight = config["xgboost_weight"]

    ensemble_score = (
        bert_weight * bert_probability
        + xgb_weight * xgb_probability
    )

    threshold = config.get("threshold", 0.5)

    prediction = int(
        ensemble_score >= threshold
    )

    explanation = explainer.explain_email(
        subject,
        body,
        url_flag=url_flag
    )

    return {
        "prediction": prediction,
        "bert_score": bert_probability,
        "xgb_score": xgb_probability,
        "ensemble_score": ensemble_score,
        "captum": explanation["captum_explanation"],
        "shap": explanation["shap_explanation"]
    }


# =====================================================
# VERTICAL EXPLANATION CHART
# =====================================================

def show_explanation_chart(data, name_column, title):

    if not data:
        st.info("No explanation data available.")
        return

    df = pd.DataFrame(data).copy()

    df["score"] = pd.to_numeric(
        df["score"],
        errors="coerce"
    )

    df = df.dropna(subset=["score"])

    df = df.reindex(
        df["score"].abs().sort_values(
            ascending=False
        ).index
    ).head(10)

    if df.empty:
        st.info("No valid explanation values available.")
        return

    df = df.iloc[::-1]

    labels = df[name_column].astype(str).tolist()
    values = df["score"].astype(float).tolist()

    colors = [
        "#FF5577" if value > 0
        else "#20C997" if value < 0
        else "#829BB9"
        for value in values
    ]

    fig, ax = plt.subplots(figsize=(11, 5))

    fig.patch.set_facecolor("#111F32")
    ax.set_facecolor("#111F32")

    bars = ax.bar(
        range(len(values)),
        values,
        color=colors,
        width=0.58,
        edgecolor="none",
        zorder=3
    )

    ax.axhline(
        0,
        color="#829BB9",
        linewidth=1,
        alpha=0.8
    )

    ax.set_xticks(range(len(labels)))

    ax.set_xticklabels(
        labels,
        rotation=25,
        ha="right",
        fontsize=9,
        color="#D8E6F5"
    )

    ax.set_title(
        title,
        color="#55D9FF",
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel(
        "Explanation Value",
        color="#A9BFD8"
    )

    ax.tick_params(
        axis="y",
        colors="#A9BFD8"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.18,
        color="#A9BFD8",
        zorder=0
    )

    for bar, value in zip(bars, values):

        offset = 5 if value >= 0 else -5

        ax.annotate(
            f"{value:.3f}",
            (
                bar.get_x() + bar.get_width() / 2,
                value
            ),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0 else "top",
            color="#FFFFFF",
            fontsize=8,
            fontweight="bold"
        )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.margins(y=0.25)

    fig.tight_layout()

    st.pyplot(fig, width="stretch")

    plt.close(fig)

    st.markdown("""
    <div style="
        display:flex;
        gap:22px;
        flex-wrap:wrap;
        padding:10px 0;
        font-size:13px;
        color:#E2EDFA;
    ">
        <span style="color:#FF7790;">● Supports phishing</span>
        <span style="color:#54E0B0;">● Against phishing</span>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# DASHBOARD HEADER
# =====================================================

st.markdown("""
<div class="dashboard-header">
    <div class="status-label">● AI SECURITY DASHBOARD</div>
    <div class="dashboard-title">TrustPhish</div>
    <div class="dashboard-subtitle">
        Explainable AI-Powered Email Threat Detection
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# INTRODUCTION
# =====================================================

st.markdown("## Welcome to Email Security")

st.markdown("""
<div class="section-description">
Analyse suspicious emails using multiple AI models.
Understand the prediction using explainable AI techniques.
</div>
""", unsafe_allow_html=True)


# =====================================================
# EMAIL INPUT
# =====================================================

st.markdown(
    '<div class="section-title">01 · Email Analysis Workspace</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    st.markdown("### 📩 Enter Email Details")

    subject = st.text_input(
        "Email Subject",
        placeholder="Enter the email subject..."
    )

    body = st.text_area(
        "Email Content",
        height=200,
        placeholder="Paste your email message here..."
    )

    st.caption(
        "🔒 Avoid entering passwords, OTPs or sensitive personal information. "
        "TrustPhish does not open links or attachments."
    )

    analyse = st.button(
        "🔍 ANALYSE EMAIL",
        width="stretch"
    )


# =====================================================
# ANALYSIS
# =====================================================

if analyse:

    clean_subject = subject.strip()
    clean_body = body.strip()

    if not clean_subject and not clean_body:

        st.warning(
            "Please enter an email subject or email content."
        )

    else:

        try:

            with st.spinner("AI models are analysing your email..."):

                models = load_models()

                result = predict_email(
                    clean_subject,
                    clean_body,
                    models
                )

            # NEW: CLEAR ANALYSIS COMPLETED MESSAGE

            st.markdown("""
            <div class="analysis-complete">
                <div class="analysis-check">✔</div>
                <div>
                    <div class="analysis-message">
                        Email Analysis Completed
                    </div>
                    <div class="analysis-submessage">
                        Your email has been successfully analysed by TrustPhish.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            prediction = result["prediction"]


            # =============================================
            # DETECTION RESULT
            # =============================================

            st.markdown(
                '<div class="section-title">02 · Detection Result</div>',
                unsafe_allow_html=True
            )

            if prediction == 1:

                st.markdown("""
                <div class="result-danger">
                    <h2>🚨 PHISHING DETECTED</h2>
                    <p>
                    Suspicious characteristics were identified.
                    Treat this email with caution.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-safe">
                    <h2>✅ LEGITIMATE PREDICTION</h2>
                    <p>
                    The models did not identify sufficient phishing signals.
                    This does not guarantee safety.
                    </p>
                </div>
                """, unsafe_allow_html=True)


            # =============================================
            # MODEL SCORES
            # =============================================

            st.markdown(
                '<div class="section-title">03 · AI Model Results</div>',
                unsafe_allow_html=True
            )

            col1, col2, col3 = st.columns(3)

            score_items = [
                (col1, "DISTILBERT", result["bert_score"]),
                (col2, "XGBOOST", result["xgb_score"]),
                (col3, "ENSEMBLE", result["ensemble_score"])
            ]

            for column, name, score in score_items:

                with column:

                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-name">{name}</div>
                            <div class="metric-score">
                                {score * 100:.2f}%
                            </div>
                            <div class="metric-name">
                                Phishing class score
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.caption(
                "Model scores are not calibrated probabilities "
                "or guaranteed confidence."
            )

            st.progress(
                float(result["ensemble_score"]),
                text="Ensemble phishing score"
            )


            # =============================================
            # EXPLAINABLE AI
            # =============================================

            st.markdown(
                '<div class="section-title">04 · Explainable AI Insights</div>',
                unsafe_allow_html=True
            )

            st.markdown("""
            <div class="section-description">
            Explore the words and structured email features
            influencing the model outputs.
            </div>
            """, unsafe_allow_html=True)

            captum_tab, shap_tab = st.tabs([
                "🧠 Captum | Word Analysis",
                "📊 SHAP | Feature Analysis"
            ])


            # =============================================
            # CAPTUM
            # =============================================

            with captum_tab:

                st.markdown("### Word-Level Explanation")

                st.caption(
                    "Captum explains token contributions to the "
                    "DistilBERT phishing-class output."
                )

                captum_data = result["captum"]

                if captum_data:

                    captum_df = pd.DataFrame(captum_data)

                    captum_df["Direction"] = captum_df["score"].apply(
                        lambda value:
                        "Supports phishing" if value > 0
                        else "Against phishing" if value < 0
                        else "Neutral"
                    )

                    show_explanation_chart(
                        captum_data,
                        "word",
                        "Captum | Important Email Words"
                    )

                    display_captum = captum_df.rename(
                        columns={
                            "word": "Email Word",
                            "score": "Attribution Score"
                        }
                    )

                    st.markdown("#### Detailed Word Explanation")

                    st.dataframe(
                        display_captum,
                        width="stretch",
                        hide_index=True
                    )

                else:

                    st.info("No Captum explanations available.")


            # =============================================
            # SHAP
            # =============================================

            with shap_tab:

                st.markdown("### Feature-Level Explanation")

                st.caption(
                    "SHAP explains how structured email features "
                    "influence the XGBoost phishing-class output."
                )

                shap_data = result["shap"]

                if shap_data:

                    shap_df = pd.DataFrame(shap_data)

                    shap_df["Direction"] = shap_df["score"].apply(
                        lambda value:
                        "Supports phishing" if value > 0
                        else "Against phishing" if value < 0
                        else "Neutral"
                    )

                    show_explanation_chart(
                        shap_data,
                        "feature",
                        "SHAP | Important Email Features"
                    )

                    display_shap = shap_df.rename(
                        columns={
                            "feature": "Email Feature",
                            "score": "SHAP Value"
                        }
                    )

                    st.markdown("#### Detailed Feature Explanation")

                    st.dataframe(
                        display_shap,
                        width="stretch",
                        hide_index=True
                    )

                else:

                    st.info("No SHAP explanations available.")


            # =============================================
            # NEW: CLEAR SECURITY NOTE
            # =============================================

            st.divider()

            st.markdown("""
            <div class="security-note">
                <div class="security-icon">🛡️</div>
                <div>
                    <div class="security-heading">
                        TrustPhish Security Notice
                    </div>
                    <div class="security-text">
                        TrustPhish provides an AI-based assessment,
                        not a guarantee. A legitimate prediction does
                        not prove safety. Never open suspicious links
                        or attachments.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        except Exception:

            st.error(
                "Analysis could not be completed. "
                "Please check the terminal for details."
            )

            import traceback
            st.code(traceback.format_exc())


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer">
    🛡️ TRUSTPHISH · AI EMAIL SECURITY
    <br><br>
    DistilBERT · XGBoost · Captum · SHAP
    <br>
    Explainable Artificial Intelligence Project
</div>
""", unsafe_allow_html=True)
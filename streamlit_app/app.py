import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Chicago Crime Analytics & Arrest Predictor",
    page_icon="🚓",
    layout="wide",
)

# --- Paste your published Tableau Public URLs here ---
DASHBOARD_LINKS = {
    "EDA Overview & Trends": {
        "url": "https://public.tableau.com/",
        "desc": "Long-term crime volume, arrest rate trends, and primary offense breakdown.",
    },
    "Geographic & District Analysis": {
        "url": "https://public.tableau.com/",
        "desc": "District-level comparisons, arrest rate disparities, and location hotspots.",
    },
    "Temporal & Hotspot Patterns": {
        "url": "https://public.tableau.com/",
        "desc": "Hourly, daily, and seasonal crime distributions across Chicago.",
    },
    "5-Model Evaluation & Comparison": {
        "url": "https://public.tableau.com/",
        "desc": "Interactive ROC, Precision-Recall, F1, and confusion matrix diagnostics.",
    },
}

MONTH_MAP = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

DAY_MAP = {
    "Sunday": 1,
    "Monday": 2,
    "Tuesday": 3,
    "Wednesday": 4,
    "Thursday": 5,
    "Friday": 6,
    "Saturday": 7,
}

HOUR_OPTIONS = list(range(0, 24))
DECISION_THRESHOLD = 0.50

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_assets():
    model = joblib.load(BASE_DIR / "arrest_model.pkl")
    with open(BASE_DIR / "ui_options.json", "r", encoding="utf-8") as f:
        options = json.load(f)
    return model, options


model, options = load_assets()

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Arrest Predictor", "Published Dashboards", "Model Summary"],
)
st.sidebar.divider()
st.sidebar.caption(
    "Active model: **Gradient Boosted Trees (GBT)**\n\n"
    "Test AUC-ROC: `0.8789` | F1: `0.8665`"
)

# --- Page 1: Arrest Predictor ---
if page == "Arrest Predictor":
    st.title("Chicago Crime — Arrest Probability Predictor")
    st.caption(
        "Powered by Gradient Boosted Trees (ranked #1 in the 5-model PySpark MLlib benchmark "
        "with Test AUC-ROC: 0.8789, AUC-PR: 0.8009, F1: 0.8665)."
    )

    left_col, right_col = st.columns([1.2, 1], gap="large")

    # Left Side: All Inputs
    with left_col:
        st.subheader("Incident Details")
        with st.container(border=True):
            primary_type = st.selectbox(
                "Primary Crime Type", options["Primary Type"])
            location = st.selectbox(
                "Location Description", options["Location Description"])
            district = st.selectbox("Police District", options["District"])
            time_of_day = st.selectbox("Time of Day", options["TimeofDay"])

            t_col1, t_col2, t_col3 = st.columns(3)
            with t_col1:
                month_label = st.selectbox(
                    "Month", list(MONTH_MAP.keys()), index=5)
            with t_col2:
                day_label = st.selectbox(
                    "Day of Week", list(DAY_MAP.keys()), index=3)
            with t_col3:
                hour = st.selectbox(
                    "Hour of Day",
                    HOUR_OPTIONS,
                    index=14,
                    format_func=lambda h: f"{h:02d}:00",
                )

            domestic = st.checkbox("Domestic Incident", value=False)

            predict_clicked = st.button(
                "Predict Arrest Probability",
                type="primary",
                use_container_width=True,
            )

    # Right Side: Prediction Output
    with right_col:
        st.subheader("Prediction Result")
        with st.container(border=True):
            if predict_clicked:
                input_df = pd.DataFrame(
                    [
                        {
                            "Primary Type": primary_type,
                            "Location Description": location,
                            "District": district,
                            "TimeofDay": time_of_day,
                            "Domestic_num": float(domestic),
                            "Month": float(MONTH_MAP[month_label]),
                            "DayOfWeek": float(DAY_MAP[day_label]),
                            "Hour_num": float(hour),
                        }
                    ]
                )

                prob = float(model.predict_proba(input_df)[0][1])

                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    st.metric("Predicted Arrest Probability", f"{prob:.1%}")
                with m_col2:
                    st.metric("Decision Threshold",
                              f"{DECISION_THRESHOLD:.1%}")

                st.progress(prob)

                if prob >= DECISION_THRESHOLD:
                    st.success("**Outcome:** Arrest Likely")
                else:
                    st.warning("**Outcome:** No Arrest Likely")

                st.divider()
                st.caption(
                    f"**Input summary:** {primary_type} • {location} • {district} • "
                    f"{day_label}, {month_label} at {hour:02d}:00 ({time_of_day}) • "
                    f"Domestic: {'Yes' if domestic else 'No'}"
                )
            else:
                st.info(
                    "Select incident details on the left and click "
                    "**Predict Arrest Probability** to display the forecast here."
                )

# --- Page 2: Published Dashboards ---
elif page == "Published Dashboards":
    st.title("Interactive Tableau Public Dashboards")
    st.write(
        "Explore each published dashboard for the Chicago Crime Analytics project:"
    )

    cols = st.columns(2, gap="medium")
    for idx, (title, info) in enumerate(DASHBOARD_LINKS.items()):
        with cols[idx % 2]:
            with st.container(border=True):
                st.subheader(title)
                st.caption(info["desc"])
                st.link_button("Open Dashboard",
                               info["url"], use_container_width=True)

# --- Page 3: Model Summary ---
else:
    st.title("5-Model Benchmark Summary")
    st.write(
        "Test-set metrics from the PySpark MLlib evaluation (ranked descending by AUC-ROC):"
    )

    summary_data = pd.DataFrame(
        [
            {
                "Rank": 1,
                "Model": "Gradient Boosted Trees (GBT)",
                "AUC-ROC": 0.8789,
                "AUC-PR": 0.8009,
                "F1": 0.8665,
                "Accuracy": 0.8723,
                "Train Time (s)": 74.21,
            },
            {
                "Rank": 2,
                "Model": "Logistic Regression (baseline)",
                "AUC-ROC": 0.8717,
                "AUC-PR": 0.7853,
                "F1": 0.8343,
                "Accuracy": 0.8339,
                "Train Time (s)": 8.31,
            },
            {
                "Rank": 3,
                "Model": "Random Forest",
                "AUC-ROC": 0.8557,
                "AUC-PR": 0.7674,
                "F1": 0.8275,
                "Accuracy": 0.8279,
                "Train Time (s)": 26.35,
            },
            {
                "Rank": 4,
                "Model": "Linear SVM",
                "AUC-ROC": 0.8510,
                "AUC-PR": 0.7677,
                "F1": 0.8591,
                "Accuracy": 0.8652,
                "Train Time (s)": 29.90,
            },
            {
                "Rank": 5,
                "Model": "Decision Tree",
                "AUC-ROC": 0.5422,
                "AUC-PR": 0.5914,
                "F1": 0.8568,
                "Accuracy": 0.8670,
                "Train Time (s)": 8.46,
            },
        ]
    )

    st.dataframe(summary_data, hide_index=True, use_container_width=True)
    st.caption(
        "Selected deployment model: **Gradient Boosted Trees (GBT)**. "
        "Note: PySpark's DecisionTreeClassifier computes AUC-ROC from coarse leaf-node counts, "
        "explaining why its AUC-ROC (0.5422) is lower than its F1 (0.8568) and Accuracy (0.8670)."
    )

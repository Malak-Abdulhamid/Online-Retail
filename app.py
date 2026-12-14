
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

# Load trained model

@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).resolve().parent
        / "customer_model.joblib"
    )

    return joblib.load(model_path)

artifacts = load_model()

model = artifacts["model"]
scaler = artifacts["scaler"]
features = artifacts["features"]
thresholds = artifacts["thresholds"]
cluster_names = artifacts["cluster_names"]
profiles = artifacts["segment_profiles"]

# Business recommendations

recommendations = {

    "RE-ENGAGE":
        "Launch win-back campaigns, personalized "
        "discounts, and special promotions.",

    "RETAIN":
        "Offer loyalty rewards and personalized "
        "product recommendations.",

    "REWARD":
        "Provide exclusive benefits, VIP perks, "
        "and early access to new products.",

    "HIGH-VALUE REGULARS":
        "Maintain engagement through loyalty "
        "incentives and personalized offers.",

    "PAMPER":
        "Provide premium customer services "
        "and personalized high-value offers.",

    "UPSELL":
        "Use product bundles, cross-selling, "
        "and volume discounts.",

    "DELIGHT":
        "Assign VIP programs, exclusive gifts, "
        "and priority customer support."
}

# Customer segmentation function

def predict_customer(spending, frequency, recency):

    monetary_limits = thresholds["TotalSpent"]
    frequency_limits = thresholds["Frequency"]

    monetary_outlier = (
        spending < monetary_limits["lower"]
        or spending > monetary_limits["upper"]
    )

    frequency_outlier = (
        frequency < frequency_limits["lower"]
        or frequency > frequency_limits["upper"]
    )

    if monetary_outlier and frequency_outlier:

        cluster = -3
        method = "IQR-based segmentation"

    elif monetary_outlier:

        cluster = -1
        method = "IQR-based segmentation"

    elif frequency_outlier:

        cluster = -2
        method = "IQR-based segmentation"

    else:

        customer = pd.DataFrame(
            [[spending, frequency, recency]],
            columns=features
        )

        scaled_customer = pd.DataFrame(
            scaler.transform(customer),
            columns=features
        )

        cluster = int(
            model.predict(scaled_customer)[0]
        )

        method = "K-Means clustering"

    return cluster_names[cluster], method


# Visual styling (presentation only; prediction logic remains unchanged)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    .stApp {
        background: radial-gradient(ellipse at 12% 4%, rgba(67, 126, 210, .13), transparent 34%),
                    radial-gradient(ellipse at 92% 18%, rgba(50, 185, 174, .10), transparent 30%),
                    #f4f7fb;
        color: #172b4d;
        font-family: 'DM Sans', sans-serif;
    }
    .block-container {padding-top: 2.2rem; padding-bottom: 2.5rem; max-width: 1450px;}
    [data-testid="stHeader"] {background: transparent;}
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 22px;
        background: linear-gradient(120deg, #102b4e 0%, #174b78 58%, #167c83 100%);
        color: white;
        box-shadow: 0 14px 35px rgba(19, 53, 87, .18);
        margin-bottom: 1.35rem;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: ''; position: absolute; width: 240px; height: 240px; right: -55px; top: -105px;
        border: 1px solid rgba(255,255,255,.18); border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025);
    }
    .hero-kicker {font-size: .78rem; letter-spacing: .15em; text-transform: uppercase; color: #a9d8e7; font-weight: 700;}
    .hero h1 {font-size: clamp(1.9rem, 4vw, 2.75rem); line-height: 1.12; color: white; margin: .55rem 0 .7rem; font-weight: 800;}
    .hero p {font-size: 1rem; color: #dceaf5; max-width: 760px; margin: 0; line-height: 1.65;}
    [data-testid="stMetric"] {background: white; border: 1px solid #e4ebf3; padding: 1rem 1.15rem; border-radius: 16px; box-shadow: 0 5px 18px rgba(22, 48, 77, .045);}
    [data-testid="stMetricLabel"] {color: #64748b; font-weight: 600;}
    [data-testid="stMetricValue"] {color: #173b61; font-weight: 800;}
    [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {gap: 1.1rem;}
    .section-heading {font-size: 1.18rem; color: #173b61; font-weight: 800; margin: .1rem 0 .25rem;}
    .section-subtitle {font-size: .88rem; color: #718096; margin-bottom: 1rem;}
    [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255,255,255,.92); border: 1px solid #e2eaf2; border-radius: 18px;
        padding: 1.15rem; box-shadow: 0 7px 22px rgba(22, 48, 77, .045);
    }
    div[data-testid="stNumberInput"] label {color: #344b65; font-weight: 600;}
    div[data-testid="stNumberInput"] input {border-radius: 10px;}
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(100deg, #1762a0, #138b91); color: white; border: 0;
        border-radius: 11px; font-weight: 700; min-height: 2.8rem;
        box-shadow: 0 5px 13px rgba(23, 98, 160, .18);
    }
    div[data-testid="stFormSubmitButton"] > button:hover {color: white; border: 0; filter: brightness(1.06);}
    [data-testid="stAlert"] {border-radius: 13px;}
    [data-testid="stDataFrame"] {border: 1px solid #e3eaf2; border-radius: 12px; overflow: hidden;}
    [data-testid="stExpander"] {background: white; border: 1px solid #e2eaf2; border-radius: 14px;}
    .footer-note {text-align: center; color: #8291a5; font-size: .8rem; padding-top: 1.2rem;}
    @media (max-width: 700px) {
        .hero {padding: 1.5rem;}
        .block-container {padding-left: 1rem; padding-right: 1rem;}
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Main interface
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Machine Learning Project · Online Retail II</div>
        <h1>Customer Segmentation System</h1>
        <p>Understand purchasing behavior, discover meaningful customer groups,
        and turn customer data into smarter, personalized marketing decisions.</p>
    </div>
    """,
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)
c1.metric("Customer Segments", "7", help="Four machine-learning clusters and three rule-based segments")
c2.metric("ML Clusters", "4")
c3.metric("Rule-based Segments", "3")

st.write("")
left, right = st.columns([0.92, 1.35], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="section-heading">Customer Information</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Enter the customer purchase details to identify their segment.</div>', unsafe_allow_html=True)

        with st.form("customer_form"):
            spending = st.number_input(
                "Total Spending (£)",
                min_value=0.01,
                value=500.0,
                step=50.0
            )
            frequency = st.number_input(
                "Purchase Frequency",
                min_value=1,
                value=3,
                step=1
            )
            recency = st.number_input(
                "Recency (Days)",
                min_value=0,
                value=30,
                step=1
            )
            predict_button = st.form_submit_button(
                "Predict Customer Segment",
                use_container_width=True
            )

        if predict_button:
            segment, method = predict_customer(
                spending,
                frequency,
                recency
            )
            st.session_state["prediction"] = {
                "segment": segment,
                "method": method,
                "spending": spending,
                "frequency": frequency,
                "recency": recency
            }

with right:
    with st.container(border=True):
        st.markdown('<div class="section-heading">Segmentation Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Your customer profile and recommended next step.</div>', unsafe_allow_html=True)

        if "prediction" in st.session_state:
            result = st.session_state["prediction"]
            segment = result["segment"]

            st.success(f"Customer Segment: {segment}")
            st.caption(f"Segmentation Method: {result['method']}")

            st.markdown("**Recommended Strategy**")
            st.info(recommendations[segment])

            st.markdown("**Customer vs. Segment Average**")
            profile = profiles[segment]
            m1, m2, m3 = st.columns(3)
            m1.metric("Avg. Spending", f"£{profile['TotalSpent']:,.2f}")
            m2.metric("Avg. Frequency", f"{profile['Frequency']:.2f}")
            m3.metric("Avg. Recency", f"{profile['Recency']:.2f}")

            comparison = pd.DataFrame({
                "Feature": [
                    "Total Spending (£)",
                    "Purchase Frequency",
                    "Recency (Days)"
                ],
                "Customer": [
                    result["spending"],
                    result["frequency"],
                    result["recency"]
                ],
                "Segment Average": [
                    profile["TotalSpent"],
                    profile["Frequency"],
                    profile["Recency"]
                ]
            })
            st.dataframe(
                comparison.style.format({
                    "Customer": "{:.2f}",
                    "Segment Average": "{:.2f}"
                }),
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("Enter customer information and click **Predict Customer Segment** to see the result here.")
            st.markdown(
                "<div style='padding: 2rem 1rem; text-align:center; color:#8a9aaf;'>"
                "<div style='font-size:2.5rem;'>◉</div>"
                "<b>Your customer insight will appear here</b><br>"
                "<span style='font-size:.85rem;'>Complete the form to get started.</span></div>",
                unsafe_allow_html=True
            )

st.write("")
with st.expander("About the Machine Learning Model"):
    st.write(
        """
        Four clustering algorithms were evaluated:
        K-Means, DBSCAN, Agglomerative Clustering,
        and HDBSCAN.

        K-Means with four clusters was selected
        based on business interpretability.

        Three additional customer segments are
        identified using IQR-based rules.
        """
    )

st.markdown(
    '<div class="footer-note">Customer Grouping · Machine Learning · Helwan National University</div>',
    unsafe_allow_html=True
)

"""Shopper Spectrum: customer segmentation and product recommendations (Streamlit app)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
# Models are normally in an "artifacts" folder, but also work if placed next to app.py
ART = HERE / "artifacts" if (HERE / "artifacts" / "segmentation_model.joblib").exists() else HERE

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")

SEGMENT_INFO = {
    "High-Value": ("🌟", "Recent, frequent, big spenders. Reward them with loyalty benefits and early access."),
    "Regular": ("🛍️", "Steady purchasers, not premium. Cross-sell and encourage more frequent orders."),
    "Occasional": ("🙂", "Light buyers with few orders. Nudge them towards a second and third purchase."),
    "At-Risk": ("⚠️", "Have not purchased for a long time. Run win-back offers before they are lost."),
}


@st.cache_resource(show_spinner="Loading models...")
def load_artifacts():
    """Load saved models once. Returns (bundle, neighbours, popularity) or raises a clear error."""
    try:
        bundle = joblib.load(ART / "segmentation_model.joblib")
        neighbours = joblib.load(ART / "product_neighbours.joblib")
        popularity = joblib.load(ART / "product_popularity.joblib")
    except FileNotFoundError as exc:
        raise RuntimeError(f"Model file missing: {exc.filename}. Upload the 3 .joblib files (in an 'artifacts' folder or next to app.py).") from exc
    return bundle, neighbours, popularity


def find_product(query, neighbours, popularity):
    """Match the typed name to a product: exact match first, then partial (most popular wins)."""
    q = " ".join(query.upper().split())
    if q in neighbours:
        return q, []
    matches = sorted((p for p in neighbours if q in p), key=lambda p: -popularity.get(p, 0))
    return (matches[0], matches[1:6]) if matches else (None, [])


def predict_segment(bundle, recency, frequency, monetary):
    """Scale raw RFM exactly as in training (log1p + StandardScaler) and predict the cluster."""
    row = pd.DataFrame([[recency, frequency, monetary]], columns=bundle["features"])
    cluster = int(bundle["kmeans"].predict(bundle["scaler"].transform(np.log1p(row)))[0])
    return bundle["label_map"][cluster]


st.title("🛒 Shopper Spectrum")
st.caption("Customer segmentation and product recommendations for e-commerce")

try:
    bundle, neighbours, popularity = load_artifacts()
except Exception as err:  # show a friendly message instead of a stack trace
    st.error(str(err))
    st.stop()

tab_rec, tab_seg = st.tabs(["🎯 Product Recommendations", "👥 Customer Segmentation"])

# ---------------- Module 1: product recommendations ----------------
with tab_rec:
    st.subheader("Find similar products")
    st.write("Type a product name (full or partial) to get 5 similar products.")
    name = st.text_input("Product name", placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER")
    if st.button("Get Recommendations", type="primary"):
        if not name.strip():
            st.warning("Please enter a product name.")
        else:
            product, alternatives = find_product(name, neighbours, popularity)
            if product is None:
                st.error(f"No product found matching '{name}'. Try a shorter keyword such as 'HEART' or 'LUNCH BAG'.")
            else:
                st.success(f"Showing recommendations for: **{product}**")
                for rank, (item, score) in enumerate(list(neighbours[product].items())[:5], start=1):
                    with st.container(border=True):
                        st.markdown(f"**{rank}. {item.title()}**")
                        st.caption(f"Similarity score: {score:.2f}")
                if alternatives:
                    st.info("Other products matching your text: " + ", ".join(a.title() for a in alternatives))

# ---------------- Module 2: customer segmentation ----------------
with tab_seg:
    st.subheader("Predict a customer's segment")
    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = c2.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=1000.0, step=50.0)
    if st.button("Predict Cluster", type="primary"):
        if monetary <= 0:
            st.warning("Monetary value must be greater than 0.")
        else:
            segment = predict_segment(bundle, recency, frequency, monetary)
            icon, advice = SEGMENT_INFO.get(segment, ("", ""))
            st.success(f"{icon} Predicted segment: **{segment}**")
            st.write(advice)


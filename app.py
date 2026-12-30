import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diamond Price Prediction App", layout="wide")

if "menu" not in st.session_state:
    st.session_state.menu = "Home"

st.markdown(
    """
    <style>
    .price-box {
        background-color: #1e293b;
        color: white;
        padding: 28px;
        border-radius: 14px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    }
    .price-title {
        font-size: 16px;
        color: #cbd5e1;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .price-value {
        font-size: 36px;
        font-weight: 800;
        color: #38bdf8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("diamond_price_model .pkl")


model = load_model()

# --- LEFT SIDEBAR ---
with st.sidebar:
    st.markdown("### Menu")
    if st.button("🏠 Home", use_container_width=True):
        st.session_state.menu = "Home"
        st.rerun()
    if st.button("💎 Diamond Prediction", use_container_width=True):
        st.session_state.menu = "Diamond Prediction"
        st.rerun()

    st.divider()
    st.markdown("### 💎 Project Information")
    st.write("**Project:** Diamond Price Prediction")
    st.write("**Model:** Random Forest Regressor")
    st.write("**Dataset:** Kaggle Diamonds Dataset")
    st.write("**Developed By:** DivyaShree S")

# --- PAGE 1: HOME PAGE ---
if st.session_state.menu == "Home":
    st.title("💎 Welcome to Diamond Price Prediction App")
    st.subheader("Predict the price of a diamond using Machine Learning")

    st.image(
        "https://unsplash.com",
        use_container_width=True,
    )

    st.write("Click below to start prediction:")
    if st.button("💎 Start Prediction"):
        st.session_state.menu = "Diamond Prediction"
        st.rerun()

# --- PAGE 2: DIAMOND PRICE PREDICTION ---
elif st.session_state.menu == "Diamond Prediction":
    st.title("💎 Diamond Price Prediction")

    st.image(
        "https://unsplash.com",
        width=450,
    )

    # Exact LabelEncoder alphabetical mappings from your Colab notebook
    cut_map = {"Fair": 0, "Good": 1, "Ideal": 2, "Premium": 3, "Very Good": 4}
    color_map = {"D": 0, "E": 1, "F": 2, "G": 3, "H": 4, "I": 5, "J": 6}
    clarity_map = {
        "I1": 0,
        "IF": 1,
        "SI1": 2,
        "SI2": 3,
        "VS1": 4,
        "VS2": 5,
        "VVS1": 6,
        "VVS2": 7,
    }

    carat = st.number_input("Carat", min_value=0.1, max_value=5.5, value=0.50, step=0.01)
    cut_label = st.selectbox("Cut", ("Fair", "Good", "Ideal", "Premium", "Very Good"), index=2)
    color_label = st.selectbox("Color", ("D", "E", "F", "G", "H", "I", "J"), index=1)
    clarity_label = st.selectbox(
        "Clarity", ("I1", "IF", "SI1", "SI2", "VS1", "VS2", "VVS1", "VVS2"), index=4
    )
    depth = st.number_input("Depth", min_value=40.0, max_value=80.0, value=61.5, step=0.1)
    table = st.number_input("Table", min_value=40.0, max_value=95.0, value=57.0, step=0.1)
    x_val = st.number_input("X (Length in mm)", min_value=0.0, max_value=12.0, value=5.10, step=0.01)
    y_val = st.number_input("Y (Width in mm)", min_value=0.0, max_value=12.0, value=5.12, step=0.01)
    z_val = st.number_input("Z (Depth in mm)", min_value=0.0, max_value=12.0, value=3.15, step=0.01)

    if st.button("💎 Predict Diamond Price"):
        row_data = {
            "carat": carat,
            "cut": cut_map.get(cut_label, 0),
            "color": color_map.get(color_label, 0),
            "clarity": clarity_map.get(clarity_label, 0),
            "depth": depth,
            "table": table,
            "x": x_val,
            "y": y_val,
            "z": z_val,
        }
        input_df = pd.DataFrame.from_records((row_data,))

        predicted_price = float(model.predict(input_df).item())

        st.markdown(
            f"""
            <div class="price-box">
                <div class="price-title">💰 Predicted Price</div>
                <div class="price-value">${predicted_price:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import sqlite3

from pathlib import Path
from datetime import datetime

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AgriSmart AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "crop_recommendation.joblib"
RESULT_PATH = BASE_DIR / "graphs" / "model_comparison_results.csv"

IMAGE_DIR = BASE_DIR / "assets" / "crops"
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "prediction_history.db"

# =====================================================
# 2. CROP IMAGE INFORMATION
# =====================================================

CROP_IMAGES = {
    "apple": ("Apple", "🍎", "apple.jpg"),
    "corn": ("Corn / Maize", "🌽", "corn.jpg"),
    "maize": ("Corn / Maize", "🌽", "corn.jpg"),
    "potato": ("Potato", "🥔", "potato.jpg"),
    "grapes": ("Grapes", "🍇", "grapes.jpg"),
    "radish": ("Radish", "🥬", "radish.jpg"),
    "carrot": ("Carrot", "🥕", "carrot.jpg"),
    "plum": ("Plum", "🫐", "plum.jpg"),
    "rice": ("Rice", "🌾", "rice.jpg"),
    "onion": ("Onion", "🧅", "onion.jpg"),
    "okra": ("Lady Finger / Okra", "🌿", "okra.jpg"),
    "lady finger": ("Lady Finger / Okra", "🌿", "okra.jpg"),
    "ridge gourd": ("Ridge Gourd", "🥒", "ridge_gourd.jpg"),
    "pumpkin": ("Pumpkin", "🎃", "pumpkin.jpg"),
    "turnip": ("Turnip", "🥬", "turnip.jpg"),
    "peas": ("Peas", "🫛", "peas.jpg"),
    "chili": ("Chili", "🌶️", "chili.jpg"),
    "chilli": ("Chili", "🌶️", "chili.jpg"),
    "bell pepper": ("Bell Pepper", "🫑", "bell_pepper.jpg"),
    "capsicum": ("Bell Pepper", "🫑", "bell_pepper.jpg"),
    "garlic": ("Garlic", "🧄", "garlic.jpg"),
    "mint": ("Mint", "🌿", "mint.jpg"),
    "coriander": ("Coriander", "🌿", "coriander.jpg"),
    "dill": ("Dill", "🌿", "dill.jpg"),
    "turmeric": ("Turmeric", "🟠", "turmeric.jpg"),
    "spinach": ("Spinach", "🥬", "spinach.jpg"),
    "cucumber": ("Cucumber", "🥒", "cucumber.jpg"),
    "tomato": ("Tomato", "🍅", "tomato.jpg"),
    "eggplant": ("Eggplant", "🍆", "eggplant.jpg"),
    "brinjal": ("Eggplant", "🍆", "eggplant.jpg"),
    "bitter gourd": ("Bitter Gourd", "🥒", "bitter_gourd.jpg")
}


def normalize_crop(name):
    return str(name).strip().lower().replace("_", " ")


def get_crop_name(name):
    key = normalize_crop(name)

    if key in CROP_IMAGES:
        return CROP_IMAGES[key][0]

    return str(name).replace("_", " ").title()


def get_crop_emoji(name):
    key = normalize_crop(name)

    if key in CROP_IMAGES:
        return CROP_IMAGES[key][1]

    return "🌱"


def get_crop_image(name):

    key = normalize_crop(name)

    if key in CROP_IMAGES:

        filename = CROP_IMAGES[key][2]
        image_path = IMAGE_DIR / filename

        if image_path.exists():
            return image_path

    return None


# =====================================================
# 3. CUSTOM CSS DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #f0fdf4, #eff6ff);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #064e3b, #166534);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    padding: 30px;
    border-radius: 20px;
    background: linear-gradient(120deg, #065f46, #16a34a, #22c55e);
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 22px rgba(22, 101, 52, 0.18);
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #ecfdf5;
    font-size: 17px;
}

.section-title {
    color: #14532d;
    font-size: 27px;
    font-weight: 800;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #bbf7d0;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}

div.stButton > button {
    background: linear-gradient(90deg, #15803d, #22c55e);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    min-height: 42px;
}

div.stButton > button:hover {
    background: #166534;
    color: white;
}

.crop-heading {
    color: #14532d;
    font-size: 20px;
    font-weight: bold;
    text-align: center;
}

.crop-status {
    background: #dcfce7;
    color: #166534;
    border-radius: 20px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. DATABASE AND HISTORY
# =====================================================

def create_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nitrogen REAL,
            phosphorus REAL,
            potassium REAL,
            temperature REAL,
            humidity REAL,
            ph REAL,
            rainfall REAL,
            crop TEXT,
            confidence REAL,
            date TEXT
        )
        """)


def save_history(values, crop, confidence):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
        INSERT INTO history (
            nitrogen, phosphorus, potassium,
            temperature, humidity, ph, rainfall,
            crop, confidence, date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            values["N"],
            values["P"],
            values["K"],
            values["temperature"],
            values["humidity"],
            values["ph"],
            values["rainfall"],
            str(crop),
            confidence,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


def get_history():

    with sqlite3.connect(DB_PATH) as conn:

        return pd.read_sql_query(
            "SELECT * FROM history ORDER BY id DESC",
            conn
        )


create_database()


# =====================================================
# 5. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


try:

    model = load_model()

except Exception as error:

    st.error(f"Model loading failed: {error}")

    st.info(
        "Train your model in Jupyter Notebook first "
        "and save it in the models folder."
    )

    st.stop()


MODEL_CLASSES = list(model.classes_)


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🌱 AI Agriculture Advisory System")

st.sidebar.caption("Smart Agriculture Advisory System")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Home Dashboard",
        "Crop Recommendation",
        "Crop Gallery",
        "Prediction History",
        "Model Comparison"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("AI Model Connected")

st.sidebar.metric(
    "Trained Crop Classes",
    len(MODEL_CLASSES)
)

st.sidebar.markdown("---")

st.sidebar.caption("📍 Panjeera, Kotli, AJK")

st.sidebar.caption("Powered by Python & Machine Learning")


# =====================================================
# 7. HOME DASHBOARD
# =====================================================

if page == "Home Dashboard":

    history = get_history()

    st.markdown("""
    <div class="hero">
        <h1>🌱 Welcome to AgriSmart AI</h1>
        <p>Intelligent Agriculture Advisory System</p>
        <p>
        Empowering farmers with smart crop recommendations
        using Artificial Intelligence and Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    total = len(history)

    unique_crops = (
        history["crop"].nunique()
        if total > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🌾 Total Predictions", total)

    col2.metric("🌱 Supported Crops", len(MODEL_CLASSES))

    col3.metric("📊 Different Predicted Crops", unique_crops)

    col4.metric("🧠 ML Model", "Connected")

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🚀 System Features</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    a.success("🌾 Crop Recommendation\n\nAI-based crop selection using soil and weather information.")

    b.info("🍃 Crop Disease Detection\n\nFuture feature: CNN-based leaf disease identification.")

    c.warning("📈 Crop Yield Prediction\n\nFuture feature: agricultural production estimation.")

    st.markdown("---")

    st.subheader("🌿 Recently Recommended Crops")

    if not history.empty:

        recent = history.head(5).copy()

        recent["Crop Name"] = recent["crop"].apply(get_crop_name)

        st.dataframe(
            recent[
                ["Crop Name", "confidence", "date"]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No prediction history available yet.")


# =====================================================
# 8. CROP RECOMMENDATION
# =====================================================

elif page == "Crop Recommendation":

    st.title("🌾 Smart Crop Recommendation")

    st.write(
        "Enter soil and weather information to get an AI-based crop recommendation."
    )

    st.markdown("---")

    with st.form("recommendation_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("🧪 Soil Information")

            nitrogen = st.number_input(
                "Nitrogen (N)",
                0.0, 200.0, 90.0
            )

            phosphorus = st.number_input(
                "Phosphorus (P)",
                0.0, 200.0, 42.0
            )

            potassium = st.number_input(
                "Potassium (K)",
                0.0, 250.0, 43.0
            )

            ph = st.number_input(
                "Soil pH",
                0.0, 14.0, 6.5
            )

        with col2:

            st.subheader("🌤️ Weather Information")

            temperature = st.number_input(
                "Temperature (°C)",
                -10.0, 60.0, 25.0
            )

            humidity = st.number_input(
                "Humidity (%)",
                0.0, 100.0, 70.0
            )

            rainfall = st.number_input(
                "Rainfall (mm)",
                0.0, 5000.0, 100.0
            )

        submitted = st.form_submit_button(
            "🌱 Predict Suitable Crop",
            type="primary",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [[
                nitrogen,
                phosphorus,
                potassium,
                temperature,
                humidity,
                ph,
                rainfall
            ]],
            columns=[
                "N", "P", "K",
                "temperature", "humidity",
                "ph", "rainfall"
            ]
        )

        try:

            prediction = model.predict(input_data)[0]

            st.markdown("---")

            st.subheader("🎯 AI Recommendation Result")

            image_path = get_crop_image(prediction)

            result_col1, result_col2 = st.columns([1, 2])

            with result_col1:

                if image_path:

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                else:

                    st.markdown(
                        f"<div style='font-size:100px;text-align:center'>"
                        f"{get_crop_emoji(prediction)}</div>",
                        unsafe_allow_html=True
                    )

                st.success(
                    f"Recommended: {get_crop_name(prediction)}"
                )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                probability_df = pd.DataFrame({
                    "Crop": MODEL_CLASSES,
                    "Percentage": probabilities * 100
                })

                probability_df = probability_df.sort_values(
                    "Percentage",
                    ascending=False
                )

                confidence = float(probabilities.max() * 100)

                with result_col2:

                    st.metric(
                        "Top Crop Probability",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        min(max(confidence / 100, 0.0), 1.0)
                    )

                    st.write(
                        "This percentage represents the model's "
                        "estimated probability for its prediction."
                    )

                st.markdown("---")

                st.subheader("📊 Percentage of All Trained Crops")

                probability_df["Crop Name"] = (
                    probability_df["Crop"].apply(get_crop_name)
                )

                probability_df["Percentage"] = (
                    probability_df["Percentage"].round(2)
                )

                chart = px.bar(
                    probability_df,
                    x="Crop Name",
                    y="Percentage",
                    color="Percentage",
                    text="Percentage",
                    color_continuous_scale="Greens",
                    title="AI Crop Prediction Probabilities"
                )

                chart.update_traces(
                    texttemplate="%{text:.2f}%",
                    textposition="outside"
                )

                chart.update_layout(
                    yaxis_title="Probability (%)",
                    xaxis_title="Crop",
                    yaxis_range=[
                        0,
                        max(100, probability_df["Percentage"].max() + 10)
                    ]
                )

                st.plotly_chart(
                    chart,
                    use_container_width=True
                )

                st.dataframe(
                    probability_df[
                        ["Crop Name", "Percentage"]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

                values = {
                    "N": nitrogen,
                    "P": phosphorus,
                    "K": potassium,
                    "temperature": temperature,
                    "humidity": humidity,
                    "ph": ph,
                    "rainfall": rainfall
                }

                save_history(
                    values,
                    prediction,
                    confidence
                )

                st.success(
                    "✅ Prediction saved in your history!"
                )

            else:

                st.warning(
                    "Your model does not support predict_proba. "
                    "Percentage estimates are unavailable."
                )

        except Exception as error:

            st.error(f"Prediction error: {error}")

    st.info(
        "AI recommendations are estimates. Confirm soil conditions "
        "and farming decisions with a local agriculture expert."
    )


# =====================================================
# 9. COLORFUL CROP GALLERY
# SHOW ONLY TRAINED CROPS
# =====================================================

elif page == "Crop Gallery":

    st.markdown("""
    <div class="hero">
        <h1>🌿 Explore Our Crops</h1>
        <p>Discover the crops supported by your trained AI model.</p>
    </div>
    """, unsafe_allow_html=True)

    search = st.text_input(
        "🔍 Search Crop",
        placeholder="Search Apple, Rice, Corn..."
    )

    available_crops = []

    # IMPORTANT:
    # Only model classes are added.
    # Crops absent from the trained model are automatically excluded.

    for model_crop in MODEL_CLASSES:

        key = normalize_crop(model_crop)

        if key in CROP_IMAGES:

            name, emoji, filename = CROP_IMAGES[key]

        else:

            name = get_crop_name(model_crop)
            emoji = "🌱"
            filename = None

        available_crops.append(
            (model_crop, name, emoji, filename)
        )

    filtered_crops = [
        item for item in available_crops
        if search.lower() in item[1].lower()
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "🌱 Total Trained Crops",
        len(available_crops)
    )

    col2.metric(
        "🔍 Search Results",
        len(filtered_crops)
    )

    st.markdown("---")

    if not filtered_crops:

        st.warning("No matching trained crops found.")

    else:

        cols = st.columns(3)

        for index, (model_crop, name, emoji, filename) in enumerate(filtered_crops):

            with cols[index % 3]:

                image_path = (
                    IMAGE_DIR / filename
                    if filename else None
                )

                st.markdown(
                    """
                    <div style="
                        background:linear-gradient(145deg,#ffffff,#dcfce7);
                        border:1px solid #bbf7d0;
                        border-radius:18px;
                        padding:12px;
                        box-shadow:0 5px 15px rgba(0,0,0,0.07);
                    ">
                    """,
                    unsafe_allow_html=True
                )

                if image_path and image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                else:

                    st.markdown(
                        f"""
                        <div style="
                            background:linear-gradient(135deg,#bbf7d0,#dbeafe);
                            border-radius:14px;
                            padding:35px;
                            text-align:center;
                            font-size:75px;
                        ">{emoji}</div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f"<div class='crop-heading'>{name}</div>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    "<div style='text-align:center;color:#15803d;"
                    "font-weight:bold;font-size:13px'>"
                    "✓ Included in trained model</div>",
                    unsafe_allow_html=True
                )

                st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# 10. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.title("📜 Previous Prediction History")

    history = get_history()

    if history.empty:

        st.info("No previous predictions found.")

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", len(history))

        col2.metric(
            "Different Crops",
            history["crop"].nunique()
        )

        col3.metric(
            "Average Probability",
            f"{history['confidence'].mean():.2f}%"
        )

        st.markdown("---")

        search = st.text_input("🔍 Search previous crop")

        filtered = history.copy()

        if search:

            filtered = filtered[
                filtered["crop"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        filtered["Crop Name"] = filtered["crop"].apply(get_crop_name)

        st.dataframe(
            filtered[
                [
                    "id",
                    "Crop Name",
                    "confidence",
                    "date"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        csv = filtered.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            csv,
            "AgriSmart_Prediction_History.csv",
            "text/csv"
        )

        st.markdown("---")

        st.subheader("📊 Crop Recommendation Distribution")

        counts = (
            history["crop"].apply(get_crop_name)
            .value_counts()
            .reset_index()
        )

        counts.columns = ["Crop", "Predictions"]

        fig = px.pie(
            counts,
            names="Crop",
            values="Predictions",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set3
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("---")

        st.subheader("Delete History")

        selected_id = st.selectbox(
            "Select record ID",
            filtered["id"].tolist()
        )

        if st.button("Delete Selected Record"):

            with sqlite3.connect(DB_PATH) as conn:

                conn.execute(
                    "DELETE FROM history WHERE id = ?",
                    (int(selected_id),)
                )

            st.success("History record deleted.")

            st.rerun()


# =====================================================
# 11. MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.title("📊 Machine Learning Model Comparison")

    if RESULT_PATH.exists():

        results = pd.read_csv(RESULT_PATH)

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        required_columns = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        if all(column in results.columns for column in required_columns):

            chart = px.bar(
                results,
                x="Model",
                y=[
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1 Score"
                ],
                barmode="group",
                color_discrete_sequence=px.colors.qualitative.Set2,
                title="Algorithm Performance Comparison"
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

            best = results.loc[
                results["Accuracy"].idxmax()
            ]

            st.success(
                f"Best Model: {best['Model']} | "
                f"Accuracy: {best['Accuracy']:.4f}"
            )

        else:

            st.warning(
                "Your CSV must contain Model, Accuracy, "
                "Precision, Recall and F1 Score columns."
            )

    else:

        st.warning(
            "Model comparison file not found. "
            "Train models in Jupyter Notebook first."
        )


# =====================================================
# 12. FOOTER
# =====================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "🌱 AgriSmart AI | Panjeera, Kotli AJK"
)

st.sidebar.caption(
    "Smart Agriculture using Machine Learning"
)

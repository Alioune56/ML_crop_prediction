import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# Configuration de la page
st.set_page_config(
    page_title="🌾 Crop Prediction",
    page_icon="🌾",
    layout="centered"
)

# Style CSS
st.markdown("""
<style>
    .main { background-color: #f8faf5; }
    .title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #2d6a4f;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #74c69d;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-box {
        background-color: #d8f3dc;
        border-left: 6px solid #2d6a4f;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        margin-top: 1.5rem;
    }
    .result-title {
        font-size: 1rem;
        color: #2d6a4f;
        font-weight: 600;
    }
    .result-culture {
        font-size: 2rem;
        font-weight: 800;
        color: #1b4332;
        text-transform: capitalize;
    }
    .result-proba {
        font-size: 0.9rem;
        color: #52b788;
        margin-top: 0.3rem;
    }
    .stButton > button {
        background-color: #2d6a4f;
        color: white;
        font-weight: 700;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        width: 100%;
        border: none;
        font-size: 1rem;
    }
    .stButton > button:hover {
        background-color: #1b4332;
    }
</style>
""", unsafe_allow_html=True)

# Charger les modèles
@st.cache_resource
def load_models():
    BASE_DIR = Path(__file__).resolve().parent
    rf           = joblib.load(BASE_DIR / 'models' / 'best_model_rf.pkl')
    lb           = joblib.load(BASE_DIR / 'models' / 'label_encoder.pkl')
    preprocessor = joblib.load(BASE_DIR / 'models' / 'onehotencoder_rf_dt.pkl')
    return rf, lb, preprocessor

rf, lb, preprocessor = load_models()

# Fonction de prédiction
def predire(temperature, humidity, ph, water_availability, season):
    df = pd.DataFrame([{
        'temperature'       : temperature,
        'humidity'          : humidity,
        'ph'                : ph,
        'water availability': water_availability,
        'season'            : season
    }])
    df_processed = preprocessor.transform(df)
    prediction   = rf.predict(df_processed)
    proba        = rf.predict_proba(df_processed).max()
    culture      = lb.inverse_transform(prediction)[0]
    return culture, round(float(proba) * 100, 2)

# Interface
st.markdown('<div class="title">🌾 Crop Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Entrez les conditions de votre sol pour obtenir une recommandation de culture</div>', unsafe_allow_html=True)

st.divider()

# Formulaire
col1, col2 = st.columns(2)

with col1:
    temperature = st.number_input(
        "🌡️ Température (°C)",
        min_value=0.0,
        max_value=50.0,
        value=24.5,
        step=0.1
    )
    ph = st.number_input(
        "🧪 pH du sol",
        min_value=0.0,
        max_value=14.0,
        value=6.5,
        step=0.1
    )
    season = st.selectbox(
        "🗓️ Saison",
        options=['rainy', 'spring', 'summer', 'winter'],
        index=0
    )

with col2:
    humidity = st.number_input(
        "💧 Humidité (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0,
        step=0.1
    )
    water_availability = st.number_input(
        "🚿 Disponibilité de l'eau (mm)",
        min_value=0.0,
        max_value=400.0,
        value=200.0,
        step=0.1
    )

st.divider()

# Bouton de prédiction
if st.button("🔍 Prédire la culture"):
    with st.spinner("Analyse en cours..."):
        try:
            culture, proba = predire(
                temperature,
                humidity,
                ph,
                water_availability,
                season
            )
            st.markdown(f"""
            <div class="result-box">
                <div class="result-title">✅ Culture recommandée</div>
                <div class="result-culture">🌱 {culture}</div>
                <div class="result-proba">Probabilité : <strong>{proba}%</strong></div>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Erreur : {e}")


st.divider()

st.text('Projet Data Science - Random Forest Classifier - Accuracy de 98%')
st.text('Outil Educatif - Remplacant pas l\'avis d\'un agronome')

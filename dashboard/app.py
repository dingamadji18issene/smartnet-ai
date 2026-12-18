import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="SmartNet AI — Diagnostic Réseau",
    page_icon="📡",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "random_forest.pkl"
DATA_PATH = ROOT / "data" / "network_data.csv"
METRICS_PATH = ROOT / "results" / "metrics.json"
CM_PATH = ROOT / "results" / "confusion_matrix.png"

FEATURE_COLS = [
    "latency_ms",
    "jitter_ms",
    "packet_loss_pct",
    "bandwidth_mbps",
    "cpu_load_pct",
    "retransmissions",
]

PRESETS = {
    "Normal": (22.0, 3.0, 0.3, 750.0, 35.0, 2),
    "High Latency": (185.0, 38.0, 1.5, 320.0, 72.0, 18),
    "Packet Loss": (75.0, 22.0, 12.0, 210.0, 60.0, 65),
    "Network Failure": (950.0, 140.0, 85.0, 5.0, 92.0, 220),
}

@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)

st.title("📡 SmartNet AI — Supervision & Diagnostic Réseau")
st.caption("Prototype académique (données simulées) — Classification Random Forest")

artifact = load_artifact()
if artifact is None:
    st.error("Modèle introuvable (models/random_forest.pkl). Lance d'abord python src/train_model.py.")
    st.stop()

model = artifact["model"]
features = artifact.get("features", FEATURE_COLS)

# Métriques globales
col1, col2, col3, col4 = st.columns(4)
metrics = artifact.get("metrics", {})
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
col2.metric("Precision (weighted)", f"{metrics.get('precision_weighted', 0):.4f}")
col3.metric("Recall (weighted)", f"{metrics.get('recall_weighted', 0):.4f}")
col4.metric("F1-score (weighted)", f"{metrics.get('f1_weighted', 0):.4f}")

tab_sim, tab_eval, tab_batch = st.tabs(["🎛️ Simulateur temps réel", "📊 Évaluation & Données", "📁 Prédiction CSV"])

with tab_sim:
    preset_name = st.selectbox("Profil de test rapide", ["Personnalisé"] + list(PRESETS.keys()))
    defaults = PRESETS.get(preset_name, (25.0, 4.0, 0.5, 700.0, 40.0, 3))

    c1, c2, c3 = st.columns(3)
    latency = c1.slider("Latence (ms)", 1.0, 1500.0, float(defaults[0]))
    jitter = c2.slider("Jitter (ms)", 0.1, 300.0, float(defaults[1]))
    loss = c3.slider("Perte de paquets (%)", 0.0, 100.0, float(defaults[2]))

    c4, c5, c6 = st.columns(3)
    bw = c4.slider("Bande passante (Mbps)", 0.0, 1000.0, float(defaults[3]))
    cpu = c5.slider("Charge CPU (%)", 0.0, 100.0, float(defaults[4]))
    retrans = c6.number_input("Retransmissions TCP", min_value=0, max_value=1000, value=int(defaults[5]))

    sample = pd.DataFrame([{
        "latency_ms": latency,
        "jitter_ms": jitter,
        "packet_loss_pct": loss,
        "bandwidth_mbps": bw,
        "cpu_load_pct": cpu,
        "retransmissions": retrans,
    }])[features]

    pred = model.predict(sample)[0]
    probs = model.predict_proba(sample)[0]
    prob_df = pd.DataFrame({"Classe": model.classes_, "Probabilité": probs}).sort_values("Probabilité", ascending=False)

    st.subheader(f"Diagnostic prédit : {pred}")
    fig = px.bar(prob_df, x="Classe", y="Probabilité", range_y=[0, 1], title="Probabilités par classe")
    st.plotly_chart(fig, width="stretch")

with tab_eval:
    left, right = st.columns(2)
    with left:
        if CM_PATH.exists():
            st.image(str(CM_PATH), caption="Matrice de confusion", width="stretch")
        else:
            st.info("Matrice de confusion non trouvée.")

    with right:
        imp_df = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=True)
        fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title="Importance des variables")
        st.plotly_chart(fig_imp, width="stretch")

    df = load_dataset()
    if df is not None:
        st.subheader("Aperçu du dataset (données simulées)")
        st.dataframe(df.head(50), width="stretch")

with tab_batch:
    uploaded = st.file_uploader("Importer un CSV contenant les colonnes métriques", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in features if c not in batch_df.columns]
        if missing:
            st.error(f"Colonnes manquantes : {missing}")
        else:
            batch_df["prediction"] = model.predict(batch_df[features])
            st.dataframe(batch_df.head(100), width="stretch")
            st.download_button(
                "Télécharger les prédictions (CSV)",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="smartnet_predictions.csv",
                mime="text/csv",
            )


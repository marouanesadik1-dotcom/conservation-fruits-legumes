import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Configuration de la page
st.set_page_config(
    page_title="Prédiction de Conservation",
    page_icon="🍅",
    layout="wide"
)

st.title("🍅 Prédiction de la durée de conservation (Fruits & Légumes)")
st.markdown("Application basée sur l'intelligence artificielle (**Random Forest**) pour estimer la durée de vie restante et la classe de qualité d'un lot.")

# Chargement des données et entraînement des modèles
@st.cache_resource
def load_and_train():
    df = pd.read_csv("dataset_conservation_fruits_legumes.csv")
    features = [
        "produit", "saison", "stade_maturite", "emballage", "ethylene_present",
        "temperature_transport_C", "duree_transport_h",
        "temperature_stockage_C", "humidite_relative_pct", "duree_stockage_j",
        "nb_ruptures_froid", "duree_ruptures_h"
    ]
    cat_cols = ["produit", "saison", "emballage"]
    num_cols = [c for c in features if c not in cat_cols]

    # Prétraitement avec gestion des valeurs manquantes (SimpleImputer)
    preprocessor = ColumnTransformer([
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols),
        ("num", SimpleImputer(strategy="median"), num_cols)
    ])

    reg = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    clf = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    X = df[features]
    reg.fit(X, df["duree_restante_j"])
    clf.fit(X, df["classe_qualite"])
    return reg, clf, df

try:
    reg, clf, df = load_and_train()
except FileNotFoundError:
    st.error("⚠️ Fichier introuvable : assurez-vous que 'dataset_conservation_fruits_legumes.csv' est bien dans le dossier projet_ia.")
    st.stop()

# Barre latérale (Formulaire de saisie)
st.sidebar.header("📋 Caractéristiques du lot")

produit = st.sidebar.selectbox(
    "Produit",
    ["tomate", "fraise", "clementine", "poivron", "avocat"]
)
saison = st.sidebar.selectbox(
    "Saison",
    ["hiver", "printemps", "ete", "automne"]
)
stade_maturite = st.sidebar.slider("Stade de maturité (1 = vert, 5 = très mûr)", 1, 5, 3)
emballage = st.sidebar.selectbox(
    "Type d'emballage",
    ["carton_standard", "vrac_caisse", "film_MAP"]
)
ethylene_present = st.sidebar.selectbox(
    "Présence d'éthylène",
    [0, 1],
    format_func=lambda x: "Oui" if x == 1 else "Non"
)

st.sidebar.subheader("🚚 Transport")
temperature_transport_C = st.sidebar.number_input("Température de transport (°C)", -5.0, 40.0, 10.0)
duree_transport_h = st.sidebar.number_input("Durée du transport (heures)", 0.0, 100.0, 12.0)

st.sidebar.subheader("🏬 Stockage")
temperature_stockage_C = st.sidebar.number_input("Température de stockage (°C)", -5.0, 40.0, 8.0)
humidite_relative_pct = st.sidebar.slider("Humidité relative (%)", 30.0, 100.0, 85.0)
duree_stockage_j = st.sidebar.number_input("Durée déjà stockée (jours)", 0.0, 30.0, 2.0)

st.sidebar.subheader("❄️ Chaîne du froid")
nb_ruptures_froid = st.sidebar.number_input("Nombre de ruptures de froid", 0, 10, 0)
duree_ruptures_h = st.sidebar.number_input("Durée totale des ruptures (heures)", 0.0, 48.0, 0.0)

# Bouton de prédiction
if st.button("🔮 Lancer la prédiction", type="primary"):
    input_df = pd.DataFrame([{
        "produit": produit,
        "saison": saison,
        "stade_maturite": stade_maturite,
        "emballage": emballage,
        "ethylene_present": ethylene_present,
        "temperature_transport_C": temperature_transport_C,
        "duree_transport_h": duree_transport_h,
        "temperature_stockage_C": temperature_stockage_C,
        "humidite_relative_pct": humidite_relative_pct,
        "duree_stockage_j": duree_stockage_j,
        "nb_ruptures_froid": nb_ruptures_froid,
        "duree_ruptures_h": duree_ruptures_h
    }])

    jours_restants = max(0.0, round(reg.predict(input_df)[0], 1))
    classe = clf.predict(input_df)[0]

    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="⏳ Durée de conservation restante", value=f"{jours_restants} jours")
    with col2:
        if classe == "Frais":
            st.success("✅ **Classe de qualité : Frais** — Produit en excellent état.")
        elif classe == "A_ecouler":
            st.warning("⚠️ **Classe de qualité : À écouler** — À vendre rapidement.")
        else:
            st.error("🚨 **Classe de qualité : Risque de perte** — Intervention urgente recommandée.")

# Aperçu des données du projet
with st.expander("📊 Aperçu du jeu de données (3000 lots)"):
    st.dataframe(df.head(10))
    st.write(f"**Nombre total de lots :** {len(df)} | **Valeurs manquantes gérées automatiquement par médiane / mode.**")
    
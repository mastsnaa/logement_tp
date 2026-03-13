import streamlit as st
import requests
import os
# Lire l'URL de l'API à partir d'une variable d'environnement avec un fallback pour le mode local
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

surface = st.number_input("Surface (m²)", min_value=5.0, max_value=500.0, step=1.0)
pieces = st.number_input("Nombre de pièces", min_value=1, max_value=10, step=1)
distance_centre = st.number_input("Distance du centre-ville (km)", min_value=0.0, max_value=50.0, step=0.1)
etage = st.number_input("Étage", min_value=0, max_value=50, step=1)
annee_construction = st.number_input("Année de construction", min_value=1900, max_value=2030, step=1)


if st.button(" Prédire le prix"):
    data = {
        "surface": surface,
        "pieces": pieces,
        "distance_centre": distance_centre,
        "etage": etage,
        "annee_construction": annee_construction
    }

    try:
        response = requests.post(API_URL, json=data)
        prediction = response.json()["prediction"]

        st.success(f"💰 Prix estimé : **{prediction:.2f} €**")

    except Exception as e:
        st.error("Erreur : impossible de contacter l’API.")
        st.error(e)

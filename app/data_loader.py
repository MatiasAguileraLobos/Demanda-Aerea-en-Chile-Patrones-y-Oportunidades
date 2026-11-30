from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "trafico_historico.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "trafico_limpio.csv"
ROUTE_MONTH_PATH = PROJECT_ROOT / "data" / "processed" / "ruta_mes.csv"
TRAIN_PATH = PROJECT_ROOT / "data" / "splits" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "splits" / "test.csv"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor_v1.joblib"
GRADIENT_BOOSTING_PATH = PROJECT_ROOT / "models" / "gradient_boosting_v1.joblib"


@st.cache_data
def load_raw_data() -> pd.DataFrame:
    """Carga el CSV original sin modificar su contenido."""
    return pd.read_csv(RAW_DATA_PATH, sep=";")


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    """Carga el dataset preparado para los análisis principales."""
    return pd.read_csv(CLEAN_DATA_PATH, sep=";")


@st.cache_data(show_spinner=False)
def load_route_month() -> pd.DataFrame:
    """Carga los totales mensuales observados por ruta direccional."""
    data = pd.read_csv(ROUTE_MONTH_PATH, sep=";")
    if "Fecha" in data.columns:
        data["Fecha"] = pd.to_datetime(data["Fecha"], errors="coerce")
    return data


@st.cache_data(show_spinner=False)
def load_modeling_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga las filas originales de entrenamiento y prueba, sin matrices OHE."""
    train = pd.read_csv(TRAIN_PATH, sep=";")
    test = pd.read_csv(TEST_PATH, sep=";")
    for data in (train, test):
        data["Año"] = pd.to_numeric(data["Año"], errors="raise").astype(int)
        data["Mes"] = pd.to_numeric(data["Mes"], errors="raise").astype(int)
        for column in ["PASAJEROS", "PASAJEROS_LAG_1", "PASAJEROS_LAG_12"]:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    return train, test


@st.cache_resource(show_spinner="Cargando modelo y preprocesador guardados…")
def load_saved_model_assets():
    """Carga el modelo final y el preprocesador sin ejecutar fit()."""
    if not PREPROCESSOR_PATH.exists() or not GRADIENT_BOOSTING_PATH.exists():
        raise FileNotFoundError(
            "Se requieren models/preprocessor_v1.joblib y "
            "models/gradient_boosting_v1.joblib."
        )
    return joblib.load(PREPROCESSOR_PATH), joblib.load(GRADIENT_BOOSTING_PATH)

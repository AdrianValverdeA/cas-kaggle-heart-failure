"""Preprocesado del dataset Heart Failure Prediction.

Todo lo que se aprende de los datos (medianas, escalado, categorías) se ajusta
dentro de un Pipeline de scikit-learn, de modo que en validación cruzada y en
test solo se usa información del conjunto de entrenamiento.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TEST_SIZE = 0.2
TARGET = "HeartDisease"

NUMERIC = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY = ["FastingBS"]
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
# Columnas en las que un 0 no es fisiológicamente posible -> valor perdido.
ZERO_AS_MISSING = ["RestingBP", "Cholesterol"]

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "heart.csv"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Lee el CSV original sin modificarlo."""
    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    """Partición train/test estratificada y con semilla fija.

    Se hace ANTES de ajustar nada. El test solo se usa al final.
    """
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Convierte los ceros imposibles (colesterol, presión) en NaN.

    Es una transformación sin estado (no aprende nada de los datos), pero se
    deja dentro del Pipeline para que el modelo final funcione con datos crudos.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        cols = self.columns if self.columns is not None else ZERO_AS_MISSING
        for c in cols:
            X[c] = X[c].replace(0, np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_preprocessor(scale: bool = True) -> Pipeline:
    """Pipeline de preprocesado.

    - Numéricas: ceros imposibles -> NaN, imputación por la mediana de train y
      un indicador binario de "valor perdido" (el hecho de faltar es informativo).
    - Categóricas: one-hot (categorías aprendidas solo en train).
    - FastingBS ya es 0/1: pasa tal cual.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(num_steps)
    categorical = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)

    columns = ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("cat", categorical, CATEGORICAL),
            ("bin", "passthrough", BINARY),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("zeros", ZeroToNaN(ZERO_AS_MISSING)), ("columns", columns)])


def make_pipeline(model, scale: bool = True) -> Pipeline:
    """Preprocesado + modelo en un único estimador."""
    return Pipeline([("prep", build_preprocessor(scale=scale)), ("model", model)])

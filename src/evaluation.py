"""Funciones de evaluación reutilizadas en los notebooks."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Colores fijos para las dos clases en todas las figuras.
COLORS = {0: "#4C72B0", 1: "#C44E52"}
LABELS = {0: "Sin enfermedad (0)", 1: "Enfermedad (1)"}


def positive_scores(estimator, X):
    """Probabilidad de la clase positiva."""
    return estimator.predict_proba(X)[:, 1]


def compute_metrics(y_true, proba, threshold=0.5) -> dict:
    """Métricas de clasificación binaria para un umbral dado."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Recall (sensibilidad)": recall_score(y_true, y_pred, zero_division=0),
        "Especificidad": tn / (tn + fp) if (tn + fp) else np.nan,
        "Precision (VPP)": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": len(y_true),
    }


def metrics_by_group(y_true, proba, groups, threshold=0.5) -> pd.DataFrame:
    """Métricas calculadas por separado para cada valor de `groups`."""
    y_true = pd.Series(np.asarray(y_true))
    proba = pd.Series(np.asarray(proba))
    groups = pd.Series(np.asarray(groups))
    rows = {}
    for g in groups.dropna().unique():
        m = (groups == g).values
        rows[g] = compute_metrics(y_true[m], proba[m], threshold)
        rows[g]["% positivos"] = y_true[m].mean()
    return pd.DataFrame(rows).T

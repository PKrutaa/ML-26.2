"""Critério de seleção compartilhado. A escolha usa exclusivamente validação."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def dividir():
    d = pd.read_csv("dados/processados/2022.csv.gz")
    return train_test_split(
        d.drop(columns="classe"),
        (d.classe > 10).astype(int),
        test_size=0.2,
        random_state=42,
        stratify=d.classe,
    )


def escala():
    # A mediana equivale à moda nos indicadores binários com maioria definida.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def limiar(y, prob):
    precisao, recall, t = precision_recall_curve(y, prob)
    f = 2 * precisao * recall / (precisao + recall + 1e-15)
    return float(t[np.argmax(f[:-1])])


def metricas(y, prob, corte):
    pred = np.asarray(prob) >= corte
    vn, fp, fn, vp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "limiar": corte,
        "acuracia": accuracy_score(y, pred),
        "precisao": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "AP": average_precision_score(y, prob),
        "VN": vn,
        "FP": fp,
        "FN": fn,
        "VP": vp,
    }

"""Rotinas numéricas compartilhadas com o notebook de apresentação."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from src.amostra import transformar


def divisao(d, ultimo=2024):
    """Usa os mesmos índices do experimento revisado de três anos."""
    recente = d.loc[d.ano.eq(ultimo)]
    ajuste, reserva = train_test_split(
        recente.index, test_size=0.30, stratify=recente.classe, random_state=42
    )
    parada, corte = train_test_split(
        reserva, test_size=0.5, stratify=d.loc[reserva, "classe"], random_state=42
    )
    return np.r_[d.index[d.ano < ultimo], ajuste], parada, corte


def dobra(d, treino, validacao, alphas):
    """Imputa dentro da dobra. Os agregados históricos já vêm do ano anterior."""
    a, b = d.iloc[treino], d.iloc[validacao]
    assert set(a.grupo).isdisjoint(b.grupo)
    med = a[["idade", "dias"]].median()
    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(transformar(a, med))
    V = imp.transform(transformar(b, med))
    y, z = a.classe.gt(10), b.classe.gt(10)
    pontos = []
    for alpha in alphas:
        m = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42).fit(X, y)
        ap = average_precision_score(z, m.predict_proba(V)[:, 1])
        pontos.append([alpha, ap, m.get_n_leaves(), len(b), int(z.sum())])
    return pd.DataFrame(pontos, columns=["alpha", "ap", "folhas", "n", "positivos"])

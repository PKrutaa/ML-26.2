"""Treino por lotes com proporções fixas, sem sintetizar fichas clínicas."""

from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from src.avaliacao import escala, limiar, metricas
from src.contexto import matriz


def lotes(y, modo, rng, tamanho=512):
    # Mesmo orçamento de atualizações para todas as variantes.
    n = len(y) // tamanho
    if modo in ("natural", "pesos"):
        return rng.permutation(len(y))[: n * tamanho]
    k = int(modo)

    # Percorre todo o grupo em ordem aleatória antes de repetir um registro.
    def ciclos(valor, por_lote):
        ids = np.flatnonzero(y == valor)
        total = n * por_lote
        ordem = np.concatenate(
            [rng.permutation(ids) for _ in range((total + len(ids) - 1) // len(ids))]
        )
        return ordem[:total].reshape(n, por_lote)

    return np.column_stack([ciclos(1, k), ciclos(0, tamanho - k)]).ravel()


def carregar(ano, regiao="NE"):
    return pd.read_pickle(f"dados/processados/{regiao}{ano}.pkl")


def ajustar(grupo, modo, seed, alvo=10):
    d = carregar(2023)
    v = carregar(2024)
    a, b = train_test_split(d.index, test_size=0.2, stratify=d.classe, random_state=42)
    x = matriz(d, grupo)
    y = (d.classe.to_numpy() > alvo).astype(int)
    z = (v.classe.to_numpy() > alvo).astype(int)
    pre = escala().fit(x.loc[a])
    A, B = pre.transform(x.loc[a]), pre.transform(x.loc[b])
    assert 10 * ((A.shape[1] + 2) * 16 + 1) <= len(A)
    pesos = np.ones(len(a))
    if modo == "pesos":
        pesos = np.where(y[a] == 1, 0.5 / y[a].mean(), 0.5 / (1 - y[a].mean()))
    rede = MLPClassifier(
        hidden_layer_sizes=(16,),
        batch_size=512,
        shuffle=False,
        alpha=0.01,
        learning_rate_init=0.003,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    melhor = -1
    with threadpool_limits(limits=1):
        for ep in range(1, 41):
            i = lotes(y[a], modo, rng)
            rede.partial_fit(A[i], y[a][i], classes=[0, 1], sample_weight=pesos[i])
            ap = average_precision_score(y[b], rede.predict_proba(B)[:, 1])
            if ap > melhor:
                melhor, epoca, m = ap, ep, deepcopy(rede)
            elif ep - epoca >= 6:
                break
        p = m.predict_proba(pre.transform(matriz(v, grupo)))[:, 1]
    corte = limiar(z, p)
    if seed == 42:
        joblib.dump((pre, m), Path(f"resultados/lote_{grupo}_{modo}_{alvo}.joblib"))
    return dict(
        grupo=grupo,
        modo=modo,
        seed=seed,
        alvo=alvo,
        p=A.shape[1],
        epoca=epoca,
        **metricas(z, p, corte),
    )

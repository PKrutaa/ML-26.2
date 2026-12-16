"""Experimentos adicionais. A seleção só lê a divisão de 2022."""

import copy

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from src.avaliacao import dividir, escala, limiar, metricas


def preparar(d):
    X, V, y, z = dividir()
    # A ampliação acrescenta colunas sem trocar a população do primeiro estudo.
    assert d[X.columns].equals(pd.concat([X, V]).sort_index())
    assert (d.classe > 10).astype(int).equals(pd.concat([y, z]).sort_index())
    return X.index, V.index, y.to_numpy(), z.to_numpy()


def atributos(d, grupo):
    x = d.drop(columns=["classe", "dias", "LEUCOPENIA", "LACO"]).copy()
    if grupo in ("dias", "completo", "curvas"):
        x["log_dias"] = np.log1p(d.dias)
    if grupo in ("exames", "completo", "curvas"):
        x[["LEUCOPENIA", "LACO"]] = d[["LEUCOPENIA", "LACO"]]
    if grupo in ("leuco", "laco"):
        chave = "LEUCOPENIA" if grupo == "leuco" else "LACO"
        x[chave] = d[chave]
    if grupo == "curvas":
        # Idade e intervalo em faixas permitem efeitos não lineares em rede pequena.
        for k in (5, 12, 18, 60):
            x[f"idade_{k}"] = (d.idade < k).astype(int)
        for k in (2, 4, 7):
            x[f"dia_{k}"] = (d.dias >= k).astype(int)
    return x


def treinar(d, partes, grupo, modo, h=16, semente=42, peso_sem=1.0):
    a, b, y, z = partes
    X = atributos(d, grupo)
    pre = escala().fit(X.loc[a])
    A, B = [pre.transform(X.loc[i]) for i in (a, b)]
    rng = np.random.default_rng(semente)
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    razao = len(neg) / len(pos)
    peso = {"raiz": np.sqrt(razao), "balanceado": razao}.get(modo, 1.0)
    rede = MLPClassifier(
        hidden_layer_sizes=(h,),
        batch_size=512,
        random_state=semente,
        alpha=0.01,
        learning_rate_init=0.003,
    )
    melhor = -1
    historico = []
    with threadpool_limits(limits=1):
        for epoca in range(1, 31):
            idx = np.arange(len(y))
            if modo == "sub":
                idx = np.r_[pos, rng.choice(neg, len(pos) * 5, replace=False)]
            if modo == "super":
                idx = np.r_[neg, rng.choice(pos, len(neg) // 5, replace=True)]
            assert len(idx) >= 10 * ((A.shape[1] + 2) * h + 1)
            pesos = np.where(y[idx] == 1, peso, 1.0)
            # Peso adicional somente nos positivos sem leucopenia do ajuste.
            if peso_sem != 1:
                sem = d.loc[a, "LEUCOPENIA"].eq(0).to_numpy()[idx]
                pesos[(y[idx] == 1) & sem] *= peso_sem
            rede.partial_fit(
                A[idx], y[idx], classes=[0, 1], sample_weight=pesos / pesos.mean()
            )
            prob = rede.predict_proba(B)[:, 1]
            ap = average_precision_score(z, prob)
            historico.append((epoca, rede.loss_, ap))
            if ap > melhor:
                melhor, quando, modelo = ap, epoca, copy.deepcopy(rede)
            elif epoca - quando >= 5:
                break
    prob = modelo.predict_proba(B)[:, 1]
    t = limiar(z, prob)
    resumo = dict(
        grupo=grupo,
        modo=modo,
        h=h,
        semente=semente,
        p=A.shape[1],
        epoca=quando,
        **metricas(z, prob, t),
    )
    return resumo, (pre, modelo), historico


def plano():
    # O primeiro bloco isola o efeito de reamostrar ou reponderar os 21 campos.
    for modo in ["natural", "raiz", "balanceado", "sub", "super"]:
        yield "base", modo, 16, 42
    for grupo in ["dias", "exames", "leuco", "laco"]:
        yield grupo, "natural", 16, 42
    # Repetir as finalistas com outras sementes, sem escolher a melhor semente.
    for grupo in ["completo", "curvas"]:
        for modo, h in [("natural", 16), ("raiz", 16), ("natural", 32), ("super", 16)]:
            for s in [42, 73, 101]:
                yield grupo, modo, h, s


def executar(config):
    from pathlib import Path

    import joblib

    d = pd.read_csv("dados/processados/ampliado.csv.gz")
    r, modelo, curva = treinar(d, preparar(d), *config)
    if config[-1] == 42:
        joblib.dump(
            modelo, Path("resultados") / ("_".join(map(str, config)) + ".joblib")
        )
    return r, curva

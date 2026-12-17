"""Reajuste com três anos de dados antes do teste externo."""

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.avaliacao import escala, limiar, metricas
from src.otimizar import R, aprender, inferir
from src.painel import ler, matriz


def atualizar(bloco, gamma, seed, *, amostra=None):
    d = ler(2022, 2023, 2024)
    ultimo = d[d.ano == 2024]
    ajuste, resto = train_test_split(
        ultimo.index, test_size=0.30, stratify=ultimo.classe, random_state=42
    )
    b, c = train_test_split(
        resto, test_size=0.5, stratify=d.classe.loc[resto], random_state=42
    )
    a = np.r_[d.index[d.ano < 2024], ajuste]
    tipo = "32"
    if amostra is not None:
        from src.amostra import sortear, transformar

        assert bloco == "mes"
        a = sortear(d, a, amostra, seed)
        medianas = d.loc[a, ["idade", "dias"]].median()
        X = transformar(d, medianas)
        if amostra == "equilibrada":
            tipo = "natural"
    else:
        X = matriz(d, bloco)
    assert 10 * ((X.shape[1] + 2) * 16 + 1) <= len(a)
    y = d.classe.gt(10).to_numpy().astype(int)
    pre = escala().fit(X.loc[a])
    A, B = pre.transform(X.loc[a]), pre.transform(X.loc[b])
    with threadpool_limits(limits=1):
        param, hist, epoca = aprender(
            A, y[a], B, y[b], seed, gamma, tipo, len(a) // 512
        )
        p = inferir(pre.transform(X.loc[c]), param)
        t = limiar(y[c], p)
        fit = metricas(y[a], inferir(A, param), t)
    nome = f"3_{bloco}_32_{gamma}_0"
    if amostra is not None:
        nome = f"corrigida_{amostra}_{gamma}"
        if seed == 42:
            joblib.dump((pre, param, medianas, hist), R / f"{nome}.joblib")
    elif seed == 42:
        joblib.dump((pre, param, bloco, hist), R / f"final_{nome}.joblib")
    return {
        "nome": nome,
        "seed": seed,
        "n_ajuste": len(a),
        "parada": len(b),
        "corte": len(c),
        "epoca": epoca,
        "Ein": 1 - fit["acuracia"],
        **metricas(y[c], p, t),
    }


def avaliar(d, selecao):
    # Os limiares são os definidos em 2024. Não otimizamos no teste.
    from src.contexto import matriz as matriz_anterior

    alvo = d.classe.gt(10).to_numpy().astype(int)
    grave = d.classe.eq(12).to_numpy()
    saida = []

    def adicionar(nome, p, t):
        saida.append(
            {
                "nome": nome,
                "N": len(alvo),
                "graves": grave.sum(),
                "detectados_graves": (p[grave] >= t).sum(),
                **metricas(alvo, p, t),
            }
        )

    pre, ant = joblib.load(R / "lote_unidade_32_10.joblib")
    t = (
        pd.read_csv(R / "grade_lotes.csv", float_precision="round_trip")
        .query("grupo=='unidade' and modo=='32' and seed==42")
        .iloc[0]
        .limiar
    )
    adicionar(
        "anterior",
        ant.predict_proba(pre.transform(matriz_anterior(d, "unidade")))[:, 1],
        t,
    )
    for r in selecao.itertuples():
        pre, param, bloco, _ = joblib.load(R / f"final_{r.nome}.joblib")
        adicionar(r.nome, inferir(pre.transform(matriz(d, bloco)), param), r.limiar)
    return pd.DataFrame(saida)

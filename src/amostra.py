"""Amostras exclusivas do ajuste e auditoria das transformações."""

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.avaliacao import escala, limiar, metricas
from src.otimizar import aprender, inferir, separar
from src.painel import ler, matriz


def sortear(d, idx, modo, seed):
    if modo == "equilibrada":
        rng = np.random.default_rng(seed)
        pos = idx[d.loc[idx, "classe"].to_numpy() > 10]
        neg = idx[d.loc[idx, "classe"].to_numpy() == 10]
        return rng.permutation(np.r_[pos, rng.choice(neg, len(pos), replace=False)])
    if modo == "100":
        return idx
    frac = 0.25 if modo == "simples" else int(modo) / 100
    estratos = None if modo == "simples" else d.loc[idx, "classe"]
    amostra, _ = train_test_split(
        idx, train_size=frac, stratify=estratos, random_state=seed
    )
    return amostra


def transformar(d, medianas):
    # Antes das faixas, preencher os campos que dão origem a essas faixas.
    x = d.copy()
    x[["idade", "dias"]] = x[["idade", "dias"]].fillna(medianas)
    return matriz(x, "mes")


def experimento(modo, seed):
    d = ler(2022, 2023)
    v = ler(2024)
    a, b = separar(d)
    i = sortear(d, a, modo, seed)
    assert len(set(i)) == len(i) and not np.intersect1d(i, b).size
    med = d.loc[i, ["idade", "dias"]].median()
    X = transformar(d, med)
    y = d.classe.gt(10).to_numpy().astype(int)
    z = v.classe.gt(10).to_numpy().astype(int)
    pre = escala().fit(X.loc[i])
    A, B = pre.transform(X.loc[i]), pre.transform(X.loc[b])
    assert len(A) >= 10 * ((A.shape[1] + 2) * 16 + 1)
    assert np.isfinite(A).all() and np.isfinite(B).all()
    with threadpool_limits(limits=1):
        tipo = "natural" if modo == "equilibrada" else "32"
        param, _, ep = aprender(A, y[i], B, y[b], seed, 2, tipo, len(i) // 512)
        p = inferir(pre.transform(transformar(v, med)), param)
    corte = limiar(z, p)
    return {
        "amostra": modo,
        "seed": seed,
        "n": len(i),
        "positivos": y[i].sum(),
        "graves": d.loc[i, "classe"].eq(12).sum(),
        "epoca": ep,
        **metricas(z, p, corte),
    }

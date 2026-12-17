import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

from src.dados import SINTOMAS, CONDICOES
from src.variantes import entradas, UNIDADE, corte


def test_entradas():
    x = pd.DataFrame(0.0, index=[0], columns=SINTOMAS + CONDICOES + UNIDADE)
    x["idade"], x["log_dias"] = 50, 2
    x[["FEBRE", "VOMITO", "DIABETES"]] = 1
    novo = entradas(x, "Clínica sem unidade")
    assert not set(novo.columns).intersection(UNIDADE)
    assert novo.iloc[0, -4:].tolist() == [2, 1, 50, 4]
    assert entradas(x, "Base").equals(x)


def test_otimo_de_cada_criterio():
    y = np.array([0, 1, 0, 1, 0, 0, 1])
    p = np.array([0.1, 0.3, 0.4, 0.4, 0.5, 0.6, 0.8])
    for beta in (1, 2):

        def valor(t):
            return fbeta_score(y, p >= t, beta=beta)

        assert valor(corte(y, p, beta)) == max(map(valor, p))


def test_rodadas_completas_e_limiares_congelados():
    v = pd.concat(
        [
            pd.read_csv(f"resultados/aula/{nome}.csv")
            for nome in ("variantes", "unidade")
        ]
    )
    chaves = ["ano", "cenario", "modelo", "seed", "criterio"]
    assert len(v) == 192
    assert v.groupby("cenario").p.first().to_dict() == {
        "Base": 43,
        "Sem unidade": 38,
        "Clínica": 47,
        "Clínica sem unidade": 42,
        "Sem taxa": 42,
        "Sem volumes": 39,
    }
    assert v.groupby(chaves).fase.nunique().eq(2).all()
    for ano, n in [(2024, 244037), (2025, 70314)]:
        dados = v.query("ano==@ano and fase=='teste'")
        assert dados[["VP", "VN", "FP", "FN"]].sum(axis=1).eq(n).all()
    assert not v.duplicated(chaves + ["fase"]).any()
    assert v.groupby(chaves).limiar.nunique().eq(1).all()
    assert (v.graves <= v.total_graves).all()
    assert np.allclose(v.f2, 5 * v.VP / (5 * v.VP + 4 * v.FN + v.FP))
    base = v.query(
        "ano==2025 and fase=='teste' and cenario=='Base' and criterio=='F1' and seed==42"
    ).set_index("modelo")
    oficial = pd.read_csv("resultados/aula/teste.csv", index_col=0).rename(
        index={"CART podada": "CART"}
    )
    for col in ["VP", "VN", "FP", "FN", "limiar", "f1"]:
        assert np.allclose(base[col], oficial.loc[base.index, col])

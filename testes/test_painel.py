import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.avaliacao import escala
from src.otimizar import gradiente, separar, sintetizar
from src.painel import mensal, sorotipos


@pytest.mark.parametrize("gamma", [0, 1, 2])
def test_derivada_focal(gamma):
    logits = np.array([-5.0, -0.2, 1.0, 4.0])
    y = np.array([0, 1, 0, 1])

    def perda(x):
        p = expit((2 * y - 1) * x)
        return -((1 - p) ** gamma) * np.log(p)

    h = 1e-5
    np.testing.assert_allclose(
        gradiente(logits, y, gamma),
        (perda(logits + h) - perda(logits - h)) / (2 * h),
        atol=1e-8,
    )


def test_sem_mes_atual():
    d = pd.DataFrame(
        {"mes": [1, 2, 12], "ID_UNIDADE": ["a"] * 3, "ID_MUNICIP": ["a"] * 3}
    )
    idx = pd.MultiIndex.from_product([["a"], range(1, 13)])
    antes = {k: pd.Series(range(1, 13), index=idx) for k in d.columns[1:]}
    agora = {k: pd.Series(range(101, 113), index=idx) for k in d.columns[1:]}
    z = mensal(d, antes, agora)
    np.testing.assert_allclose(np.expm1(z.local_1), [12, 101, 111])
    np.testing.assert_allclose(np.expm1(z.municipal_3), [10, 11, 109])
    np.testing.assert_allclose(np.expm1(z.local_12), [1, 2, 12])


def test_tipagem_exclui_nao_encerrado():
    ant = pd.DataFrame(
        {
            "ID_MUNICIP": ["25", "25", "25"],
            "fechado": [True, True, False],
            "SOROTIPO": ["2", "0", "4"],
        }
    )
    z = sorotipos(ant, ant)
    assert z.cobertura.eq(0.5).all()
    np.testing.assert_allclose(z.filter(regex="^den").sum(axis=1), 1)


def test_validacao_apenas_no_ultimo_ano():
    d = pd.DataFrame({"ano": [2022] * 60 + [2023] * 60, "classe": [10, 11, 12] * 40})
    a, b = separar(d)
    assert set(a).isdisjoint(b)
    assert d.loc[b, "ano"].eq(2023).all()
    assert len(b) == 12


def test_smotenc_respeita_categorias():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "idade": rng.integers(0, 70, 120),
            "log_dias": np.log1p(rng.integers(1, 10, 120)),
            "sexo": rng.integers(2, size=120),
            "FEBRE": rng.integers(2, size=120),
        }
    )
    for k in [5, 12, 18, 60]:
        x[f"idade_{k}"] = (x.idade < k).astype(int)
    for k in [2, 4, 7]:
        x[f"dia_{k}"] = (x.log_dias >= np.log1p(k)).astype(int)
    pre = escala().fit(x)
    A = pre.transform(x)
    y = np.array([0] * 100 + [1] * 20)
    novo, classes = sintetizar(A, y, pre, list(x), 42, 0.5)
    np.testing.assert_array_equal(novo[:120], A)
    assert classes.sum() == 50
    bruto = pre[-1].inverse_transform(novo)
    np.testing.assert_allclose(bruto[:, 2:], np.round(bruto[:, 2:]), atol=1e-10)


def test_grade_e_grupos():
    grade = pd.read_csv("resultados/comparacao_6.csv")
    assert grade.groupby("nome").seed.nunique().eq(3).all()
    assert len(grade) == 36
    assert grade.n_val.eq(244037).all()
    assert ((grade.p + 2) * 16 + 1 <= grade.n_ajuste / 10).all()
    grupos = pd.read_csv("resultados/unidades_cv.csv")
    assert grupos.groupby("nome").fold.nunique().eq(5).all()
    assert grupos.groupby("nome").n_val.sum().eq(244037).all()


def test_cortes_externos():
    t = pd.read_csv("resultados/externo_6.csv")
    c = pd.read_csv("resultados/congelados.csv")
    assert set(t.regiao) == {"NE", "GO"}
    assert (t.VP + t.VN + t.FP + t.FN == t.N).all()
    assert t.groupby("regiao").N.nunique().eq(1).all()
    assert t.groupby("nome").regiao.nunique().eq(2).all()
    assert len(t) == 2 * (len(c) + 1)
    m = t.merge(c, on="nome")
    np.testing.assert_allclose(m.limiar_x, m.limiar_y)
    assert (t.detectados_graves <= t.graves).all()


def test_imputacao_antes_de_faixas():
    from src.amostra import sortear, transformar
    from src.painel import BASE, HIST, MES

    d = pd.DataFrame(0.0, index=range(4), columns=BASE + HIST + MES)
    d["classe"] = [10, 10, 10, 12]
    d["idade"] = [28, 29, 80, np.nan]
    x = transformar(d, d.loc[:2, ["idade", "dias"]].median())
    assert x.loc[3, "idade"] == 29 and x.loc[3, "idade_60"] == 1
    i = sortear(d, d.index.to_numpy(), "equilibrada", 42)
    assert len(np.unique(i)) == 2 and d.loc[i, "classe"].eq(12).sum() == 1


def test_escalas_e_amostras():
    r = pd.read_csv("resultados/preparo.csv")
    assert len(r) == 43 and r.ausentes_depois.sum() == 0
    assert np.allclose(r.media_padrao, 0, atol=1e-7)
    assert np.allclose(r.desvio_padrao, 1, atol=1e-7)
    amostras = pd.read_csv("resultados/amostras.csv")
    b = amostras[amostras.amostra == "equilibrada"]
    assert len(amostras) == 18 and (b.n == 2 * b.positivos).all()
    assert (amostras.VP + amostras.FN == 8718).all()

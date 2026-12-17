import numpy as np
import pytest

from src.otimizar import penalizar


@pytest.mark.parametrize("l1,l2", [(0, 0), (0.01, 0), (0, 0.03), (0.01, 0.03)])
def test_gradiente_por_diferencas_finitas(l1, l2):
    valores = [
        np.array([[1.0, -3.0], [0.0, 2.0]]),
        np.array([2.0, -1.0]),
        np.array([0.2, -0.4]),
        np.array([0.3]),
    ]
    grad = [np.ones_like(x) for x in valores]
    penalizar(grad, valores, l1, l2)

    def custo():
        return sum(
            l1 * np.abs(valores[j]).sum() + l2 * (valores[j] ** 2).sum() for j in (0, 2)
        )

    h = 1e-6
    for w, g in zip(valores, grad, strict=True):
        for i in np.ndindex(w.shape):
            original = w[i]
            w[i] = original + h
            maior = custo()
            w[i] = original - h
            menor = custo()
            w[i] = original
            assert g[i] == pytest.approx(1 + (maior - menor) / (2 * h), abs=1e-8)


def test_grade_e_controles():
    import pandas as pd
    from src.regularizacao import GRADE

    r = pd.read_csv("resultados/aula/regularizacao.csv")
    assert len(r) == 108
    assert set(r.penalidade) == set(GRADE)
    assert not r.duplicated(["ano", "cenario", "penalidade", "seed"]).any()
    assert r.groupby(["ano", "cenario", "penalidade"]).seed.nunique().eq(3).all()
    assert np.allclose(r.gap_f1, r.ajuste_f1 - r.teste_f1)
    assert np.allclose(r.gap_erro, r.Eout - r.Ein)
    for fase in ["ajuste", "validacao", "teste"]:
        vp, fp, vn, fn = [r[f"{fase}_{campo}"] for campo in ["VP", "FP", "VN", "FN"]]
        assert np.allclose(r[f"{fase}_f1"], 2 * vp / (2 * vp + fp + fn))
        if fase == "teste":
            assert np.all(vp + fp + vn + fn == np.where(r.ano == 2025, 70314, 244037))
    indices = ["ano", "cenario", "seed"]
    t = pd.read_csv("resultados/aula/tratamentos.csv")
    controles = (
        t.query("fase=='teste' and modelo=='MLP' and cenario in ['Base','Indicadores']")
        .set_index(indices)
        .sort_index()
    )
    ref = r[r.penalidade.eq("Sem penalidade")].set_index(indices).sort_index()
    assert controles.index.equals(ref.index)
    for campo in ["VP", "FP", "f1", "recall", "precisao"]:
        assert np.allclose(controles[campo], ref["teste_" + campo])
    assert np.allclose(controles.limiar, ref.limiar)

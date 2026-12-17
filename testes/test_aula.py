from pathlib import Path

import numpy as np
import pandas as pd

R = Path("resultados/aula")


def test_comparacao_na_mesma_populacao():
    for etapa, n, positivos in [
        ("ajuste", 418705, 10775),
        ("validacao", 36606, 1308),
        ("teste", 70314, 2428),
    ]:
        df = pd.read_csv(R / f"{etapa}.csv", index_col=0)
        assert set(df.index) == {"MLP", "CART inicial", "CART podada"}
        assert (df[["VN", "FP", "FN", "VP"]].sum(axis=1) == n).all()
        assert (df.VP + df.FN == positivos).all()
        assert np.allclose(df.f1, 2 * df.VP / (2 * df.VP + df.FP + df.FN))
        if etapa == "validacao":
            cortes = df.limiar
            assert df.f1.idxmax() == "CART podada"
        if etapa == "teste":
            assert cortes.equals(df.limiar)
            assert np.allclose(df.Eout, 1 - df.acuracia)


def test_poda_e_parada():
    cv = pd.read_csv(R / "poda.csv")
    assert len(cv) == 35
    assert cv.groupby("alpha").n.sum().eq(418705).all()
    assert cv.groupby("alpha").positivos.sum().eq(10775).all()
    curva = pd.read_csv(R / "aprendizado.csv", index_col=0)
    assert curva.parada.idxmax() == 24
    assert len(curva) == 29

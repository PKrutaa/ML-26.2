"""Garantias para reamostragem e separação temporal."""

import numpy as np
import pandas as pd

from src.contexto import historico
from src.lotes import lotes


def test_proporcao_em_cada_lote():
    y = np.r_[np.ones(10), np.zeros(2040)]
    for k in [4, 16, 32, 64, 128, 256]:
        i = lotes(y, str(k), np.random.default_rng(7))
        assert (y[i].reshape(-1, 512).sum(axis=1) == k).all()
        assert len(i) == 2048


def test_historico_nao_usa_classe_atual_nem_fichas_abertas():
    ant = pd.DataFrame(
        {
            "classe": [10, 12, 11],
            "fechado": [True, True, False],
            "ID_UNIDADE": ["a", "b", "c"],
            "ID_MUNICIP": ["m", "n", "m"],
        }
    )
    atual = ant.copy()
    esperado = historico(ant, atual)
    atual["classe"] = 12
    pd.testing.assert_frame_equal(esperado, historico(ant.iloc[:2], atual))
    assert esperado.loc[2, "volume_unidade"] == 0
    assert np.isclose(esperado.loc[2, "taxa_unidade"], np.log(0.5))


def test_avaliacao_preserva_prevalencia():
    for nome, n, pos in [("grade_lotes", 90, 8718), ("grave_lotes", 36, 749)]:
        r = pd.read_csv(f"resultados/{nome}.csv")
        assert len(r) == n
        assert (r.VP + r.FN == pos).all()
        assert (r.VN + r.FP + r.VP + r.FN == 244037).all()
    t = pd.read_csv("resultados/transferencia.csv")
    assert (t.VN + t.FP + t.VP + t.FN == t.n).all()
    assert t.groupby(["regiao", "alvo"])["limiar"].size().sum() == 14
    assert (t.groupby("modelo").limiar.nunique() == 1).all()
    g = t[t.alvo == 11]
    assert (g.VP + g.FN == g.graves).all()

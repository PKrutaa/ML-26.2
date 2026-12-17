import numpy as np
import pandas as pd
import pytest

from src.largura import LARGURAS, SEMENTES
from src.otimizar import aprender, inferir
from src.variantes import R


@pytest.mark.parametrize("h", LARGURAS)
def test_formato_da_rede(h):
    x = np.random.default_rng(17).normal(size=(512, 43))
    y = np.arange(512) % 2
    rede, _, _ = aprender(x, y, x, y, 42, 0, "32", 1, l2=0.0001, largura=h)
    assert [p.shape for p in rede] == [(43, h), (h,), (h,), (1,)]
    assert sum(p.size for p in rede) == 45 * h + 1
    assert np.isfinite(inferir(x, rede)).all()


@pytest.mark.parametrize(
    "arquivo,coef", [("largura.csv", 1e-4), ("largura_leve.csv", 1e-5)]
)
def test_controles_pareados(arquivo, coef):
    dados = pd.read_csv(R / arquivo, dtype={"l1": float})
    assert len(dados) == 48
    assert dados.l2.eq(coef).all() and dados.l1.eq(0).all()
    assert dados.parametros.eq((dados.p + 2) * dados.largura + 1).all()
    assert np.allclose(dados.gap_erro, dados.Eout - dados.Ein)
    assert np.allclose(dados.gap_f1, dados.ajuste_f1 - dados.teste_f1)
    assert set(dados.largura) == set(LARGURAS)
    for _, g in dados.groupby(["ano", "cenario", "largura"]):
        assert sorted(g.seed) == sorted(SEMENTES)
    ref = pd.read_csv(R / "regularizacao.csv").query("l2==@coef and l1==0")
    idx = ["ano", "cenario", "seed"]
    atual = dados.query("largura==16")[ref.columns]
    pd.testing.assert_frame_equal(
        ref.set_index(idx).sort_index(), atual.set_index(idx).sort_index()
    )

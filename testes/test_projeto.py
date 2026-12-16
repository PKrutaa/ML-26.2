"""Verificações dos artefatos agregados. Não exigem acesso às fichas."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.avaliacao import limiar, metricas
from src.dados import BINARIOS

R = Path("resultados")


def test_lista_de_entradas():
    x = pd.read_csv(R / "perfil.csv", index_col=0)
    assert list(x.index) == ["idade", "sexo", *BINARIOS]
    assert not any(
        k.startswith(("ALRM", "GRAV", "DT_", "CLASSI", "HOSPITALIZ", "EVOLUCAO"))
        for k in x.index
    )


def test_limiar_com_empates():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.8, 0.2, 0.8])
    assert metricas(y, p, limiar(y, p))["f1"] == 1


def test_arquitetura():
    m = pd.read_csv(R / "mlp.csv")
    assert (m.pesos == 23 * m.h + 1).all()
    assert (10 * m.pesos <= 139504).all()


def test_poda():
    poda = pd.read_csv(R / "poda.csv")
    c = pd.read_csv(R / "cart.csv").iloc[-1]
    assert c.alpha == pytest.approx(poda.loc[poda.AP.idxmax(), "alpha"])


def test_teste_congelado():
    teste = pd.read_csv(R / "teste.csv", index_col=0)
    sel = pd.read_csv(R / "selecao.csv", index_col=0)
    assert np.allclose(teste.loc[sel.index, "limiar"], sel.limiar)
    assert teste[["VN", "FP", "FN", "VP"]].sum(axis=1).nunique() == 1
    assert (teste.FN + teste.VP).nunique() == 1


def test_notebooks_executados():
    for arq in Path("notebooks").glob("*.ipynb"):
        for c in json.loads(arq.read_text())["cells"]:
            if c["cell_type"] == "code":
                assert c["execution_count"] is not None
                assert not any(o["output_type"] == "error" for o in c["outputs"])


def test_rodadas_comparaveis():
    runs = pd.read_csv(R / "rodadas.csv")
    assert len(runs) == 33
    assert ((runs.VP + runs.FN) == 539).all()
    assert (runs[["VP", "FN", "FP", "VN"]].sum(axis=1) == 34876).all()
    assert (((runs.p + 2) * runs.h + 1) * 10 <= 139504).all()
    escolha = pd.read_csv(R / "escolha_mlp.csv", index_col=0).valor
    assert int(escolha.semente) == 42
    topo = pd.read_csv(R / "estabilidade.csv").iloc[0]
    assert (escolha.grupo, escolha.modo, int(escolha.h)) == (
        topo.grupo,
        topo.modo,
        topo.h,
    )


def test_confirmacao_externa():
    res = pd.read_csv(R / "confirmacao.csv", index_col=0)
    sub = pd.read_csv(R / "subtipos_2024.csv", index_col=0)
    assert (res[["VN", "FP", "FN", "VP"]].sum(axis=1) == sub.total.sum()).all()
    assert (res.VP == sub.loc[[11, 12], res.index].sum()).all()
    assert (res.FP == sub.loc[10, res.index]).all()
    mlp = pd.read_csv(R / "escolha_mlp.csv", index_col=0).valor
    cart = pd.read_csv(R / "cart_ampliada.csv").iloc[0]
    assert res.loc["MLP ampliada", "limiar"] == pytest.approx(float(mlp.limiar))
    assert res.loc["CART ampliada", "limiar"] == pytest.approx(cart.limiar)


def test_ultimo_ano():
    r = pd.read_csv(R / "teste_2025.csv", index_col=0)
    assert (r[["VN", "FP", "FN", "VP"]].sum(axis=1) == 70314).all()
    assert (r.VP + r.FN == 2428).all()
    assert (r.graves_detectados <= r.graves).all()
    cv = pd.read_csv(R / "sensibilidade.csv")
    for regra, grupo in cv.groupby("regra"):
        assert r.loc[regra, "limiar"] == pytest.approx(
            grupo.loc[grupo.f1.idxmax(), "limiar"]
        )
    assert (cv.loc[cv.regra == "cobertura", "recall_sem"] >= 0.20).all()

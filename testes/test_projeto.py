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

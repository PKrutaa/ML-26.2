from pathlib import Path

import numpy as np
import pandas as pd

from src.estrutura import CENARIOS
from src.variantes import R


def test_coortes_e_cortes():
    natural = pd.read_csv(R / "estrutura.csv")
    reserva = pd.read_csv(R / "reserva.csv")
    br = pd.read_csv(R / "escala_br.csv")
    for quadro, grupos, modelos in [(natural, 6, 9), (reserva, 2, 9), (br, 4, 1)]:
        assert len(quadro) == grupos * modelos * 3
        assert not quadro.duplicated(["seed", "treino", "fase"]).any()
        assert quadro.groupby(["seed", "treino"]).limiar.nunique().eq(1).all()
        assert quadro.groupby("fase").avaliados.nunique().eq(1).all()
        assert (quadro.VP + quadro.VN + quadro.FP + quadro.FN == quadro.avaliados).all()
        assert np.allclose(
            quadro.f1, 2 * quadro.VP / (2 * quadro.VP + quadro.FP + quadro.FN)
        )
    assert set(natural.treino) == set(reserva.treino) == set(CENARIOS)
    assert br.n.eq(8426174).all()
    for df, nome, n, total in [
        (natural, "Novas", 1901, 47),
        (natural, "Hospitais novos", 202, 12),
        (reserva, "Reservados", 4480, 422),
    ]:
        q = df[df.fase == nome]
        assert (
            len(q) == 27 and q.avaliados.eq(n).all() and (q.VP + q.FN).eq(total).all()
        )


def test_igualdade_com_referencia():
    base = pd.read_csv(R / "estrutura.csv").query("treino=='0 Base'")
    anterior = pd.read_csv(R / "expansao.csv").query("treino=='NE 2022–24'")
    cols = ["fase", "seed"]
    for k in ["VP", "FP", "f1", "limiar"]:
        esperado = anterior.set_index(cols)[k]
        assert np.allclose(esperado, base.set_index(cols)[k].reindex(esperado.index))


def test_vinculos():
    c = pd.read_csv(R / "cobertura_cnes_ne.csv")
    assert c.fichas.iloc[:4].sum() == 562231
    assert (c.fichas >= c.cnes).all() and (c.cnes >= c.area).all()
    assert (c.area >= c.setor_unico).all()
    assert len(Path("dados/cnes_ne.sha256").read_text().splitlines()) == 36

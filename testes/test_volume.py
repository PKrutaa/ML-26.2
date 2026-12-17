import numpy as np
import pandas as pd

from src.ampliar import REGIOES
from src.variantes import R
from src.volume import FRACOES, amostra


def test_amostras_aninhadas():
    d = pd.DataFrame(
        {"ano": np.repeat([2022, 2023], 300), "classe": np.tile([10, 11, 12], 200)}
    )
    anterior = set()
    for pct in FRACOES:
        atual = amostra(d, d.index.to_numpy(), pct, 42)
        assert anterior.issubset(atual)
        assert len(set(atual)) == len(atual) == 6 * pct
        anterior = set(atual)


def test_curva_e_controle():
    c = pd.read_csv(R / "curva_volume.csv")
    assert len(c) == 8 * 3 * 4
    assert c.groupby(["seed", "treino"]).limiar.nunique().eq(1).all()
    controle = (
        pd.read_csv(R / "regularizacao.csv")
        .query("ano==2025 and cenario=='Indicadores' and penalidade=='L2 1e-4'")
        .set_index("seed")
        .sort_index()
    )
    linha = c.query("treino==100 and fase=='Todas'").set_index("seed").sort_index()
    assert np.allclose(controle.teste_f1, linha.f1)
    assert np.allclose(controle.ajuste_f1, linha.f1_ajuste)
    assert np.allclose(controle.limiar, linha.limiar)


def test_auditoria():
    dic = pd.read_csv(R / "dicionario.csv")
    assert len(dic) == 121 and dic.campo.is_unique
    assert dic.iloc[:, 2:].nunique(axis=1).eq(1).all()
    assert dic.decisao.notna().all()
    perm = pd.read_csv(R / "permutacao.csv")
    assert len(perm) == 51 * 3 * 5
    assert not perm.duplicated(["campo", "seed", "repeticao"]).any()
    amb = pd.read_csv(R / "ambiguidade.csv")
    assert amb.p.tolist() == [31, 47]
    assert amb.fichas.ge(2 * amb.conflitos).all()


def test_expansao_e_unidades():
    assert len({uf for reg in REGIOES.values() for uf in reg}) == 27
    fontes = pd.read_csv(R / "fontes_extras.csv")
    ne = fontes.query("regiao=='NE'").n.sum()
    br = fontes.query("regiao!='NE'").n.sum()
    df = pd.read_csv(R / "expansao.csv")
    assert len(df) == 48
    assert set(df.n) == {418705, 418705 + ne, 418705 + br, 418705 + br + ne}
    assert df.groupby(["treino", "seed"]).limiar.nunique().eq(1).all()
    assert df.groupby("fase").avaliados.nunique().eq(1).all()
    assert df.avaliados.eq(df.VP + df.VN + df.FP + df.FN).all()
    assert df.query("fase=='Todas'").avaliados.eq(70314).all()
    novas = df.query("fase=='Novas'")
    assert (novas.VP + novas.FN).eq(47).all()
    assert novas.avaliados.eq(1901).all()
    assert np.allclose(df.f1, 2 * df.VP / (2 * df.VP + df.FP + df.FN))

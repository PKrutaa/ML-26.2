import numpy as np
import pandas as pd
from src.tratamentos import Tratamento, naturais


def test_limites_aprendidos_sem_teste():
    v = np.arange(101)
    x = pd.DataFrame(
        dict(
            idade=v,
            log_dias=np.log1p(v),
            taxa_unidade=np.log((v + 1) / 200),
            volume_unidade=np.log1p(v),
            FEBRE=v % 2,
        )
    )
    x.loc[100, "volume_unidade"] = np.log1p(5000)
    treino = x.iloc[:41]
    teste = x.iloc[-1:]
    t = Tratamento("Combinado").fit(treino)
    z = t.transform(teste)
    assert z.filter(like="extremo_").sum(axis=1).item() == 4
    assert z.FEBRE.equals(teste.FEBRE)
    assert np.isclose(z.idade.item(), 39.6)
    assert np.isclose(np.expm1(z.volume_unidade.item()), 39.6)
    limitado = Tratamento("IQR").fit(treino).transform(teste)
    assert naturais(limitado).idade.item() == 60
    assert naturais(limitado).volume_unidade.item() == 60
    assert (
        Tratamento("Indicadores").fit(treino).transform(teste)[x.columns].equals(teste)
    )


def test_atraso_longo_nao_e_inversao():
    indices = Tratamento("Datas").ajuste(
        pd.DataFrame({"dias": [0, 1, 30, 307, -1]}), np.arange(5)
    )
    assert indices.tolist() == [0, 1, 2, 3]


def test_protocolo_completo():
    df = pd.read_csv("resultados/aula/tratamentos.csv")
    assert len(df) == 112
    chave = ["ano", "modelo", "seed", "cenario"]
    assert not df.duplicated(chave + ["fase"]).any()
    assert df.groupby(chave).limiar.nunique().eq(1).all()
    assert df.groupby(chave).fase.nunique().eq(2).all()
    assert df.p.eq(
        np.where(df.cenario.isin(["Indicadores", "Combinado"]), 47, 43)
    ).all()
    assert df.n_ajuste.eq(np.where(df.ano == 2025, 418705, 225830)).all()
    assert np.allclose(df.f1, 2 * df.VP / (2 * df.VP + df.FP + df.FN))
    for ano, n in [(2024, 244037), (2025, 70314)]:
        sub = df.query("ano==@ano and fase=='teste'")
        assert sub[["VP", "VN", "FP", "FN"]].sum(axis=1).eq(n).all()
    anterior = pd.read_csv("resultados/aula/variantes.csv").query(
        "criterio=='F1' and cenario=='Base'"
    )

    def assinatura(t):
        return t.set_index(["ano", "modelo", "seed", "fase"])[
            ["VP", "FP", "FN", "VN", "f1", "limiar"]
        ].sort_index()

    for cenario in ["Base", "Datas"]:
        pd.testing.assert_frame_equal(
            assinatura(anterior), assinatura(df[df.cenario.eq(cenario)])
        )

"""Contexto anterior à notificação. Nunca calcula taxas com o alvo do próprio ano."""

import numpy as np
import pandas as pd

from src.dados import BINARIOS, extrair
from src.rodadas import atributos

BASE = ["idade", "sexo", *BINARIOS, "dias", "LEUCOPENIA", "LACO", "classe"]


def historico(anterior, atual):
    anterior = anterior.loc[anterior.fechado].copy()
    anterior["positivo"] = anterior.classe.gt(10)
    taxa = anterior.positivo.mean()
    saida = pd.DataFrame(index=atual.index)
    for chave, sufixo in [("ID_MUNICIP", "cidade"), ("ID_UNIDADE", "unidade")]:
        ant = anterior[~anterior[chave].isin(["", "0000000", "000000"])]
        tabela = ant.groupby(chave).positivo.agg(["size", "sum"])
        n = atual[chave].map(tabela["size"]).fillna(0)
        casos = atual[chave].map(tabela["sum"]).fillna(0)
        # Suavização em direção à taxa regional com 30 observações de referência.
        saida["taxa_" + sufixo] = np.log((casos + 30 * taxa) / (n + 30))
        saida["volume_" + sufixo] = np.log1p(n)
    return saida


def gerar(parana=False):
    anterior = None
    auditoria = []
    for ano in range(2024 if parana else 2022, 2026):
        d, _ = extrair(ano, True, contexto=True, parana=parana)
        if anterior is not None:
            if ano < 2025:
                d = d.loc[d.fechado].copy()
            a = historico(anterior, d)
            for nivel in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "10"]:
                a["escola_" + nivel] = d.CS_ESCOL_N.eq(nivel).astype(int)
            a["gestacao"] = d.CS_GESTANT.isin(["1", "2", "3", "4"]).astype(int)
            a["infancia"] = d.idade.between(7, 12).astype(int)
            coorte = pd.concat([d[BASE], a], axis=1).reset_index(drop=True)
            nome = "PR" if parana else "NE"
            coorte.to_pickle(f"dados/processados/{nome}{ano}.pkl")
            for classe, g in d.groupby("classe"):
                auditoria.append([nome, ano, classe, len(g), g.auditoria.sum()])
        anterior = d[["ID_MUNICIP", "ID_UNIDADE", "fechado", "classe"]].copy()
    return pd.DataFrame(
        auditoria, columns=["regiao", "ano", "classe", "n", "campos_preenchidos"]
    )


def matriz(d, grupo):
    x = atributos(d[BASE], "curvas")
    if grupo in ("perfil", "tudo"):
        x = x.join(d.filter(regex="^escola_|^gestacao$|^infancia$"))
    if grupo in ("cidade", "unidade", "tudo"):
        x = x.join(d[["taxa_cidade", "volume_cidade"]])
    if grupo in ("unidade", "tudo"):
        x = x.join(d[["taxa_unidade", "volume_unidade"]])
    return x


def unidade_2025(parana, fichas):
    """Índices locais para reamostragem. Nunca retornam ao modelo."""
    from src.dados import BRUTOS, ler_dbf

    d = ler_dbf(
        BRUTOS / "DENGBR25.dbf", ["SG_UF_NOT", "DT_NOTIFIC", "ID_UNIDADE", "CLASSI_FIN"]
    )
    ufs = [b"41"] if parana else [str(i).encode() for i in range(21, 30)]
    d = d[
        d.SG_UF_NOT.isin(ufs)
        & d.CLASSI_FIN.isin([b"10", b"11", b"12"])
        & d.DT_NOTIFIC.str.decode("ascii").str.startswith("2025")
    ]
    assert np.array_equal(d.CLASSI_FIN.astype(int).to_numpy(), fichas.classe.to_numpy())
    return pd.factorize(d.ID_UNIDADE)[0]

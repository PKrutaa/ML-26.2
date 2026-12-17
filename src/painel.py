"""Atributos temporais sem usar diagnósticos do ano avaliado."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.contexto import BASE, historico
from src.dados import extrair
from src.rodadas import atributos

D = Path("dados/processados")
HIST = ["taxa_cidade", "volume_cidade", "taxa_unidade", "volume_unidade"]
MES = [
    "seno",
    "cosseno",
    "local_1",
    "local_3",
    "local_12",
    "municipal_1",
    "municipal_3",
    "municipal_12",
]
SORO = ["den1", "den2", "den3", "den4", "cobertura"]


def mensal(atual, antes, agora):
    # Os volumes incluem todos os registros no arquivo, antes de filtrar o alvo.
    # Cada mês enxerga só meses anteriores, inclusive na virada do ano.
    m = atual.mes.to_numpy().astype(int)
    x = pd.DataFrame(
        {"seno": np.sin(2 * np.pi * m / 12), "cosseno": np.cos(2 * np.pi * m / 12)},
        index=atual.index,
    )
    for chave, prefixo in [("ID_UNIDADE", "local"), ("ID_MUNICIP", "municipal")]:
        series = [antes[chave], agora[chave]]
        blocos = [
            s.unstack(fill_value=0).reindex(columns=range(1, 13), fill_value=0)
            for s in series
        ]
        tab = pd.concat(blocos, axis=1, ignore_index=True).fillna(0)
        valores = tab.reindex(atual[chave], fill_value=0).to_numpy()
        lin = np.arange(len(m))
        for lag in [1, 3, 12]:
            x[f"{prefixo}_{lag}"] = np.log1p(valores[lin, 11 + m - lag])
    return x


def sorotipos(ant, d):
    # Mistura de sorotipos entre tipados no ano anterior. 30 pseudocontagens
    # suavizam estimativas locais para a composição da região.
    ant = ant.loc[ant.fechado]
    uf = ant.ID_MUNICIP.str[:2]
    tab = pd.crosstab(uf, ant.SOROTIPO).reindex(columns=list("1234"), fill_value=0)
    total = tab.sum(axis=1)
    media = (tab.sum() + 1) / (total.sum() + 4)
    x = (tab + 30 * media).div(total + 30, axis=0)
    x = x.reindex(d.ID_MUNICIP.str[:2]).fillna(media)
    x.index = d.index
    x.columns = SORO[:4]
    x["cobertura"] = d.ID_MUNICIP.str[:2].map(total / uf.value_counts()).fillna(0)
    return x


def gerar(regiao="NE"):
    ant = None
    vol = None
    contagens = []
    for ano in range(2021 if regiao == "NE" else 2024, 2026):
        d, fluxo = extrair(ano, True, contexto=True, painel=regiao)
        if ano < 2025:
            d = d[d.fechado].copy()
        d = d.reset_index(drop=True)
        n = d.SOROTIPO.isin(list("1234")).sum()
        contagens.append([regiao, ano, len(d), d.classe.gt(10).sum(), n, n / len(d)])
        if ant is not None:
            x = pd.concat(
                [
                    d[BASE],
                    historico(ant, d),
                    mensal(d, vol, fluxo["volumes"]),
                    sorotipos(ant, d),
                ],
                axis=1,
            )
            # Este campo é exclusivo do agrupamento e não pode ser preditor.
            x["grupo"] = d.ID_UNIDADE
            if regiao == "SE":
                x["uf_avaliacao"] = d.SG_UF_NOT
            x["ano"] = ano
            x.to_pickle(D / f"painel_{regiao}{ano}.pkl")
        ant = d[["fechado", "ID_MUNICIP", "ID_UNIDADE", "classe", "SOROTIPO"]].copy()
        vol = fluxo["volumes"]
    return pd.DataFrame(
        contagens, columns=["regiao", "ano", "n", "positivos", "tipados", "fracao"]
    )


def ler(*anos, regiao="NE"):
    return pd.concat(
        [pd.read_pickle(D / f"painel_{regiao}{ano}.pkl") for ano in anos],
        ignore_index=True,
    )


def matriz(d, bloco):
    cols = list(HIST)
    if bloco in ("mes", "ambos"):
        cols += MES
    if bloco in ("soro", "ambos"):
        cols += SORO
    return atributos(d[BASE], "curvas").join(d[cols])

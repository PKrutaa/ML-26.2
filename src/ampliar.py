"""Painéis de treino por macrorregião. Não altera os recortes históricos."""

import pandas as pd

from src.contexto import BASE, historico
from src.dados import extrair
from src.painel import D, mensal

REGIOES = {
    "N": [11, 12, 13, 14, 15, 16, 17],
    "NE": list(range(21, 30)),
    "SE": [31, 32, 33, 35],
    "S": [41, 42, 43],
    "CO": [50, 51, 52, 53],
}


def montar(regiao):
    D.mkdir(exist_ok=True, parents=True)
    anos = range(2018, 2022) if regiao == "NE" else range(2021, 2025)
    ant = None
    vol = None
    for ano in anos:
        recorte = [str(i).encode() for i in REGIOES[regiao]]
        d, f = extrair(ano, True, contexto=True, painel=regiao, filtro_uf=recorte)
        d = d.loc[d.fechado].reset_index(drop=True)
        print(regiao, ano, len(d), d.classe.value_counts().to_dict(), flush=True)
        if ant is not None:
            x = pd.concat(
                [d[BASE], historico(ant, d), mensal(d, vol, f["volumes"])], axis=1
            )
            x["grupo"] = d.ID_UNIDADE
            x["ano"] = ano
            x["uf"] = d.SG_UF_NOT
            x.to_pickle(D / f"extra_{regiao}{ano}.pkl")
            del x
        ant = d[["fechado", "ID_MUNICIP", "ID_UNIDADE", "classe"]].copy()
        vol = f["volumes"]
        del d, f


if __name__ == "__main__":
    for r in ["SE", "S", "CO", "N", "NE"]:
        montar(r)

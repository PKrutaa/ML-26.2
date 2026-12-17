"""Reserva de hospitais inteiros com remoção dos registros dos agregados históricos."""

import numpy as np
import pandas as pd

from src.amostra import transformar
from src.aula import divisao
from src.avaliacao import escala
from src.contexto import historico
from src.dados import BRUTOS, ler_dbf
from src.estrutura import comparar
from src.painel import D, ler, mensal
from src.tratamentos import Tratamento
from src.variantes import R


def reconstruir(reserva):
    quadros = []
    ant = vol = None
    for ano in range(2021, 2026):
        cols = (
            ["DT_NOTIFIC", "DT_ENCERRA", "CLASSI_FIN", "ID_UNIDADE", "ID_MUNICIP", "SG_UF_NOT"]
        )
        d = ler_dbf(
            BRUTOS / f"DENGBR{ano % 100}.dbf",
            cols,
            [str(i).encode() for i in range(21, 30)],
        )
        for k in cols:
            d[k] = d[k].str.decode("ascii").str.strip()
        inicio = pd.to_datetime(d.DT_NOTIFIC, format="%Y%m%d", errors="coerce")
        d["mes"] = inicio.dt.month
        sem = d[~d.ID_UNIDADE.isin(reserva)]
        agora = {
            k: sem.groupby([k, "mes"]).size() for k in ("ID_UNIDADE", "ID_MUNICIP")
        }
        fim = pd.to_datetime(d.DT_ENCERRA, format="%Y%m%d", errors="coerce")
        d["fechado"] = fim.between(inicio, pd.Timestamp(ano, 12, 31))
        d = d[inicio.dt.year.eq(ano) & d.CLASSI_FIN.isin(["10", "11", "12"])]
        if ano < 2025:
            d = d[d.fechado]
        d = d.reset_index(drop=True)
        d["classe"] = d.CLASSI_FIN.astype(int)
        if ano > 2021:
            x = ler(ano)
            assert x.grupo.equals(d.ID_UNIDADE) and x.classe.equals(d.classe)
            for bloco in [historico(ant, d), mensal(d, vol, agora)]:
                x[bloco.columns] = bloco
            quadros.append(x)
        ant = d[~d.ID_UNIDADE.isin(reserva)]
        vol = agora
    return pd.concat(quadros, ignore_index=True)


def executar():
    t = ler(2025)
    v = pd.read_pickle(D / "vinculos.pkl")
    h = v.tail(len(t)).reset_index(drop=True)
    hosp = h.tipo_05.eq(1) | h.tipo_07.eq(1)
    ids = np.sort(t.grupo[hosp].unique())
    reserva = np.random.default_rng(42).choice(
        ids, round(len(ids) * 0.20), replace=False
    )
    d = reconstruir(reserva)
    ano25 = d.ano.eq(2025)
    a, b, c = divisao(d.loc[~ano25])
    retidos = d.grupo.isin(reserva)
    a, b, c = [i[~retidos.iloc[i].to_numpy()] for i in (a, b, c)]
    teste = d.index[ano25 & retidos]
    assert set(d.loc[teste, "grupo"]) == set(reserva)
    assert set(d.loc[np.r_[a, b, c], "grupo"]).isdisjoint(reserva)
    med = d.loc[a, ["idade", "dias"]].median()
    x = transformar(d, med)
    pre = escala()
    imp, pad = pre[0], pre[1]
    imp.fit(x.loc[a])
    tr = Tratamento("Indicadores").fit(x.loc[a])
    X = tr.transform(pd.DataFrame(imp.transform(x), columns=x.columns))
    pad.fit(X.iloc[a])
    conjuntos = [a, b, c, teste]
    partes = [(pad.transform(X.iloc[i]), d.classe.to_numpy()[i]) for i in conjuntos]
    extras = [v.iloc[i] for i in conjuntos]
    pd.DataFrame(
        [
            {
                "hospitais": len(reserva),
                "n": len(teste),
                "positivos": int(d.classe.loc[teste].gt(10).sum()),
                "graves": int(d.classe.loc[teste].eq(12).sum()),
                "ajuste": len(a),
                "parada": len(b),
                "corte": len(c),
            }
        ]
    ).to_csv(R / "reserva_amostra.csv", index=False)
    comparar(
        partes,
        list(X.columns),
        extras,
        {"Reservados": np.ones(len(teste), dtype=bool)},
        "reserva.csv",
    )


if __name__ == "__main__":
    executar()

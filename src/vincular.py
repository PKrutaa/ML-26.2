"""Ligação retrospectiva da ficha à unidade por CNES e ano anterior."""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.cnes import URL
from src.dados import BRUTOS, baixar, ler_dbf
from src.painel import D, ler
from src.variantes import R


def estabelecimentos():
    dados = []
    campos = [
        "CNES",
        "NAT_JUR",
        "VINC_SUS",
        "TP_UNID",
        "COMPETEN",
        "COD_CEP",
        "CODUFMUN",
        "QTLEITP1",
        "QTLEITP2",
        "QTLEITP3",
        "LEITHOSP",
        "URGEMERG",
        "ATENDAMB",
        "NIVATE_H",
        "NIVATE_A",
    ]
    for linha in Path("dados/cnes_ne.sha256").read_text().splitlines():
        sha, nome = linha.split()
        dbc = BRUTOS / "cnes" / nome
        dbc.parent.mkdir(exist_ok=True)
        baixar(URL + nome, dbc, sha)
        dbf = dbc.with_suffix(".dbf")
        subprocess.run([BRUTOS / "blast", dbc, dbf], check=True)
        x = ler_dbf(dbf, campos)
        for k in campos:
            x[k] = x[k].str.decode("ascii").str.strip()
        assert x.COMPETEN.eq("20" + nome[4:8]).all()
        x["ano"] = x.COMPETEN.str[:4].astype(int) + 1
        dados.append(x)
    st = pd.concat(dados, ignore_index=True)
    return st[
        st.CNES.str.fullmatch(r"\d{7}")
        & st.CNES.ne("0000000")
        & ~st.duplicated(["ano", "CNES"], False)
    ]


def residencia(ano, painel):
    cols = [
        "ID_UNIDADE",
        "DT_NOTIFIC",
        "DT_ENCERRA",
        "SG_UF_NOT",
        "CLASSI_FIN",
        "ID_MUNICIP",
        "ID_MN_RESI",
    ]
    d = ler_dbf(
        BRUTOS / f"DENGBR{ano % 100}.dbf",
        cols,
        [str(i).encode() for i in range(21, 30)],
    )
    for k in cols:
        d[k] = d[k].str.decode("ascii").str.strip()
    d = d[d.DT_NOTIFIC.str.startswith(str(ano)) & d.CLASSI_FIN.isin(["10", "11", "12"])]
    if ano < 2025:
        ini = pd.to_datetime(d.DT_NOTIFIC, format="%Y%m%d", errors="coerce")
        fim = pd.to_datetime(d.DT_ENCERRA, format="%Y%m%d", errors="coerce")
        d = d[fim.between(ini, pd.Timestamp(ano, 12, 31))]
    assert np.array_equal(d.ID_UNIDADE, painel.grupo) and np.array_equal(
        d.CLASSI_FIN.astype(int), painel.classe
    )
    ok = d.ID_MN_RESI.str.fullmatch(r"[1-5]\d{5}") & d.ID_MUNICIP.str.fullmatch(
        r"[1-5]\d{5}"
    )
    return pd.DataFrame(
        {
            "outro_municipio": d.ID_MN_RESI.ne(d.ID_MUNICIP).where(ok).astype(float),
            "outra_uf": d.ID_MN_RESI.str[:2]
            .ne(d.ID_MUNICIP.str[:2])
            .where(ok)
            .astype(float),
        }
    ).reset_index(drop=True)


def executar():
    st = estabelecimentos()
    area = pd.read_pickle(D / "cep_2010.pkl")
    partes = []
    for ano in range(2022, 2026):
        d = ler(ano)
        x = d[["ano", "grupo"]].merge(
            st,
            left_on=["ano", "grupo"],
            right_on=["ano", "CNES"],
            how="left",
            validate="m:1",
        )
        assert x.grupo.equals(d.grupo)
        x = x.join(area, on=x.CODUFMUN + x.COD_CEP)
        x = x.join(residencia(ano, d))
        partes.append(x)
    x = pd.concat(partes, ignore_index=True)
    v = pd.DataFrame(index=x.index)
    v["sem_cnes"] = x.CNES.isna()
    for natureza in "1234":
        v["nat_" + natureza] = x.NAT_JUR.str[0].eq(natureza)
    v["sus"] = pd.to_numeric(x.VINC_SUS, errors="coerce").where(
        x.VINC_SUS.isin(["0", "1"])
    )
    for tp in ["01", "02", "04", "05", "07", "15", "20", "21", "22", "36", "73"]:
        v["tipo_" + tp] = x.TP_UNID.eq(tp)
    for k in ["QTLEITP1", "QTLEITP2", "QTLEITP3"]:
        v[k] = np.log1p(pd.to_numeric(x[k], errors="coerce").clip(lower=0))
    for k in ["LEITHOSP", "URGEMERG", "ATENDAMB", "NIVATE_H", "NIVATE_A"]:
        v[k] = pd.to_numeric(x[k], errors="coerce").where(x[k].isin(["0", "1"]))
    v["sem_area"] = x.renda.isna()
    v["log_renda"] = np.log1p(x.renda)
    for k in ["moradores", "agua", "esgoto", "lixo", "outro_municipio", "outra_uf"]:
        v[k] = x[k]
    v.astype(float).to_pickle(D / "vinculos.pkl")
    mask = np.load(D / "mascaras_ne.npz")["Novas"]

    def cobertura(g):
        return [
            len(g),
            g.CNES.notna().sum(),
            g.renda.notna().sum(),
            g.setores.eq(1).sum(),
            g.outro_municipio.notna().sum(),
            g.TP_UNID.isin(["05", "07"]).sum(),
        ]

    linhas = [[ano, *cobertura(g)] for ano, g in x.groupby("ano")]
    linhas.append(["Novas", *cobertura(x[x.ano.eq(2025)].loc[mask])])
    pd.DataFrame(
        linhas,
        columns=[
            "ano",
            "fichas",
            "cnes",
            "area",
            "setor_unico",
            "residencia",
            "hospital",
        ],
    ).to_csv(R / "cobertura_cnes_ne.csv", index=False)


if __name__ == "__main__":
    executar()

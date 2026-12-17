"""Piloto descritivo com a competência anterior ao ano de notificação."""

import subprocess
from pathlib import Path

import pandas as pd

from src.aula import divisao
from src.dados import BRUTOS, baixar, converter, ler_dbf
from src.painel import ler

URL = "ftp://ftp.datasus.gov.br/dissemin/publicos/CNES/200508_/Dados/ST/"
R = Path("resultados/aula")


def cadastro():
    pasta = BRUTOS / "cnes"
    pasta.mkdir(parents=True, exist_ok=True)
    if not (BRUTOS / "blast").exists():
        converter(2022)
    quadros = []
    for linha in Path("dados/cnes.sha256").read_text().splitlines():
        sha, nome = linha.split()
        dbc = pasta / nome
        baixar(URL + nome, dbc, sha)
        dbf = dbc.with_suffix(".dbf")
        subprocess.run([BRUTOS / "blast", dbc, dbf], check=True)
        campos = ["CNES", "NAT_JUR", "TP_UNID", "COMPETEN", "COD_CEP", "CODUFMUN"]
        x = ler_dbf(dbf, campos)
        for k in campos:
            x[k] = x[k].str.decode("ascii").str.strip()
        assert x.COMPETEN.eq("202312").all()
        x["uf"] = nome[2:4]
        quadros.append(x)
    st = pd.concat(quadros, ignore_index=True)
    return st[
        st.CNES.str.fullmatch(r"\d{7}")
        & st.CNES.ne("0000000")
        & ~st.CNES.duplicated(False)
    ]


def executar():
    d = ler(2022, 2023, 2024)
    a = d.loc[divisao(d)[0]]
    x = a.loc[a.ano.eq(2024), ["classe", "grupo"]].merge(
        cadastro(), how="left", left_on="grupo", right_on="CNES", validate="m:1"
    )
    x["positivo"] = x.classe.gt(10)
    x["grave"] = x.classe.eq(12)
    x["natureza"] = (
        x.NAT_JUR.str[0]
        .map(
            {
                "1": "Administração pública",
                "2": "Empresarial",
                "3": "Sem fins lucrativos",
                "4": "Pessoa física",
            }
        )
        .fillna("Outra ou ignorada")
    )
    x["tipo"] = x.TP_UNID.map(
        {
            "02": "UBS ou centro",
            "05": "Hospital geral",
            "07": "Hospital especializado",
            "73": "Pronto atendimento",
        }
    ).fillna("Outros")
    x["cep_formato"] = x.COD_CEP.str.fullmatch(r"\d{8}", na=False) & x.COD_CEP.ne(
        "00000000"
    )
    x["vinculo"] = x.CNES.notna()
    # Dentro da mesma cidade, exigimos pelo menos 30 fichas em cada grupo.
    hospitais = x[
        x.tipo.eq("Hospital geral")
        & x.natureza.isin(["Administração pública", "Empresarial"])
    ]
    g = hospitais.groupby(["CODUFMUN", "natureza"]).positivo
    total = g.size().unstack()
    taxas = g.mean().unstack().loc[total.ge(30).all(axis=1)]
    diferenca = taxas["Empresarial"] - taxas["Administração pública"]
    pd.DataFrame(
        [
            {
                "municipios": len(taxas),
                "maior_empresarial": int((diferenca > 0).sum()),
                "maior_publica": int((diferenca < 0).sum()),
                "empate": int((diferenca == 0).sum()),
                "mediana_diferenca": diferenca.median(),
            }
        ]
    ).to_csv(R / "cnes_municipios.csv", index=False)
    for nome, chaves in [
        ("uf", ["uf"]),
        ("cobertura", ["vinculo"]),
        ("natureza", ["natureza"]),
        ("tipo", ["tipo"]),
        ("estratos", ["tipo", "natureza"]),
    ]:
        tab = (
            x[x.vinculo | (nome == "cobertura")]
            .groupby(chaves)
            .agg(
                fichas=("grupo", "size"),
                unidades=("CNES", "nunique"),
                positivos=("positivo", "sum"),
                graves=("grave", "sum"),
                fracao=("positivo", "mean"),
                com_cep=("cep_formato", "sum"),
            )
        )
        tab.to_csv(R / f"cnes_{nome}.csv")


if __name__ == "__main__":
    executar()

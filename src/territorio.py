"""Indicadores de 2010 por CEP e município, sem armazenar endereços individuais."""

import subprocess
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.dados import BRUTOS, baixar
from src.painel import D

URL = "https://ftp.ibge.gov.br/Censos/Censo_Demografico_2010/"
UFS = ["MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA"]


def setor(uf, numero):
    pasta = BRUTOS / "ibge"
    with ZipFile(pasta / f"{uf}.zip") as z:

        def tabela(tipo, cols):
            nome = next(n for n in z.namelist() if n.endswith(f"/{tipo}_{uf}.csv"))
            df = pd.read_csv(
                z.open(nome),
                sep=";",
                encoding="latin1",
                decimal=",",
                na_values=["X", "x"],
                dtype={"Cod_setor": str},
                usecols=["Cod_setor", *cols],
            )
            return df.set_index("Cod_setor").astype(float)

        b = tabela("Basico", ["V003", "V005"])
        s = tabela("Domicilio01", ["V002", "V012", "V017", "V035"])
        base = pd.DataFrame(
            {
                "renda": b.V005,
                "moradores": b.V003,
                "agua": s.V012 / s.V002,
                "esgoto": s.V017 / s.V002,
                "lixo": s.V035 / s.V002,
            }
        ).dropna()
    # A Bahia usa Deflate64, ausente no zipfile da biblioteca padrão.
    with subprocess.Popen(
        ["unzip", "-p", pasta / f"end_{uf}.zip", f"{numero}.txt"],
        stdout=subprocess.PIPE,
    ) as processo:
        f = processo.stdout
        pares = Counter(
            (linha[:15], linha[550:558])
            for linha in f
            if linha[471:473] == b"01"
            and linha[550:558].isdigit()
            and linha[550:558] != b"00000000"
        )
    if processo.returncode or not pares:
        raise ValueError(f"Falha ao descompactar CNEFE {uf}")
    pesos = pd.DataFrame(
        [(k.decode(), cep.decode(), n) for (k, cep), n in pares.items()],
        columns=["setor", "cep", "n"],
    )
    tab = pesos.join(base, on="setor", how="inner")
    chave = tab.setor.str[:6] + tab.cep
    # Distribuir o peso de um CEP entre todos os setores residenciais correspondentes.
    soma = tab.n.groupby(chave).sum()
    m = tab[base.columns].mul(tab.n, axis=0).groupby(chave).sum().div(soma, axis=0)
    m["setores"] = tab.groupby(chave).size()
    return m


def executar():
    pasta = BRUTOS / "ibge"
    pasta.mkdir(parents=True, exist_ok=True)
    hashes = {
        n: h
        for h, n in (
            l.split() for l in Path("dados/ibge_ne.sha256").read_text().splitlines()
        )
    }
    quadros = []
    for numero, uf in enumerate(UFS, 21):
        print(uf, flush=True)
        for nome, url in [
            (
                f"{uf}.zip",
                f"Resultados_do_Universo/Agregados_por_Setores_Censitarios/{uf}_20260615.zip",
            ),
            (
                f"end_{uf}.zip",
                f"Cadastro_Nacional_de_Enderecos_Fins_Estatisticos/{uf}/{numero}.zip",
            ),
        ]:
            baixar(URL + url, pasta / nome, hashes[nome])
        quadros.append(setor(uf, numero))
    df = pd.concat(quadros, verify_integrity=True)
    assert (
        np.isfinite(df).all().all()
        and df[["agua", "esgoto", "lixo"]].ge(0).all().all()
        and (df[["agua", "esgoto", "lixo"]] <= 1.000001).all().all()
    )
    df.to_pickle(D / "cep_2010.pkl")


if __name__ == "__main__":
    executar()

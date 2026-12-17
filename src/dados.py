"""Aquisição e leitura seletiva das fichas públicas do SINAN."""

import hashlib
import struct
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

BRUTOS = Path("dados/brutos")
BASE = "ftp://ftp.datasus.gov.br/dissemin/publicos/SINAN/DADOS/FINAIS/"
VERSAO = "f4b567e1248ae97f97f7c528e935c102da6bcd83"
HASHES = {
    2018: "1885b32fd6d48be68efe30d879e63900a9309776f366b90be89a50995202571c",
    2019: "893bf3e1c18b94ec0162209efffeef3fced7404b5a744c28d1a4fa650b4f0d7b",
    2020: "52baabbad73986d078866d1f3b538eb7f58f025dc354ae187720974a137fca02",
    2021: "40ebda6829d71fbae10d722ec0828989b51971dca5cc3d901fdba17fefaa759c",
    2025: "87831a1ee61d03d0f83dcb788c23b1a5cfd938ec22f7e44313833e9eb6445d29",
    2024: "cd66ee77271a9718c81ef0b78f60d906087d9cc61e1b1ced15719227cde5d59a",
    2022: "1a5a3a1be0d63c8b179abe63aa1c3b3296336c6dc9e2ce78a867c17591a955c6",
    2023: "c0e7f95ef832c09793adb21fe9a5b7bdfbb5b9a0bb6c8561ef31b7197cb1cf90",
}
FONTES = {
    "blast-dbf.c": "2b2b18e10f4c0b95ed7a9862688aa14f1ef12d343a6ae585d6f13f522a20a6af",
    "blast.c": "34cad3a3c7081ee0e329b74f4b648d5404094fb804b50d7b30cd4f1b4aad8c2e",
    "blast.h": "825e2f90c605133c96dc134ace6b62b70cc08156c7306a299bc8847f8fbb8ecb",
}
SINTOMAS = [
    "FEBRE",
    "MIALGIA",
    "CEFALEIA",
    "EXANTEMA",
    "VOMITO",
    "NAUSEA",
    "DOR_COSTAS",
    "CONJUNTVIT",
    "ARTRITE",
    "ARTRALGIA",
    "PETEQUIA_N",
    "DOR_RETRO",
]
CONDICOES = [
    "DIABETES",
    "HEMATOLOG",
    "HEPATOPAT",
    "RENAL",
    "HIPERTENSA",
    "ACIDO_PEPT",
    "AUTO_IMUNE",
]
BINARIOS = SINTOMAS + CONDICOES


def baixar(url, destino, esperado):
    if not destino.exists():
        tmp = destino.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", tmp], check=True)
        tmp.replace(destino)
    with destino.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != esperado:
            raise ValueError(
                f"{destino} diverge da versão documentada. Confira a atualização da fonte."
            )


def converter(ano):
    BRUTOS.mkdir(parents=True, exist_ok=True)
    dbc = BRUTOS / f"DENGBR{ano % 100}.dbc"
    baixar(BASE + dbc.name, dbc, HASHES[ano])
    for nome, sha in FONTES.items():
        baixar(
            f"https://raw.githubusercontent.com/eaglebh/blast-dbf/{VERSAO}/{nome}",
            BRUTOS / nome,
            sha,
        )
    subprocess.run(
        ["cc", "-O2", "blast-dbf.c", "blast.c", "-o", "blast"], cwd=BRUTOS, check=True
    )
    dbf = dbc.with_suffix(".dbf")
    subprocess.run([BRUTOS / "blast", dbc, dbf], check=True)
    return dbf


def ler_dbf(arquivo, campos, filtro_uf=None):
    # O cabeçalho DBF informa quantas linhas existem e o tamanho de cada coluna.
    # Uma visão com stride igual à largura da linha evita carregar campos pessoais.
    raw = np.memmap(arquivo, dtype="u1", mode="r")
    n, inicio, largura = struct.unpack_from("<IHH", raw, 4)
    if inicio + n * largura > len(raw):
        raise ValueError("DBF incompleto")
    pos = 1
    colunas = {}
    for i in range(32, inicio - 1, 32):
        nome = bytes(raw[i : i + 11]).split(b"\0")[0].decode()
        tam = int(raw[i + 16])
        if nome in campos:
            colunas[nome] = np.ndarray(
                n, dtype=f"S{tam}", buffer=raw, offset=inicio + pos, strides=(largura,)
            )
        pos += tam
    if set(campos) != set(colunas) or pos != largura:
        raise ValueError("Layout DBF inesperado")
    incluir = raw[inicio : inicio + n * largura : largura] != 42
    if filtro_uf is not None:
        incluir &= np.isin(colunas["SG_UF_NOT"], filtro_uf)
    return pd.DataFrame(
        {k: v[incluir] for k, v in colunas.items()}, index=np.flatnonzero(incluir)
    )


def extrair(
    ano,
    ampliado=False,
    *,
    contexto=False,
    parana=False,
    painel=None,
    auditar_dias=False,
    filtro_uf=None,
):
    campos = BINARIOS + [
        "DT_NOTIFIC",
        "SG_UF_NOT",
        "DT_ENCERRA",
        "CLASSI_FIN",
        "NU_IDADE_N",
        "CS_SEXO",
    ]
    if ampliado:
        campos += ["DT_SIN_PRI", "LEUCOPENIA", "LACO"]
    if contexto:
        campos += [
            "ID_MUNICIP",
            "ID_UNIDADE",
            "CS_ESCOL_N",
            "CS_GESTANT",
            "ALRM_HIPOT",
            "GRAV_PULSO",
        ]
    if painel is not None:
        campos.append("SOROTIPO")
    arquivo = BRUTOS / f"DENGBR{ano % 100}.dbf"
    if not contexto or not arquivo.exists():
        arquivo = converter(ano)
    d = ler_dbf(arquivo, campos, filtro_uf)
    fluxo = {"arquivo": len(d)}
    # Códigos das nove UFs do Nordeste, segundo a UF de notificação.
    ufs = [b"41"] if parana else [str(i).encode() for i in range(21, 30)]
    if painel == "SE":
        ufs = [b"31", b"32"]
    elif painel == "GO":
        ufs = [b"52"]
    if filtro_uf is None:
        d = d[d.SG_UF_NOT.isin(ufs)].copy()
    fluxo[painel or ("Paraná" if parana else "Nordeste")] = len(d)
    for k in campos:
        d[k] = d[k].str.decode("ascii").str.strip()
    if painel is not None:
        # Contamos notificações antes do filtro de classe, inclusive descartadas.
        d["mes"] = pd.to_datetime(
            d.DT_NOTIFIC, format="%Y%m%d", errors="coerce"
        ).dt.month
        volumes = {
            chave: d.groupby([chave, "mes"]).size()
            for chave in ["ID_UNIDADE", "ID_MUNICIP"]
        }
    d = d[
        d.DT_NOTIFIC.str.startswith(str(ano)) & d.CLASSI_FIN.isin(["10", "11", "12"])
    ].copy()
    fluxo["dengue"] = len(d)
    if ano == 2022:
        fim = pd.to_datetime(d.DT_ENCERRA, format="%Y%m%d", errors="coerce")
        d = d[
            fim.between(
                pd.to_datetime(d.DT_NOTIFIC, format="%Y%m%d"),
                pd.Timestamp("2022-12-31"),
            )
        ].copy()
    fluxo["elegiveis"] = len(d)
    # Unidade de idade do SINAN: 1 horas, 2 dias, 3 meses, 4 anos.
    idade = pd.to_numeric(d.NU_IDADE_N, errors="coerce")
    d["idade"] = (idade - 4000).where(idade.between(4000, 4120))
    d.loc[idade.between(1000, 3999), "idade"] = 0
    d["sexo"] = d.CS_SEXO.map({"M": 1, "F": 0})
    for k in BINARIOS:
        d[k] = d[k].map({"1": 1, "2": 0})
    d["classe"] = d.CLASSI_FIN.astype(int)
    extras = []
    if ampliado:
        # Janela da notificação, sem olhar a data de encerramento como entrada.
        datas = [
            pd.to_datetime(d[k], format="%Y%m%d", errors="coerce")
            for k in ["DT_NOTIFIC", "DT_SIN_PRI"]
        ]
        dias = (datas[0] - datas[1]).dt.days
        if auditar_dias:
            # Apenas na auditoria, sem incluir uma nova entrada no modelo.
            fluxo["dias_originais"] = dias
        d["dias"] = dias.where(dias >= 0).clip(upper=30)
        for k in ["LEUCOPENIA", "LACO"]:
            d[k] = d[k].map({"1": 1, "2": 0})
        extras = ["dias", "LEUCOPENIA", "LACO"]
    if contexto:
        # Só para auditar o viés de preenchimento. Nunca entram em X.
        d["auditoria"] = d.ALRM_HIPOT.isin(["1", "2"]) | d.GRAV_PULSO.isin(["1", "2"])
        fim = pd.to_datetime(d.DT_ENCERRA, format="%Y%m%d", errors="coerce")
        d["fechado"] = fim.between(
            pd.to_datetime(d.DT_NOTIFIC, format="%Y%m%d"), pd.Timestamp(ano, 12, 31)
        )
        extras += [
            "ID_MUNICIP",
            "ID_UNIDADE",
            "CS_ESCOL_N",
            "CS_GESTANT",
            "fechado",
            "auditoria",
        ]
    if painel is not None:
        extras += ["mes", "SOROTIPO", "SG_UF_NOT"]
        fluxo["volumes"] = volumes
    return d[["idade", "sexo", *BINARIOS, *extras, "classe"]], fluxo

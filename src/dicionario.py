"""Confronta os campos divulgados com a ficha e o dicionário SINAN Online."""

import struct

import pandas as pd

from src.aula import divisao
from src.dados import BINARIOS, BRUTOS, converter, ler_dbf
from src.painel import ler
from src.variantes import R

# Decisões analíticas, não regras clínicas. Fontes e diferenças em dados/auditoria.md.
GRUPOS = {
    "Individuais": "NU_IDADE_N CS_SEXO LEUCOPENIA LACO " + " ".join(BINARIOS),
    "Tempo e contexto": "DT_NOTIFIC DT_SIN_PRI ID_MUNICIP ID_UNIDADE",
    "Recorte e encerramento": "SG_UF_NOT DT_ENCERRA",
    "Alvo": "CLASSI_FIN",
    "Auditar disponibilidade e equidade": "CS_GESTANT CS_RACA CS_ESCOL_N ID_OCUPA_N SG_UF ID_MN_RESI ID_PAIS",
    "Geografia ou data redundante": "SEM_NOT NU_ANO ID_REGIONA SEM_PRI ANO_NASC ID_RG_RESI",
    "Investigação posterior": "DT_INVEST TPAUTOCTO COUFINF COPAISINF COMUNINF CRITERIO DOENCA_TRA CLINC_CHIK",
    "Exames sem garantia de disponibilidade": "DT_CHIK_S1 DT_CHIK_S2 DT_PRNT RES_CHIKS1 RES_CHIKS2 RESUL_PRNT DT_SORO RESUL_SORO DT_NS1 RESUL_NS1 DT_VIRAL RESUL_VI_N DT_PCR RESUL_PCR_ SOROTIPO HISTOPA_N IMUNOH_N",
    "Internação e desfecho": "HOSPITALIZ DT_INTERNA UF MUNICIPIO EVOLUCAO DT_OBITO",
    "Legado ou complicação": "MANI_HEMOR EPISTAXE GENGIVO METRO PETEQUIAS HEMATURA SANGRAM LACO_N PLASMATICO EVIDENCIA PLAQ_MENOR CON_FHD COMPLICA",
    "Administrativos": "TP_NOT ID_AGRAVO TP_SISTEMA NDUPLIC_N DT_DIGITA CS_FLXRET FLXRECEBI MIGRADO_W",
}


def cabecalho(ano):
    path = BRUTOS / f"DENGBR{ano % 100}.dbf"
    if not path.exists():
        converter(ano)
    with path.open("rb") as f:
        n = struct.unpack_from("<H", f.read(32), 8)[0]
        h = f.read(n - 32)
    return {
        h[i : i + 11].split(b"\0")[0].decode(): int(h[i + 16])
        for i in range(0, n - 33, 32)
    }


def executar():
    anos = {a: cabecalho(a) for a in range(2018, 2026)}
    mapa = {c: g for g, s in GRUPOS.items() for c in s.split()}
    for c in set().union(*anos.values()):
        if c.startswith(("ALRM_", "GRAV_")) or c in ("DT_GRAV", "DT_ALRM"):
            mapa[c] = "Sinal ou data que revela o alvo"
    assert set(mapa) == set().union(*anos.values())
    tabela = pd.DataFrame(anos).sort_index()
    tabela.insert(0, "decisao", tabela.index.map(mapa))
    tabela.to_csv(R / "dicionario.csv", index_label="campo")
    # Frequências apenas nas fichas do ajuste original, nunca no teste.
    campos = [
        "CS_GESTANT",
        "CS_RACA",
        "CS_ESCOL_N",
        "ID_OCUPA_N",
        "ID_MN_RESI",
        "PLAQ_MENOR",
        "HOSPITALIZ",
        "RESUL_NS1",
        "SOROTIPO",
    ]
    quadros = []
    for ano in range(2022, 2025):
        d = ler_dbf(
            BRUTOS / f"DENGBR{ano % 100}.dbf",
            campos
            + ["SG_UF_NOT", "DT_NOTIFIC", "DT_ENCERRA", "CLASSI_FIN", "ID_UNIDADE"],
            [str(i).encode() for i in range(21, 30)],
        )
        for k in d:
            d[k] = d[k].str.decode("ascii").str.strip()
        ini = pd.to_datetime(d.DT_NOTIFIC, format="%Y%m%d", errors="coerce")
        fim = pd.to_datetime(d.DT_ENCERRA, format="%Y%m%d", errors="coerce")
        quadros.append(
            d.loc[
                ini.dt.year.eq(ano)
                & fim.between(ini, pd.Timestamp(ano, 12, 31))
                & d.CLASSI_FIN.isin(["10", "11", "12"])
            ]
        )
    bruto = pd.concat(quadros, ignore_index=True)
    base = ler(2022, 2023, 2024)
    assert bruto.ID_UNIDADE.equals(base.grupo) and bruto.CLASSI_FIN.astype(int).equals(
        base.classe
    )
    a = bruto.loc[divisao(base)[0]]
    # Contagem literal de vazios e códigos frequentes, sem equiparar "não se aplica" a ausente.
    linhas = []
    for k in campos:
        freq = a[k].value_counts()
        linhas.append(
            [
                k,
                len(a),
                int(freq.get("", 0)),
                int(freq.get("9", 0)),
                int(freq.get("6", 0)),
                a[k].nunique(),
            ]
        )
    pd.DataFrame(
        linhas,
        columns=["campo", "total", "vazios", "codigo_9", "codigo_6", "distintos"],
    ).to_csv(R / "cobertura.csv", index=False)


if __name__ == "__main__":
    executar()

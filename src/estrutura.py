"""Comparação pareada das entradas estruturais e territoriais da MLP."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from src.aula import divisao
from src.avaliacao import escala
from src.painel import D, ler
from src.variantes import UNIDADE, R
from src.volume import SEEDS, referencia, treinar

blocos = {
    "N": ["sem_cnes", "nat_1", "nat_2", "nat_3", "nat_4", "sus"],
    "T": [
        "sem_cnes",
        *[
            f"tipo_{x}"
            for x in ["01", "02", "04", "05", "07", "15", "20", "21", "22", "36", "73"]
        ],
    ],
    "I": [
        "sem_cnes",
        "QTLEITP1",
        "QTLEITP2",
        "QTLEITP3",
        "LEITHOSP",
        "URGEMERG",
        "ATENDAMB",
        "NIVATE_H",
        "NIVATE_A",
    ],
    "R": ["sem_area", "log_renda", "moradores"],
    "S": ["sem_area", "agua", "esgoto", "lixo"],
    "M": ["outro_municipio", "outra_uf"],
}
CENARIOS = {
    "0 Base": "",
    "2 Natureza e SUS": "N",
    "3 Tipo": "T",
    "4 Infraestrutura": "I",
    "5 Renda e moradores": "R",
    "6 Saneamento": "S",
    "7 Deslocamento": "M",
    "8 Substituição": "NTI",
    "9 Completo": "NTIRSM",
}


def montar(partes, nomes, extras, nome):
    if nome == "0 Base":
        return partes
    cols = list(dict.fromkeys(k for grupo in CENARIOS[nome] for k in blocos[grupo]))
    conservar = [
        i
        for i, k in enumerate(nomes)
        if not nome.startswith("8 ") or k.removeprefix("extremo_") not in UNIDADE
    ]
    pre = escala().fit(extras[0][cols])
    return [
        (np.column_stack((x[:, conservar], pre.transform(w[cols]))), y)
        for (x, y), w in zip(partes, extras, strict=True)
    ]


def rodar(partes, nome, seed, grupos):
    res, _, _ = treinar(partes, seed, nome, grupos)
    for x in res:
        x["p"] = partes[0][0].shape[1]
    return res


def comparar(partes, nomes, extras, grupos, arquivo):
    linhas = []
    with (
        parallel_config(backend="loky", inner_max_num_threads=1),
        Parallel(n_jobs=3, verbose=5) as jobs,
    ):
        for nome in CENARIOS:
            print(nome, flush=True)
            dados = montar(partes, nomes, extras, nome)
            res = jobs(delayed(rodar)(dados, nome, seed, grupos) for seed in SEEDS)
            linhas.extend([linha for bloco in res for linha in bloco])
            pd.DataFrame(linhas).to_csv(R / arquivo, index=False)


def executar():
    d = ler(2022, 2023, 2024)
    a, b, c = divisao(d)
    partes, _, nomes = referencia()
    v = pd.read_pickle(D / "vinculos.pkl")
    extras = [v.iloc[i] for i in [a, b, c]] + [v.iloc[len(d) :]]
    grupos = dict(np.load(D / "mascaras_ne.npz"))
    hospitais = (extras[-1].tipo_05.eq(1) | extras[-1].tipo_07.eq(1)).to_numpy()
    grupos["Hospitais novos"] = grupos["Novas"] & hospitais
    grupos["Hospitais"] = hospitais
    comparar(partes, nomes, extras, grupos, "estrutura.csv")


if __name__ == "__main__":
    executar()

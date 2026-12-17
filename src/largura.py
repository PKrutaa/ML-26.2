"""Uma camada oculta com L2 fixa. Comparações pareadas por ano, entradas e semente."""

import pandas as pd
from joblib import Parallel, delayed, parallel_config

from src.regularizacao import ensaio, preparar
from src.variantes import R

LARGURAS = (16, 32, 64, 128)
SEMENTES = (42, 17, 73)


def rodada(partes, ano, cenario, h, seed, nome):
    n, p = partes[0][0].shape
    pesos = (p + 2) * h + 1
    assert n >= 10 * pesos
    m = ensaio(partes, ano, cenario, nome, seed, largura=h)
    return {"largura": h, "parametros": pesos, **m}


def executar(nome="L2 1e-4"):
    arquivo = {"L2 1e-4": "largura.csv", "L2 1e-5": "largura_leve.csv"}[nome]
    R.mkdir(exist_ok=True, parents=True)
    linhas = []
    with (
        parallel_config(backend="loky", inner_max_num_threads=1),
        Parallel(n_jobs=6, verbose=10) as jobs,
    ):
        for ano in (2025, 2024):
            for cenario in ("Indicadores", "Base"):
                print(ano, cenario, flush=True)
                partes = preparar(ano, cenario)
                linhas.extend(
                    jobs(
                        delayed(rodada)(partes, ano, cenario, h, seed, nome)
                        for h in reversed(LARGURAS)
                        for seed in SEMENTES
                    )
                )
                del partes
    df = pd.DataFrame(linhas).sort_values(["ano", "cenario", "largura", "seed"])
    df.to_csv(R / arquivo, index=False)
    return df


if __name__ == "__main__":
    executar()

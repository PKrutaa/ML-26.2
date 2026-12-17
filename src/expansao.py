"""Expansões isoladas e conjuntas com o mesmo pré-processamento do Nordeste."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from src.painel import D, ler
from src.variantes import R
from src.volume import SEEDS, referencia, treinar


def simular(pasta, n, resto, grupos, seed, nome):
    X = np.memmap(pasta / "X", dtype="float64", mode="r", shape=(n, 47))
    y = np.memmap(pasta / "y", dtype="int8", mode="r", shape=(n,))
    return treinar([(X, y), *resto], seed, nome, grupos)[0]


def executar():
    R.mkdir(exist_ok=True, parents=True)
    partes, aplicar, _ = referencia()
    A, y = partes[0]
    vistos = set(ler(2022, 2023, 2024).grupo)
    t = ler(2025).grupo
    validos = ~t.isin(["", "0000000", "000000"])
    contagens = []
    with TemporaryDirectory(dir=D) as tmp:
        pasta = Path(tmp)
        with open(pasta / "X", "wb") as fx, open(pasta / "y", "wb") as fy:
            A.tofile(fx)
            y.astype("int8").tofile(fy)
            n = len(A)
            for reg in ["N", "S", "CO", "SE", "NE"]:
                if reg == "NE":
                    nacional = n
                for ano in range(2019, 2022) if reg == "NE" else range(2022, 2025):
                    print(reg, ano, flush=True)
                    d = pd.read_pickle(D / f"extra_{reg}{ano}.pkl")
                    vistos.update(d.grupo.unique())
                    contagens.append(
                        [
                            reg,
                            ano,
                            len(d),
                            d.uf.nunique(),
                            d.classe.gt(10).sum(),
                            d.classe.eq(12).sum(),
                            d.FEBRE.isna().mean(),
                        ]
                    )
                    for j in range(0, len(d), 100000):
                        aplicar(d.iloc[j : j + 100000]).astype(
                            "float64", copy=False
                        ).tofile(fx)
                    d.classe.to_numpy(dtype="int8").tofile(fy)
                    n += len(d)
                    del d
        pd.DataFrame(
            contagens,
            columns=[
                "regiao",
                "ano",
                "n",
                "ufs",
                "positivos",
                "graves",
                "febre_ausente",
            ],
        ).to_csv(R / "fontes_extras.csv", index=False)
        grupos = {
            "Todas": np.ones(len(t), dtype=bool),
            "Vistas": (validos & t.isin(vistos)).to_numpy(),
            "Novas": (validos & ~t.isin(vistos)).to_numpy(),
        }
        pd.DataFrame(
            [[nome, idx.sum(), t[idx].nunique()] for nome, idx in grupos.items()],
            columns=["fase", "fichas", "unidades"],
        ).to_csv(R / "unidades.csv", index=False)
        linhas = []
        with (
            parallel_config(backend="loky", inner_max_num_threads=1),
            Parallel(n_jobs=3, verbose=10) as jobs,
        ):

            def avaliar(nome, tamanho):
                print(nome, tamanho, flush=True)
                res = jobs(
                    delayed(simular)(pasta, tamanho, partes[1:], grupos, s, nome)
                    for s in SEEDS
                )
                linhas.extend([linha for bloco in res for linha in bloco])
                pd.DataFrame(linhas).to_csv(R / "expansao.csv", index=False)

            avaliar("NE 2022–24", len(A))
            avaliar("BR 2022–24", nacional)
            avaliar("BR + NE antigo", n)
            # Copiar somente o histórico do NE sobre a parte externa após avaliar o Brasil.
            for nome, tam in [("X", 47 * 8), ("y", 1)]:
                with open(pasta / nome, "r+b") as f:
                    f.seek(nacional * tam)
                    bloco = f.read()
                    f.seek(len(A) * tam)
                    f.write(bloco)
            avaliar("NE 2019–24", len(A) + n - nacional)


if __name__ == "__main__":
    executar()

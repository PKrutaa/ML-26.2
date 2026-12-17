"""Reestime só a padronização, preservando imputação e flags do experimento BR."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.preprocessing import StandardScaler

from src.expansao import simular
from src.painel import D, ler
from src.variantes import R
from src.volume import SEEDS, referencia


def executar():
    partes, aplicar, _ = referencia()
    A, y = partes[0]
    vistos = set(ler(2022, 2023, 2024).grupo)
    t = ler(2025).grupo
    validos = ~t.isin(["", "0000000", "000000"])
    pad = StandardScaler()
    with TemporaryDirectory(dir=D) as tmp:
        pasta = Path(tmp)
        # Uma nova padronização de variáveis já padronizadas é equivalente
        # a padronizar diretamente na população nacional (transformação afim).
        with open(pasta / "X", "wb") as fx, open(pasta / "y", "wb") as fy:
            pad.partial_fit(A)
            A.tofile(fx)
            y.astype("int8").tofile(fy)
            for reg in ["N", "S", "CO", "SE", "NE"]:
                for ano in range(2019, 2022) if reg == "NE" else range(2022, 2025):
                    print(reg, ano, flush=True)
                    d = pd.read_pickle(D / f"extra_{reg}{ano}.pkl")
                    vistos.update(d.grupo.unique())
                    if reg != "NE":
                        for j in range(0, len(d), 100000):
                            z = aplicar(d.iloc[j : j + 100000])
                            pad.partial_fit(z)
                            z.tofile(fx)
                        d.classe.to_numpy(dtype="int8").tofile(fy)
                    del d
        grupos = {
            "Todas": np.ones(len(t), dtype=bool),
            "Vistas": (validos & t.isin(vistos)).to_numpy(),
            "Novas": (validos & ~t.isin(vistos)).to_numpy(),
        }
        np.savez(D / "mascaras_ne.npz", **grupos)
        n = int(pad.n_samples_seen_)
        assert n == 8426174
        X = np.memmap(pasta / "X", dtype="float64", mode="r+", shape=(n, 47))
        conf = StandardScaler()
        for i in range(0, n, 100000):
            bloco = X[i : i + 100000]
            pad.transform(bloco, copy=False)
            conf.partial_fit(bloco)
        X.flush()
        assert np.allclose(conf.mean_, 0) and np.allclose(conf.var_, 1)
        del bloco, X
        resto = [(pad.transform(m), cls) for m, cls in partes[1:]]
        print("Ajuste nacional", n, flush=True)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            out = Parallel(n_jobs=3, verbose=10)(
                delayed(simular)(pasta, n, resto, grupos, s, "Escala BR") for s in SEEDS
            )
        pd.DataFrame([linha for bloco in out for linha in bloco]).to_csv(
            R / "escala_br.csv", index=False
        )


if __name__ == "__main__":
    executar()

"""Sete protocolos nos campos dos boxplots. O teste nunca define limites."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler
from joblib import Parallel, delayed, parallel_config
from src.variantes import R, rodada

NOMES = ["Base", "RobustScaler", "P1–P99", "IQR", "Indicadores", "Datas", "Combinado"]
CAMPOS = ["idade", "log_dias", "taxa_unidade", "volume_unidade"]


def naturais(x):
    # Reverter as transformações do painel antes de identificar extremos.
    return pd.DataFrame(
        {
            "idade": x.idade,
            "log_dias": np.expm1(x.log_dias).round(),
            "taxa_unidade": np.exp(x.taxa_unidade),
            "volume_unidade": np.expm1(x.volume_unidade).round(),
        }
    )


class Tratamento:
    def __init__(self, nome):
        if nome not in NOMES:
            raise ValueError(nome)
        self.nome = nome

    def ajuste(self, d, a):
        # A extração substitui datas invertidas por NaN. Nenhum NaN nas
        # duas janelas, confirmado também nas datas brutas. Nunca excluir
        # uma data ausente por suposição ou por um atraso apenas longo.
        if self.nome == "Datas":
            dias = d.loc[a, "dias"]
            if dias.isna().any():
                raise ValueError(
                    "Conferir os intervalos originais antes de excluir fichas."
                )
            return np.asarray(a)[dias.ge(0).to_numpy()]
        return a

    def fit(self, x):
        q = naturais(x).quantile([0.01, 0.25, 0.75, 0.99])
        margem = 1.5 * (q.loc[0.75] - q.loc[0.25])
        self.iqr = (q.loc[0.25] - margem, q.loc[0.75] + margem)
        self.percentis = (q.loc[0.01], q.loc[0.99])
        return self

    def transform(self, x):
        if self.nome in ("Base", "Datas", "RobustScaler"):
            return x
        v = naturais(x)
        if self.nome in ("Indicadores", "Combinado"):
            fora = (v < self.iqr[0]) | (v > self.iqr[1])
            x = x.join(fora.astype(int).add_prefix("extremo_"))
        if self.nome in ("IQR", "P1–P99", "Combinado"):
            limites = self.iqr if self.nome == "IQR" else self.percentis
            w = v.clip(*limites, axis=1)
            x = x.copy()
            # Conservar exatamente os valores originais dentro dos limites.
            w["log_dias"] = np.log1p(w.log_dias)
            w["taxa_unidade"] = np.log(w.taxa_unidade)
            w["volume_unidade"] = np.log1p(w.volume_unidade)
            x[CAMPOS] = x[CAMPOS].where((v >= limites[0]) & (v <= limites[1]), w)
        return x

    def escalador(self):
        return (
            RobustScaler()
            if self.nome in ("RobustScaler", "Combinado")
            else StandardScaler()
        )


def executar():
    R.mkdir(exist_ok=True, parents=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        grupos = Parallel(n_jobs=4, verbose=10)(
            delayed(rodada)(ano, nome, seed, Tratamento(nome))
            for ano in (2025, 2024)
            for seed in (42, None, 17, 73)
            for nome in NOMES
        )
    df = pd.DataFrame([linha for grupo in grupos for linha in grupo])
    df = df[df.criterio == "F1"]
    df.to_csv(R / "tratamentos.csv", index=False)
    return df


if __name__ == "__main__":
    executar()

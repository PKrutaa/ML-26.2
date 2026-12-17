"""Ablação fatorial e limiares. Cada rodada reserva o último ano para avaliação."""

from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import precision_recall_curve
from sklearn.tree import DecisionTreeClassifier
from src.amostra import transformar
from src.aula import divisao
from src.avaliacao import escala, metricas
from src.dados import SINTOMAS, CONDICOES
from src.otimizar import aprender, inferir
from src.painel import ler

R = Path("resultados/aula")
UNIDADE = ["taxa_unidade", "volume_unidade", "local_1", "local_3", "local_12"]
CENARIOS = ["Base", "Sem unidade", "Clínica", "Clínica sem unidade"]


PARCIAIS = ["Sem taxa", "Sem volumes"]


def entradas(x, cenario):
    """Recebe os 43 campos já imputados com as medianas do ajuste."""
    if cenario not in CENARIOS + PARCIAIS:
        raise ValueError(cenario)
    if cenario == "Sem taxa":
        return x.drop(columns=UNIDADE[:1])
    if cenario == "Sem volumes":
        return x.drop(columns=UNIDADE[1:])
    if "unidade" in cenario:
        x = x.drop(columns=UNIDADE)
    if cenario.startswith("Clínica"):
        sintomas = x[SINTOMAS].sum(axis=1)
        condicoes = x[CONDICOES].sum(axis=1)
        x = x.assign(
            sintomas=sintomas,
            condicoes=condicoes,
            idade_condicoes=x.idade * condicoes,
            tempo_sintomas=x.log_dias * sintomas,
        )
    return x


def corte(y, p, beta):
    prec, rec, t = precision_recall_curve(y, p)
    f = (1 + beta**2) * prec * rec / (beta**2 * prec + rec + 1e-15)
    return float(t[f[:-1].argmax()])


def avaliar(y, p, classes, t):
    m = metricas(y, p, t)
    m["f2"] = 5 * m["VP"] / (5 * m["VP"] + 4 * m["FN"] + m["FP"])
    m["graves"] = int(((p >= t) & (classes == 12)).sum())
    m["total_graves"] = int((classes == 12).sum())
    return m


def rodada(ano, cenario, seed, tratamento=None):
    d = ler(*range(2022, ano))
    a, b, c = divisao(d, ano - 1)
    if tratamento is not None:
        a = tratamento.ajuste(d, a)
    med = d.loc[a, ["idade", "dias"]].median()
    x = transformar(d, med)
    imp = escala()[0].fit(x.loc[a])

    if tratamento is not None:
        tratamento.fit(x.loc[a])

    def montar(quadro):
        dados = pd.DataFrame(imp.transform(quadro), columns=x.columns)
        if tratamento is not None:
            return tratamento.transform(dados)
        return entradas(dados, cenario)

    X = montar(x)
    y = d.classe.gt(10).to_numpy().astype(int)
    if seed is None:
        # Mantemos o mesmo alpha para isolar a mudança das entradas.
        modelo = DecisionTreeClassifier(random_state=42, ccp_alpha=0.00003).fit(
            X.iloc[a], y[a]
        )
        ep = 0

        def prever(v):
            return modelo.predict_proba(v)[:, 1]
    else:
        pad = (escala()[1] if tratamento is None else tratamento.escalador()).fit(
            X.iloc[a]
        )
        rede, _, ep = aprender(
            pad.transform(X.iloc[a]),
            y[a],
            pad.transform(X.iloc[b]),
            y[b],
            seed=seed,
            gamma=0,
            modo="32",
            passos=len(a) // 512,
        )

        def prever(v):
            return inferir(pad.transform(v), rede)

    p = prever(X.iloc[c])
    cortes = {beta: corte(y[c], p, beta) for beta in (1, 2)}
    teste = ler(ano)
    q = prever(montar(transformar(teste, med)))
    linhas = []
    for beta, t in cortes.items():
        for fase, classes, escore in [
            ("validação", d.classe.to_numpy()[c], p),
            ("teste", teste.classe.to_numpy(), q),
        ]:
            linhas.append(
                dict(
                    ano=ano,
                    modelo="MLP" if seed else "CART",
                    cenario=cenario,
                    seed=seed or 42,
                    epoca=ep,
                    p=X.shape[1],
                    criterio=f"F{beta}",
                    fase=fase,
                    **avaliar((classes > 10).astype(int), escore, classes, t),
                )
            )
    if tratamento is not None:
        for linha in linhas:
            linha["n_ajuste"] = len(a)
    return linhas


def executar(parcial=False):
    cenarios = PARCIAIS if parcial else CENARIOS
    R.mkdir(exist_ok=True, parents=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        saida = Parallel(n_jobs=4, verbose=10)(
            delayed(rodada)(ano, cenario, seed)
            for ano in (2025, 2024)
            for seed in (42, None, 17, 73)
            for cenario in cenarios
        )
    df = pd.DataFrame([r for grupo in saida for r in grupo])
    df.to_csv(R / ("unidade.csv" if parcial else "variantes.csv"), index=False)
    return df


if __name__ == "__main__":
    executar()

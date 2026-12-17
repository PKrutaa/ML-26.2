"""Curva de aprendizado e diagnósticos no Nordeste. Nenhuma ficha é exportada."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import average_precision_score, f1_score

from src.amostra import transformar
from src.aula import divisao
from src.avaliacao import escala, limiar
from src.otimizar import aprender, inferir
from src.painel import ler
from src.tratamentos import Tratamento
from src.variantes import R, avaliar

FRACOES = (1, 5, 10, 20, 40, 60, 80, 100)
SEEDS = (42, 17, 73)


def amostra(d, a, pct, seed):
    if pct == 100:
        return a
    # Prefixos de uma permutação por ano e classe, aninhados dentro de cada semente.
    rng = np.random.default_rng(seed)
    grupos = d.loc[a].groupby(["ano", "classe"]).groups
    return np.concatenate(
        [rng.permutation(g)[: round(len(g) * pct / 100)] for g in grupos.values()]
    )


def referencia(pct=100, seed=42):
    d = ler(2022, 2023, 2024)
    a, b, c = divisao(d)
    a = amostra(d, a, pct, seed)
    med = d.loc[a, ["idade", "dias"]].median()
    x = transformar(d, med)
    pre = escala()
    imp, pad = pre[0], pre[1]
    imp.fit(x.loc[a])
    tr = Tratamento("Indicadores").fit(x.loc[a])

    def montar(quadro):
        return tr.transform(pd.DataFrame(imp.transform(quadro), columns=x.columns))

    X = montar(x)
    pad.fit(X.iloc[a])

    def aplicar(quadro):
        return pad.transform(montar(transformar(quadro, med)))

    partes = [(pad.transform(X.iloc[i]), d.classe.to_numpy()[i]) for i in [a, b, c]]
    teste = ler(2025)
    partes.append((aplicar(teste), teste.classe.to_numpy()))
    return partes, aplicar, list(X.columns)


def coortes():
    d = ler(2022, 2023, 2024)
    t = ler(2025)
    validos = ~t.grupo.isin(["", "0000000", "000000"])
    vistos = t.grupo.isin(d.grupo)
    return {
        "Todas": np.ones(len(t), dtype=bool),
        "Vistas": (validos & vistos).to_numpy(),
        "Novas": (validos & ~vistos).to_numpy(),
    }


def treinar(partes, seed, nome, grupos):
    (A, y), (B, z), (C, v), (T, r) = partes
    rede, _, ep = aprender(
        A,
        (y > 10).astype(int),
        B,
        (z > 10).astype(int),
        seed,
        0,
        "32",
        len(A) // 512,
        l2=0.0001,
    )
    pc = inferir(C, rede)
    t = limiar((v > 10).astype(int), pc)
    qt = inferir(T, rede)
    resultados = []
    for fase, k, p in [("Validação", v, pc)] + [
        (nome_g, r[i], qt[i]) for nome_g, i in grupos.items()
    ]:
        resultados.append(
            {
                "treino": nome,
                "seed": seed,
                "epoca": ep,
                "n": len(y),
                "positivos": int((y > 10).sum()),
                "fase": fase,
                "avaliados": len(k),
                **avaliar((k > 10).astype(int), p, k, t),
            }
        )
    return resultados, rede, t


def ambiguos(partes, nomes):
    A, y = partes[0]
    dados = pd.DataFrame(A, columns=nomes)
    saida = []
    for nome, cols in [("Individuais", nomes[:31]), ("Completas", nomes)]:
        # Igualdade exata depois da imputação e escala. Agrupar sem usar o alvo.
        s = (
            pd.Series((y > 10).astype(int))
            .groupby(dados.groupby(cols, sort=False).ngroup())
            .agg(["sum", "size"])
        )
        conflito = s[(s["sum"] > 0) & (s["sum"] < s["size"])]
        saida.append(
            [
                nome,
                len(cols),
                len(s),
                len(conflito),
                conflito["size"].sum(),
                conflito["sum"].sum(),
                np.minimum(conflito["sum"], conflito["size"] - conflito["sum"]).sum(),
            ]
        )
    pd.DataFrame(
        saida,
        columns=[
            "entradas",
            "p",
            "perfis",
            "conflitos",
            "fichas",
            "positivos",
            "erros_minimos",
        ],
    ).to_csv(R / "ambiguidade.csv", index=False)


def importancia(C, v, rede, t, nomes, seed):
    y = v > 10
    rng = np.random.default_rng(seed)
    p = inferir(C, rede)
    ap = average_precision_score(y, p)
    f = f1_score(y, p >= t)
    grupos = {n: [i] for i, n in enumerate(nomes)}
    for bloco, prefixos in [
        ("Unidade", ("taxa_unidade", "volume_unidade", "local_")),
        ("Município", ("taxa_cidade", "volume_cidade", "municipal_")),
        ("Idade", ("idade",)),
        ("Dias", ("log_dias", "dia_")),
    ]:
        grupos["Bloco " + bloco] = [
            i
            for i, n in enumerate(nomes)
            if n.removeprefix("extremo_").startswith(prefixos)
        ]
    saida = []
    for rep in range(5):
        idx = rng.permutation(len(y))
        tmp = C.copy()
        for nome, cols in grupos.items():
            tmp[:, cols] = C[idx][:, cols] if len(cols) > 1 else C[idx, cols[0], None]
            q = inferir(tmp, rede)
            saida.append(
                [
                    seed,
                    rep,
                    nome,
                    len(cols),
                    ap - average_precision_score(y, q),
                    f - f1_score(y, q >= t),
                ]
            )
            tmp[:, cols] = C[:, cols]
    return pd.DataFrame(
        saida, columns=["seed", "repeticao", "campo", "p", "queda_ap", "queda_f1"]
    )


def curva(pct, seed):
    partes, _, nomes = referencia(pct, seed)
    res, rede, t = treinar(partes, seed, str(pct), coortes())
    if pct == 100:
        if seed == 42:
            ambiguos(partes, nomes)
        imp = importancia(*partes[2], rede, t, nomes, seed)
    else:
        imp = None
    A, y = partes[0]
    treino = f1_score(y > 10, inferir(A, rede) >= t)
    for linha in res:
        linha["f1_ajuste"] = treino
    return res, imp


def executar():
    R.mkdir(exist_ok=True, parents=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        out = Parallel(n_jobs=3, verbose=10)(
            delayed(curva)(p, s) for p in FRACOES for s in SEEDS
        )
    pd.DataFrame([linha for res, _ in out for linha in res]).to_csv(
        R / "curva_volume.csv", index=False
    )
    pd.concat([i for _, i in out if i is not None]).to_csv(
        R / "permutacao.csv", index=False
    )


if __name__ == "__main__":
    executar()

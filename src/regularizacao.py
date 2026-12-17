"""Experimentos pareados com penalizações nos pesos das duas camadas da MLP."""

import pandas as pd
from joblib import Parallel, delayed, parallel_config

from src.amostra import transformar
from src.aula import divisao
from src.avaliacao import escala, limiar
from src.otimizar import aprender, inferir
from src.painel import ler
from src.tratamentos import Tratamento
from src.variantes import R, avaliar

# A combinação divide a intensidade total 0,0001 em partes iguais.
GRADE = {
    "Sem penalidade": (0, 0),
    **{f"L1 {v}": (float(v), 0) for v in ["1e-5", "1e-4", "1e-3"]},
    **{f"L2 {v}": (0, float(v)) for v in ["1e-5", "1e-4", "1e-3", "1e-2"]},
    "Elastic Net": (5e-5, 5e-5),
}


def preparar(ano, cenario):
    d = ler(*range(2022, ano))
    a, b, c = divisao(d, ano - 1)
    med = d.loc[a, ["idade", "dias"]].median()
    x = transformar(d, med)
    pre = escala()
    imp, pad = pre[0], pre[1]
    imp.fit(x.loc[a])
    tr = Tratamento(cenario).fit(x.loc[a])

    def montar(quadro):
        return tr.transform(pd.DataFrame(imp.transform(quadro), columns=x.columns))

    X = montar(x)
    pad.fit(X.iloc[a])
    partes = [(pad.transform(X.iloc[i]), d.classe.to_numpy()[i]) for i in [a, b, c]]
    teste = ler(ano)
    partes.append(
        (pad.transform(montar(transformar(teste, med))), teste.classe.to_numpy())
    )
    return partes


def ensaio(partes, ano, cenario, nome, seed, largura=16):
    (A, y), (B, z), (C, v), (T, r) = partes
    l1, l2 = GRADE[nome]
    rede, _, ep = aprender(
        A,
        (y > 10).astype(int),
        B,
        (z > 10).astype(int),
        seed,
        0,
        "32",
        len(A) // 512,
        l1=l1,
        l2=l2,
        largura=largura,
    )
    pc = inferir(C, rede)
    t = limiar((v > 10).astype(int), pc)
    dados = {
        "ano": ano,
        "cenario": cenario,
        "penalidade": nome,
        "l1": l1,
        "l2": l2,
        "seed": seed,
        "p": A.shape[1],
        "epoca": ep,
        "limiar": t,
    }
    for fase, classes, p in [
        ("ajuste", y, inferir(A, rede)),
        ("validacao", v, pc),
        ("teste", r, inferir(T, rede)),
    ]:
        m = avaliar((classes > 10).astype(int), p, classes, t)
        dados.update({f"{fase}_{k}": valor for k, valor in m.items() if k != "limiar"})
    dados["Ein"] = 1 - dados["ajuste_acuracia"]
    dados["Eout"] = 1 - dados["teste_acuracia"]
    dados["gap_erro"] = dados["Eout"] - dados["Ein"]
    dados["gap_f1"] = dados["ajuste_f1"] - dados["teste_f1"]
    return dados


def executar():
    R.mkdir(exist_ok=True, parents=True)
    resultados = []
    with (
        parallel_config(backend="loky", inner_max_num_threads=1),
        Parallel(n_jobs=5, verbose=10) as paralelo,
    ):
        for ano in [2025, 2024]:
            for cenario in ["Base", "Indicadores"]:
                print(ano, cenario, flush=True)
                partes = preparar(ano, cenario)
                resultados.extend(
                    paralelo(
                        delayed(ensaio)(partes, ano, cenario, nome, seed)
                        for nome in GRADE
                        for seed in [42, 17, 73]
                    )
                )
                del partes
    df = pd.DataFrame(resultados)
    df.to_csv(R / "regularizacao.csv", index=False)
    return df


if __name__ == "__main__":
    executar()

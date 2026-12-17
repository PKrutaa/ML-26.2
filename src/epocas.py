"""Repete a MLP da aula por 60 épocas, sem interromper após cinco épocas sem melhora."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.amostra import transformar
from src.aula import divisao
from src.avaliacao import escala, limiar, metricas
from src.otimizar import aprender, inferir
from src.painel import ler

R = Path("resultados/aula")
DESTINO = R / "epocas60"


def executar():
    d = ler(2022, 2023, 2024)
    a, b, c = divisao(d)
    y = d.classe.gt(10).to_numpy().astype(int)
    medianas = d.loc[a, ["idade", "dias"]].median()
    X = transformar(d, medianas)
    pre = escala().fit(X.loc[a])
    A, B, C = [pre.transform(X.loc[i]) for i in (a, b, c)]
    original = pd.read_csv(R / "aprendizado.csv", index_col=0)
    referencia = int(original.parada.idxmax())
    pesos = {referencia: None, 60: None}
    registro = []
    with threadpool_limits(limits=1):
        rede, _, melhor = aprender(
            A,
            y[a],
            B,
            y[b],
            seed=42,
            gamma=0,
            modo="32",
            passos=len(a) // 512,
            registro=registro,
            epocas=60,
            paciencia=None,
            checkpoints=pesos,
        )
    curva = pd.DataFrame(registro).set_index("epoca")
    print(curva.tail(), melhor, flush=True)
    assert len(curva) == 60
    np.testing.assert_allclose(curva.loc[original.index], original, rtol=0, atol=1e-12)
    pesos[melhor] = rede
    cortes = {ep: limiar(y[c], inferir(C, p)) for ep, p in pesos.items()}
    teste = ler(2025)
    T = pre.transform(transformar(teste, medianas))
    z = teste.classe.gt(10).astype(int).to_numpy()
    linhas = []
    for ep, p in sorted(pesos.items()):
        for fase, x, alvo in [
            ("ajuste", A, y[a]),
            ("validacao", C, y[c]),
            ("teste", T, z),
        ]:
            m = metricas(alvo, inferir(x, p), cortes[ep])
            if ep == referencia:
                antigo = pd.read_csv(R / f"{fase}.csv", index_col=0).loc["MLP"]
                np.testing.assert_allclose(
                    [m[k] for k in antigo.index if k in m],
                    [antigo[k] for k in antigo.index if k in m],
                    atol=1e-10,
                    rtol=0,
                )
            linhas.append(dict(epoca=ep, fase=fase, **m))
    tabela = pd.DataFrame(linhas)
    print(tabela.to_string(index=False))
    DESTINO.mkdir(exist_ok=True)
    curva.to_csv(DESTINO / "curva.csv")
    tabela.to_csv(DESTINO / "metricas.csv", index=False)
    desenhar(curva, referencia, melhor)
    np.savez(
        DESTINO / "pesos.npz",
        **{f"ep{ep}_{k}": q for ep, p in pesos.items() for k, q in zip("wbuc", p)},
    )


def desenhar(curva, referencia, melhor):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for col, cor, nome in [
        ("ajuste", "#4054c3", "Treino"),
        ("parada", "#00736b", "Validação de parada"),
    ]:
        ax.plot(curva.index, curva[col], label=nome, color=cor, linewidth=2)
    ax.set_title(
        "Precisão média (AP) da MLP ao longo de 60 épocas",
        loc="left",
        weight="bold",
        fontsize=17,
        pad=15,
    )
    ax.axvline(29, linestyle=":", color="#7b8794", label="Parada original (29)")
    for ep in sorted({referencia, melhor, len(curva)}):
        ap = curva.loc[ep, "parada"]
        ax.scatter(ep, ap, color="#00736b", s=55, zorder=4)
        ax.annotate(
            f"Época {ep} · {ap:.2%}".replace(".", ","),
            (ep, ap),
            xytext=(0, 15 if ep != 60 else -34),
            textcoords="offset points",
            ha="center" if ep != 60 else "right",
            weight="bold",
            color="#064c4a",
        )
    ax.set_ylim(0.255, 0.37)
    ax.set_xticks([1, 5, 10, 15, 20, 24, 29, 35, 40, 44, 50, 55, 60])
    ax.set_xlabel("Época")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dae3ed")
    ax.legend(frameon=False, loc="lower right", ncol=3)
    fig.savefig(DESTINO / "curva.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    executar()

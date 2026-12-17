"""Lê somente os resultados salvos. Não ajusta modelos nem acessa microdados."""

import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

AZUL, VERDE, TINTA = "#354ac1", "#00736b", "#142338"


def imagem(base64, legenda):
    return f'<img src="data:image/png;base64,{base64}" alt="{legenda}">'


def figura(largura, altura):
    fig, ax = plt.subplots(figsize=(largura, altura), layout="constrained")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=14, pad=8, colors=TINTA)
    ax.set_axisbelow(True)
    return fig, ax


def salvar(fig, legenda):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, transparent=True)
    plt.close(fig)
    return imagem(b64encode(buf.getvalue()).decode(), legenda)


def distribuicao(classes):
    totais = classes.sum(axis=1)
    fig, ax = figura(11, 2.25)
    for i, valor in enumerate(totais):
        prop = valor / totais.sum()
        ax.barh(2 - i, prop, height=0.55, color=AZUL if not i else VERDE)
        txt = f"{valor:,}".replace(",", ".") + f"  ({prop:.2%})".replace(".", ",")
        ax.text(
            prop + 0.016,
            2 - i,
            txt,
            va="center",
            fontsize=14,
            weight="bold",
            color=TINTA,
        )
    ax.set_yticks([2, 1, 0], ["Sem alarme", "Com sinais de alarme", "Dengue grave"])
    ax.set_xlim(0, 1.33)
    ax.set_xticks([])
    return salvar(fig, "Fichas por classificação final no teste de 2025")


def aprendizado(curva):
    fig, ax = figura(7.4, 4.6)
    for campo, titulo, cor in [
        ("ajuste", "Treino", AZUL),
        ("parada", "Validação", VERDE),
    ]:
        ax.plot(curva.index, curva[campo], label=titulo, color=cor, linewidth=3)
    ep = curva.parada.idxmax()
    ax.axvline(ep, color=TINTA, linestyle=":", linewidth=1.6)
    ax.scatter(ep, curva.parada.max(), s=90, color=VERDE, zorder=4)
    ax.set_xticks([1, 5, 10, 15, 20, ep, curva.index[-1]])
    ax.set_xlabel("Época", fontsize=14)
    ax.set_yticks([0.26, 0.28, 0.30, 0.32, 0.34, 0.36])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#c5dae3")
    ax.legend(frameon=False, loc="lower right", fontsize=14)
    return salvar(fig, "Precisão média no treino e na validação por época")


def erros(teste):
    fig, ax = figura(10.5, 3.6)
    nomes = ["CART inicial", "CART podada", "MLP"]
    for campo, cor, rotulo, desloc in [
        ("Ein", AZUL, "Treino (Ein)", 0.18),
        ("Eout", VERDE, "Teste (Eout)", -0.18),
    ]:
        for i, nome in enumerate(nomes):
            valor = teste.loc[nome, campo]
            y = 2 - i + desloc
            ax.barh(y, valor, height=0.30, color=cor, label=rotulo if not i else None)
            ax.text(
                valor + 0.001,
                y,
                f"{valor:.2%}".replace(".", ","),
                va="center",
                fontsize=14,
                color=TINTA,
            )
    ax.set_xlim(0, 0.102)
    ax.set_xticks([])
    ax.set_yticks([2, 1, 0], nomes)
    ax.legend(frameon=False, loc="lower right", fontsize=14)
    return salvar(fig, "Percentual de erros no treino e no teste, por modelo")


def arvores():
    notebook = json.loads(Path("notebooks/Dengue.ipynb").read_text())
    for celula in notebook["cells"]:
        if "plot_tree(" in "".join(celula["source"]):
            for saida in celula["outputs"]:
                if png := saida.get("data", {}).get("image/png"):
                    return imagem(
                        "".join(png), "Primeiros níveis da CART antes e depois da poda"
                    )
    raise ValueError("O notebook precisa conter a figura das árvores.")

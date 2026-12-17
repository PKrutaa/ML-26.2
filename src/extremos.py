"""Auditoria exploratória da amostra de ajuste, sem excluir fichas."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.dados import extrair


def intervalos(d):
    partes = []
    for ano in sorted(d.ano.unique()):
        linhas, fluxo = extrair(
            ano, True, contexto=True, painel="NE", auditar_dias=True
        )
        fechadas = linhas.loc[linhas.fechado]
        painel = d.loc[d.ano.eq(ano)]
        assert np.array_equal(fechadas.ID_UNIDADE, painel.grupo)
        assert np.array_equal(fechadas.classe, painel.classe)
        original = fluxo["dias_originais"].loc[fechadas.index]
        partes.append(pd.Series(original.to_numpy(), index=painel.index))
    bruto = pd.concat(partes).reindex(d.index)
    assert np.allclose(bruto.where(bruto >= 0).clip(upper=30), d.dias, equal_nan=True)
    return bruto


def auditar(ajuste, dias):
    campos = {
        "Idade (anos)": ajuste.idade,
        "Até a notificação (dias)": dias.loc[ajuste.index],
        "Taxa histórica da unidade (%)": 100 * np.exp(ajuste.taxa_unidade),
        "Volume anual da unidade (fichas)": np.expm1(ajuste.volume_unidade).round(),
    }
    resumo = []
    for nome, s in campos.items():
        q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
        margem = 1.5 * (q3 - q1)
        baixo, alto = q1 - margem, q3 + margem
        fora = (s < baixo) | (s > alto)
        resumo.append(
            dict(
                campo=nome,
                n=s.count(),
                q1=q1,
                mediana=med,
                q3=q3,
                inferior=baixo,
                superior=alto,
                maximo=s.max(),
                extremos=fora.sum(),
                percentual=100 * fora.sum() / s.count(),
            )
        )
    return campos, pd.DataFrame(resumo).set_index("campo")


def grafico(campos, resumo):
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.4))
    fig.subplots_adjust(
        top=0.77, bottom=0.15, left=0.055, right=0.96, wspace=0.19, hspace=0.9
    )
    azul = "#14354d"
    fig.text(
        0.04,
        0.92,
        "Dengue no Nordeste  |  Valores extremos no ajuste",
        fontsize=19,
        color=azul,
        weight="bold",
    )
    fig.text(
        0.04,
        0.85,
        "Caixa = 50% centrais     •     Traço escuro = mediana     •     Pontos laranja = valores fora dos limites de Tukey",
        color=azul,
        fontsize=11,
    )
    ticks = [
        [0, 20, 40, 60, 80, 100, 120],
        [0, 1, 3, 5, 11, 30, 90, 307],
        [0, 1, 3, 6, 15, 30, 66],
        [0, 1, 5, 13, 50, 149, 500, 2000, 5328],
    ]
    for i, (ax, (nome, s)) in enumerate(zip(axes.flat, campos.items())):
        linha = resumo.loc[nome]
        ax.boxplot(
            s.dropna(),
            orientation="horizontal",
            patch_artist=True,
            widths=0.48,
            boxprops=dict(facecolor="#81d4c4", edgecolor="#00786d"),
            medianprops=dict(color=azul, linewidth=3),
            whiskerprops=dict(color=azul),
            flierprops=dict(
                marker="o", markersize=3, markerfacecolor="#d9621a", markeredgewidth=0
            ),
        )
        if i:
            ax.set_xscale("function", functions=(np.log1p, np.expm1))
        ax.set_xticks(ticks[i], labels=ticks[i])
        ax.set_yticks([])
        ax.set_xlim(-0.08 if i else -2, ticks[i][-1] * 1.1 if i else 123)
        ax.set_title(nome, loc="left", fontsize=12, weight="bold", color=azul)
        ax.set_title(
            f"{linha.percentual:.2f}%".replace(".", ","),
            loc="right",
            color="#ad4911",
            weight="bold",
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, labelcolor=azul)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.text(
        0.04,
        0.026,
        "Percentuais por ficha válida. Eixos em log(1 + x), exceto idade. Limites calculados na escala original.",
        fontsize=10,
        color=azul,
    )
    return fig

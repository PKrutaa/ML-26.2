"""Gera sete telas autocontidas a partir dos resultados consolidados."""

from pathlib import Path

import pandas as pd

R = Path("resultados/aula")


def dados(nome):
    return pd.read_csv(R / f"{nome}.csv", index_col=0)


def fmt(x, casas=2):
    return f"{x:.{casas}%}".replace(".", ",")


def inteiro(x):
    return f"{x:,.0f}".replace(",", ".")


def bloco(valor, legenda):
    return f'<div class="numero"><strong>{valor}</strong>{legenda}</div>'


def barras(valores):
    return "".join(
        f'<div class="linha"><label>{nome}</label><div class="trilho"><i style="width:{100 * v:.3f}%"></i></div><b>{fmt(v)}</b></div>'
        for nome, v in valores
    )


def tela(tema, titulo, corpo):
    paginas.append(
        f"<section><header>UFPB &nbsp; / &nbsp; {tema}<span>{len(paginas) + 1:02d} &nbsp; / &nbsp; 07</span></header><article><h2>{titulo}</h2>{corpo}</article></section>"
    )


paginas = []
val, teste = dados("validacao"), dados("teste")
cart = teste.loc["CART podada"]
positivos = cart.VP + cart.FN
assert val.f1.idxmax() == "CART podada"
tela(
    "Aprendizagem de Máquina · 2026.2",
    "Dengue no Nordeste",
    f"""
<p class="pergunta">As fichas do SINAN permitem identificar <em>dengue com sinais de alarme ou dengue grave</em>?</p>
<div class="numeros">{bloco("562.231", "notificações do SINAN")}{bloco("2022–2025", "Nordeste brasileiro")}{bloco("2 modelos", "Rede neural e árvore de decisão")}</div>
<small>Fonte · Ministério da Saúde, SINAN / DATASUS</small>""",
)
tela(
    "Dados e preparo",
    "Por que usar o F1?",
    f"""
<div class="colunas"><div><div class="grande">2,57%</div><p>das fichas de ajuste tinham sinais de alarme ou dengue grave.</p>
<p>O F1 combina a precisão dos alertas e a proporção de positivos detectados.</p></div>
<div><h3>Separação temporal</h3>
<dl><dt>Ajuste · 2022 a 2024</dt><dd>418.705</dd><dt>Parada · 2024</dt><dd>36.606</dd><dt>Limiar · 2024</dt><dd>36.606</dd><dt>Teste · 2025</dt><dd>70.314</dd></dl></div></div>
<aside>Em 2025, prever sempre a classe mais comum daria {fmt(1 - positivos / 70314)} de acurácia e F1 zero.</aside>""",
)
tela(
    "Método",
    "Mesmas 43 entradas para os dois modelos",
    """
<p>Usamos dados individuais, sintomas, comorbidades e histórico local. Excluímos os campos que definem diretamente alarme e gravidade.</p>
<div class="colunas modelos"><div><h3>Rede neural · MLP</h3><strong>43 → 16 → 1</strong><p>Uma camada oculta com ReLU e saída sigmoide. Padronização pelo ajuste e 32 positivos por lote de 512.</p><b>Melhor época &nbsp; 24</b></div>
<div><h3>Árvore de decisão · CART</h3><strong>14.647 → 53 folhas</strong><p>Poda por custo-complexidade. Cinco dobras separadas por unidade de saúde para escolher a penalização.</p><b>α &nbsp; 0,00003</b></div></div>
<small>Os valores ausentes foram preenchidos com medianas do ajuste.</small>""",
)
linhas = ""
for nome in ["CART inicial", "MLP", "CART podada"]:
    x = teste.loc[nome]
    linhas += (
        f"<tr><th>{nome}</th>"
        + "".join(
            f"<td>{fmt(v)}</td>"
            for v in [val.loc[nome, "f1"], x.f1, x.precisao, x.recall]
        )
        + "</tr>"
    )
tela(
    "Resultados · comparação principal",
    "A poda quase dobrou o F1 no teste",
    f"""
<p>A árvore podada venceu na validação de 2024. Em 2025, a diferença entre ela e a rede foi de apenas <b>0,16 ponto percentual</b>.</p>
<table><thead><tr><th>Modelo</th><td>F1 · validação</td><td>F1 · teste</td><td>Precisão¹</td><td>Recall¹</td></tr></thead><tbody>{linhas}</tbody></table>
<aside>A poda reduziu a diferença entre os erros de ajuste e teste de 8,44 para 1,74 pontos percentuais.</aside><small>¹ Teste de 2025 com os limiares definidos em 2024.</small>""",
)
exp = dados("expansao").query("fase=='Todas'").groupby(level=0).f1.mean()
tela(
    "Análise complementar · volume de dados",
    "Mais fichas não elevaram o F1 regional",
    f"""
<p>Testamos uma MLP com L2 e quatro indicadores de valores extremos. Todos os treinos foram avaliados nas mesmas 70.314 fichas do Nordeste em 2025.</p>
<h3>F1 médio em três sementes</h3>
{barras([("Nordeste · 419 mil", exp["NE 2022–24"]), ("Brasil · 8,43 milhões", exp["BR 2022–24"]), ("Brasil + histórico · 8,71 milhões", exp["BR + NE antigo"])])}
<aside>O treino combinado elevou o recall de 39,22% para 44,26%, mas a precisão caiu de 31,65% para 28,42%.</aside>""",
)
h = (
    dados("reserva")
    .query("fase=='Reservados'")
    .groupby(level=0)
    .mean(numeric_only=True)
)
base, infra = h.loc["0 Base"], h.loc["4 Infraestrutura"]
tela(
    "Análise complementar · 186 hospitais",
    "O que ajuda em hospitais inéditos?",
    f"""
<p>Retiramos 186 hospitais do treino, da validação e dos históricos. O teste separado reuniu 4.480 notificações, com 422 positivos.</p>
<div class="numeros">{bloco(fmt(base.f1), "F1 da MLP de referência")}{bloco(fmt(infra.f1), "F1 com dados de infraestrutura")}{bloco("+" + inteiro(infra.VP - base.VP), "positivos detectados em média")}</div>
<aside>O ganho teve um custo. Os falsos alertas passaram de {inteiro(base.FP)} para {inteiro(infra.FP)} por treino, em média.</aside>
<small>Fonte · SINAN e CNES. Um sorteio de hospitais, três sementes da rede.</small>""",
)
tela(
    "Conclusão",
    "O que a árvore conseguiu identificar?",
    f"""
<div class="colunas"><div><div class="grande">{inteiro(cart.VP)} <em>de</em> {inteiro(positivos)}</div>
<p>positivos sinalizados em 2025 pela CART podada, escolhida na validação.</p></div>
<div><h3>Limites da avaliação</h3><p>A árvore deixou passar <b>{inteiro(cart.FN)} positivos</b>, incluindo 122 dos 202 casos graves.</p>
<p>A ficha pode ser atualizada ao longo do atendimento. O estudo é retrospectivo.</p></div></div>
<aside>O contexto hospitalar merece investigação em outro período. Os resultados ainda não demonstram segurança para triagem clínica.</aside>""",
)
assert len(paginas) == 7
html = (
    Path("scripts/slides.html").read_text().replace("<!-- telas -->", "".join(paginas))
)
Path("relatorio/apresentacao.html").write_text(html, encoding="utf-8")

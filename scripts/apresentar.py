"""Apresentação offline com notas de fala e métricas dos experimentos salvos."""

from base64 import b64encode
from pathlib import Path

import pandas as pd


def dados(nome):
    return pd.read_csv(Path("resultados/aula") / f"{nome}.csv", index_col=0)


def pct(x):
    return f"{x:.2%}".replace(".", ",")


def media(x):
    return f"{x:.1f}".replace(".", ",")


def n(x):
    return f"{x:,.0f}".replace(",", ".")


paginas = []
ms = '<a href="https://www.gov.br/saude/pt-br/assuntos/saude-de-a-a-z/d/dengue/dengue">Ministério da Saúde, Dengue</a>'
sinan = '<a href="https://portalsinan.saude.gov.br/images/documentos/Agravos/Dengue/DIC_DADOS_ONLINE.pdf#page=14">Ministério da Saúde, SINAN</a>'
arte = '<a href="https://www.slidescarnival.com/template/hospital-resident-practice-medical-center/182449/">SlidesCarnival para Canva</a>'


def tela(corpo, fala, fonte, classe="", foto=""):
    fundo = ""
    if foto:
        img = b64encode(Path(f"scripts/arte/{foto}.jpg").read_bytes()).decode()
        fundo = f'<div class="foto" style="background-image:url(data:image/jpeg;base64,{img})"></div>'
    paginas.append(
        f'<section class="{classe}">{fundo}<article>{corpo}</article>'
        f"<footer>{fonte}</footer><template><b>Fala sugerida</b><p>{fala}</p>"
        f"<small>{fonte}</small></template></section>"
    )


val, teste = dados("validacao"), dados("teste")
cart = teste.loc["CART podada"]
classes = dados("por_classe").iloc[:, :2]
positivos = cart.VP + cart.FN
total = positivos + cart.VN + cart.FP
assert val.f1.idxmax() == "CART podada"
assert classes.iloc[1:].sum().sum() == positivos
assert classes.sum().sum() == total

tela(
    """<p>UFPB, Aprendizagem de Máquina<br>2026.2</p>
    <h1>A febre<br>baixou.<br>O risco<br>passou?</h1><b>Dengue no Nordeste</b>""",
    "Imagine que alguém da sua família está com dengue. No quarto dia, a febre baixa e todo mundo respira aliviado. Só que a pessoa começa a sentir uma dor forte na barriga que não passa. O que mudou? Esse exemplo é fictício e ajuda a entender a pergunta do nosso estudo.",
    f"Design de {arte}",
    "capa",
    "capa",
)

tela(
    """<h2>Quando a febre baixa</h2>
    <p>É nessa fase que podem aparecer os primeiros sinais de piora.</p>
    <div><h3>Dengue com sinais de alarme</h3>
    <p>Dor abdominal intensa e contínua ou vômitos persistentes indicam risco de piora e exigem atendimento imediato.</p></div>
    <div><h3>Dengue grave</h3>
    <p>Já existe uma complicação, como choque, sangramento intenso ou comprometimento grave de um órgão.</p></div>""",
    "A dor do exemplo é um sinal de alarme. Ela indica que a pessoa precisa de avaliação urgente, mesmo que a febre tenha passado. Um exemplo de dengue grave ocorre quando tanto líquido sai dos vasos que a circulação fica comprometida e a pessoa entra em choque. Um sinal de alarme, por si só, não significa que isso vai acontecer.",
    ms,
    "clinica",
    "equipe",
)

tela(
    f"""<h2>O que as fichas de dengue revelam?</h2>
    <p>Usamos <b>562.231 notificações</b> do Nordeste de 2022 a 2025. Os modelos conseguem identificar quais fichas registram dengue com sinais de alarme ou dengue grave na classificação final?</p>
    <div class="dupla"><div><h3>Treino e validação</h3><p>De 2022 a 2024, usamos 418.705 fichas para treinar e 73.212 para validar os modelos.</p></div>
    <div><h3>Teste de 2025</h3><p>Das {n(total)} fichas, {n(classes.iloc[1].sum())} registraram sinais de alarme e {n(classes.iloc[2].sum())} registraram dengue grave.</p></div></div>
    <p>Juntamos essas duas categorias na classe positiva. As outras {n(cart.VN + cart.FP)} fichas do teste registraram dengue sem sinais de alarme.</p>""",
    "O SINAN é o Sistema de Informação de Agravos de Notificação. Cada linha representa uma notificação. Usamos o código 10 como classe negativa e os códigos 11 e 12 como positiva. Portanto, quando falamos em positivo, estamos falando de uma das duas classificações de interesse. Todos os grupos já têm dengue. Dividimos a validação em duas partes de 36.606 fichas para decidir quando parar o treino e qual limiar usar.",
    f"{sinan}, classificação final das notificações",
)

idade = dados("extremos").loc["Idade (anos)"]
tela(
    f"""<h2>Como preparamos as fichas?</h2>
    <table class="limpeza">
    <tr><td>Seleção</td><td>Mantivemos as notificações do Nordeste com datas válidas e uma das três classificações de dengue.</td></tr>
    <tr><td>Dados ausentes</td><td>Tratamos “ignorado” como dado ausente. Para as {n(418705 - idade.n)} idades em falta no treino, usamos a mediana de {n(idade.mediana)} anos.</td></tr>
    <tr><td>Valores extremos</td><td>Se a notificação levou mais de 30 dias desde o início dos sintomas, usamos 30 dias e mantivemos a ficha.</td></tr>
    <tr><td>Padronização</td><td>Na rede neural, subtraímos a média e dividimos pelo desvio padrão de cada variável, ambos calculados no treino.</td></tr></table>
    <p>Excluímos das entradas a classificação final, a internação e os campos que já indicavam alarme ou gravidade.</p>""",
    "Uma resposta em branco sobre um sintoma é diferente de uma resposta negativa. Primeiro preservamos essa diferença. Depois preenchemos os valores ausentes com medianas do treino. Um atraso de 45 dias, por exemplo, entra como 30. Também usamos os mesmos parâmetros do treino para padronizar a validação e o teste da rede. A árvore dispensa essa mudança de escala.",
    f"{sinan}, análise das fichas de treino",
)

linhas = ""
for nome in ["CART inicial", "CART podada", "MLP"]:
    x = teste.loc[nome]
    linhas += (
        f"<tr><td>{nome}</td>"
        + "".join(
            f"<td>{pct(v)}</td>"
            for v in [val.loc[nome, "f1"], x.f1, x.precisao, x.recall]
        )
        + "</tr>"
    )
tela(
    f"""<h2>Árvore de decisão ou rede neural?</h2>
    <p>Comparamos a árvore (CART) e a rede (MLP) com as mesmas 43 variáveis, incluindo sintomas, idade e histórico local.</p>
    <p>Sem emitir um único alerta, acertaríamos <b>{pct(1 - positivos / total)}</b> das fichas em 2025. Por isso usamos o F1, que combina a precisão dos alertas com a proporção de casos positivos que o modelo identifica.</p>
    <table><tr><th>Modelo</th><th>F1 em 2024</th><th>F1 em 2025</th><th>Precisão em 2025</th><th>Recall em 2025</th></tr>{linhas}</table>
    <p>Escolhemos a árvore podada pelo maior F1 na validação de 2024. No teste de 2025, a rede ficou 0,16 ponto percentual à frente.</p>""",
    "A poda simplificou a árvore de 14.647 para 53 folhas. A MLP tinha uma camada oculta com 16 neurônios e usou 32 positivos por lote de 512 fichas. A precisão responde quantos alertas acertamos. O recall responde quantos dos casos que procurávamos encontramos. Um modelo que nunca alerta tem F1 zero.",
    "Resultados do estudo com o SINAN, validação de 2024 e teste de 2025",
)

h = (
    dados("reserva")
    .query("fase=='Reservados'")
    .groupby(level=0)
    .mean(numeric_only=True)
)
base, infra = h.loc["0 Base"], h.loc["4 Infraestrutura"]
tela(
    f"""<h2>E nos hospitais que ficaram fora do treino?</h2>
    <p>Em um teste separado, deixamos 186 hospitais de fora do treino, da validação e dos históricos. A rede avaliou 4.480 fichas desses hospitais, das quais 422 tinham alarme ou gravidade.</p>
    <table><tr><th>Dados da rede neural</th><th>F1</th><th>Positivos detectados</th><th>Falsos alertas</th></tr>
    <tr><td>Sem dados de infraestrutura</td><td>{pct(base.f1)}</td><td>{n(base.VP)}</td><td>{media(base.FP)}</td></tr>
    <tr><td>Com dados de infraestrutura</td><td>{pct(infra.f1)}</td><td>{n(infra.VP)}</td><td>{media(infra.FP)}</td></tr></table>
    <p>Ao incluir informações sobre a estrutura e os serviços dos hospitais, a rede identificou em média <b>mais {n(infra.VP - base.VP)} casos positivos</b>. Também gerou <b>cerca de {n(infra.FP - base.FP)} alertas falsos a mais</b>.</p>""",
    "Aqui mudou tanto a rede quanto o conjunto de teste. Comparamos apenas as duas linhas desta tabela. Cruzamos as fichas com o Cadastro Nacional de Estabelecimentos de Saúde. Os dados podem refletir diferenças de atendimento ou de registro. Esse resultado não mostra que a estrutura do hospital causou a gravidade.",
    "SINAN e CNES, médias de três treinos da MLP no mesmo grupo de hospitais em 2025",
)

tela(
    f"""<h2>Quem ficou<br>sem alerta?</h2>
    <div><strong>{n(cart.FN)} de {n(positivos)}</strong><p>casos com sinais de alarme ou dengue grave passaram sem alerta pela árvore podada em 2025.</p></div>
    <p>Entre os {n(classes.iloc[2].sum())} casos de dengue grave, a árvore deixou passar <b>{n(classes.iloc[2, 0])}</b>.</p>
    <p>Estudamos fichas que a equipe pode atualizar ao longo do atendimento. Esses resultados não justificam usar o modelo na triagem.</p>""",
    "Voltando à pessoa do início, a queda da febre não garante que o risco passou. E o silêncio do modelo também não. A árvore encontrou 867 dos 2.428 casos de interesse, incluindo 80 casos graves. Para estudar previsão na chegada, precisaríamos registrar exatamente o que a equipe sabia naquele momento e acompanhar a evolução depois.",
    f"Teste de 2025, {sinan}",
    "fim",
    "consulta",
)

assert len(paginas) == 7
html = (
    Path("scripts/slides.html").read_text().replace("<!-- telas -->", "".join(paginas))
)
Path("relatorio/apresentacao.html").write_text(html, encoding="utf-8")

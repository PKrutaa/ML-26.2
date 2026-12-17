"""Apresentação offline com notas de fala e métricas dos experimentos salvos."""

from base64 import b64encode
from pathlib import Path

import graficos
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

base = dados("classes_por_ano").loc[[10, 11, 12], ["2022", "2023", "2024", "2025"]]
quantidade = base.to_numpy().sum()
assert quantidade == 418705 + 73212 + total
assert base["2025"].tolist() == classes.sum(axis=1).tolist()
alvo = base.loc[[11, 12]].to_numpy().sum()
tela(
    f"""<h2>Classificação das {n(quantidade)} fichas de dengue</h2>
    {graficos.distribuicao(base)}""",
    f"O gráfico reúne as notificações do Nordeste de 2022 a 2025. Cada ficha do SINAN representa uma notificação. Agrupamos os {n(alvo)} casos com sinais de alarme ou dengue grave na classe positiva, que corresponde a {pct(alvo / quantidade)} da base. Usamos 43 variáveis por ficha. De 2022 a 2024, foram 418.705 fichas para treino e duas amostras de 36.606 para validação da parada e do limiar. Avaliamos os modelos nas {n(total)} fichas de 2025.",
    f"{sinan}, Nordeste de 2022 a 2025",
    "distribuicao",
)

tela(
    """<h2>As 43 entradas da MLP</h2>
    <div class="dupla">
    <div><h3>31 da ficha individual</h3>
    <p><b>6 de perfil.</b> Idade, sexo e quatro indicadores de idade abaixo de 5, 12, 18 e 60 anos.</p>
    <p><b>21 clínicas.</b> Doze sinais e sintomas, como febre e vômitos, sete comorbidades, leucopenia e prova do laço.</p>
    <p><b>4 de tempo.</b> Dias entre os primeiros sintomas e a notificação e três indicadores de atraso de pelo menos 2, 4 e 7 dias.</p></div>
    <div><h3>12 entradas de contexto</h3>
    <p><b>Mês da notificação.</b> Dois valores, seno e cosseno, localizam o mês num círculo. Assim, dezembro e janeiro ficam lado a lado.</p>
    <p><b>Ano anterior.</b> Para a unidade e para o município, calculamos o total de fichas e a proporção de casos com alarme ou gravidade. São 4 entradas.</p>
    <p><b>Meses anteriores.</b> Contamos as notificações de 1, 3 e 12 meses atrás. São 3 contagens da unidade e 3 do município.</p></div></div>""",
    "Os dois modelos usam as mesmas 43 entradas. Uma ficha gera vários indicadores. Por exemplo, uma pessoa de 10 anos atende aos cortes abaixo de 12, 18 e 60 anos. Imagine um relógio com janeiro no 1 e dezembro no 12. Se usássemos só esses números, a diferença seria 11, embora os meses sejam vizinhos. Usamos duas coordenadas para marcar a posição do mês no relógio. O seno indica a posição horizontal e o cosseno, a vertical. Assim a rede pode aprender padrões que se repetem ao longo do ano. Suavizamos as taxas anuais com a média regional. Para uma notificação de abril de 2025, as contagens mensais vêm de março de 2025, janeiro de 2025 e abril de 2024, em cada um dos dois níveis geográficos. São meses específicos, sem acumular os intervalos. Aplicamos transformações logarítmicas aos volumes, às taxas e ao intervalo até a notificação.",
    f"{sinan}, variáveis usadas na MLP e na CART",
    "tecnica entradas",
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

fichas = int(dados("ajuste").loc["MLP", ["VP", "VN", "FP", "FN"]].sum())
validacao = quantidade - fichas - total
assert validacao == 2 * val.loc["MLP", ["VP", "VN", "FP", "FN"]].sum()
tela(
    f"""<h2>Como dividimos as {n(quantidade)} fichas?</h2>
    <p>Separamos os dados por ano para avaliar se os modelos reconheciam os casos de interesse em um período posterior ao treino.</p>
    <table><tr><th>Etapa</th><th>Período</th><th>Fichas</th><th>Proporção do total</th></tr>
    <tr><td>Treino</td><td>2022, 2023 e 70% de 2024</td><td>{n(fichas)}</td><td><b>{pct(fichas / quantidade)}</b></td></tr>
    <tr><td>Validação</td><td>30% de 2024</td><td>{n(validacao)}</td><td><b>{pct(validacao / quantidade)}</b></td></tr>
    <tr><td>Teste</td><td>2025</td><td>{n(total)}</td><td><b>{pct(total / quantidade)}</b></td></tr></table>
    <p>Dividimos a validação em dois grupos de {n(validacao / 2)} fichas. Um indicou quando parar o treino da rede. O outro serviu para escolher o limiar de classificação.</p>""",
    "Em 2024, sorteamos os grupos mantendo a proporção das classes, com semente 42. Aproveitamos os dois anos anteriores e a maior parte de 2024 para o treino. Assim, cada decisão de validação contou com uma amostra separada. Como já consultamos os dados de 2025 em outras rodadas, os resultados desse ano são exploratórios.",
    f"{sinan}, Nordeste de 2022 a 2025",
)

curva = dados("aprendizado")
epoca = curva.parada.idxmax()
tela(
    f"""<h2>Arquitetura da MLP e dimensão VC</h2>
    <div class="graf"><div>{graficos.arquitetura()}</div>
    <div><h3>Pesos e vieses</h3>
    <p>Camada oculta<br><b>(43 + 1) × 16 = 704</b></p>
    <p>Camada de saída<br><b>(16 + 1) × 1 = 17</b></p>
    <p><b>d<sub>VC</sub> ≈ 704 + 17 = 721</b></p></div></div>
    <p>A regra de ouro sugere pelo menos <b>10 × 721 = 7.210 exemplos</b>. Usamos <b>418.705 fichas</b> para treinar a rede.</p>""",
    "Cada neurônio oculto recebe as 43 variáveis e tem um viés próprio. O neurônio de saída recebe os 16 valores da camada oculta e também tem um viés. As reticências omitem parte dos neurônios no desenho. A sigmoide gera um escore. O limiar escolhido na validação foi 0,4078. O teorema de aproximação universal motiva testar uma camada oculta não linear suficientemente larga, sem garantir que 16 seja o melhor número. O total de 721 parâmetros é exato. A estimativa de VC e a regra de dez vezes são heurísticas e não garantem generalização.",
    "Arquitetura da rede na comparação principal, SINAN de 2022 a 2024",
    "tecnica",
)
lote = 512
por_epoca = fichas // lote
executadas = int(curva.index.max())
tela(
    f"""<h2>Quando paramos de treinar a rede?</h2>
    <div class="graf"><div><h3>Precisão média (AP) por época</h3>{graficos.aprendizado(curva)}</div>
    <div><h3>Por que lotes de 512 fichas?</h3>
    <p>Escolhemos {lote} fichas para limitar o uso de memória e reduzir a oscilação dos gradientes em relação a lotes menores.</p>
    <p>A seleção por classe garantiu positivos em cada lote. Fizemos <b>{por_epoca} atualizações por época</b>, com limite de 30 épocas.</p>
    <p>O melhor resultado foi <b>{pct(curva.parada.max())} na época {epoca}</b>. Após cinco épocas sem melhora, recuperamos esses pesos.</p></div></div>
    <p>As curvas de treino e validação não se afastam de forma persistente. Não há uma época clara de início de sobreajuste.</p>""",
    f"A parada antecipada encerrou o treino após {executadas} épocas e {n(executadas * por_epoca)} atualizações. O tamanho do lote limita a memória usada em cada passo. A amostragem por classe garante a presença de positivos. Escolhemos 512 como compromisso prático, sem afirmar que é o tamanho ótimo. Contamos somente lotes completos. A época 24 terminou após 19.608 atualizações. Restauramos os pesos da melhor época após cinco épocas sem melhora. Limitamos o custo a 30 épocas com parada antecipada. Usamos Adam e entropia cruzada. A AP resume o desempenho em vários limiares e difere do F1.",
    "SINAN, treino de 2022 a 2024 e validação de parada de 2024",
    "tecnica",
)
tela(
    f"""<h2>A poda reduziu a árvore a 53 folhas</h2>
    <div class="custo"><b>R<sub>α</sub>(T) = R(T) + α × |T|</b><p>R(T) é a impureza de Gini ponderada das folhas. |T| é o número de folhas e α é o custo por folha.</p></div>
    <div class="arvore">{graficos.arvores()}</div>
    <p>Testamos sete valores de α em cinco dobras por unidade. Com <b>α = 0,00003</b>, a árvore passou de 14.647 para 53 folhas e a profundidade caiu de 42 para 10.</p>""",
    "O algoritmo Minimal Cost-Complexity Pruning busca a subárvore de menor custo. A expressão |T| conta as folhas. Quanto maior o alfa, mais caro é manter um ramo. A primeira divisão usou a taxa histórica da unidade de saúde por ser o corte que mais reduziu a impureza de Gini. Na primeira divisão, um ramo reuniu 2.049 positivos em 6.215 fichas, cerca de 33%. O outro ficou com 2,12%. A taxa da unidade está transformada, por isso o corte é negativo. A poda por custo e complexidade penaliza o número de folhas. Cada dobra tinha cerca de 83.741 fichas de validação. Escolhemos o alfa com a maior precisão média entre as dobras.",
    "SINAN, primeiros níveis da árvore podada no treino de 2022 a 2024",
    "tecnica",
)


def gap(nome):
    x = teste.loc[nome]
    return f"{100 * (x.Eout - x.Ein):.2f}".replace(".", ",")


tela(
    f"""<h2>A poda reduziu o erro no teste</h2>
    <p>O erro é a porcentagem de fichas que o modelo classificou incorretamente.</p>
    {graficos.erros(teste)}
    <p>Com a poda, a diferença entre os erros de treino e teste caiu de <b>{gap("CART inicial")} para {gap("CART podada")} pontos percentuais</b>. Na rede, a diferença foi de {gap("MLP")} pontos percentuais.</p>""",
    "A árvore inicial quase zerou o erro de treino, mas errou mais no teste. Isso sugere sobreajuste. A poda aumentou o erro de treino e reduziu o de teste. A diferença entre os anos também pode influenciar esses números. Como a classe positiva é rara, o erro global sozinho não mostra se o modelo identifica os casos de interesse.",
    "SINAN, erro de classificação no treino de 2022 a 2024 e no teste de 2025",
    "tecnica erros",
)
linhas = ""
for nome in ["CART inicial", "CART podada", "MLP"]:
    x = teste.loc[nome]
    linhas += (
        f"<tr><td>{nome}</td>"
        + "".join(
            f"<td>{pct(v)}</td>" for v in [x.acuracia, x.precisao, x.recall, x.f1]
        )
        + "</tr>"
    )
tela(
    f"""<h2>O F1 dos dois modelos ficou perto de 34%</h2>
    <p>Escolhemos a CART podada pelo F1 na validação de 2024. Ela atingiu <b>{pct(val.loc["CART podada", "f1"])}</b> e a MLP, {pct(val.loc["MLP", "f1"])}.</p>
    <div><h3>Resultados no teste de 2025</h3>
    <table><tr><th>Modelo</th><th>Acurácia</th><th>Precisão</th><th>Recall</th><th>F1</th></tr>{linhas}</table></div>
    <p>A MLP ficou 0,16 ponto percentual à frente em F1. A árvore podada identificou <b>{n(cart.VP)} dos {n(positivos)} positivos</b>, contra {n(teste.loc["MLP", "VP"])} da rede.</p>
    <p class="ressalva">Já havíamos consultado 2025 em rodadas anteriores. A comparação é exploratória.</p>""",
    f"Se nunca emitíssemos alertas, teríamos {pct(1 - positivos / total)} de acurácia e F1 zero. A precisão mede a fração dos alertas que acertamos. O recall mede a fração de positivos que encontramos. O F1 é a média harmônica dessas medidas. Escolhemos os limiares em 2024. A CART podada usou 0,2051 e a rede, 0,4078. Precisaríamos de outro período ainda intocado para uma avaliação independente.",
    "SINAN, validação de limiar de 2024 e teste de 2025",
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
    f"""<h2>Conclusão</h2>
    <p>A poda elevou o F1 da árvore de <b>{pct(teste.loc["CART inicial", "f1"])} para {pct(cart.f1)}</b>. A rede atingiu {pct(teste.loc["MLP", "f1"])} no mesmo teste.</p>
    <p>A árvore identificou <b>{pct(cart.recall)} dos casos com alarme ou gravidade</b>. Esse desempenho é insuficiente para orientar a triagem.</p>
    <p>O próximo passo é testar os modelos em outro período, usando apenas os dados disponíveis na primeira consulta.</p>""",
    "A árvore podada venceu na validação e teve desempenho próximo ao da rede em 2025. A poda melhorou a generalização, mas a árvore encontrou apenas 867 dos 2.428 casos de interesse. A ficha pode mudar ao longo do atendimento. Para responder à pergunta inicial sobre o risco quando a febre baixa, precisaríamos acompanhar os pacientes desde a primeira consulta.",
    f"Teste de 2025, {sinan}",
    "fim",
    "consulta",
)

assert len(paginas) == 13
html = (
    Path("scripts/slides.html").read_text().replace("<!-- telas -->", "".join(paginas))
)
Path("relatorio/apresentacao.html").write_text(html, encoding="utf-8")

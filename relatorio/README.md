# Dengue no Nordeste brasileiro

**Aprendizagem de Máquina · UFPB · Centro de Informática · 2026.2**

## 1. Pergunta e aplicação

Entre as notificações de dengue, em que medida sintomas gerais, condições preexistentes, idade e sexo permitem distinguir os registros com sinais de alarme ou gravidade? O objetivo é medir a informação contida nas fichas de vigilância e verificar se os padrões de um ano se repetem no seguinte.

**Resultado principal.** A MLP teve o maior F1 no teste de 2023, com 11,36%. Detectou 294 dos 2.226 casos de interesse. A baixa sensibilidade limita a aplicação prática. O experimento não sustenta decisões clínicas individuais.

## 2. Fonte e população

Os arquivos DENGBR22 e DENGBR23 vêm do [SINAN, disponibilizado pelo DATASUS](https://datasus.saude.gov.br/transferencia-de-arquivos/). Usamos fichas de notificação reais das nove UFs do Nordeste. A região inclui a Paraíba e reúne mais observações da classe rara que um recorte estadual. O [dicionário oficial](https://portalsinan.saude.gov.br/images/documentos/Agravos/Dengue/DIC_DADOS_ONLINE.pdf) define a classificação final.

| Etapa | 2022 | 2023 |
|---|---:|---:|
| Registros nacionais lidos | 1.405.095 | 1.645.956 |
| Notificados no Nordeste | 243.094 | 104.876 |
| Classificações 10, 11 ou 12 no ano | 179.538 | 77.387 |
| Após os critérios de elegibilidade | 174.380 | 77.387 |
| Com alarme ou gravidade | 2.694 | 2.226 |

O programa verifica os arquivos por SHA-256, converte DBC em DBF com [blast-dbf](https://github.com/eaglebh/blast-dbf) e seleciona colunas pelo cabeçalho. Excluímos classificações fora da pergunta. No desenvolvimento exigimos encerramento entre a notificação e 31/12/2022, retirando 5.158 registros adicionais. Isso reduz o uso de desfechos futuros, mas pode desfavorecer casos de encerramento demorado. Os arquivos finais ainda podem incluir correções posteriores.

## 4.1. Preparação e exploração

A unidade é a notificação. A amostra total tem **N = 251.767** e **p = 21** entradas. X contém idade em anos, sexo registrado, 12 sintomas e sete condições preexistentes. O vetor y vale zero para dengue (10) e um para dengue com sinais de alarme (11) ou grave (12). O alvo combinado aumenta a quantidade de positivos. Só 297 registros do desenvolvimento tinham código 12.

Usamos 2022 para desenvolvimento e mantivemos todo o ano seguinte como teste externo. A divisão temporal resultou em 69,26% e 30,74% das linhas. Dentro de 2022, sorteamos 139.504 fichas para ajuste e 34.876 para validação, com semente 42 e estratificação pelos três códigos. Isso deixou 539 positivos na validação e 2.155 no ajuste. As dobras de validação cruzada da árvore usam apenas o ajuste.

Ignorados ficam ausentes. No ajuste faltavam 19 idades e 165 valores de sexo. Imputamos medianas aprendidas no ajuste. Nos indicadores binários isso reproduz a categoria majoritária. Para a rede, subtraímos a média e dividimos pelo desvio padrão do ajuste, evitando que a idade domine a escala dos indicadores. A árvore trabalha nas unidades originais com imputação reajustada em cada dobra.

![Sintomas em cada classe no ajuste](../resultados/sintomas.png)

Vômito aparece em 48,96% das respostas válidas na classe positiva e 20,31% na classe zero. Para náusea, as proporções são 45,94% e 27,92%. A ficha distingue vômito geral de vômito persistente. O segundo, os demais sinais específicos de alarme ou gravidade, a internação, os exames, a evolução e o óbito ficaram fora de X para reduzir vazamento do alvo.

## 4.2. Rede neural multicamada

O teorema de aproximação universal motiva o uso de uma camada oculta não linear suficientemente larga. Ele não especifica o número de unidades nem garante bom desempenho futuro. Pela aproximação da disciplina, usamos o número de parâmetros como estimativa da dimensão VC, e não como identidade teórica.

**dVC ≈ (21 + 1)h + (h + 1) = 23h + 1.** Os dois termos incluem os vieses. A regra N de ajuste ≥ 10 × dVC admite no máximo 606 unidades. Comparamos duas redes compactas, com 8 e 32 unidades ReLU, mantendo a mesma saída sigmoide.

| Unidades | Parâmetros | Mínimo de fichas | Melhor época | F1 de validação |
|---|---:|---:|---:|---:|
| 8 | 185 | 1.850 | 50 | 11,51% |
| 32 | 737 | 7.370 | 18 | 11,33% |

Treinamos com Adam e entropia cruzada binária. Um lote de 512 contém em média 7,9 positivos. O limite de 50 épocas controla o custo. Após cinco épocas sem melhora na perda de validação, restauramos os melhores pesos. Para cada rede, escolhemos o limiar que maximiza F1 na validação, dando importância tanto aos falsos positivos quanto aos negativos. O limiar da vencedora foi 0,06087.

![Perdas por época nas duas MLPs](../resultados/epocas.png)

Na rede de 32 unidades a perda de validação sobe de 0,073343 na época 18 a 0,073417 na época 23, enquanto a de ajuste cai de 0,072909 a 0,072542. É um sinal pequeno de sobreajuste a partir da época 19. Na de oito unidades, o mínimo ocorreu na última época, sem piora sustentada. O erro de classificação da vencedora foi 4,40% no ajuste e 4,50% na validação.

## 4.3. Árvore de decisão e regularização

A CART inicial dividiu os exemplos por impureza de Gini até obter 6.614 folhas e profundidade 39. A precisão média ao longo da curva precisão-recall (AP) caiu de 64,95% no ajuste para 2,05% na validação. O contraste indica forte sobreajuste.

![Níveis iniciais da árvore sem poda](../resultados/inicial.png)

O algoritmo de custo-complexidade mínima minimiza a impureza ponderada das folhas mais α multiplicado pelo número de folhas. Comparamos zero e 13 valores de α de 10⁻⁷ a 10⁻³. Cada uma das cinco dobras estratificadas reservou 27.900 ou 27.901 exemplos, com 431 positivos. Usamos AP para escolher a poda sem depender do limiar. O melhor α foi 0,00001, com AP média de 3,80% e desvio de 0,24 ponto percentual.

![Escolha da poda por validação cruzada](../resultados/poda.png)

Depois da poda restaram 28 folhas e profundidade 11. A AP no ajuste caiu para 5,15%, enquanto a de validação subiu para 3,85%. O limiar de F1 na validação foi 0,05579. A poda sacrificou ajuste aos dados conhecidos e recuperou mais positivos na validação.

## 4.3. Comparação das árvores

![Níveis iniciais após a poda](../resultados/podada.png)

As figuras mostram os primeiros níveis. O repositório contém as árvores navegáveis [integral](https://github.com/PKrutaa/ML-26.2/blob/main/resultados/inicial.html) e [podada](https://github.com/PKrutaa/ML-26.2/blob/main/resultados/podada.html), com acesso a todas as folhas. Na figura, a coluna da esquerda nas contagens de cada nó corresponde ao código 10.

| Validação | Acurácia | Precisão | Recall | F1 |
|---|---:|---:|---:|---:|
| CART inicial | 95,33% | 4,43% | 9,83% | 6,11% |
| CART podada | 93,73% | 6,27% | 21,89% | 9,74% |
| MLP de 8 unidades | 95,50% | 8,27% | 18,92% | 11,51% |

### Generalização

Definimos erro de classificação como a proporção de previsões incorretas. Eᵢₙ é medido no ajuste. O erro de validação estima o erro fora da amostra durante a seleção. A estimativa final de Eₒᵤₜ vem do ano reservado. Nenhum candidato descartado foi reavaliado no teste.

| Modelo | Eᵢₙ | Erro de validação | Eₒᵤₜ de teste |
|---|---:|---:|---:|
| CART inicial | 2,38% | 4,67% | — |
| CART podada | 6,12% | 6,27% | 8,30% |
| MLP escolhida | 4,40% | 4,50% | 5,93% |

A proporção de positivos passou de 1,54% no desenvolvimento para 2,88% no teste. Essa mudança e o preenchimento das fichas podem influenciar a generalização. Um erro global pequeno não garante que o modelo detecte a classe rara.

## 4.5. Escolha e avaliação externa

A MLP ganhou por F1 na validação. Congelamos modelos e limiares no commit 7deca77 antes de aplicar ambos a 2023. A regra de sempre prever classe zero serve de referência. Sua precisão foi registrada como zero por convenção, pois ela nunca produz alertas.

| Teste de 2023 | Acurácia | Precisão | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|
| Sempre classe zero | 97,12% | 0% | 0% | 0% | 2,88% |
| MLP | 94,07% | 9,97% | 13,21% | 11,36% | 6,81% |
| CART podada | 91,70% | 7,67% | 17,07% | 10,58% | 5,35% |

![Matrizes de confusão e curva precisão-recall](../resultados/teste.png)

Dos 2.226 positivos, a MLP identificou 294 e perdeu 1.932. A árvore encontrou 380 e perdeu 1.846. Para detectar 86 casos adicionais, a árvore gerou 1.919 falsos alertas a mais. Entre os 196 registros graves, a rede identificou 35 e a árvore 42. O alvo combinado não deve ser confundido com dengue grave isolada.

### Conclusão

A rede apresentou o maior F1, mas a diferença de 0,78 ponto percentual não estabelece superioridade estatística. Ambos os modelos deixaram escapar a maioria dos positivos. A acurácia isolada premiaria a regra que ignora todos eles.

A base não garante quando cada sintoma foi observado nem permite identificar todas as notificações repetidas de uma pessoa. Os resultados são retrospectivos e restritos ao recorte regional. Para testar previsão precoce seria preciso obter variáveis com horário de coleta conhecido, definir o momento da previsão e validar outra coorte sem reutilizar 2023 para ajuste.

# Dengue no Nordeste brasileiro

**Aprendizagem de Máquina · UFPB · Centro de Informática · 2026.2**

[Notebook único executado](notebooks/Dengue.ipynb) · [Apresentação para baixar](relatorio/apresentacao.html) · [Métricas e curvas](resultados/aula)

Para apresentar, baixe o HTML e abra em um navegador local. Use ← e → para navegar e **Ver código** para abrir cada implementação. O arquivo contém as figuras e tabelas e funciona offline.

## CNES, território e hospitais inéditos

As seções 5.23 a 5.27 apresentam os dez experimentos com 57 ajustes distintos. [Fontes e reprodução](dados/territorio.md) · [Escala nacional](resultados/aula/escala_br.csv) · [Teste regional](resultados/aula/estrutura.csv) · [Hospitais reservados](resultados/aula/reserva.csv).

No teste regional de 2025, incluir a divergência entre municípios e UFs de residência e notificação elevou o F1 médio de 35,02% para 35,98%. Nas 600 unidades inéditas, a inclusão do tipo de estabelecimento elevou o F1 de 13,24% para 18,89%. O contexto territorial é uma aproximação pelo CEP da unidade no Censo 2010.

Em um segundo desenho, retiramos 186 hospitais das fichas e dos agregados que alimentam o desenvolvimento. Nos hospitais reservados, a infraestrutura levou o F1 de 31,39% a 42,04% e o recall de 26,78% a 59,24%. Os falsos alertas médios passaram de 185 para 519. A combinação de todos os blocos venceu na validação nos dois desenhos. Os destaques no teste são retrospectivos.

## Mais dados melhoraram o F1?

As seções 5.17 a 5.22 contêm os sete estudos de volume, contexto e transferência. Usamos uma MLP de 16 neurônios com 47 entradas e L2 de 0,0001, três sementes e 70.314 notificações do Nordeste em 2025. As métricas são médias dos três treinos em cada cenário.

| Ajuste | Fichas | F1 de validação | F1 de teste | Precisão | Recall | F1 em unidades novas |
|---|---:|---:|---:|---:|---:|---:|
| Nordeste 2022–24 | 418.705 | 42,36% | 35,02% | 31,65% | 39,22% | 13,24% |
| Nordeste 2019–24 | 701.352 | 40,75% | 34,85% | 35,41% | 34,35% | 10,46% |
| Brasil 2022–24 | 8.426.174 | 31,75% | 33,71% | 27,56% | 43,68% | 13,49% |
| Brasil 2022–24 + NE 2019–21 | 8.708.821 | 32,02% | 34,61% | 28,42% | 44,26% | 15,19% |

- A [curva de aprendizado](resultados/aula/curva_volume.csv) passou de 24,16% de F1 em 1% do ajuste para 34,94% em 60% e 35,02% em 100%. O histórico agregado ficou disponível em todas as frações. Apenas o ponto de 1% fica abaixo do tamanho heurístico da disciplina.
- A [permutação](resultados/aula/permutacao.csv) do bloco da unidade reduziu o F1 em 28,22 pontos na validação. É dependência preditiva, sem interpretação causal. Na [auditoria de perfis](resultados/aula/ambiguidade.csv), 36.199 fichas compartilhavam entradas individuais com classificações divergentes. Com 47 entradas, foram 107.
- A [auditoria dos 121 campos](dados/auditoria.md) documenta fontes, compatibilidade, cobertura e exclusões. Os [quatro recortes](resultados/aula/expansao.csv) usam a mesma lista de 600 unidades ausentes da união dos recortes de desenvolvimento. Há 47 positivos em 1.901 fichas novas. As 147 sem identificador válido entram só no teste geral. A curva usa o histórico de 2022–24 para definir seus próprios subgrupos, por isso as contagens por unidade devem ser comparadas somente dentro de cada arquivo.

O estudo é exploratório. Para refazer os 36 treinos adicionais, use `REFAZER_VOLUME = True` ou os comandos da auditoria. O processamento nacional usa arquivos temporários de cerca de 3,3 GB além dos DBFs e painéis. O HTML e o notebook executado funcionam com os resultados agregados.

## Pergunta e recorte

Entre as notificações de dengue do SINAN no Nordeste, conseguimos distinguir os registros com sinais de alarme ou dengue grave (11 e 12) dos classificados como dengue (10)? A análise é retrospectiva. Os registros podem incorporar informações posteriores ao atendimento inicial.

O notebook segue as seções 4.1, 4.2, 4.3 e 4.5 do enunciado. A comparação usa 43 entradas, 418.705 fichas de ajuste, 36.606 para parada, 36.606 para o limiar e 70.314 para teste. Os modelos usam a mesma divisão. Os dados de 2021 servem para construir o histórico de 2022.

| Modelo | F1 de validação em 2024 | F1 em 2025 | Precisão em 2025 | Recall em 2025 |
|---|---:|---:|---:|---:|
| CART inicial | 31,95% | 16,96% | 12,83% | 25,00% |
| CART podada | **44,44%** | 33,64% | 31,80% | 35,71% |
| MLP | 42,19% | 33,80% | 33,83% | 33,77% |

A CART podada venceu pelo critério de validação. O teste de 2025 já havia sido consultado em experimentos anteriores. A média dos escores foi testada depois e ficou fora da escolha oficial.

## Três hipóteses e 48 treinos adicionais

Testamos seis conjuntos de entradas, em duas janelas temporais, com três sementes da MLP e uma CART por cenário. A rede e a árvore mantiveram a arquitetura e a poda da comparação original. Cada modelo escolheu separadamente os cortes de F1 e F2 no ano anterior ao teste. O corte por F2 dá mais peso ao recall. A rodada de 2024 é retrospectiva, pois a poda original usou registros até 2024.

- **Dependência da unidade.** Em 2025 retirar os cinco campos da unidade reduziu o F1 médio da MLP de 33,92% para 26,27%. Retirar só a taxa histórica reduziu o F1 da CART de 33,64% para 16,99%. A origem dessa associação ainda precisa ser investigada.
- **Quatro atributos clínicos.** A média da MLP subiu de 33,92% para 34,01% em 2025. Uma das três sementes melhorou. Em 2024 a média caiu de 20,55% para 20,04%. A evidência de ganho é fraca.
- **Limiar F2.** Na árvore original, o recall em 2025 subiu de 35,71% para 41,76%. O F1 caiu para 31,34%. Foram 147 positivos e 1.170 falsos alertas adicionais. Entre 202 notificações graves, os acertos passaram de 80 para 90.

[Resultados dos quatro cenários principais](resultados/aula/variantes.csv) · [Taxa e volumes em separado](resultados/aula/unidade.csv) · [Código dos experimentos](src/variantes.py)

As médias são calculadas sobre os F1 das três sementes. O resultado de 33,80% na tabela original corresponde à semente 42. Para refazer os 48 treinos, defina `REFAZER_VARIANTES = True` no notebook e execute as células na ordem. A configuração padrão lê os resultados salvos.

## Valores extremos e 56 treinos adicionais

As seções 5.5 a 5.8 comparam sete estratégias, com três sementes da MLP e uma CART por ano. O quadro mostra F1 nos testes temporais. A rede usa a média dos F1 individuais. A validação do ano anterior determina o limiar de cada treino.

| Tratamento | CART 2024 | MLP 2024 | CART 2025 | MLP 2025 |
|---|---:|---:|---:|---:|
| Base | 20,25% | 20,55% | 33,64% | 33,92% |
| RobustScaler | 20,25% | 20,12% | 33,64% | 34,31% |
| P1–P99 | 22,46% | 19,66% | 34,31% | 32,53% |
| IQR | 18,79% | 18,41% | 26,27% | 29,97% |
| Indicadores | 20,25% | 20,40% | 33,64% | 34,68% |
| Datas | 20,25% | 20,55% | 33,64% | 33,92% |
| Combinado | 22,46% | 18,62% | 34,31% | 33,68% |

Os limites e os indicadores usam os quatro campos dos [boxplots](resultados/aula/boxplots.png) após o teto de 30 dias, com estatísticas calculadas no ajuste. O RobustScaler atua em todas as entradas da rede. A árvore dispensa padronização. Não houve intervalos invertidos entre sintomas e notificação nas duas amostras de ajuste, então o controle de datas reproduziu a referência.

A MLP combinada venceu nas duas validações, mas ficou abaixo da base nos testes. Os indicadores isolados obtiveram o maior F1 médio da MLP em 2025. A CART com P1–P99 ganhou F1 nos dois testes, embora tenha perdido para a base nas validações. Em 2025, reduziu os falsos alertas de 1.859 para 1.377 e os acertos positivos de 867 para 788. Mantemos a escolha oficial da CART podada original, pois os testes já eram conhecidos.

[Implementação](src/tratamentos.py) · [Métricas por ano, fase e semente](resultados/aula/tratamentos.csv). Para repetir, altere `REFAZER_TRATAMENTOS` para `True` no notebook.

## Regularização e generalização da MLP

Nas seções 5.9 a 5.12 comparamos nove configurações, com 43 ou 47 entradas, em três sementes e dois anos de teste. Os 108 treinos mantêm a parada antecipada. A penalização incide nos pesos das duas camadas, sem os vieses. Para Elastic Net dividimos 0,0001 igualmente entre L1 e L2.

**Teste de 2025.** Médias das três sementes. O gap de erro equivale a Eout − Ein e o de F1 a F1 do ajuste − F1 do teste. Usamos o mesmo limiar por treino, fixado na validação. Os F1 estão em porcentagem e os gaps em pontos percentuais.

| Penalização | F1 base | Gap erro | Gap F1 | F1 com indicadores | Gap erro | Gap F1 |
|---|---:|---:|---:|---:|---:|---:|
| Sem penalidade | 33,92 | 1,55 | 5,30 | 34,68 | 1,75 | 4,79 |
| L1 1e-5 | 33,77 | 1,50 | 5,54 | 34,61 | 1,72 | 5,36 |
| L1 1e-4 | 34,13 | 1,89 | 4,47 | 34,38 | 1,77 | 4,50 |
| L1 1e-3 | 32,35 | 1,61 | -0,18 | 32,28 | 1,90 | 0,87 |
| L2 1e-5 | 34,53 | 1,40 | 4,37 | 34,72 | 1,81 | 5,35 |
| L2 1e-4 | 34,40 | 1,62 | 4,04 | 35,02 | 1,70 | 4,57 |
| L2 1e-3 | 33,44 | 2,12 | 2,58 | 34,59 | 1,72 | 1,95 |
| L2 1e-2 | 30,46 | 1,84 | -1,84 | 31,54 | 1,66 | -1,62 |
| Elastic Net | 33,92 | 2,02 | 4,76 | 34,66 | 1,67 | 4,71 |

A seleção por F1 médio na validação de 2024 favoreceu L2 de 0,0001 com indicadores. Em 2025 o ganho de 0,34 ponto percentual sobre o mesmo conjunto de entradas sem penalização veio de uma das três sementes. Na janela anterior essa configuração ficou abaixo do controle. Em 2023, a validação selecionou L2 de 0,00001 sem indicadores, que obteve 20,30% no teste de 2024 frente a 20,55% da base. O histórico de consultas aos dois testes torna as conclusões exploratórias.

[Resultados individuais](resultados/aula/regularizacao.csv) · [Grade e cálculo dos gaps](src/regularizacao.py) · [Gradientes](src/otimizar.py). Para repetir, defina `REFAZER_REGULARIZACAO = True` na seção 5.10.

## Largura da camada oculta

As seções 5.13 a 5.16 comparam 16, 32, 64 e 128 neurônios em 96 treinos. Mantivemos lotes, sementes, parada antecipada e uma camada oculta. A escala inicial dos pesos de saída varia com o inverso da raiz da largura. Para cada ano, conjunto de entradas e L2, exigimos ganho de F1 médio sobre 16 neurônios sem aumento em nenhum dos dois gaps absolutos médios.

| L2 | Entradas | Neurônios | F1 val. 2024 (%) | F1 teste 2025 (%) | Gap erro (p.p.) | Gap F1 (p.p.) |
|---|---|---:|---:|---:|---:|---:|
| 0,0001 | Base | 16 | 41,43 | 34,40 | 1,62 | 4,04 |
| 0,0001 | Base | 32 | 42,52 | 33,61 | 2,27 | 6,67 |
| 0,0001 | Base | 64 | 42,43 | 35,18 | 1,67 | 5,15 |
| 0,0001 | Base | 128 | 42,71 | 34,26 | 1,86 | 6,54 |
| 0,0001 | Indicadores | 16 | 42,36 | 35,02 | 1,70 | 4,57 |
| 0,0001 | Indicadores | 32 | 42,10 | 34,97 | 1,74 | 5,59 |
| 0,0001 | Indicadores | 64 | 42,18 | 34,48 | 1,87 | 5,98 |
| 0,0001 | Indicadores | 128 | 42,90 | 34,75 | 1,87 | 6,53 |
| 0,00001 | Base | 16 | 42,03 | 34,53 | 1,40 | 4,37 |
| 0,00001 | Base | 32 | 41,90 | 34,09 | 1,75 | 6,59 |
| 0,00001 | Base | 64 | 41,56 | 34,15 | 1,82 | 7,05 |
| 0,00001 | Base | 128 | 42,33 | 33,72 | 1,82 | 9,63 |
| 0,00001 | Indicadores | 16 | 42,03 | 34,72 | 1,81 | 5,35 |
| 0,00001 | Indicadores | 32 | 42,30 | 34,27 | 1,72 | 6,74 |
| 0,00001 | Indicadores | 64 | 42,34 | 33,33 | 1,72 | 9,10 |
| 0,00001 | Indicadores | 128 | 42,08 | 33,75 | 2,03 | 9,97 |

Em 2025 nenhuma ampliação atingiu os três critérios. A rede de 64 neurônios sem indicadores com L2 de 0,0001 obteve o maior F1 médio de teste, mas aumentou os dois gaps frente à referência de 16 com as mesmas entradas. Em 2024 apenas 128 neurônios sem indicadores com L2 de 0,00001 atenderam à regra, sem repetição no ano seguinte.

A segunda intensidade foi testada após examinar a primeira rodada. São comparações retrospectivas. Use `REFAZER_LARGURAS = True` para recalcular os dois arquivos. [Código](src/largura.py) · [L2 de 0,0001](resultados/aula/largura.csv) · [L2 de 0,00001](resultados/aula/largura_leve.csv)

## Execução a partir da raiz

Use Python 3.12, uv, curl com FTP, compilador C e make. Reserve cerca de 12 GB para a execução padrão e espaço adicional para os painéis nacionais opcionais. A primeira execução exige internet para os arquivos do DATASUS e o conversor. O Git guarda apenas resultados agregados.

```sh
uv sync --frozen
make tudo
uv run python -m pytest -q testes
```

Para gerar só o HTML a partir das saídas salvas, use `make apresentar`. A busca de poda usa o arquivo agregado de cinco dobras por padrão. Altere `REFAZER_CV` no notebook para refazer os 35 ajustes. O quadro de seis amostragens reutiliza a revisão já registrada.

## Histórico

O [relatório original](relatorio/dengue.pdf) e as [notas de extração](dados/README.md) documentam também recortes anteriores. Para os resultados multianuais apresentados em aula, consulte o notebook acima. Os [23 notebooks originais](https://github.com/PKrutaa/ML-26.2/tree/bf0cc48e17893bce70dee15ff3aa60886ab90719/notebooks) permanecem disponíveis na versão anterior. O código auxiliar e os resultados dos ensaios continuam em src e resultados.

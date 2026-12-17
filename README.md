# Dengue no Nordeste brasileiro

**Aprendizagem de Máquina · UFPB · Centro de Informática · 2026.2**

[Notebook único executado](notebooks/Dengue.ipynb) · [Apresentação para baixar](relatorio/apresentacao.html) · [Métricas e curvas](resultados/aula)

Para apresentar, baixe o HTML e abra em um navegador local. Use ← e → para navegar e **Ver código** para abrir cada implementação. O arquivo contém as figuras e tabelas e funciona offline.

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

## Execução a partir da raiz

Use Python 3.12, uv, curl com FTP, compilador C e make. Reserve cerca de 12 GB para dados e ambiente. A primeira execução exige internet para os arquivos do DATASUS e o conversor. O Git guarda apenas resultados agregados.

```sh
uv sync --frozen
make tudo
uv run python -m pytest -q testes
```

Para gerar só o HTML a partir das saídas salvas, use `make apresentar`. A busca de poda usa o arquivo agregado de cinco dobras por padrão. Altere `REFAZER_CV` no notebook para refazer os 35 ajustes. O quadro de seis amostragens reutiliza a revisão já registrada.

## Histórico

O [relatório original](relatorio/dengue.pdf) e as [notas de extração](dados/README.md) documentam também recortes anteriores. Para os resultados multianuais apresentados em aula, consulte o notebook acima. Os [23 notebooks originais](https://github.com/PKrutaa/ML-26.2/tree/bf0cc48e17893bce70dee15ff3aa60886ab90719/notebooks) permanecem disponíveis na versão anterior. O código auxiliar e os resultados dos ensaios continuam em src e resultados.

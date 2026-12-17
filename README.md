# Dengue no Nordeste brasileiro

**Aprendizagem de Máquina · UFPB · Centro de Informática · 2026.2**

Entre as notificações de dengue, quanto os sintomas gerais, as condições preexistentes e o perfil demográfico ajudam a distinguir casos com sinais de alarme ou graves?

[Relatório em PDF](relatorio/dengue.pdf) · [Relatório em Markdown](relatorio/README.md) · [Origem e dicionário dos dados](dados/README.md) · [Métricas externas](resultados/teste.csv)

## Preparação revisada e resultados multianuais

Comece pelo [notebook 21 de pré-processamento](notebooks/21_preparo_amostra.ipynb). O ajuste de dois anos tinha 561 valores ausentes em 361 fichas. A revisão preenche idade e dias antes de construir as faixas. As 43 entradas são imputadas e padronizadas com estatísticas apenas do ajuste. A [auditoria](resultados/preparo.csv) confere as transformações. As rodadas históricas preservam a ordem original para comparação.

Nos treinos revisados de três anos, usar todo o ajuste com entropia cruzada venceu na seleção interna. O F1 de 2025 no Nordeste ficou em 33,80%. A variante focal atingiu 34,18% e a amostra equilibrada com entropia cruzada atingiu 30,89%. As quatro regiões já eram conhecidas nessa revisão. [Resultados por região](resultados/revisao_2025.csv).

| Etapa | Notebook |
|---|---|
| Fontes e agregados mensais defasados | [16 · Painel](notebooks/16_painel.ipynb) |
| Treino multianual, perda focal, SMOTENC e sorotipos | [17 · Comparação](notebooks/17_comparacao.ipynb) |
| Cinco dobras separadas por unidade | [18 · Grupos](notebooks/18_grupos.ipynb) |
| Inclusão de 2024 e congelamento dos cortes | [19 · Atualização](notebooks/19_atualizacao.ipynb) |
| Comparação em Goiás e Nordeste | [20 · Avaliação](notebooks/20_goias.ipynb) |
| Aleatorização, imputação, escala e seis amostras | [21 · Auditoria](notebooks/21_preparo_amostra.ipynb) |
| Transferência para MG e ES com pesos congelados | [22 · Confirmação](notebooks/22_confirmacao.ipynb) |
| Revisão da ordem de imputação e das faixas | [23 · Sensibilidade](notebooks/23_revisao.ipynb) |

## Balanceamento e transferência regional · SINAN 2022–2025

No Nordeste de 2025, a MLP com histórico agregado do município e da unidade do ano anterior teve F1 de **32,35%**, contra 21,27% da rede anterior. O alvo combina sinais de alarme e dengue grave. **Dengue grave isolada teve F1 de 6,45%** em outro experimento. Os resultados são retrospectivos. O histórico pode refletir encaminhamentos e padrões de preenchimento.

A validação de 2024 escolheu 32 positivos em cada lote de 512. A CART teve F1 de validação superior ao da MLP. Na avaliação geográfica inédita do Paraná de 2025, com histórico local de 2024, a CART atingiu 25,51% e a MLP escolhida atingiu 21,17%. O Nordeste de 2025 já havia sido analisado e passou a ter caráter exploratório nesta rodada.

![Balanceamento e transferência](resultados/transferencia.png)

[11 · Literatura e vazamento](notebooks/11_literatura.ipynb) · [12 · Lotes](notebooks/12_lotes.ipynb) · [13 · Código 12 e CART](notebooks/13_grave.ipynb) · [14 · Transferência](notebooks/14_transferencia.ipynb) · [15 · Incerteza](notebooks/15_incerteza.ipynb)

[Resultados regionais](resultados/transferencia.csv) · [Grade de validação](resultados/medias_lotes.csv) · [Bootstrap de unidades](resultados/incerteza.csv)

## Rodada anterior · SINAN 2022–2025

No teste independente de 2025, a MLP livre recuperou 534 de 2.428 notificações com alarme ou gravidade. Seu F1 passou de 11,72% na versão original para **21,27%**. Usar apenas leucopenia atingiu 20,96%. A diferença pequena e a baixa sensibilidade limitam as conclusões.

![Teste de 2025](resultados/teste_2025.png)

[Resultados de 2025](resultados/teste_2025.csv) · [Auditoria de 2024](resultados/auditoria.csv) · [33 treinamentos de MLP](resultados/rodadas.csv)

## Primeira rodada · 2022 e 2023

Treinamos em notificações de 2022 e avaliamos em 77.387 registros de 2023. A classe positiva combina os códigos 11 e 12 do SINAN. O código 10 forma a classe negativa. Os demais códigos ficam fora do estudo.

| Modelo | Acurácia | Precisão | Recall | F1 | Positivos detectados |
|---|---:|---:|---:|---:|---:|
| Sempre classe zero | 97,12% | 0% | 0% | 0% | 0 de 2.226 |
| MLP | 94,07% | 9,97% | 13,21% | 11,36% | 294 de 2.226 |
| CART podada | 91,70% | 7,67% | 17,07% | 10,58% | 380 de 2.226 |

A MLP teve o maior F1 de validação e manteve a vantagem no teste. A CART recuperou mais positivos. Ambas perderam a maioria dos casos. Os campos podem ter sido atualizados após a notificação. O exercício é retrospectivo e não valida uma ferramenta clínica.

![Teste em 2023](resultados/teste.png)

## Roteiro de leitura

Os notebooks foram executados em ordem e já contêm resultados e explicações. Os números seguem o enunciado, que passa de 4.3 a 4.5.

| Item | Notebook | Evidência |
|---|---|---|
| 4.1 | [01 · Extração](notebooks/01_extracao.ipynb) | Baixar, verificar e converter DBC, ler campos, excluir registros e definir a população |
| 4.1 | [02 · Preparação](notebooks/02_preparo.ipynb) | Exploração, X, y, N, p, divisão, imputação e padronização |
| 4.2 | [03 · MLP](notebooks/03_mlp.ipynb) | Aproximação universal, dimensão VC, vieses, lotes, épocas, perdas e sobreajuste |
| 4.3 | [04 · CART](notebooks/04_cart.ipynb) | Árvore inicial, cinco dobras, poda e seleção pré-teste |
| 4.5 | [05 · Teste](notebooks/05_teste.ipynb) | Métricas externas, matrizes de confusão, erros e comparação por subtipo |

### Experimentos após a avaliação inicial

- [06 · Desbalanceamento e atributos](notebooks/06_experimentos.ipynb) compara pesos, reamostragem, exames e tempo até a notificação.
- [07 · Nova CART](notebooks/07_cart_ampliada.ipynb) testa pesos e poda em cinco dobras.
- [08 · Confirmação em 2024](notebooks/08_confirmacao.ipynb) compara versões nas mesmas fichas e analisa erros entre os casos graves.
- [09 · Sensibilidade](notebooks/09_sensibilidade.ipynb) reutiliza 2023 como validação temporal e testa maior peso para positivos sem leucopenia.
- [10 · Teste de 2025](notebooks/10_teste_2025.ipynb) mede o custo dos falsos alertas sem ajustar as decisões pelo novo teste.

As rotinas reutilizáveis ficam em [src](src). Para explorar todos os nós, abra localmente [a árvore inicial](resultados/inicial.html) e [a árvore podada](resultados/podada.html).

## Reprodução

Usamos Python 3.12, uv, curl com FTP, compilador C (cc) e make em macOS. Reserve cerca de 12 GB para ambiente e dados. Na raiz do projeto, execute em ordem.

```sh
uv sync --frozen
make tudo
uv run python -m pytest -q testes
```

O comando de reprodução atualiza as saídas locais. É preciso acesso ao DATASUS e ao GitHub para o primeiro download. Consulte [dados](dados/README.md) se o FTP estiver bloqueado. As fichas, os pesos e o conversor compilado ficam fora do Git. Os notebooks 03 e 04 salvam modelos locais que o 05 carrega. Execute apenas os artefatos gerados no próprio ambiente. As sementes são fixas, mas pequenas diferenças de ponto flutuante entre plataformas podem ocorrer.

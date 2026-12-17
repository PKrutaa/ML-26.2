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

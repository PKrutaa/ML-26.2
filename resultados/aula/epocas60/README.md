# MLP por 60 épocas

Com os painéis locais do notebook, execute `uv run python -m src.epocas`. Mantivemos a semente 42, a divisão temporal, as 43 entradas, 16 neurônios ocultos, Adam e lotes de 512 com 32 positivos. Alteramos o limite para 60 e desativamos a parada antecipada. Foram 49.020 atualizações. O script verifica a reprodução das primeiras 29 épocas e das métricas da época 24.

![Curvas de treino e validação](curva.png)

Na validação de parada, a AP superou a referência da época 24 pela primeira vez na 35 e atingiu o máximo na 44. Para cada conjunto de pesos, a segunda validação definiu o limiar pelo maior F1. Os arquivos preservam a época 24 do slide, a melhor por AP (44) e a final (60).

| Época | F1 na validação de limiar | F1 em 2025 | Positivos detectados | Falsos alertas |
|---|---:|---:|---:|---:|
| 24 | 42,19% | 33,80% | 820 | 1.604 |
| 44 | 42,61% | 33,90% | 800 | 1.492 |
| 60 | 42,50% | 32,51% | 662 | 983 |

O teste de 2025 já foi consultado em outras rodadas. Uma semente e uma diferença de 0,10 ponto percentual em F1 oferecem evidência limitada de ganho. O experimento preserva a comparação principal do notebook.

# Dengue no Nordeste brasileiro

**Aprendizagem de Máquina · UFPB · 2026.2**

[Apresentação em PDF](relatorio/apresentacao.pdf) · [HTML offline](relatorio/apresentacao.html) · [Notebook executado](notebooks/Dengue.ipynb)

O estudo usa 562.231 notificações do SINAN para identificar dengue com sinais de alarme ou dengue grave. A apresentação tem treze slides. Para projetar, abra o PDF em tela cheia ou baixe o HTML e navegue com ← e →. Pressione **N** para abrir ou fechar o roteiro de fala na própria tela. O PDF não inclui essas notas.

A abertura usa um exemplo fictício para explicar [sinais de alarme e dengue grave](https://www.gov.br/saude/pt-br/assuntos/saude-de-a-a-z/d/dengue/dengue). O design adapta o [modelo hospitalar da SlidesCarnival para Canva](scripts/arte/README.md).

Os slides 3 a 11 apresentam a distribuição das classes, as 43 entradas dos modelos, a limpeza, a divisão temporal, a arquitetura e a estimativa de dimensão VC, a curva de aprendizado da MLP, os primeiros níveis da CART podada, os erros de treino e teste e as métricas dos modelos. O notebook mostra as duas árvores.

## Resultado principal

A CART podada venceu na validação de 2024 com F1 de 44,44%. No teste de 2025, a árvore atingiu 33,64% e a MLP, 33,80%. A árvore identificou 867 dos 2.428 positivos. Como já consultamos 2025 em rodadas anteriores, a comparação é exploratória. A análise é retrospectiva e não demonstra segurança para triagem clínica.

## Reprodução

O notebook contém o preparo, os dois modelos, a validação, os erros de treino e teste e a conclusão. As saídas salvas podem ser lidas sem executar código. Para reproduzir a comparação principal, use Python 3.12, uv, curl com FTP, compilador C e make. A primeira execução exige internet e cerca de 12 GB disponíveis.

```sh
uv sync --frozen
make tudo
uv run python -m pytest -q testes
```

A busca de poda usa 35 avaliações salvas. Para repeti-las, defina `REFAZER_CV = True`. Use `make apresentar` para gerar apenas o HTML com os resultados existentes. Para criar o PDF, imprima o HTML no navegador com gráficos de fundo e sem cabeçalhos nem rodapés.

[Resultado por modelo](resultados/aula/teste.csv) · [Auditoria do SINAN](dados/auditoria.md) · [Hospitais reservados](dados/territorio.md) · [Arquivo dos experimentos](https://github.com/PKrutaa/ML-26.2/tree/5fa354cc71f1ef7b14f0120793140ec68b66ad55)

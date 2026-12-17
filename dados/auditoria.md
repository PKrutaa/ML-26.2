# Auditoria do SINAN para a expansão

Comparamos os cabeçalhos dos oito DBFs nacionais de 2018 a 2025 com o [dicionário de investigação do SINAN Online](https://portalsinan.saude.gov.br/images/documentos/Agravos/Dengue/DIC_DADOS_ONLINE.pdf) e a [ficha de investigação de dengue e chikungunya](https://portalsinan.saude.gov.br/images/documentos/Agravos/Dengue/Ficha_DENGCHIK_FINAL.pdf). Os arquivos vêm do [DATASUS](https://datasus.saude.gov.br/transferencia-de-arquivos/). Os hashes dos DBCs usados estão em src/dados.py.

Os 121 nomes e as respectivas larguras em bytes coincidiram em todos os anos. O [inventário](../resultados/aula/dicionario.csv) associa uma decisão de uso a cada campo e mostra as larguras anuais. A compatibilidade do layout não garante que a qualidade do preenchimento tenha permanecido estável. A classificação final elegível manteve os códigos 10, 11 e 12. O arquivo de 2018 fornece contexto a 2019. A ficha inclui itens que não aparecem no DBF público, e o DBF também mantém campos legados.

## O que pode entrar no modelo

- A ficha geral e as páginas 2 a 4 do dicionário cobrem dados pessoais, sinais, sintomas e condições preexistentes. O modelo usa idade, sexo, sintomas, condições e intervalo até a notificação. A disponibilidade de leucopenia e prova do laço na primeira consulta não está garantida.
- Os códigos de município e unidade alimentam somente agregados históricos. O ano anterior fornece os volumes anuais e a frequência suavizada com 30 observações de referência da macrorregião. Os meses anteriores fornecem volumes defasados. O banco final não permite garantir que todas as notificações já estivessem digitadas na época.
- Os exames das páginas 4 a 7, dados de hospitalização, local provável de infecção e desfecho das páginas 7 a 15 não têm disponibilidade inicial assegurada. Excluímos os sinais e datas das páginas 16 a 27 por relação direta com o alvo. O encerramento serve para elegibilidade e histórico. Variáveis de processamento e complicações legadas também ficaram fora.
- O dicionário descreve a queda de plaquetas como sinal de alarme. Não é uma série de contagens antes do desfecho. O campo legado PLAQ_MENOR estava vazio nas 418.705 fichas de ajuste. O inventário não mostrou medidas quantitativas seriadas de pressão, hematócrito ou plaquetas utilizáveis nesse recorte.

## Próximos candidatos

O [quadro de cobertura](../resultados/aula/cobertura.csv) separa vazios literais e códigos. O significado de cada código varia por campo. Em CS_GESTANT, 6 significa que a pergunta não se aplica e 9 indica resposta ignorada. Não converter esses códigos em ausência de gestação. O campo pode ser investigado nos estratos pertinentes. O município de residência tem um vazio no ajuste e permite testar divergência entre residência e notificação, com cuidado para não confundir encaminhamento e gravidade.

Ocupação tem 307.857 vazios e sorotipo, 406.847. Escolaridade e raça/cor têm muitos valores ignorados. Recomendamos auditar cobertura e desempenho por subgrupo antes de usá-los como sinais preditivos. Nenhum candidato novo foi inserido na comparação do tamanho da amostra.

## Reprodução

A partir da raiz, com o ambiente instalado e os painéis originais gerados, execute em ordem.

```sh
uv run python -m src.ampliar
uv run python -m src.dicionario
uv run python -m src.volume
uv run python -m src.expansao
```

O último comando usa arquivos temporários locais para compartilhar a matriz nacional. Os modelos de 16 neurônios mantêm os limites, a imputação e a padronização do ajuste original nas expansões. A curva refaz essas etapas em cada subamostra, com o contexto histórico previamente construído. Os lotes de 512 contêm 32 positivos. As épocas maiores permitem mais atualizações e o efeito não isola o orçamento computacional.

## Piloto territorial com CNES

O comando `uv run python -m src.cnes` usa os arquivos ST de dezembro de 2023 das nove UFs do Nordeste, conferidos pelos hashes de dados/cnes.sha256. Ligamos o código da unidade notificadora do SINAN ao CNES único daquela competência. Usamos apenas as 170.825 fichas do ajuste de 2024. Houve 168.575 correspondências em 6.671 unidades. As outras 2.250 fichas permanecem sem classificação. O cadastro anterior ao ano pode omitir unidades novas ou mudanças de situação.

O [CNES](https://dadosabertos.saude.gov.br/dataset/cnes_estabelecimentos_cadastrados) identifica o estabelecimento. Usamos TP_UNID segundo a [tabela de tipos do Ministério da Saúde](https://www.inca.gov.br/sites/ufu.sti.inca.local/files/media/document/manual_siscan_modulo1_2021.pdf#page=24) e o grupo de NAT_JUR segundo a [CONCLA](https://concla.ibge.gov.br/images/concla/documentacao/CONCLA-TNJ2021-EstruturaDetalhada.pdf). Natureza jurídica não identifica quem pagou o atendimento.

Entre hospitais gerais, as proporções dos códigos 11 e 12 foram 3,35% na administração pública, 6,41% em entidades empresariais e 4,17% nas sem fins lucrativos. Comparando públicos e empresariais dentro de municípios com pelo menos 30 fichas de cada grupo, a proporção foi maior nos públicos em 11 de 15 cidades. Escolhemos esse mínimo exploratório para reduzir o peso de amostras muito pequenas. A primeira comparação dá peso a cada ficha. A segunda dá peso igual a cada município elegível e usa uma subamostra. Os resultados podem refletir encaminhamento, cobertura e preenchimento. Não medem causalidade ou qualidade do serviço.

Os seis CSVs cnes_* em resultados/aula contêm agregados. Nenhuma dessas variáveis entrou nos treinos. Um CEP com oito dígitos pode abranger vários setores. Para estudar renda do entorno, validar coordenadas históricas e cruzar com os [agregados por setor do Censo 2022](https://www.ibge.gov.br/estatisticas/sociais/saude/22827-censo-demografico-2022.html?edicao=41852). Não inferir renda do paciente a partir do endereço da unidade. Checar disponibilidade temporal antes de usar qualquer indicador em previsão.

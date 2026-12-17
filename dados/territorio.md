# Generalização em unidades e hospitais inéditos

## Fontes e temporalidade

- [Cadastro de estabelecimentos do CNES](https://dadosabertos.saude.gov.br/dataset/cnes_estabelecimentos_cadastrados). Usamos 36 arquivos ST do DATASUS, um dezembro anterior a cada ano de notificação por UF do Nordeste. Os hashes estão em cnes_ne.sha256. Aceitamos correspondências únicas por código CNES e competência. Uma unidade notificadora não é necessariamente o local da internação. Natureza jurídica e vínculo com o SUS não identificam o pagador de um atendimento individual.
- [Agregados por setores do Censo 2010](https://ftp.ibge.gov.br/Censos/Censo_Demografico_2010/Resultados_do_Universo/Agregados_por_Setores_Censitarios/) e [Cadastro Nacional de Endereços para Fins Estatísticos de 2010](https://ftp.ibge.gov.br/Censos/Censo_Demografico_2010/Cadastro_Nacional_de_Enderecos_Fins_Estatisticos/). Usamos Basico V005 (rendimento nominal médio mensal dos responsáveis, com e sem rendimento) e V003 (moradores por domicílio). Domicilio01 fornece as proporções de água da rede geral, esgoto da rede geral ou pluvial e coleta de lixo, com numeradores V012, V017 e V035 e denominador V002.
- A chave territorial combina os seis primeiros dígitos do município e o CEP do estabelecimento, ponderando setores com dados completos pelo número de endereços do tipo 01 no CNEFE com a mesma chave. Sem inferência de coordenadas, renda individual ou classificação de bairros. A versão dos agregados disponível em 2026 descreve o Censo de 2010. A defasagem é grande e a reconstrução é retrospectiva. Das 70.314 notificações do teste, 69.198 tinham CNES localizado, 53.318 tinham contexto territorial e apenas 5.795 tinham um único setor correspondente. Imputamos as faltas com medianas do ajuste e incluímos indicadores de cobertura nos blocos pertinentes. Os hashes estão em ibge_ne.sha256.
- O experimento 7 mede divergência de códigos de município e UF entre residência e notificação. Não mede distância, encaminhamento ou deslocamento real. O campo pode representar processos de atendimento e registro.

## Desenho

Cada rede possui 16 neurônios ocultos, L2 de 0,0001, parada antecipada, 32 positivos por lote de 512 e sementes 17, 42 e 73. As métricas são médias de três ajustes independentes. A parada e a escolha do limiar usam partes distintas de 2024. Cada limiar é fixo para todas as coortes de 2025 daquele treino.

1. Reestimar apenas StandardScaler nos 8.426.174 registros de ajuste do Brasil. Imputação e limites dos extremos permanecem os da referência nacional anterior. A nova padronização é aplicada em blocos à matriz já transformada por uma transformação afim. O código confere as médias e variâncias finais.
2. Natureza jurídica, vínculo SUS e disponibilidade cadastral.
3. Indicadores de tipo de estabelecimento.
4. Infraestrutura e oferta de serviços. Usamos QTLEITP1 a QTLEITP3 transformados por log(1 + x), LEITHOSP, URGEMERG, ATENDAMB, NIVATE_H e NIVATE_A.
5. Renda e ocupação média por domicílio.
6. Água, esgoto e coleta de lixo.
7. Divergência entre residência e notificação.
8. Retirar taxa, volume anual, três volumes mensais e dois indicadores de extremos da unidade, mantendo o contexto municipal. Acrescentar os blocos 2 a 4.
9. Acrescentar todos os blocos 2 a 7 à referência regional.
10. Comparar os ajustes regionais nos dois desenhos de avaliação abaixo.

## Testes independentes do ajuste

- Teste temporal original no Nordeste. Entre 600 unidades novas há 39 hospitais gerais ou especializados identificados por TP_UNID 05 ou 07 no cadastro anterior. Nesse subconjunto há 202 fichas e só 12 positivos. O agrupamento de 600 usa a união dos recortes de desenvolvimento anteriores descrita em auditoria.md. A comparação nacional é separada da regional.
- Teste adicional de transferência. Entre 928 hospitais gerais e especializados identificados no teste, sorteamos 186 com semente 42 sem consultar os rótulos. Removemos esses identificadores de todo o desenvolvimento, inclusive dos históricos e volumes mensais usados no ajuste e teste. A composição é outra, com 391.000 fichas no ajuste e 4.480 nas unidades reservadas. A seleção de hospitais é única. Três sementes da rede não substituem outras amostras de hospitais.

A escolha pela validação favoreceu o modelo completo em ambos os desenhos. Os máximos observados no teste servem para gerar hipóteses. A divulgação de resultados anteriores de 2025 impede tratá-los como confirmação independente ou evidência de causalidade.

## Reprodução

Execute a preparação original e os painéis extras da seção 5.17. Use unzip com suporte a Deflate64 para o CNEFE da Bahia. Os arquivos intermediários ficam em dados/brutos e dados/processados e não são versionados.

```sh
uv run python -m src.escala_br
uv run python -m src.territorio
uv run python -m src.vincular
uv run python -m src.estrutura
uv run python -m src.reserva
```

As saídas agregadas estão em resultados/aula. O notebook lê essas tabelas por padrão. Para recalcular, selecione REFAZER_CNES na seção 5.23.

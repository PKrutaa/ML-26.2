# Procedência e transformação

1. No [DATASUS](https://datasus.saude.gov.br/transferencia-de-arquivos/), a fonte é SINAN, dengue, abrangência Brasil. Usamos os arquivos finais DENGBR22.dbc e DENGBR23.dbc do diretório `ftp://ftp.datasus.gov.br/dissemin/publicos/SINAN/DADOS/FINAIS/`. O notebook 01 lê 2022. O 05 só abre 2023 após a seleção.
2. [src/dados.py](../src/dados.py) fixa os hashes SHA-256 dos DBCs e do conversor [blast-dbf](https://github.com/eaglebh/blast-dbf/tree/f4b567e1248ae97f97f7c528e935c102da6bcd83). Se sua rede bloquear FTP, coloque os dois DBCs idênticos em `dados/brutos/`. Uma revisão da fonte gera erro de hash e exige conferência antes de alterar as constantes.
3. Os DBFs ficam em `dados/brutos/`. O leitor usa o tamanho de registro e os descritores de coluna do cabeçalho, ignora linhas excluídas e lê só a lista de campos. O filtro usa UF de notificação, ano da notificação e classificação final. No desenvolvimento exigimos encerramento até 31/12/2022 e não anterior à notificação.
4. O [dicionário do SINAN](https://portalsinan.saude.gov.br/images/documentos/Agravos/Dengue/DIC_DADOS_ONLINE.pdf) descreve as categorias. O ajuste usa apenas as variáveis abaixo. O CSV reduzido de 2022 fica em `dados/processados/`. Em 2023 a seleção é processada em memória.
5. As contagens agregadas por etapa ficam em [2022](../resultados/fluxo_2022.csv) e [2023](../resultados/fluxo_2023.csv). O Git ignora bases individuais, conversor compilado e modelos locais.

| Campos originais | Papel |
|---|---|
| NU_IDADE_N, CS_SEXO | Idade em anos completos, sexo registrado |
| FEBRE, MIALGIA, CEFALEIA, EXANTEMA | Febre, dor muscular, dor de cabeça e exantema |
| VOMITO, NAUSEA, DOR_COSTAS, CONJUNTVIT | Vômito, náusea, dor nas costas e conjuntivite |
| ARTRITE, ARTRALGIA, PETEQUIA_N, DOR_RETRO | Artrite, artralgia, petéquias e dor retro-orbital |
| DIABETES, HEMATOLOG, HEPATOPAT, RENAL | Diabetes, condição hematológica, hepática e renal |
| HIPERTENSA, ACIDO_PEPT, AUTO_IMUNE | Hipertensão, doença ácido-péptica e autoimune |
| CLASSI_FIN | Somente alvo, 10 versus 11 e 12 |
| DT_NOTIFIC, DT_ENCERRA, SG_UF_NOT | Somente seleção da coorte |

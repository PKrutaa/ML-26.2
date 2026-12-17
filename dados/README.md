# Procedência e transformação

> **Histórico do projeto.** Para a comparação atual de MLP e CART com 43 entradas, veja o [notebook consolidado](../notebooks/Dengue.ipynb). As etapas numeradas abaixo pertencem às rodadas anteriores.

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

## Segunda rodada

O notebook 06 reprocessa o mesmo arquivo de 2022 com três campos adicionais. O intervalo até a notificação vem de DT_NOTIFIC menos DT_SIN_PRI, com valores negativos tratados como ausentes e limite de 30 dias. LEUCOPENIA e LACO indicam leucopenia e prova do laço positiva na ficha geral. Não há garantia de disponibilidade no primeiro contato. Campos ALRM_* e GRAV_* continuam excluídos. A MLP ampliada usa ainda indicadores para idade menor que 5, 12, 18 e 60 anos e para intervalos de pelo menos 2, 4 e 7 dias. Para idade ausente, as comparações de faixa produzem zero.

O arquivo oficial DENGBR24.dbc fica no mesmo diretório FTP. O notebook 08 usa o mesmo recorte de 2023 e as mesmas observações para todas as estratégias. O [fluxo de 2024](../resultados/fluxo_2024.csv) registra as contagens. A extração de 2024 gera um DBF local de cerca de 2 GB.

## Confirmação final

O notebook 09 reaproveita DENGBR23.dbc para escolher os novos limiares. O notebook 10 reserva DENGBR25.dbc do mesmo diretório para [teste final](../resultados/teste_2025.csv). A unidade é a notificação em todos os anos. Os arquivos anuais são versões congeladas por hash em src/dados.py. A reamostragem é exclusiva do treino e não altera as contagens dos testes.

## Estudos de balanceamento e transferência regional

Os notebooks 11 a 15 reutilizam os DBFs criados nas etapas anteriores. Em 2023 e 2024 consideramos somente notificações encerradas dentro do mesmo ano. O recorte de 2025 permanece igual ao do notebook 10. A avaliação de transferência usa UF 41 (Paraná) em 2025, com histórico de 2024 do próprio estado. Nenhum registro do Paraná foi usado para ajustar pesos, cortes ou hiperparâmetros.

ID_UNIDADE e ID_MUNICIP servem para formar quatro indicadores históricos agregados do ano anterior e para a análise por unidade. Os códigos individuais não entram em X. CS_ESCOL_N e CS_GESTANT e o indicador de idade de 7 a 12 anos compõem o bloco de perfil avaliado. ALRM_HIPOT e GRAV_PULSO aparecem somente na auditoria de preenchimento. Os arquivos pkl em dados/processados são artefatos locais gerados pelos notebooks. Não abra arquivos pkl de terceiros.

## Painel histórico e avaliação em Goiás

O notebook 16 usa também DENGBR21.dbc no diretório de arquivos finais do SINAN. O SHA-256 foi fixado no código. 2021 fornece exclusivamente histórico. Os volumes de notificações por município e unidade são calculados com todos os registros no arquivo antes do filtro por classificação. Para uma linha de janeiro, os volumes de 1, 3 e 12 meses atrás referem-se a dezembro, outubro e janeiro do ano anterior. As contagens dependem da disponibilidade dos dados e podem conter revisões posteriores. Chaves vazias são agrupadas no cálculo de volumes e na separação dos serviços.

Os campos de sorotipo individual nunca entram na matriz do próprio ano. Usamos apenas agregados por UF de notificação de fichas encerradas no ano anterior com códigos 1 a 4 para sorotipo, mais a proporção de tipagem. O histórico de unidade e município do ano anterior não inclui fichas em aberto. Goiás usa o código 52 e históricos locais de 2024 para avaliar o ano de 2025. Os identificadores que permitem separar unidades ficam só nos arquivos locais ignorados pelo Git.

As confirmações adicionais usam os códigos 31 e 32, Minas Gerais e Espírito Santo, em 2024 e 2025. A sigla interna SE neste painel indica somente esse par de estados. As entradas nunca incluem a UF individual como código. A ordem revisada de imputação e criação de faixas está em src/amostra.py. Os notebooks anteriores à auditoria preservam as transformações já avaliadas.

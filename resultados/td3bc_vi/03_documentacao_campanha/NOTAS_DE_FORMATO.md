# Seeds nos CSVs de avaliação por cenário

As coletas `20261116T031037_888365Z` e `20261116T031135_603725Z` preservam o campo
`seed` original de cada cenário de avaliação no arquivo `avaliacoes_por_cenario.csv`.
A seed de treinamento é identificada pelo `run_key` nessas duas coletas.

A partir da coleta `20261116T031225_567526Z`, esse arquivo usa colunas explícitas:
`seed` para a seed de treinamento e `scenario_seed` para a seed do cenário.

Os resumos JSON brutos e os manifestos originais das coletas foram preservados.
Esta diferença de formato não altera episódios, desfechos ou métricas registradas.

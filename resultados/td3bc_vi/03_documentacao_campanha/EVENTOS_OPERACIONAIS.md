# Queda de energia e retomada

Em 16/11/2026 a campanha sofreu uma interrupção operacional. Havia 9.050 episódios
registrados: quatro execuções completas e base seed 2 com 1.050 episódios.
A retomada foi autorizada e efetuada em 16/11/2026, usando o checkpoint após 1.000
episódios da base seed 2. Os episódios 1.001–1.050 são refeitos; os registros originais
estão no recovery_archive oficial e na auditoria diagnostico_energia_20261116.

As coletas anteriores à queda continuam preservadas. Não concatenar CSVs de coletas
distintas como se fossem episódios novos: cada coleta é uma fotografia temporal.
Use a trajetória corrente para contagem, mantendo os registros anteriores como auditoria.
Os vídeos anteriores continuam sendo observações válidas do que foi registrado naquele
momento, com seus próprios timestamps. A retomada não é afirmada como idêntica bit a bit
a uma execução contínua sem queda.

O estado auxiliar do coletor, danificado por bytes nulos, foi reconstruído a partir dos
metadados de mídias existentes e verificadas. Os bytes anteriores foram copiados para
retomada_td3bc_20261116/auxiliares_antes_reativacao. Nenhum checkpoint foi alterado.
